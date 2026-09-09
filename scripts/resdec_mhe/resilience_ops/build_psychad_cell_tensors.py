"""Build PsychAD's per-donor `cell_data` + `cell_offsets`, the one input a full-stack transport lacks.

WHY THIS EXISTS. `run_psychad_transport.py` is a TabPFN in-context transport: it never loads an
encoder checkpoint, so two encoders that differ return the SAME number through it. Any comparison of
trained arms on PsychAD needs the deep encoder to actually run, and the encoder consumes cell-level
tensors that nothing has built for this cohort. Everything else is already on disk: the pseudobulk is
`[1494, 31, 4785]` on the deployed panel with its cell-type mask, and the base term for all 762
scorable donors is in `psychad_transport.json`.

THE RECIPE IS IMPORTED, NEVER RETYPED. `normalize_present_chunk`, `resolve_panel_columns` and
`map_cell_type_indices` come from `build_seaad_pseudobulk`, which reproduces the deployed ROSMAP
pipeline verbatim, and the sampler is `seaad_cell_tensors.build_cell_data`, which is pure and
cohort-agnostic despite its module name. The three PsychAD field differences are the same three
`build_psychad_pseudobulk.py` already handles: counts in `layers/counts`, genes as ENSEMBL in
`var/gene_id`, barcodes in `obs/barcodekey`. The panel is symbols, so it goes through the same
GENCODE v44 crosswalk.

MEMORY IS BOUNDED BY A FACT ABOUT THE FILE, not by a sampling shortcut. `obs/SubID_export_synapse`
changes 1,493 times over 1,494 donors, so each donor's cells are CONTIGUOUS. One donor is read at a
time and the largest carries 16,528 nuclei, about 316 MB of float32 on the panel. The SEA-AD builder
holds a whole region and needs roughly 26 GB for 1.36M cells; streaming per donor is what makes 6.3M
fit, and it does NOT change the sampling rule, because `build_cell_data` still sees every one of a
donor's cells before it chooses.

THE DEPLOYED SAMPLER, UNCHANGED. `max_cells_per_type=1000`, `min_cells_threshold=50`, a fresh
`default_rng(42)` per donor advanced across `CELL_TYPE_ORDER`. A cell type under 50 cells is dropped
and its offset does not advance; over 1000 it is `rng.choice(n, 1000, replace=False)`. Exact barcodes
need not match the ROSMAP loader, only the rule, which is the same allowance the SEA-AD builder
records.

ONLY THE SCORABLE DONORS BY DEFAULT. 762 of the 1,494 carry an outcome. **MEASURED ON THE FULL RUN:
3,123,988 nuclei seen, 2,420,682 kept after the deployed cap, 19.0 min, 44 GB logical and 11 GB on
disk** because the storage layer compresses about fourfold and every row carries a zero for each of
the 355 panel genes PsychAD does not measure.

TWO PROJECTIONS OF MINE WERE WRONG AND THE CHEAPER ONE WAS BETTER. A three-donor pilot gave 82.4 MB
per donor and 63 GB; the true mean is 57.7 MB, because three donors do not sample the size
distribution. And that figure was `os.path.getsize`, a LOGICAL size quoted as though it were disk
usage. A capped-nuclei calculation done with no pilot at all gave 47.8 GB, within 8 percent of the
44 GB logical truth. `--all-donors` builds the remaining 732 donors.

RUNTIME SCALES WITH DONORS, not with the pilot: about 1.5 s per donor once the ~1 min fixed setup
(decoding 6.3M barcodes to check the annotation lines up) is paid.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/build_psychad_cell_tensors.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.build_psychad_pseudobulk import (  # noqa: E402
    ANNOT, CROSSWALK, GENE_FIELD, PANEL, SRC, _decode, read_labels,
)
from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (  # noqa: E402
    TARGET_SUM, map_cell_type_indices, normalize_present_chunk, resolve_panel_columns,
)
from src.analysis.replication.seaad_cell_tensors import build_cell_data  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES  # noqa: E402

OUT_ROOT = _ROOT / "outputs/replication/psychad/cell_tensors"
REPORT = _ROOT / "outputs/canonical/psychad_cell_tensors_report.json"
TRANSPORT = _ROOT / "outputs/canonical/psychad_transport.json"
DONOR_FIELD = "obs/SubID_export_synapse"
COUNTS_LAYER = "layers/counts"
SAMPLING_SEED = 42


def donor_blocks(codes: np.ndarray, categories: list[str]) -> list[tuple[str, int, int]]:
    """Contiguous `(donor, lo, hi)` row ranges, refusing a file that is not grouped by donor.

    The whole memory argument rests on contiguity, so it is asserted rather than assumed: a donor
    appearing in two separate blocks would make a per-donor read silently drop the second one.
    """
    change = np.flatnonzero(np.diff(codes) != 0) + 1
    bounds = np.concatenate([[0], change, [len(codes)]])
    blocks = [(categories[int(codes[lo])], int(lo), int(hi))
              for lo, hi in zip(bounds[:-1], bounds[1:])]
    seen: dict[str, int] = {}
    for d, _lo, _hi in blocks:
        seen[d] = seen.get(d, 0) + 1
    split = {d: n for d, n in seen.items() if n > 1}
    if split:
        raise RuntimeError(
            f"{len(split)} donor(s) occupy more than one contiguous block, e.g. "
            f"{sorted(split)[:5]}. This builder reads one block per donor, so it would drop every "
            f"block after the first. Group the file by donor or restore the chunked collector.")
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot-dir", type=Path, default=ANNOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--all-donors", action="store_true",
                    help="build all 1,494 donors rather than the 762 that carry an outcome")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after this many donors; for exercising the path end to end")
    args = ap.parse_args()
    t0 = time.time()

    panel = [str(g) for g in np.load(PANEL, allow_pickle=True)]
    cw = pd.read_csv(CROSSWALK)
    sym2ens: dict[str, str] = {}
    for gid, sym in zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)):
        sym2ens.setdefault(sym, gid.split(".")[0])
    lab = read_labels(args.annot_dir)
    ct_idx, unknown = map_cell_type_indices(lab["supercluster_name"].to_numpy())
    print(f"panel {len(panel)} symbols; annotation {len(lab):,} nuclei", flush=True)
    if unknown:
        print(f"  supercluster names outside CELL_TYPE_ORDER (skipped): {unknown}", flush=True)

    wanted: set[str] | None = None
    if not args.all_donors:
        wanted = {str(d) for d in json.loads(TRANSPORT.read_text())["donor_ids"]}
        print(f"  restricting to the {len(wanted)} donors with a scorable outcome", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    per_ct_total = np.zeros(N_CELL_TYPES, dtype=np.int64)
    rows = []

    with h5py.File(SRC, "r") as fin:
        g = fin[COUNTS_LAYER]
        n_obs, n_var = (int(v) for v in g.attrs["shape"])
        head = g["data"][:200_000]
        if not np.allclose(head, np.rint(head)):
            raise RuntimeError(f"{COUNTS_LAYER} is not integer-valued; PsychAD's X is the "
                               "log-normalised matrix and must not be used here")
        n_use = len(lab)
        if n_use > n_obs:
            raise RuntimeError(f"annotation has {n_use:,} rows against the assay's {n_obs:,}")
        bc = _decode(fin["obs/barcodekey"][:n_use])
        if bc != lab["cell_id"].astype(str).tolist():
            raise RuntimeError("annotation cell_ids do not match the assay barcodes in order")

        var_names = _decode(fin[GENE_FIELD][:])
        panel_ensg = [sym2ens.get(s) for s in panel]
        present_var_cols, present_out_pos, missing_genes, missing_out_pos = resolve_panel_columns(
            var_names, panel_ensg)
        if len(present_var_cols) < 0.5 * len(panel):
            raise RuntimeError(
                f"only {len(present_var_cols)} of {len(panel)} panel genes resolve against "
                "PsychAD's var; that is a namespace failure, not sparse coverage. Refusing.")
        print(f"  panel: {len(present_var_cols)} present, {len(missing_genes)} missing", flush=True)

        dgrp = fin[DONOR_FIELD]
        codes = dgrp["codes"][:n_use]
        cats = _decode(dgrp["categories"][:])
        blocks = [b for b in donor_blocks(codes, cats) if wanted is None or b[0] in wanted]
        if args.limit:
            blocks = blocks[: args.limit]
        print(f"  {len(blocks)} donor blocks to build", flush=True)

        indptr = g["indptr"]
        for i, (donor, lo, hi) in enumerate(blocks, 1):
            ip = indptr[lo:hi + 1]
            a, b = int(ip[0]), int(ip[-1])
            block = sp.csr_matrix((g["data"][a:b], g["indices"][a:b], ip - ip[0]),
                                  shape=(hi - lo, n_var))
            # Normalisation is the deployed one: panel subset FIRST, so the CP10k denominator is the
            # panel sum and not the whole transcriptome, then log1p.
            norm = np.asarray(normalize_present_chunk(block[:, present_var_cols],
                                                      TARGET_SUM).todense(), dtype=np.float32)
            cts = ct_idx[lo:hi]
            cells_by_ct: dict[str, np.ndarray] = {}
            for k, name in enumerate(CELL_TYPE_ORDER):
                sel = np.flatnonzero(cts == k)
                if sel.size == 0:
                    continue
                # Scatter present-panel columns back to full panel width; a panel gene PsychAD does
                # not measure stays 0 here, matching how the deployed model encodes an absent gene
                # in a cell row.
                full = np.zeros((sel.size, len(panel)), dtype=np.float32)
                full[:, present_out_pos] = norm[sel]
                cells_by_ct[name] = full
            cell_data, cell_offsets = build_cell_data(
                cells_by_ct, min_cells_threshold=50, max_cells_per_type=1000,
                seed=SAMPLING_SEED, n_genes=len(panel))
            per_ct_total += np.diff(cell_offsets)
            torch.save({
                "cell_data": torch.from_numpy(cell_data),
                "cell_offsets": torch.from_numpy(cell_offsets),
                "donor_id": str(donor),
                "region": "PFC",
                "n_cells_kept": int(cell_offsets[-1]),
                "cell_type_order": list(CELL_TYPE_ORDER),
            }, args.out_root / f"{donor}.pt")
            rows.append({"donor": str(donor), "n_cells_seen": int(hi - lo),
                         "n_cells_kept": int(cell_offsets[-1])})
            if i % 25 == 0 or i == len(blocks):
                el = (time.time() - t0) / 60
                print(f"    {i}/{len(blocks)} donors, {sum(r['n_cells_kept'] for r in rows):,} "
                      f"rows kept, {el:.1f} min", flush=True)

    np.save(args.out_root / "gene_names.npy", np.array(panel, dtype=object))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "what": "per-donor cell_data / cell_offsets for PsychAD, the one input a full-stack "
                "transport of the deep encoder lacked",
        "recipe": "imported from build_seaad_pseudobulk (panel subset in panel order, "
                  "normalize_total(1e4) on the PANEL sum, log1p) and sampled by "
                  "seaad_cell_tensors.build_cell_data at the deployed 1000 / 50 / random rule",
        "memory": "one donor at a time; obs/SubID_export_synapse is contiguous per donor, asserted "
                  "in donor_blocks, so the sampler still sees every cell of a donor before choosing",
        "sampling_seed": SAMPLING_SEED,
        "n_donors": len(rows),
        "restricted_to_scorable": wanted is not None,
        "n_cells_seen": int(sum(r["n_cells_seen"] for r in rows)),
        "n_cells_kept": int(sum(r["n_cells_kept"] for r in rows)),
        "per_cell_type_kept": {c: int(n) for c, n in zip(CELL_TYPE_ORDER, per_ct_total)},
        "panel_genes_present": int(len(present_var_cols)),
        "panel_genes_missing": int(len(missing_genes)),
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "per_donor": rows,
    }, indent=1) + "\n")
    def _rel(q: Path) -> str:
        try:
            return str(q.resolve().relative_to(_ROOT))
        except ValueError:
            return str(q)
    print(f"\n[WROTE] {len(rows)} donor tensors under {_rel(args.out_root)}")
    print(f"[WROTE] {_rel(args.report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
