"""Build PsychAD's per-(donor, cell-type) pseudobulk on the deployed recipe.

WHAT THIS IS FOR. The re-annotation (`reannotate_psychad.py`) assigns 6,320,459 nuclei to the
Siletti-31 superclusters. On its own that produces nothing usable. This turns those labels into the
substrate a transport arm consumes: a [n_donors, 31, 4785] matrix on the same normalisation the
deployed ROSMAP features were built with, so a ROSMAP-fitted model reads PsychAD on the scale it was
trained on.

THE RECIPE IS NOT RE-TYPED. `normalize_present_chunk`, `PseudobulkAccumulator`,
`assemble_full_output`, `resolve_panel_columns` and `map_cell_type_indices` are imported from
`build_seaad_pseudobulk.py`, which reproduces the deployed ROSMAP pipeline verbatim:

    subset raw counts to the 4,785-gene panel IN PANEL ORDER
      -> normalize_total(target_sum=1e4) whose denominator is the PANEL sum, not all genes
      -> log1p
      -> plain MEAN over a donor's cells of that type, so mean(log1p(CP10k)) and never log1p(mean)

An absent cell type is an all-zeros row, matching the deployed schema. A panel gene absent from
PsychAD's `var` is excluded from the per-cell denominator and its output column is NaN rather than
zero, because a gene nobody measured is not a gene measured at zero.

THE LAYOUT DIFFERENCES FROM SEA-AD, and each one is a place a silent error lives:
raw counts are in `layers/counts` rather than `layers/UMIs`; genes are `var/gene_id` rather than
`var/gene_ids`; barcodes are `obs/barcodekey`. **PsychAD's `X` is log-normalised and must never be
read here.** The guard refuses if the counts layer is not integer-valued.

REGION. PsychAD's biospecimen metadata records `tissue = dorsolateral prefrontal cortex` for all
1,494 donors, so every nucleus belongs to the deployed PFC slot, `REGION_ORDER[0]`. That is read from
the metadata rather than chosen.

WHAT THIS DOES NOT BUILD, AND WHAT THAT WOULD TAKE. The frozen deep encoder scores a donor from
`cell_data [total_cells, 4785]` plus `cell_offsets [32]` rather than from this matrix. That is an
ENGINEERING TASK of known size, not a boundary, and the path already exists:
`build_seaad_cell_tensors.py` does it for SEA-AD by reusing this same normalisation and calling the
pure, cohort-agnostic sampler `src.analysis.replication.seaad_cell_tensors.build_cell_data`. A
PsychAD driver changes the same three field names this file already changed (`layers/counts`,
`var/gene_id`, `obs/barcodekey`) and nothing in the sampler.

**The real cost is memory, and it is the one thing that needs designing.** That driver holds a
region's cells in float32 until per-donor sampling caps them, measured at roughly 26 GB for DFC's
1.36M cells; PsychAD is 6,320,459 cells, 4.6 times that. Restructuring the stream to sample
per donor as it goes, rather than after, is what makes it fit. Note also that EXP-335's
"2,625,469 parameters on 80 donors" ruled out TRAINING an encoder on a replication cohort. It says
nothing about INFERENCE with the frozen ROSMAP encoder, which is what this path does.

RUN, after the annotation completes:
    .venv/bin/python -u scripts/resdec_mhe/resilience_ops/build_psychad_pseudobulk.py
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

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (  # noqa: E402
    PseudobulkAccumulator, assemble_full_output, map_cell_type_indices, resolve_panel_columns,
)
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, REGION_ORDER  # noqa: E402

SRC = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
ANNOT = _ROOT / "outputs/canonical/psychad_reannotation/full"
PANEL = _ROOT / "data/precomputed/gene_names.npy"
OUT = _ROOT / "outputs/canonical/psychad_pseudobulk.npz"
REPORT = _ROOT / "outputs/canonical/psychad_pseudobulk_report.json"
CROSSWALK = _ROOT / "outputs/monocyte_quant/_matrix/gene_id_to_symbol.csv"

COUNTS_LAYER = "layers/counts"
GENE_FIELD = "var/gene_id"
REGION_SLOT = 0                      # REGION_ORDER[0] == "PFC"; PsychAD is DLPFC throughout


def _decode(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def read_labels(annot: Path) -> pd.DataFrame:
    """cell_id -> supercluster_name and donor, from the annotation's own outputs."""
    csv = annot / "output.csv"
    if not csv.exists():
        raise RuntimeError(f"no annotation at {csv}; run reannotate_psychad.py first")
    skip = 0
    with csv.open() as fh:
        for line in fh:
            if line.startswith("#"):
                skip += 1
            else:
                break
    lab = pd.read_csv(csv, skiprows=skip, usecols=["cell_id", "supercluster_name"])
    dn = pd.read_csv(annot / "cell_to_donor.csv")
    out = lab.merge(dn, on="cell_id", how="left", validate="one_to_one")
    if out["donor"].isna().any():
        raise RuntimeError(f"{int(out['donor'].isna().sum())} annotated cells have no donor")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=100_000,
                    help="nuclei per streamed chunk; the accumulator is exact at any size")
    ap.add_argument("--annot-dir", type=Path, default=ANNOT,
                    help="an annotation directory; a pilot's works and is the way to exercise "
                         "this end to end before the full pass lands")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()
    t0 = time.time()

    panel = [str(g) for g in np.load(PANEL, allow_pickle=True)]
    # Panel symbols to unversioned ENSG, through the GENCODE v44 crosswalk this project already
    # uses for the monocyte quantification and for EXP-337's coverage count.
    cw = pd.read_csv(CROSSWALK)
    sym2ens: dict[str, str] = {}
    for gid, sym in zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)):
        sym2ens.setdefault(sym, gid.split(".")[0])
    n_mapped = sum(1 for s in panel if s in sym2ens)
    print(f"panel: {len(panel)} symbols, {n_mapped} with a GENCODE v44 ENSG id", flush=True)
    lab = read_labels(args.annot_dir)
    print(f"annotation: {len(lab):,} nuclei over {lab['donor'].nunique():,} donors, "
          f"{lab['supercluster_name'].nunique()} distinct superclusters", flush=True)

    with h5py.File(SRC, "r") as fin:
        if COUNTS_LAYER not in fin:
            raise RuntimeError(f"{SRC} has no {COUNTS_LAYER}")
        g = fin[COUNTS_LAYER]
        n_obs, n_var = (int(v) for v in g.attrs["shape"])
        head = g["data"][:200_000]
        if not np.allclose(head, np.rint(head)):
            raise RuntimeError(f"{COUNTS_LAYER} is not integer-valued; PsychAD's X is the "
                               "log-normalised matrix and must not be used here")
        var_names = _decode(fin[GENE_FIELD][:])
        # THE ANNOTATION MUST LINE UP WITH THE ASSAY ROW FOR ROW, and a count check does not
        # establish that. Both the full pass and a pilot annotate a contiguous PREFIX, so the
        # barcodes are compared in order over however many rows the annotation covers.
        n_use = len(lab)
        if n_use > n_obs:
            raise RuntimeError(f"annotation has {n_use:,} rows, more than the assay's {n_obs:,}")
        bc = _decode(fin["obs/barcodekey"][:n_use])
        if bc != lab["cell_id"].astype(str).tolist():
            raise RuntimeError("annotation cell_ids do not match the assay barcodes in order; "
                               "the annotation is not a contiguous prefix of this assay")
        if n_use < n_obs:
            print(f"  PARTIAL annotation: {n_use:,} of {n_obs:,} nuclei. This is a pilot substrate "
                  f"and is not the deployable one.", flush=True)

        # THE PANEL IS SYMBOLS AND PsychAD's var IS ENSG, so the two must be put in one namespace
        # first. SEA-AD needs no such step because its var index carries symbols. Without this,
        # resolve_panel_columns matches nothing, every column is "missing", and the builder happily
        # writes an all-NaN array: measured on the pilot, 0 of 4,785 present.
        panel_ensg = [sym2ens.get(s) for s in panel]
        present_var_cols, present_out_pos, missing_genes, missing_out_pos = resolve_panel_columns(
            var_names, panel_ensg)
        n_present = len(present_var_cols)
        if n_present < 0.5 * len(panel):
            raise RuntimeError(
                f"only {n_present} of {len(panel)} panel genes resolve against PsychAD's var. "
                "That is a namespace failure, not sparse coverage, and the substrate it would "
                "write is mostly NaN. Refusing.")
        ct_idx, unknown = map_cell_type_indices(lab["supercluster_name"].to_numpy())
        donors = lab["donor"].to_numpy()
        print(f"  panel: {len(present_var_cols)} of {len(panel)} genes present, "
              f"{len(missing_genes)} missing", flush=True)
        if unknown:
            print(f"  supercluster names outside CELL_TYPE_ORDER (skipped): {unknown}", flush=True)

        acc = PseudobulkAccumulator(n_present=len(present_var_cols), n_cell_types=N_CELL_TYPES)
        indptr = g["indptr"]
        n_done = 0
        for lo in range(0, n_use, args.chunk_size):
            hi = min(lo + args.chunk_size, n_use)
            ip = indptr[lo:hi + 1]
            a, b = int(ip[0]), int(ip[-1])
            chunk = sp.csr_matrix((g["data"][a:b], g["indices"][a:b], ip - ip[0]),
                                  shape=(hi - lo, n_var))
            acc.update(chunk[:, present_var_cols], donors[lo:hi], ct_idx[lo:hi])
            n_done = hi
            if (lo // args.chunk_size) % 10 == 0:
                el = time.time() - t0
                print(f"    {n_done:,} / {n_use:,} nuclei  ({n_done/n_use:.1%}, "
                      f"{el/60:.1f} min elapsed)", flush=True)

    pseudobulk_present, counts = acc.finalize()
    full = assemble_full_output(pseudobulk_present, counts, present_out_pos, missing_out_pos,
                                n_panel=len(panel), n_cell_types=N_CELL_TYPES)

    ids = sorted(full)
    arr = np.stack([full[d]["pseudobulk"] for d in ids]).astype(np.float32)
    cell_counts = np.stack([full[d]["cell_counts"] for d in ids]).astype(np.int64)
    ct_mask = np.stack([full[d]["cell_type_mask"] for d in ids])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, pseudobulk=arr, subject_ids=np.array(ids, dtype=object),
                        cell_counts=cell_counts, cell_type_mask=ct_mask,
                        gene_names=np.array(panel, dtype=object),
                        cell_types=np.array(CELL_TYPE_ORDER, dtype=object))

    per_ct = cell_counts.sum(0)
    args.report.write_text(json.dumps({
        "question": "The per-(donor, cell-type) pseudobulk substrate PsychAD needs before any "
                    "transport arm can read it.",
        "recipe": "imported verbatim from build_seaad_pseudobulk.py, which reproduces the deployed "
                  "ROSMAP pipeline: panel subset in panel order, normalize_total(1e4) on the PANEL "
                  "sum, log1p, then a plain mean over a donor's cells of that type",
        "region": {"slot": REGION_SLOT, "name": REGION_ORDER[REGION_SLOT],
                   "why": "PsychAD biospecimen metadata records tissue = dorsolateral prefrontal "
                          "cortex for all 1,494 donors, so the slot is read and not chosen"},
        "source": {"file": str(SRC), "counts_layer": COUNTS_LAYER, "n_nuclei_assayed": int(n_obs), "n_nuclei_used": int(n_use),
                   "n_genes_assayed": int(n_var)},
        "panel": {"n_panel": len(panel), "n_with_a_gencode_ensg": n_mapped,
                  "namespace": "panel symbols mapped to unversioned ENSG via GENCODE v44; PsychAD var is ENSG while the panel and SEA-AD var are symbols", "n_present": int(n_present),
                  "n_missing": len(missing_genes), "missing_genes": list(missing_genes)[:50],
                  "missing_are_NaN_not_zero": True},
        "output": {"shape": list(arr.shape), "n_donors": len(ids)},
        "nuclei_per_cell_type": {CELL_TYPE_ORDER[i]: int(per_ct[i]) for i in range(N_CELL_TYPES)},
        "supercluster_names_outside_the_deployed_order": unknown,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    print(f"\n  wrote {arr.shape} for {len(ids)} donors")
    print(f"[WROTE] {args.out}")
    print(f"[WROTE] {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
