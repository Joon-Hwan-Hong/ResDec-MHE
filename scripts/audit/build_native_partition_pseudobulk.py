"""Rebuild the ROSMAP pseudobulk on NATIVE cell-type vocabularies, one pass, one artifact each.

WHY THIS EXISTS. Every per-cell-type number in this project is computed on the Allen ABC / Siletti
31-supercluster partition, and the pipeline has never been rebuilt on a native one. The question a
rebuild answers is whether the headline per-cell-type result is a property of the biology or of the
label: ROSMAP's DLPFC component carries its own `class` / `subset` / `state` annotation and the Xiong
2025 multiregion component carries its own `RNA.Class` / `RNA.Subclass` / `RNA.Subtype`, both on the
same cells the model was fitted on.

WHAT THIS BUILDS AND WHAT IT DOES NOT. It builds the pseudobulk half: per donor, per native label, the
mean over that donor's cells of the deployed 4,785-gene panel, which is exactly the row that
leave-one-cell-type-out zeroes. It does NOT build `cell_data`, the CCC edges or the per-region rows, so
it does not on its own feed a retrain. It feeds every row-level instrument, which is where the identity
and content questions live.

ONE PASS, EVERY PARTITION. The matrix is 3,913,067 by 4,785 with 2.99e9 stored values and reading it is
the dominant cost, so all rosters are accumulated in the same streaming pass rather than one pass each.

THE PRECONDITION IS THE WHOLE GUARD. Run with the ABC roster, this must reproduce the deployed
`data/precomputed/*.pt`. `cell_counts` are integers and must match EXACTLY. `pseudobulk` is a mean
accumulated in a different ORDER from the deployed per-donor computation, which is a REASSOCIATION and
not a code-motion change, so the right instrument is a tolerance plus the per-cell-type Spearman this
project uses as its fidelity anchor, not bit equality.

THE NATIVE LABELS ARE CARRIED BY POSITION, NOT BY A BARCODE MATCH. The modelling object is the exact
positional concatenation of the two ABC-mapped source files (measured, not assumed: see
`native_partition_diagnostic.py`), so the join is lossless and covers every cell. The script re-verifies
that concatenation on the barcodes before it reads a single expression value.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats

import sys

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
PREPROC = ROOT / "data/snRNAseq/adata_ROSMAP_preprocessed.h5ad"
DLPFC = DS / "DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
MULTI = DS / "multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad"
DEPLOYED = ROOT / "data/precomputed"
SEAAD_PURITY = ROOT / "outputs/canonical/interpretability/_abc_purity_16.json"
OUT_ROOT = ROOT / "data/precomputed_native"
REPORT = ROOT / "outputs/canonical/interpretability/native_partition_pseudobulk_build.json"

UNMAPPED = "<no native label in this component>"
# THE BAR, SET FROM THE ARITHMETIC RATHER THAN FROM THE RESULT. The deployed row is a float32 mean
# accumulated per donor; this one is a float64 mean accumulated in streaming order and cast at the
# end. That is a REASSOCIATION, so bit equality is the wrong instrument and so is any absolute bound
# chosen after seeing the difference. float32 carries 1.19e-7 relative precision per operation and a
# donor can hold tens of thousands of cells in one type, so a sequential float32 mean accumulates up
# to order 1e-5 relative error on its own. The bar is therefore RELATIVE, at 1e-4, an order above
# what float32 can produce and four orders below the 0.00409 span of the per-cell-type LOCO deltas
# these rows feed. The DISCRIMINATING instrument is the second one below: every compared row must
# agree in RANK, which is this project's fidelity anchor and which a wrong partition cannot pass.
PSEUDOBULK_RTOL = 1e-4
# The rank bar is "about 1.0, not identity", which is this project's stated fidelity anchor for
# exactly this class of comparison. Demanding Spearman EXACTLY 1.0 over 4,785 float32 genes is a
# bit-identity bar wearing a rank statistic's clothes: a handful of near-tied genes swap and the
# coefficient lands at 0.9999999995. 0.999 is the operational reading of the anchor, and it is four
# decimal orders above what a WRONG partition produces (a deliberately truncated pass scored 0.256).
SPEARMAN_MIN = 0.999


def cat(obs, name):
    g = obs[name]
    return ([c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]],
            g["codes"][:])


def decode(arr):
    return np.array([b.decode() if isinstance(b, bytes) else b for b in arr])


def build_label_arrays() -> tuple[dict, np.ndarray, list[str], dict]:
    """Every candidate partition as a (codes, names) pair over the merged cell ordering."""
    with h5py.File(DLPFC, "r") as f:
        o = f["obs"]
        d_index = decode(o[o.attrs["_index"]][:])
        d_subset_n, d_subset_c = cat(o, "subset")
        d_state_n, d_state_c = cat(o, "state")
    with h5py.File(MULTI, "r") as f:
        o = f["obs"]
        m_index = decode(o[o.attrs["_index"]][:])
        m_class_n, m_class_c = cat(o, "RNA.Class")
        m_subcl_n, m_subcl_c = cat(o, "RNA.Subclass")
        m_subty_n, m_subty_c = cat(o, "RNA.Subtype")
    with h5py.File(PREPROC, "r") as f:
        o = f["obs"]
        g_index = decode(o[o.attrs["_index"]][:])
        g_abc_n, g_abc_c = cat(o, "supercluster_name")
        g_don_n, g_don_c = cat(o, "ROSMAP_IndividualID")
        g_ds_n, g_ds_c = cat(o, "dataset")

    n_d = d_index.size
    join = {
        "dlpfc_block_identical": bool(np.array_equal(g_index[:n_d], d_index)),
        "multiregion_block_identical": bool(np.array_equal(g_index[n_d:], m_index)),
        "total_matches": bool(n_d + m_index.size == g_index.size),
    }
    if not all(join.values()):
        raise RuntimeError(f"the preprocessed object is not the positional concatenation of the two "
                           f"source files: {join}")

    is_dlpfc = g_ds_c == g_ds_n.index("DLPFC")

    def stitch(dl_codes, dl_names, mr_codes, mr_names):
        names = list(dl_names) + list(mr_names)
        codes = np.concatenate([np.asarray(dl_codes, dtype=np.int64),
                                np.asarray(mr_codes, dtype=np.int64) + len(dl_names)])
        return codes, names

    const_d = np.zeros(n_d, dtype=np.int64)
    const_m = np.zeros(m_index.size, dtype=np.int64)

    # The ABC roster is written in the DEPLOYED order, not the h5ad's alphabetical category order,
    # because this partition exists to reproduce the deployed tensors and a roster in a different
    # order would compare row 0 against row 0 while meaning two different cell types.
    from src.data.constants import CELL_TYPE_ORDER
    abc_lut = np.array([CELL_TYPE_ORDER.index(x) for x in g_abc_n], dtype=np.int64)

    parts = {
        "abc_supercluster_31": (abc_lut[g_abc_c.astype(np.int64)], list(CELL_TYPE_ORDER)),
        "rosmap_dlpfc_state_95": stitch(d_state_c, d_state_n, const_m, [UNMAPPED]),
        "rosmap_dlpfc_subset_7": stitch(d_subset_c, d_subset_n, const_m, [UNMAPPED]),
        "xiong_multiregion_subclass_34": stitch(const_d, [UNMAPPED], m_subcl_c, m_subcl_n),
        "xiong_multiregion_subtype_67": stitch(const_d, [UNMAPPED], m_subty_c, m_subty_n),
    }
    # The coarse tier both components DO share, harmonized by the name correspondence the diagnostic
    # verified against the cells (7 pairs, 6 agreeing on their modal ABC supercluster; the one
    # disagreement is MGE against CGE interneuron, inside the inhibitory class).
    coarse = {"Astrocytes": "Ast", "CUX2+": "Exc", "Endothelial": "Vasc", "Inhibitory": "Inh",
              "Microglia": "Mic_Immune", "OPCs": "OPC", "Oligodendrocytes": "Oli"}
    shared = sorted(set(coarse.values()))
    dl_map = np.array([shared.index(coarse[x]) for x in d_subset_n], dtype=np.int64)
    mr_map = np.array([shared.index(x) for x in m_class_n], dtype=np.int64)
    parts["native_shared_class_7"] = (
        np.concatenate([dl_map[d_subset_c], mr_map[m_class_c]]), shared)

    # SEA-AD's own Subclass, reachable on ROSMAP only as a modal recode of the ABC label, which merges
    # the two pairs SEA-AD's vocabulary does not separate and moves no cell between rows otherwise.
    modal = json.loads(SEAAD_PURITY.read_text())["modal"]
    absent = "<ABC label absent from SEA-AD cortex>"
    names = sorted(set(modal.values()) | {absent})
    lut = np.array([names.index(modal.get(x, absent)) for x in g_abc_n], dtype=np.int64)
    parts["seaad_subclass_recode_15"] = (lut[g_abc_c.astype(np.int64)], names)

    meta = {"merged_source_join": join, "n_cells": int(g_index.size),
            "n_dlpfc_component_cells": int(is_dlpfc.sum())}
    return parts, g_don_c.astype(np.int64), list(g_don_n), meta


def accumulate(parts, donor_codes, n_donors, chunk_rows: int, limit: int | None):
    """Stream the CSR once, accumulating a sum and a count per (donor, label) for every partition."""
    sums, counts = {}, {}
    for key, (codes, names) in parts.items():
        sums[key] = np.zeros((n_donors * len(names), 4785), dtype=np.float64)
        counts[key] = np.zeros(n_donors * len(names), dtype=np.int64)
    t0 = time.time()
    with h5py.File(PREPROC, "r") as f:
        X = f["X"]
        indptr = X["indptr"][:]
        n_rows = indptr.size - 1
        if limit:
            n_rows = min(n_rows, limit)
        data, indices = X["data"], X["indices"]
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            lo, hi = int(indptr[start]), int(indptr[stop])
            chunk = sp.csr_matrix(
                (data[lo:hi], indices[lo:hi], indptr[start:stop + 1] - lo),
                shape=(stop - start, 4785))
            m = stop - start
            for key, (codes, names) in parts.items():
                g = donor_codes[start:stop] * len(names) + codes[start:stop]
                # Only the (donor, label) groups this chunk actually touches get a dense row, so the
                # temporary is the size of the chunk's groups rather than of the whole roster.
                uniq, inv = np.unique(g, return_inverse=True)
                ind = sp.csr_matrix((np.ones(m, dtype=np.float64), (inv, np.arange(m))),
                                    shape=(uniq.size, m))
                sums[key][uniq] += (ind @ chunk).toarray()
                counts[key] += np.bincount(g, minlength=counts[key].size)
            done = stop / n_rows
            print(f"  {stop:>10,} / {n_rows:,} rows ({done:5.1%})  "
                  f"{time.time() - t0:7.1f}s elapsed", flush=True)
    return sums, counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunk-rows", type=int, default=250_000)
    ap.add_argument("--limit-rows", type=int, default=None,
                    help="stop after this many cells; for a smoke test only, and it makes the "
                         "reproduction precondition meaningless, so --strict refuses it")
    ap.add_argument("--check-donors", type=int, default=25,
                    help="donors sampled for the reproduction precondition against the deployed "
                         "tensors")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the ABC roster fails to reproduce the deployed pseudobulk")
    ap.add_argument("--verify-only", action="store_true",
                    help="skip the streaming pass and re-check the already-written trees; the "
                         "reproduction guard is the point of this script and must be re-runnable "
                         "without a rebuild")
    args = ap.parse_args()
    if args.strict and args.limit_rows:
        raise SystemExit("--strict and --limit-rows are contradictory: a partial pass cannot "
                         "reproduce the deployed tensors")

    if args.verify_only:
        return verify_only(args)
    parts, donor_codes, donor_names, meta = build_label_arrays()
    print(f"join verified: {meta['merged_source_join']}")
    for k, (c, n) in parts.items():
        print(f"  {k:32s} {len(n):>4d} labels")
    sums, counts = accumulate(parts, donor_codes, len(donor_names), args.chunk_rows, args.limit_rows)

    report = {"meta": meta, "partitions": {}, "recipe": (
        "per (donor, label) mean over that donor's cells of the deployed 4,785-gene panel, read from "
        "adata_ROSMAP_preprocessed.h5ad, which is already panel-subset, CP10k-normalised and log1p'd. "
        "This is the same quantity src/data/datasets.py::_compute_pseudobulk writes, accumulated in a "
        "streaming order rather than per donor.")}

    deployed = {Path(p).stem for p in glob.glob(str(DEPLOYED / "*.pt"))}
    for key, (codes, names) in parts.items():
        out_dir = OUT_ROOT / key
        out_dir.mkdir(parents=True, exist_ok=True)
        n_lab = len(names)
        written = 0
        for di, donor in enumerate(donor_names):
            if donor not in deployed:
                continue
            sl = slice(di * n_lab, (di + 1) * n_lab)
            cnt = counts[key][sl]
            pb = np.zeros((n_lab, 4785), dtype=np.float32)
            has = cnt > 0
            pb[has] = (sums[key][sl][has] / cnt[has][:, None]).astype(np.float32)
            torch.save({"pseudobulk": torch.from_numpy(pb),
                        "cell_counts": torch.from_numpy(cnt.copy()),
                        "cell_type_mask": torch.from_numpy(has.copy()),
                        "cell_type_order": list(names),
                        "subject_id": donor,
                        "partition": key}, out_dir / f"{donor}.pt")
            written += 1
        med = np.median(np.stack([counts[key][di * n_lab:(di + 1) * n_lab]
                                  for di, d in enumerate(donor_names) if d in deployed]), axis=0)
        report["partitions"][key] = {
            "roster_size": n_lab,
            "labels": list(names),
            "donors_written": written,
            "out_dir": str(out_dir),
            "present_roster_median_cells_ge_1": int((med >= 1).sum()),
            "median_cells_per_donor": {n: float(m) for n, m in zip(names, med)},
        }
        print(f"wrote {written} donors to {out_dir} ({n_lab} labels, "
              f"{int((med >= 1).sum())} present)")

    report["precondition_abc_reproduces_deployed"], ok = check_precondition(args.check_donors)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print_precondition(report["precondition_abc_reproduces_deployed"])
    print(f"wrote {REPORT}")
    if args.strict and not ok:
        return 1
    return 0


def check_precondition(n_check: int) -> tuple[dict, bool]:
    """The ABC roster written here must reproduce the deployed per-donor tensors.

    ONE implementation, called from the build path and from --verify-only, so re-checking cannot
    become a second instrument that disagrees with the one the build ran.
    """
    deployed = sorted({Path(p).stem for p in glob.glob(str(DEPLOYED / "*.pt"))})
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(deployed, size=min(n_check, len(deployed)), replace=False))
    max_abs, max_rel, spearmans, counts_equal = 0.0, 0.0, [], True
    for donor in sample:
        got = torch.load(OUT_ROOT / "abc_supercluster_31" / f"{donor}.pt",
                         map_location="cpu", weights_only=False)
        ref = torch.load(DEPLOYED / f"{donor}.pt", map_location="cpu", weights_only=False)
        if list(got["cell_type_order"]) != list(ref["cell_type_order"]):
            raise RuntimeError(f"{donor}: roster order differs from the deployed tensor")
        a, b = got["pseudobulk"].numpy(), ref["pseudobulk"].numpy()
        diff = np.abs(a - b)
        max_abs = max(max_abs, float(diff.max()))
        scale = np.maximum(np.abs(b).max(axis=1, keepdims=True), 1e-6)
        max_rel = max(max_rel, float((diff / scale).max()))
        counts_equal &= bool(np.array_equal(got["cell_counts"].numpy(),
                                            ref["cell_counts"].numpy()))
        for i in np.flatnonzero(ref["cell_counts"].numpy() > 0):
            if np.ptp(b[i]) > 0 and np.ptp(a[i]) > 0:
                spearmans.append(float(stats.spearmanr(a[i], b[i]).statistic))
    block = {
        "n_donors_checked": len(sample),
        "cell_counts_exactly_equal": counts_equal,
        "max_abs_pseudobulk_difference": max_abs,
        "max_relative_pseudobulk_difference": max_rel,
        "relative_tolerance": PSEUDOBULK_RTOL,
        "within_relative_tolerance": max_rel <= PSEUDOBULK_RTOL,
        "per_cell_type_spearman_min": float(np.min(spearmans)) if spearmans else None,
        "per_cell_type_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "rank_bar": SPEARMAN_MIN,
        "rows_at_or_above_rank_bar": int(sum(1 for r in spearmans if r >= SPEARMAN_MIN)),
        "all_rows_at_or_above_rank_bar": bool(spearmans and min(spearmans) >= SPEARMAN_MIN),
        "n_rows_compared": len(spearmans),
        "why_not_bit_equality": (
            "The deployed value is a float32 mean over a donor's cells computed per donor; this one "
            "is a float64 mean accumulated in streaming order and cast at the end. That is a "
            "REASSOCIATION, not code motion, so bit equality is the wrong instrument and an absolute "
            "bound chosen after seeing the difference would be fitting the bar to the result. Counts "
            "are integers and are compared exactly; values are compared relative to each row's own "
            "scale, and the discriminating check is that every row agrees in RANK."),
    }
    ok = (counts_equal and max_rel <= PSEUDOBULK_RTOL
          and bool(spearmans) and min(spearmans) >= SPEARMAN_MIN)
    return block, ok


def print_precondition(p: dict) -> None:
    print(f"\nPRECONDITION over {p['n_donors_checked']} donors: counts exact "
          f"{p['cell_counts_exactly_equal']}, max relative diff "
          f"{p['max_relative_pseudobulk_difference']:.3e} (tol {PSEUDOBULK_RTOL:.0e}, max absolute "
          f"{p['max_abs_pseudobulk_difference']:.3e}), rows at or above the rank bar "
          f"{p['rows_at_or_above_rank_bar']} of {p['n_rows_compared']} "
          f"(min Spearman {p['per_cell_type_spearman_min']:.10f}, bar {SPEARMAN_MIN})")


def verify_only(args) -> int:
    """Re-check the already-written trees without repeating the streaming pass."""
    block, ok = check_precondition(args.check_donors)
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    report["precondition_abc_reproduces_deployed"] = block
    REPORT.write_text(json.dumps(report, indent=2))
    print_precondition(block)
    print(f"wrote {REPORT}")
    return 1 if (args.strict and not ok) else 0


if __name__ == "__main__":
    raise SystemExit(main())
