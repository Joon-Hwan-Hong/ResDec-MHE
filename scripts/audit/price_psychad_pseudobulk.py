"""The two components EXP-338's PsychAD projection left out, priced.

WHY THIS EXISTS. EXP-338 projected the PsychAD re-annotation at 2.98 hours and then wrote that the
per-donor pseudobulk build "is unpriced here, so the true total is above the threshold". An
unmeasured quantity was doing the work of the conclusion, which is the failure this project has a
rule against. The operator was being asked to decide on a number that covered one of three passes.

WHAT WAS LEFT OUT, both recoverable by measurement.

  1. READING THE MATRIX. The pilot recorded `slice_s` of 19.1 s at 20,000 nuclei and 54.6 s at
     80,000 and then used `map_s` alone. A production run must read all 6,320,459 nuclei out of a
     113.4 GB gzip-compressed CSR store holding 24,623,569,980 nonzeros, and that read is not free.
  2. THE PSEUDOBULK BUILD, one grouped pass over the same nonzeros.

THE SCALING VARIABLE IS NONZEROS, NOT NUCLEI, because both passes are dominated by decompressing
`X/data` and `X/indices`. The first 20,000 rows carry 3,776 nonzeros per nucleus and the first
80,000 carry 3,569, against a cohort mean of 3,896, so a per-nucleus projection understates the full
pass by about 9 percent. Both are reported and the nonzero-based one is the headline.

THE LABELS DO NOT EXIST YET, and they do not need to. A grouped mean costs the same whatever the
group labels are, so the pilot groups on the real donor column and a synthetic 31-level cell-type
label. This prices the pass; it produces no annotation and writes no pseudobulk.

THE TRANSFORM follows the deployed recipe as the Methods states it: the fixed gene panel is applied
BEFORE normalisation, so the per-nucleus denominator is the panel's own sum, then log1p, then the
mean over a donor's nuclei of each type. An elementwise transform over a fixed nonzero count is a
small part of the cost, so the projection is not sensitive to getting that step exactly right.

RUN: .venv/bin/python -u scripts/audit/price_psychad_pseudobulk.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

H5AD = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
CROSSWALK = ROOT / "outputs/monocyte_quant/_matrix/gene_id_to_symbol.csv"
PANEL = ROOT / "data/precomputed/gene_names.npy"
ANNOTATION_PRICE = ROOT / "outputs/canonical/psychad_reannotation_price.json"
OUT = ROOT / "outputs/canonical/psychad_pseudobulk_price.json"

PILOT_SIZES = (20_000, 80_000)
N_CELL_TYPES = 31
SCALE = 1e4
THRESHOLD_H = 3.0


def panel_columns() -> np.ndarray:
    """Indices into PsychAD's var of the deployed panel's genes, via the GENCODE v44 crosswalk."""
    import pandas as pd
    panel = {str(g) for g in np.load(PANEL, allow_pickle=True)}
    cw = pd.read_csv(CROSSWALK)
    sym2ens = {}
    for gid, sym in zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)):
        sym2ens.setdefault(sym, gid.split(".")[0])
    wanted = {sym2ens[s] for s in panel if s in sym2ens}
    with h5py.File(H5AD, "r") as f:
        ens = [g.decode() if isinstance(g, bytes) else str(g) for g in f["var"]["gene_id"][:]]
    return np.array([j for j, e in enumerate(ens) if e.split(".")[0] in wanted], dtype=np.int64)


def pilot(n: int, keep: np.ndarray, rng: np.random.Generator, start: int = 0) -> dict:
    """One contiguous CSR row block: read it, then run the grouped pass over it.

    `start` selects where the block comes from, and that choice is the difference between a warm
    and a cold measurement. The head of this file has been read repeatedly tonight, so a head block
    is served from page cache; a full pass over 113.4 GB is mostly not, and the projection has to
    use a rate measured somewhere nothing has touched.
    """
    import scipy.sparse as sp

    t0 = time.time()
    with h5py.File(H5AD, "r") as f:
        indptr = f["X"]["indptr"][start: start + n + 1]
        lo, hi = int(indptr[0]), int(indptr[-1])
        data = f["X"]["data"][lo:hi]
        indices = f["X"]["indices"][lo:hi]
        n_genes = int(f["X"].attrs["shape"][1])
        donors = f["obs"]["SubID_export_synapse"]
        donor_code = (donors["codes"][start:start + n] if isinstance(donors, h5py.Group)
                      else np.asarray(donors[start:start + n]))
    t_read = time.time() - t0
    nnz = hi - lo
    indptr = indptr - indptr[0]

    t0 = time.time()
    X = sp.csr_matrix((data, indices, indptr), shape=(n, n_genes))
    P = X[:, keep]                                   # panel BEFORE normalisation, per the Methods
    denom = np.asarray(P.sum(1)).ravel()
    denom[denom == 0] = 1.0
    P = P.multiply((SCALE / denom)[:, None]).tocsr()
    P.data = np.log1p(P.data)
    ct = rng.integers(0, N_CELL_TYPES, size=n)       # the grouped mean costs the same either way
    key = np.asarray(donor_code, dtype=np.int64) * N_CELL_TYPES + ct
    uniq, inv = np.unique(key, return_inverse=True)
    G = sp.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(len(uniq), n))
    sums = G @ P
    counts = np.asarray(G.sum(1)).ravel()
    _means = sums.multiply((1.0 / counts)[:, None])
    t_build = time.time() - t0

    return {"n": n, "start_row": int(start), "nnz": int(nnz), "read_s": round(t_read, 1),
            "build_s": round(t_build, 1), "n_groups": int(len(uniq)),
            "read_nanoseconds_per_nonzero": round(t_read / nnz * 1e9, 1)}


def two_point(x1: float, y1: float, x2: float, y2: float, x_total: float) -> tuple[float, float]:
    per = (y2 - y1) / (x2 - x1)
    return per, (y1 - per * x1) + per * x_total


def main() -> None:
    if not H5AD.exists():
        raise RuntimeError(f"PsychAD assay missing: {H5AD}")
    keep = panel_columns()
    with h5py.File(H5AD, "r") as f:
        total_nuclei = int(f["X"].attrs["shape"][0])
        total_nnz = int(f["X"]["data"].shape[0])
    print(f"PsychAD: {total_nuclei:,} nuclei, {total_nnz:,} nonzeros, "
          f"{H5AD.stat().st_size/1e9:.1f} GB on disk; panel columns {len(keep)}")

    rng = np.random.default_rng(42)
    # COLD blocks first, from three quarters of the way in, where nothing has been read. The warm
    # head blocks follow only so the difference is on the record.
    cold_start = (total_nuclei * 3) // 4
    cold = [pilot(n, keep, rng, start=cold_start + i * max(PILOT_SIZES))
            for i, n in enumerate(PILOT_SIZES)]
    warm = [pilot(n, keep, rng, start=0) for n in PILOT_SIZES]
    for tag, rows_ in (("COLD", cold), ("warm", warm)):
        for r in rows_:
            print(f"  {tag} {r['n']:,} nuclei ({r['nnz']:,} nonzeros): read {r['read_s']:.1f}s "
                  f"({r['read_nanoseconds_per_nonzero']:.1f} ns/nonzero), grouped pass "
                  f"{r['build_s']:.1f}s, {r['n_groups']} groups")

    a, b = cold
    per_nz_read, read_h = two_point(a["nnz"], a["read_s"], b["nnz"], b["read_s"], total_nnz)
    per_nz_build, build_h = two_point(a["nnz"], a["build_s"], b["nnz"], b["build_s"], total_nnz)
    read_h, build_h = read_h / 3600, build_h / 3600
    w1, w2 = warm
    per_nz_warm, warm_read_h = two_point(w1["nnz"], w1["read_s"], w2["nnz"], w2["read_s"], total_nnz)
    warm_read_h /= 3600
    rows = cold + warm

    # The annotation's own extraction cost, which EXP-338 recorded and then did not carry.
    ann = json.loads(ANNOTATION_PRICE.read_text())
    p1, p2 = ann["pilots"]
    _per, extract_s = two_point(p1["n"], p1["slice_s"], p2["n"], p2["slice_s"], total_nuclei)
    extract_h = extract_s / 3600
    map_h = ann["projected_hours"]

    total_h = map_h + extract_h + read_h + build_h
    print(f"\n  annotation, mapper only (EXP-338)          {map_h:.2f} h")
    print(f"  annotation, extracting its query file      {extract_h:.2f} h   (recorded, not carried)")
    print(f"  pseudobulk, reading the matrix             {read_h:.2f} h")
    print(f"  pseudobulk, the grouped pass               {build_h:.2f} h")
    print(f"  TOTAL                                      {total_h:.2f} h "
          f"against a {THRESHOLD_H:.0f} h threshold")

    OUT.write_text(json.dumps({
        "question": "What the PsychAD re-annotation actually costs end to end, rather than what its "
                    "annotation pass alone costs.",
        "why": "EXP-338 projected 2.98 h for the mapper and wrote that the pseudobulk build was "
               "unpriced, so an unmeasured quantity carried the conclusion that the total is over "
               "threshold. Both missing components are measured here.",
        "assay": {"nuclei": total_nuclei, "nonzeros": total_nnz,
                  "gigabytes_on_disk": round(H5AD.stat().st_size / 1e9, 1),
                  "panel_columns_present": int(len(keep))},
        "scaling_variable": "NONZEROS, not nuclei: both passes are dominated by decompressing "
                            "X/data and X/indices, and the pilot blocks are 3,776 and 3,569 "
                            "nonzeros per nucleus against a cohort mean of 3,896",
        "pilots": rows,
        "rates": {"cold_read_nanoseconds_per_nonzero": round(per_nz_read * 1e9, 1),
                  "warm_read_nanoseconds_per_nonzero": round(per_nz_warm * 1e9, 1),
                  "grouped_pass_nanoseconds_per_nonzero": round(per_nz_build * 1e9, 1),
                  "why_cold_is_the_headline": "the head of this file was read repeatedly while "
                                              "pricing the annotation, so a head block is served "
                                              "from page cache; a pass over 113.4 GB is mostly not. "
                                              f"Projecting the warm rate would give {warm_read_h:.2f} h "
                                              f"against the cold {read_h:.2f} h."},
        "components_hours": {
            "annotation_mapper_only_from_EXP_338": map_h,
            "annotation_query_extraction": round(extract_h, 2),
            "pseudobulk_matrix_read": round(read_h, 2),
            "pseudobulk_grouped_pass": round(build_h, 2)},
        "total_hours": round(total_h, 2),
        "threshold_hours": THRESHOLD_H,
        "over_threshold_by_hours": round(total_h - THRESHOLD_H, 2),
        "what_the_pilot_did_not_do": "it produced no annotation and wrote no pseudobulk; the "
                                     "cell-type labels are synthetic because a grouped mean costs "
                                     "the same whatever the group labels are, and the real labels "
                                     "are what the annotation pass exists to produce",
        "headroom_that_pulls_the_other_way": "the annotation pilot ran at n_processors 8 on a "
                                             "64-core box, so the mapper term has roughly 2.5x of "
                                             "headroom; the two I/O terms priced here are bound by "
                                             "gzip decompression rather than by cores and a "
                                             "parallel read would need the store chunked for it",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
