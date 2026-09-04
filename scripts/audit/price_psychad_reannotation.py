"""What would it cost to re-annotate PsychAD's 6.32M nuclei to the Siletti 31?

WHY A PILOT AND NOT AN ESTIMATE. The goal's rule is to price a run before launching it, and this
programme's escalation threshold is about three hours. Everything the pipeline needs is already
here: `cell_type_mapper` 1.6.1 (the version `configs/cohorts/seaad.yaml` pins), the 8.7 GB
`precomputed_stats.siletti.training.h5`, and `query_markers.n10.20240221800.json`. PsychAD's `var`
already holds ENSG ids, so `map_to_ensembl` stays False exactly as it does for ROSMAP. The only
unknown is wall-clock.

TWO SIZES, NOT ONE, and that is the point. Loading an 8.7 GB reference is a FIXED cost paid once per
run, and mapping is a per-cell cost. A single small pilot extrapolated linearly would carry that
fixed cost 6.32M times over and overstate the total by hours. Running at two sizes and solving for
(fixed, per-cell) separates them, which is the difference between a price and a guess.

THE SLICE IS THE FIRST N NUCLEI, taken as a contiguous CSR row block so the extraction itself is
cheap. It is NOT a random sample and this is not an annotation anyone should use: the labels are
discarded and only the clock is kept. A production run maps every nucleus.

RUN: .venv/bin/python -u scripts/audit/price_psychad_reannotation.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

H5AD = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
MMC = Path("/host/milan/tank/Joon/neurodegeneration-connectome/data/mapmycells")
STATS = MMC / "precomputed_stats.siletti.training.h5"
MARKERS = MMC / "query_markers.n10.20240221800.json"
WORK = ROOT / "outputs/canonical/psychad_pricing"
OUT = ROOT / "outputs/canonical/psychad_reannotation_price.json"
PILOT_SIZES = (20_000, 80_000)
TOTAL_NUCLEI = 6_320_459


def slice_h5ad(n: int, dest: Path) -> float:
    """First n nuclei as a standalone h5ad. Contiguous CSR rows, so the read is cheap."""
    t0 = time.time()
    with h5py.File(H5AD, "r") as f:
        indptr = f["X"]["indptr"][: n + 1]
        lo, hi = int(indptr[0]), int(indptr[-1])
        data = f["X"]["data"][lo:hi]
        indices = f["X"]["indices"][lo:hi]
        n_genes = int(f["X"].attrs["shape"][1])
        genes = [g.decode() if isinstance(g, bytes) else str(g)
                 for g in f["var"]["gene_id"][:]]
    X = sp.csr_matrix((data, indices, indptr - indptr[0]), shape=(n, n_genes))
    a = ad.AnnData(X=X)
    a.var_names = genes
    a.obs_names = [f"cell_{i}" for i in range(n)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(dest)
    return time.time() - t0


def run_mapper(query: Path, out_json: Path, tmp: Path) -> float:
    """One FromSpecifiedMarkersRunner pass, the deployed method and parameters."""
    from cell_type_mapper.cli.from_specified_markers import FromSpecifiedMarkersRunner
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = {
        "query_path": str(query),
        "extended_result_path": str(out_json),
        "map_to_ensembl": False,
        "tmp_dir": str(tmp),
        "precomputed_stats": {"path": str(STATS)},
        "query_markers": {"serialized_lookup": str(MARKERS)},
        "type_assignment": {"normalization": "raw", "bootstrap_factor": 0.5,
                            "bootstrap_iteration": 100, "rng_seed": 42,
                            "n_processors": 8, "chunk_size": 5000},
    }
    t0 = time.time()
    FromSpecifiedMarkersRunner(input_data=cfg, args=[]).run()
    return time.time() - t0


def main() -> None:
    for p in (H5AD, STATS, MARKERS):
        if not p.exists():
            raise RuntimeError(f"pipeline input missing: {p}")
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in PILOT_SIZES:
        q = WORK / f"pilot_{n}.h5ad"
        t_slice = slice_h5ad(n, q)
        print(f"sliced {n:,} nuclei in {t_slice:.1f}s -> {q.stat().st_size/1e6:.0f} MB", flush=True)
        t_map = run_mapper(q, WORK / f"pilot_{n}_result.json", WORK / f"tmp_{n}")
        print(f"  mapped {n:,} nuclei in {t_map/60:.2f} min", flush=True)
        rows.append({"n": n, "slice_s": round(t_slice, 1), "map_s": round(t_map, 1)})
        q.unlink(missing_ok=True)
        shutil.rmtree(WORK / f"tmp_{n}", ignore_errors=True)

    (n1, t1), (n2, t2) = (rows[0]["n"], rows[0]["map_s"]), (rows[1]["n"], rows[1]["map_s"])
    per_cell = (t2 - t1) / (n2 - n1)
    fixed = t1 - per_cell * n1
    projected_s = fixed + per_cell * TOTAL_NUCLEI
    print(f"\n  fixed cost per run: {fixed/60:.2f} min   per-cell: {per_cell*1e6:.1f} us")
    print(f"  PROJECTED for {TOTAL_NUCLEI:,} nuclei: {projected_s/3600:.2f} h")

    OUT.write_text(json.dumps({
        "question": "Whether re-annotating PsychAD to the Siletti 31 fits under this programme's "
                    "three-hour escalation threshold.",
        "method": "FromSpecifiedMarkersRunner, the deployed harness: normalization raw, "
                  "bootstrap_factor 0.5, map_to_ensembl False (PsychAD var is already ENSG)",
        "inputs_all_present": {"cell_type_mapper": "1.6.1", "precomputed_stats": str(STATS),
                               "query_markers": str(MARKERS)},
        "pilots": rows,
        "two_sizes_because": "loading an 8.7 GB reference is a FIXED cost per run and mapping is a "
                             "per-cell cost; extrapolating one small pilot linearly carries the "
                             "fixed cost 6.32M times over",
        "fixed_cost_min": round(fixed / 60, 2),
        "per_cell_microseconds": round(per_cell * 1e6, 1),
        "total_nuclei": TOTAL_NUCLEI,
        "projected_hours": round(projected_s / 3600, 2),
        "escalation_threshold_hours": 3,
        # A BINARY VERDICT ON A TWO-POINT FIT IS OVERCONFIDENT. The per-cell term is the
        # difference between two runs, so its uncertainty propagates by the ratio below; report
        # the MARGIN and what a given error in that difference does to it, not a yes or no.
        "margin_vs_threshold_min": round((3 * 3600 - projected_s) / 60, 1),
        "margin_fraction": round(abs(3 * 3600 - projected_s) / (3 * 3600), 4),
        "sensitivity": {
            "per_cell_comes_from_a_difference_of_s": round(t2 - t1, 1),
            "hours_if_that_difference_were_10pct_larger":
                round((fixed + 1.1 * per_cell * TOTAL_NUCLEI) / 3600, 2),
            "hours_if_10pct_smaller":
                round((fixed + 0.9 * per_cell * TOTAL_NUCLEI) / 3600, 2)},
        "not_a_verdict": "the projection covers the ANNOTATION only. A production run also needs "
                         "the per-donor pseudobulk build afterwards, which is unpriced here, and "
                         "runs at n_processors 8 on a 64-core box so a tuned run has headroom. "
                         "Read the margin, not a threshold test.",
        "caveat": "the pilot maps the FIRST n nuclei as a contiguous CSR block, not a random "
                  "sample, and its labels are discarded. Only the clock is used. A production run "
                  "maps every nucleus and would also need the per-donor pseudobulk build after it.",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
