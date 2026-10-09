"""Per-donor, per-population nuclear-quality medians from the source single-nucleus objects (item 3).

Pre-registration: outputs/canonical/review_cycle_20261009/hes4/PLAN.md.

The deployed pseudobulk (data/precomputed/*.pt) averages every nucleus a donor has in a
population, pooled over both sources (DLPFC, Green 2024; multiregion, Liu 2025) and all
regions (src/data/datasets.py _compute_pseudobulk). This builds, over the same nuclei, two
per-nucleus quality measures and their per-(donor, population) medians:

  pct_mt   mitochondrial read fraction, MT- gene counts / total counts of the nucleus.
  n_genes  genes detected in the nucleus.

Sources (the objects merged by src/data/preprocessing.merge_h5ads):
  DLPFC: population and donor from ROSMAP_DLPFC_ABC_mapped.h5ad obs (supercluster_name,
         individualID), n_genes = obs nFeature_RNA. That object has no MT column and its X is
         mixed-scale, so MT and total counts are computed from the raw integer counts in the seven
         h5ad_rawcounts/*.h5ad parts (gene symbols, all 13 MT- genes), joined by barcode.
         Computed totals are checked against obs nCount_RNA.
  Multiregion: ROSMAP_111.h5ad obs pct_counts_mt (percent, divided by 100) and
         n_genes_by_counts, with ROSMAP_IndividualID and supercluster_name.
Gene sets differ between sources (DLPFC parts about 20k genes, multiregion 36,601), so n_genes and
the MT denominator are each source's own; per-source medians are kept beside the pooled ones.

Check: per-(donor, population) nucleus counts must equal the .pt cell_counts for all 516 donors.

RUN (detached): .venv/bin/python scripts/audit/review_cycle_hes4_nuclear_qc_20261009.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
ABC = DS / "DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
PARTS = sorted((DS / "DLPFC/h5ad_rawcounts").glob("*.h5ad"))
MR = DS / "multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad"
COHORT = ROOT / "cache/metadata_cohort_filtered.parquet"
PB = ROOT / "data/precomputed"
OUT = ROOT / "outputs/canonical/review_cycle_20261009/hes4"
# Reads are aligned to the gzip chunk (536,870,911 elements), so each chunk is decompressed once.


def _str(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)


def read_obs_col(g, name):
    o = g[name]
    if isinstance(o, h5py.Group):
        cats = _str(o["categories"][:])
        codes = o["codes"][:]
        out = np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
        return out
    v = o[:]
    return _str(v) if v.dtype.kind in "SO" else v


def part_mt(path: Path) -> pd.DataFrame:
    t0 = time.time()
    with h5py.File(path, "r") as f:
        bc = _str(f["obs/_index"][:])
        genes = _str(f["var/_index"][:])
        mt = np.where(np.char.startswith(genes.astype(str), "MT-"))[0]
        indptr = f["X/indptr"][:].astype(np.int64)
        n = len(indptr) - 1
        mt_counts = np.zeros(n)
        tot = np.zeros(n)
        is_mt = np.zeros(len(genes), dtype=bool)
        is_mt[mt] = True
        nnz = int(indptr[-1])
        slab = int(f["X/data"].chunks[0])
        for s in range(0, nnz, slab):
            e = min(nnz, s + slab)
            d = f["X/data"][s:e]
            ix = f["X/indices"][s:e]
            r0 = int(np.searchsorted(indptr, s, side="right") - 1)
            r1 = int(np.searchsorted(indptr, e - 1, side="right") - 1)
            starts = np.clip(indptr[r0:r1 + 1], s, e) - s
            lens = np.diff(np.append(starts, e - s))
            rid = np.repeat(np.arange(r0, r1 + 1), lens)
            tot += np.bincount(rid, weights=d, minlength=n)
            m = is_mt[ix]
            mt_counts += np.bincount(rid[m], weights=d[m], minlength=n)
            del d, ix, rid, m
        n_counts = f["obs/nCount_RNA"][:]
        n_feat = f["obs/nFeature_RNA"][:]
    print(f"{path.name}: {n} nuclei, {len(mt)} MT genes, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame({"barcode": bc, "mt_counts": mt_counts, "total_counts": tot,
                         "obs_nCount_RNA": n_counts, "parts_nnz": np.diff(indptr),
                         "parts_nFeature_RNA": n_feat, "part": path.name, "n_mt_genes": len(mt)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(part_mt, PARTS))
    dl = pd.concat(parts, ignore_index=True)
    assert dl["barcode"].is_unique
    with h5py.File(ABC, "r") as f:
        o = f["obs"]
        abc = pd.DataFrame({"barcode": read_obs_col(o, "_index"),
                            "donor": read_obs_col(o, "individualID"),
                            "population": read_obs_col(o, "supercluster_name"),
                            "n_genes": o["nFeature_RNA"][:]})
    assert abc["barcode"].is_unique and len(abc) == len(dl), (len(abc), len(dl))
    dl = abc.merge(dl, on="barcode", how="left", validate="one_to_one")
    assert dl["mt_counts"].notna().all()
    total_check = {
        "max_abs_total_minus_nCount": float(np.abs(dl["total_counts"] - dl["obs_nCount_RNA"]).max()),
        "n_mismatch_gt_0.5": int((np.abs(dl["total_counts"] - dl["obs_nCount_RNA"]) > 0.5).sum()),
        "nFeature_abc_equals_parts": bool((dl["n_genes"].to_numpy() == dl["parts_nFeature_RNA"].to_numpy()).all()),
        "max_abs_parts_nnz_minus_nFeature": float(np.abs(dl["parts_nnz"] - dl["parts_nFeature_RNA"]).max()),
    }
    dl["pct_mt"] = dl["mt_counts"] / dl["total_counts"]
    dl["source"] = "DLPFC"
    with h5py.File(MR, "r") as f:
        o = f["obs"]
        mr = pd.DataFrame({"barcode": read_obs_col(o, "_index"),
                           "donor": read_obs_col(o, "ROSMAP_IndividualID"),
                           "population": read_obs_col(o, "supercluster_name"),
                           "n_genes": o["n_genes_by_counts"][:],
                           "pct_mt": o["pct_counts_mt"][:] / 100.0,
                           "total_counts": o["total_counts"][:]})
    mr["source"] = "multiregion"
    cols = ["barcode", "donor", "population", "source", "n_genes", "pct_mt", "total_counts"]
    nuc = pd.concat([dl[cols], mr[cols]], ignore_index=True)
    nuc = nuc[nuc["donor"].notna() & (nuc["donor"] != "NA")]
    nuc.to_parquet(OUT / "nuclear_qc_per_nucleus.parquet", index=False)

    cohort = pd.read_parquet(COHORT)
    ids = cohort["ROSMAP_IndividualID"].astype(str).tolist()
    sub = nuc[nuc["donor"].isin(set(ids))]
    agg = sub.groupby(["donor", "population"]).agg(
        n_nuclei=("pct_mt", "size"), median_pct_mt=("pct_mt", "median"),
        median_n_genes=("n_genes", "median")).reset_index()
    per_src = sub.groupby(["donor", "population", "source"]).agg(
        n=("pct_mt", "size"), median_pct_mt=("pct_mt", "median"),
        median_n_genes=("n_genes", "median")).reset_index()
    counts = load_pseudobulk_matrix(precomputed_dir=PB, subject_ids=ids, field="cell_counts", log_every=0)
    got = agg.pivot(index="donor", columns="population", values="n_nuclei").reindex(index=ids, columns=CELL_TYPE_ORDER).fillna(0).to_numpy()
    mism = int((got != np.asarray(counts)).sum())
    agg.to_parquet(OUT / "nuclear_qc_per_donor_population.parquet", index=False)
    per_src.to_parquet(OUT / "nuclear_qc_per_donor_population_source.parquet", index=False)
    unknown_pops = sorted(set(agg["population"]) - set(CELL_TYPE_ORDER))
    (OUT / "nuclear_qc_provenance.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "sources": {"dlpfc_obs": str(ABC), "dlpfc_counts_parts": [str(p) for p in PARTS], "multiregion_obs": str(MR)},
        "n_nuclei_dlpfc": int(len(dl)), "n_nuclei_multiregion": int(len(mr)),
        "n_nuclei_in_516": int(len(sub)),
        "dlpfc_total_and_feature_checks": total_check,
        "n_mt_genes_per_part": {p.name: int(x["n_mt_genes"].iloc[0]) for p, x in zip(PARTS, parts)},
        "cell_count_mismatches_vs_pt": mism, "cell_count_cells_compared": int(got.size),
        "unknown_population_labels": unknown_pops,
        "pct_mt_definition": "MT- counts / total counts of the nucleus; DLPFC over its part's genes, multiregion over 36,601 genes (obs pct_counts_mt / 100)",
        "n_genes_definition": "DLPFC obs nFeature_RNA; multiregion obs n_genes_by_counts",
        "elapsed_s": time.time() - t0,
    }, indent=1))
    print("done; cell-count mismatches vs .pt:", mism, total_check, flush=True)


if __name__ == "__main__":
    main()
