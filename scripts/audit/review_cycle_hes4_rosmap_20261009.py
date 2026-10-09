"""HES4 partial association under alternative conditioning sets, in ROSMAP (review cycle 9 Oct).

Pre-registration: outputs/canonical/review_cycle_20261009/hes4/PLAN.md.

ESTIMAND. Per population, the standardized residual-product score mean(R) / sd(R) (ddof 0),
R = r_cog * r_hes4, the OLS residuals (with intercept) of cogn_global and pseudobulk HES4 on a
conditioning set Z. It is signed T / sqrt(n) of gcm_independence._process_one_pair, which every
full-sample score is checked against. Intervals: donor bootstrap, 2,000 resamples, both
residualizations refit per resample, percentile 2.5/97.5, the resampling of
scripts/audit/meta_review_hes4_intervals_20261008.py (same seed; rng.integers(0, n, (B, n))).
Only Z changes between arms.

Residualization in a resample uses least squares (minimum-norm solution when a resample drops
every donor carrying an indicator, which leaves the residual projection unchanged), as the
stored producer does. Several outcome columns share one design per resample; least squares
solves each column independently, so this changes no arithmetic beyond reassociation.

STAGES (all written to one JSON):
  copath    item 1: Z = the 15-column copath_all design; then plus the donor covariates.
  allpops   item 2: Z = gpath in all 31 populations (all 516 donors, and donors with nuclei),
            paired bootstrap differences neuronal minus glial.
  overlap   item 5: overlap of the 516 with the 427 donors of Mathys et al. 2023.
  nucqual   item 3: Z = gpath (+ donor covariates) + per-population nuclear-quality medians,
            read from a per-donor table built by review_cycle_hes4_nuclear_qc_20261009.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.cohort_inference import gcm_independence  # noqa: E402
from src.analysis.cohort_inference.donor_covariates import (  # noqa: E402
    build_donor_covariates,
    load_component_assign,
)
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.data.residualization import binarize_axes, missingness_indicators  # noqa: E402

COHORT = ROOT / "cache/metadata_cohort_filtered.parquet"
METADATA_CSV = ROOT / "data/metadata_ROSMAP/metadata.csv"
PB = ROOT / "data/precomputed"
GENES = ROOT / "data/precomputed/gene_names.npy"
COMPONENT_MAP = ROOT / "outputs/canonical/interpretability/loco_donor_component_map.json"
COPATH_SUMMARY = ROOT / "outputs/canonical/cogn_residual/copath_all/cache/summary.json"
STORED = ROOT / "outputs/canonical/meta_review_20261008/hes4_partial_association_intervals.json"
COMPASS = Path("/host/milan/tank/Joon/__datasets/ROSMAP/COMPASS/"
               "m19-v2-m23-v2--m23-m24-b22-djg24-multiome-fixed-annotated_compressed_restricted_metadata.h5ad")
OUT_DIR = ROOT / "outputs/canonical/review_cycle_20261009/hes4"
NUCQC = OUT_DIR / "nuclear_qc_per_donor_population.parquet"

NEURONAL = ["CGE interneuron", "MGE interneuron", "LAMP5-LHX6 and Chandelier",
            "Deep-layer corticothalamic and 6b", "Deep-layer intratelencephalic",
            "Deep-layer near-projecting", "Upper-layer intratelencephalic"]
GLIAL = ["Astrocyte", "Oligodendrocyte precursor", "Oligodendrocyte", "Microglia"]
COPATH_AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4",
               "ci_num2_gct", "ci_num2_mct"]
COPATH_BIN = ["dlbdx", "hspath_typ"]
B, SEED = 2000, 20261008
# Mathys et al. 2023 (Cell 186:4365) profiled 427 participants; in ROSMAP-Compass its donors
# carry these four `dataset` labels (disjoint; union checked against the paper's counts).
MATHYS2023_LABELS = ("Mathys 2023", "Mathys 2023 V2", "Mathys 2019 V2", "Blanchard 2022")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def residualize(Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(Y)), Z])
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]


def scores(y: np.ndarray, Xg: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Score for each column of Xg (n, k) against y given Z (n, p)."""
    R = residualize(np.column_stack([y, Xg]), Z)
    P = R[:, :1] * R[:, 1:]
    m = P.mean(0)
    v = (P * P).mean(0) - m * m
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, m / np.sqrt(np.where(v > 0, v, 1.0)), np.nan)


def bootstrap(y, Xg, Z, seed=SEED, b=B):
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, size=(b, n))
    out = np.empty((b, Xg.shape[1]))
    rank_def = 0
    for k, i in enumerate(idx):
        Zi = Z[i]
        if np.linalg.matrix_rank(np.column_stack([np.ones(n), Zi])) < Zi.shape[1] + 1:
            rank_def += 1
        out[k] = scores(y[i], Xg[i], Zi)
    return out, rank_def


def check_against_helper(y, x, path, cov, value, tol=1e-8):
    row = gcm_independence._process_one_pair(ct_name="", gene_name="HES4", cogn=y, path=path,
                                             gene_vec=x, covariates=cov)
    ref = row["T_stat"] / np.sqrt(row["n_used"])
    assert abs(ref - value) < tol, (ref, value)
    return float(ref)


def summarize(full, boots, names, n, extra=None):
    rows = {}
    for j, pop in enumerate(names):
        bj = boots[:, j]
        ok = np.isfinite(bj)
        rows[pop] = {"score": float(full[j]), "n": int(n),
                     "boot95": ([float(np.quantile(bj[ok], 0.025)), float(np.quantile(bj[ok], 0.975))]
                                if ok.sum() > 0.9 * len(bj) else None),
                     "boot_finite": int(ok.sum())}
        if extra:
            rows[pop].update(extra.get(pop, {}))
    return rows


def load_base():
    cohort = pd.read_parquet(COHORT)
    ids = cohort["ROSMAP_IndividualID"].astype(str).tolist()
    genes = np.load(GENES, allow_pickle=True).astype(str)
    g = int(np.where(genes == "HES4")[0][0])
    pb = load_pseudobulk_matrix(PB, ids)
    counts = load_pseudobulk_matrix(precomputed_dir=PB, subject_ids=ids, field="cell_counts",
                                    log_every=0)
    hes4 = pb[:, :, g].astype(np.float64)
    meta = pd.read_csv(METADATA_CSV)
    meta = meta[meta["ROSMAP_IndividualID"].astype(str).isin(set(ids))]
    meta = meta.set_index(meta["ROSMAP_IndividualID"].astype(str)).loc[ids].reset_index(drop=True)
    return cohort, ids, hes4, np.asarray(counts, float), meta


def copath_design(meta: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = binarize_axes(meta, COPATH_BIN, missing="nan")
    axes = COPATH_AXES + [f"{a}_bin" for a in COPATH_BIN]
    df, ind = missingness_indicators(df, axes, fill=0.0, return_names=True)
    axes = axes + ind
    contract = json.loads(COPATH_SUMMARY.read_text())["axes"]
    assert axes == contract, (axes, contract)
    return df, axes


def donor_covs(cohort, counts):
    aug, cov_cols, ct_cols, defs = build_donor_covariates(
        cohort, component_assign=load_component_assign(COMPONENT_MAP),
        cell_counts=counts, cell_type_names=CELL_TYPE_ORDER)
    return aug, cov_cols, ct_cols


def arm(y, hes4, Zfun, pops, label, path_col_for_check, n_mask=None):
    """Run one arm over `pops`; Zfun(pop) returns the (n, p) conditioning matrix with gpath first."""
    rows = {}
    for pop in pops:
        j = CELL_TYPE_ORDER.index(pop)
        Z = Zfun(pop)
        x = hes4[:, j]
        keep = np.all(np.isfinite(Z), axis=1) & np.isfinite(y) & np.isfinite(x)
        if n_mask is not None:
            keep &= n_mask[:, j]
        yy, xx, ZZ = y[keep], x[keep][:, None], Z[keep]
        if keep.sum() < 30 or np.std(xx) == 0:
            rows[pop] = {"score": None, "n": int(keep.sum()), "boot95": None,
                         "note": "fewer than 30 donors or constant expression"}
            continue
        full = scores(yy, xx, ZZ)
        ref = check_against_helper(yy, xx[:, 0], ZZ[:, 0], ZZ[:, 1:] if ZZ.shape[1] > 1 else None,
                                   float(full[0]))
        boots, rd = bootstrap(yy, xx, ZZ)
        r = summarize(full, boots, [pop], keep.sum())[pop]
        r["helper_check"] = ref
        r["rank_deficient_resamples"] = rd
        rows[pop] = r
        print(label, pop, keep.sum(), round(float(full[0]), 4), r["boot95"], flush=True)
    return rows


def stage_copath(base, res):
    cohort, ids, hes4, counts, meta = base
    df, axes = copath_design(meta)
    y = cohort["cogn_global"].to_numpy(float)
    assert np.allclose(df["gpath"].to_numpy(float), cohort["gpath"].to_numpy(float))
    Zc = df[axes].to_numpy(float)
    aug, cov_cols, ct_cols = donor_covs(cohort, counts)
    res["copath"] = {
        "design_columns": axes,
        "missing_per_axis": {a: int(meta[a].isna().sum()) for a in COPATH_AXES + COPATH_BIN},
        "copath_only": arm(y, hes4, lambda p: Zc, NEURONAL, "copath", None),
        "copath_plus_donor_covariates": arm(
            y, hes4,
            lambda p: np.column_stack([Zc, aug[cov_cols + ct_cols[p]].to_numpy(float)]),
            NEURONAL, "copath+cov", None),
        "donor_covariate_columns": cov_cols + ["cov_log1p_nuclei_z (population's own)"],
    }


def stage_allpops(base, res):
    cohort, ids, hes4, counts, meta = base
    y = cohort["cogn_global"].to_numpy(float)
    gp = cohort["gpath"].to_numpy(float)[:, None]
    present = counts > 0
    stored = json.loads(STORED.read_text())["rows"]
    pops = [p for p in CELL_TYPE_ORDER]
    # deployed estimator over all populations, all 516 donors, one shared resample matrix so that
    # paired differences use the same resamples
    ok_cols = [j for j, p in enumerate(pops) if np.std(hes4[:, j]) > 0]
    Xg = hes4[:, ok_cols]
    full = scores(y, Xg, gp)
    for k, j in enumerate(ok_cols):
        check_against_helper(y, Xg[:, k], gp[:, 0], None, float(full[k]))
    boots, rd = bootstrap(y, Xg, gp)
    names = [pops[j] for j in ok_cols]
    extra = {pops[j]: {"n_donors_with_nuclei": int(present[:, j].sum()),
                       "median_nuclei": float(np.median(counts[:, j]))} for j in range(len(pops))}
    all516 = summarize(full, boots, names, len(y), extra)
    for p in pops:
        if p not in all516:
            all516[p] = {"score": None, "n": len(y), "boot95": None,
                         "note": "HES4 pseudobulk constant (no nuclei in any donor)", **extra[p]}
    for p in NEURONAL:  # reproduces the stored producer, same seed and resamples
        s = stored[p]
        assert abs(all516[p]["score"] - s["score"]) < 1e-8
        assert np.allclose(all516[p]["boot95"], s["boot95"], atol=1e-8), (p, all516[p]["boot95"], s["boot95"])
    # paired differences
    col = {n: k for k, n in enumerate(names)}
    diffs = {}
    for a in NEURONAL:
        for g in GLIAL:
            d = boots[:, col[a]] - boots[:, col[g]]
            diffs[f"{a} - {g}"] = {"diff": float(full[col[a]] - full[col[g]]),
                                   "boot95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    nm = boots[:, [col[a] for a in NEURONAL]].mean(1)
    gm = boots[:, [col[g] for g in GLIAL]].mean(1)
    diffs["mean(7 neuronal) - mean(4 glial)"] = {
        "diff": float(full[[col[a] for a in NEURONAL]].mean() - full[[col[g] for g in GLIAL]].mean()),
        "boot95": [float(np.quantile(nm - gm, .025)), float(np.quantile(nm - gm, .975))],
        "neuronal_mean": float(full[[col[a] for a in NEURONAL]].mean()),
        "glial_mean": float(full[[col[g] for g in GLIAL]].mean())}
    present_rows = arm(y, hes4, lambda p: gp, [p for p in pops if present[:, CELL_TYPE_ORDER.index(p)].sum() >= 30],
                       "present", None, n_mask=present)
    res["allpops"] = {"all_516_donors": all516, "rank_deficient_resamples": rd,
                      "paired_differences": diffs,
                      "donors_with_nuclei_only": present_rows,
                      "reproduces_stored_producer": True}


def stage_overlap(base, res):
    import h5py
    cohort, ids, *_ = base
    with h5py.File(COMPASS, "r") as f:
        o = f["obs"]
        dcat = o["dataset/categories"][:].astype(str)
        dcode = o["dataset/codes"][:]
        icat = o["individual_id/categories"][:].astype(str)
        icode = o["individual_id/codes"][:]
        projid = o["projid"][:]
    pairs = pd.DataFrame({"d": dcode, "i": icode, "p": projid}).drop_duplicates()
    pairs["dataset"] = dcat[pairs["d"]]
    pairs["iid"] = icat[pairs["i"]]
    by = {k: set(g["iid"]) for k, g in pairs.groupby("dataset")}
    m23 = set().union(*[by[k] for k in MATHYS2023_LABELS])
    disjoint = sum(len(by[k]) for k in MATHYS2023_LABELS) == len(m23)
    meta = pd.read_csv(METADATA_CSV)
    meta["iid"] = meta["ROSMAP_IndividualID"].astype(str)
    mm = meta[meta["iid"].isin(m23)]
    braak = pd.to_numeric(mm["braaksc"], errors="coerce")
    cogdx = pd.to_numeric(mm["cogdx"], errors="coerce")
    check = {
        "n_with_clinical": int(len(mm)),
        "male_female": [int((mm["msex"] == 1).sum()), int((mm["msex"] == 0).sum())],
        "paper_male_female": [212, 215],
        "braak_0_2__3_4__5_6": [int((braak <= 2).sum()), int(braak.between(3, 4).sum()), int((braak >= 5).sum())],
        "paper_braak": [115, 198, 114],
        "cogdx_1__2__4": [int((cogdx == 1).sum()), int((cogdx == 2).sum()), int((cogdx == 4).sum())],
        "paper_nci_mci_ad": [146, 102, 144],
    }
    s516 = set(ids)
    src = load_component_assign(COMPONENT_MAP)
    ov = s516 & m23
    by_source = {lvl: {"n_in_516": sum(1 for d in ids if src[d] == lvl),
                       "n_overlap": sum(1 for d in ov if src[d] == lvl)}
                 for lvl in ("dlpfc_only", "multiregion_only", "both")}
    res["overlap"] = {
        "reference": "Mathys et al. 2023 Cell 186:4365-4385, doi 10.1016/j.cell.2023.08.039 (manuscript ref [4], field mathys2023)",
        "donor_list_source": f"{COMPASS} obs: dataset in {list(MATHYS2023_LABELS)}; individual_id",
        "per_label_n": {k: len(by[k]) for k in MATHYS2023_LABELS},
        "labels_disjoint": bool(disjoint),
        "n_reference_donors": len(m23),
        "validation_against_paper": check,
        "n_modelling": len(s516),
        "n_overlap": len(ov),
        "fraction_of_516": len(ov) / len(s516),
        "fraction_of_427": len(ov) / len(m23),
        "overlap_by_input_source": by_source,
        "other_compass_studies_overlap_516": {k: len(v & s516) for k, v in by.items()},
    }
    # HES4 score on the non-overlapping donors (same estimand, gpath), for independence
    base_rows = {}
    cohort_, ids_, hes4, counts, meta_ = base
    y = cohort_["cogn_global"].to_numpy(float)
    gp = cohort_["gpath"].to_numpy(float)[:, None]
    mask = np.array([d not in m23 for d in ids_])
    for label, msk in (("not_in_reference", mask), ("in_reference", ~mask)):
        Mk = np.repeat(msk[:, None], len(CELL_TYPE_ORDER), axis=1)
        base_rows[label] = arm(y, hes4, lambda p: gp, NEURONAL, label, None, n_mask=Mk)
    res["overlap"]["hes4_by_reference_membership"] = base_rows
    (OUT_DIR / "mathys2023_donor_overlap.csv").write_text(
        "ROSMAP_IndividualID,in_mathys2023,input_source\n"
        + "".join(f"{d},{int(d in m23)},{src[d]}\n" for d in ids))


def stage_nucqual(base, res):
    cohort, ids, hes4, counts, meta = base
    q = pd.read_parquet(NUCQC)
    y = cohort["cogn_global"].to_numpy(float)
    gp = cohort["gpath"].to_numpy(float)[:, None]
    aug, cov_cols, ct_cols = donor_covs(cohort, counts)
    out = {"source_table": str(NUCQC.relative_to(ROOT)), "source_sha256": sha256(NUCQC), "arms": {}}
    qc_cols = {}
    for pop in NEURONAL:
        sub = q[q["population"] == pop].set_index("donor").reindex(ids)
        # A donor without nuclei in the population lacks both medians together, so ONE
        # missingness indicator covers both (two identical indicator columns would make the design
        # rank-deficient). Median fill + indicator as in donor_covariates' PMI policy; a single
        # missing donor is dropped instead (leverage-1 indicator, same reasoning as there).
        cols = []
        miss = ~np.isfinite(sub["median_pct_mt"].to_numpy(float))
        assert (miss == ~np.isfinite(sub["median_n_genes"].to_numpy(float))).all()
        for c in ("median_pct_mt", "median_n_genes"):
            v = sub[c].to_numpy(float)
            fill = np.where(miss, np.nanmedian(v), v)
            z = (fill - fill.mean()) / fill.std()
            cols.append(np.where(miss, np.nan, z) if miss.sum() == 1 else z)
        if miss.sum() >= 2:
            cols.append(miss.astype(float))
        qc_cols[pop] = np.column_stack(cols)
        out.setdefault("missing_qc_donors", {})[pop] = int((~np.isfinite(sub["median_pct_mt"].to_numpy(float))).sum())
        out.setdefault("spearman_qc_vs_hes4", {})[pop] = {
            c: float(pd.Series(sub[c].to_numpy(float)).corr(pd.Series(hes4[:, CELL_TYPE_ORDER.index(pop)]), method="spearman"))
            for c in ("median_pct_mt", "median_n_genes")}
        out.setdefault("spearman_qc_vs_cognition", {})[pop] = {
            c: float(pd.Series(sub[c].to_numpy(float)).corr(pd.Series(y), method="spearman"))
            for c in ("median_pct_mt", "median_n_genes")}
    out["arms"]["gpath_plus_qc"] = arm(y, hes4, lambda p: np.column_stack([gp, qc_cols[p]]), NEURONAL, "qc", None)
    out["arms"]["gpath_plus_donor_covariates_plus_qc"] = arm(
        y, hes4, lambda p: np.column_stack([gp, aug[cov_cols + ct_cols[p]].to_numpy(float), qc_cols[p]]),
        NEURONAL, "cov+qc", None)
    out["arms"]["gpath_plus_donor_covariates"] = arm(
        y, hes4, lambda p: np.column_stack([gp, aug[cov_cols + ct_cols[p]].to_numpy(float)]),
        NEURONAL, "cov", None)
    res["nucqual"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["copath", "allpops", "overlap", "nucqual"])
    a = ap.parse_args()
    base = load_base()
    out_path = OUT_DIR / "hes4_rosmap.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for s in a.stages:
        globals()[f"stage_{s}"](base, res)
    res["provenance"] = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "plan": "outputs/canonical/review_cycle_20261009/hes4/PLAN.md",
        "bootstrap": {"resamples": B, "seed": SEED, "interval": "percentile 2.5/97.5",
                      "resample_matrix": "np.random.default_rng(seed).integers(0, n, (B, n)), regenerated per n"},
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in (COHORT, METADATA_CSV, GENES, COMPONENT_MAP, COPATH_SUMMARY, STORED)},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
