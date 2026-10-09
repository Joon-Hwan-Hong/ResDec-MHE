"""Is the serum prediction of brain VGF a correlate of brain VGF, or of dementia severity?

Reads the per-donor serum predictions written by
`scripts/connection/modalities/serum_predicts_brain_proteins.py --out-dir <OUT>` with ADJUST_SEX=1
(the published EXP-171 run, reproduced into the meta-review directory), and computes, in each
supported protein's scoring donors (all outside the 516 tissue-modelling donors):

(a) for VGF, the partial Pearson correlation of the serum prediction with measured brain VGF given
    terminal global cognition (`cogn_global`, the RADC last-valid value), global pathology (`gpath`)
    and age at death, all from the project metadata (`data/metadata_ROSMAP/metadata.csv`, whose
    `age_death` is uncensored, unlike ROSMAP_clinical.csv);
(b) the same for the other nine supported proteins;
(c) the Pearson correlation of serum-predicted VGF with the out-of-fold co-pathology-adjusted
    cognitive target behind the manuscript's 0.2695 and 0.2831, in donors carrying both.

Measured abundance is taken on the scale r 0.1985 is scored on: the producer's sex-residualised
value, the sex fit made on training donors. Partial correlation residualises both variables on an
intercept plus the covariates by least squares; the analytic p is the two-sided t test on
n - 2 - k degrees of freedom, cross-checked against the t statistic of the prediction in the
multiple regression of the measured value on the prediction and covariates (statsmodels OLS).
Complete cases only; no covariate is imputed.

(c) has no overlap by construction: the serum predictions exist only for donors outside the 516,
and the out-of-fold target exists only inside them. The script records that count and, as a
separately named reading, the correlation with the pathology-adjusted cognitive target that the
manuscript's serum-to-cognition result (r 0.3897, 194 outside donors) is scored against,
reconstructed by calling `serum_heldout_corrected`'s own target code and verified by reproducing
0.3897 before use.

RUN: ADJUST_SEX is not needed here.
  .venv/bin/python scripts/audit/meta_review_serum_vgf_conditioning.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "outputs/canonical/meta_review_20261008/serum_vgf"
CANONICAL = ROOT / "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
METADATA = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SPLITS = ROOT / "outputs/splits.json"
HELDOUT_JSON = ROOT / "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json"
COVARIATES = ("cogn_global", "gpath", "age_death")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def partial_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> dict:
    """Pearson r of x and y after least-squares removal of an intercept and Z from both."""
    n, k = len(x), Z.shape[1]
    A = np.column_stack([np.ones(n), Z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - 2 - k
    t = r * np.sqrt(df / (1.0 - r * r))
    return {"r": r, "n": n, "k_covariates": k, "df": df, "t": float(t),
            "p_two_sided": float(2 * stats.t.sf(abs(t), df))}


def ols_t_crosscheck(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> dict:
    import statsmodels.api as sm
    fit = sm.OLS(y, sm.add_constant(np.column_stack([x, Z]))).fit()
    return {"t": float(fit.tvalues[1]), "p": float(fit.pvalues[1])}


def load_metadata() -> pd.DataFrame:
    md = pd.read_csv(METADATA, low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    return md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")


def oof_copath_target() -> pd.Series:
    """The out-of-fold co-pathology-adjusted target over the 516, as vgf_covariate_robustness builds it."""
    splits = json.loads(SPLITS.read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan)
    for f, spec in enumerate(splits["folds"]):
        t = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = t[pos[str(s)]]
    return pd.Series(oof, index=ids0)


def heldout_metabolon_target() -> tuple[pd.Series, dict]:
    """The pathology-adjusted cognitive target behind r 0.3897, from serum_heldout_corrected's code.

    The same statements as that producer's metabolon branch up to `tmap`, then its `corrected`
    prediction, so the reconstruction is verified against the recorded r before it is used.
    """
    from scripts.connection.modalities import serum_heldout_corrected as H
    from src.data.residualization import (apply_residual, binarize_axes, fit_pathology_residual,
                                          missingness_indicators)
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID")
    coh = set(str(s) for s in np.load(H.CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"])
    frame, feat, dolog = H.load("metabolon")
    inside = [i for i in frame.index if i in coh]
    outside = [i for i in frame.index if i not in coh]
    keep = inside + outside
    df = md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df = df.loc[[d for d in keep if d in df.index]].reset_index()
    d2, names = missingness_indicators(binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
                                       H.AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0,
                                       return_names=True)
    design = H.AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
    fit = fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],
                                 target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                    apply_residual(d2, target="cogn_global", fit=fit)))
    tr = [i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te = [i for i in outside if i in tmap and np.isfinite(tmap[i])]
    RAWtr = frame.loc[tr, feat].to_numpy(float); RAWte = frame.loc[te, feat].to_numpy(float)
    detect = np.array([np.mean(np.isfinite(RAWtr[:, j]) & (RAWtr[:, j] > 0)) for j in range(RAWtr.shape[1])])
    halfmin = np.empty(RAWtr.shape[1])
    for j in range(RAWtr.shape[1]):
        g = RAWtr[:, j][np.isfinite(RAWtr[:, j]) & (RAWtr[:, j] > 0)]
        halfmin[j] = (g.min() / 2.0) if g.size else 1.0

    def prep(X):
        X = X.copy()
        for j in range(X.shape[1]):
            bad = (~np.isfinite(X[:, j])) | (X[:, j] <= 0)
            if bad.any():
                X[bad, j] = halfmin[j]
        return np.log(X) if dolog else X
    Ltr, Lte = prep(RAWtr), prep(RAWte)
    mask = np.isfinite(Ltr).all(0) & (detect >= H.MIN_DETECT) & (Ltr.std(0) >= H.MIN_SD)
    ytr = np.array([tmap[i] for i in tr]); yte = np.array([tmap[i] for i in te])
    p, _alpha = H.fitpred(Ltr[:, mask], ytr, Lte[:, mask])
    r = float(stats.pearsonr(yte, p)[0])
    rec = json.loads(HELDOUT_JSON.read_text())["metabolon|corrected"]
    check = {"recomputed_r": r, "recorded_r": rec["r"], "recomputed_n_heldout": len(te),
             "recorded_n_heldout": rec["n_heldout"], "recomputed_n_train": len(tr),
             "recorded_n_train": rec["n_train"], "recomputed_n_feat": int(mask.sum()),
             "recorded_n_feat": rec["n_feat"],
             "reproduces": bool(round(r, 4) == rec["r"] and len(te) == rec["n_heldout"]
                                and len(tr) == rec["n_train"] and int(mask.sum()) == rec["n_feat"])}
    return pd.Series(yte, index=te), check


def main(out_dir: Path = OUT_DIR) -> None:
    per = pd.read_csv(out_dir / "serum_predicts_brain_proteins_sexadj_per_donor.csv")
    rerun = json.loads((out_dir / "serum_predicts_brain_proteins_sexadj.json").read_text())
    canon = json.loads(CANONICAL.read_text())
    if rerun != canon:
        raise SystemExit("the rerun summary differs from the canonical EXP-171 summary; stopping")
    supported = [r["protein"] for r in rerun["rows"] if r["q_BH"] < 0.05]
    row = {r["protein"]: r for r in rerun["rows"]}

    md = load_metadata()
    out_rows = {}
    for prot in supported:
        d = per[per["protein"] == prot].set_index("individualID")
        x = d["serum_prediction"].to_numpy(float)
        y = d["measured_as_scored"].to_numpy(float)
        r_all = float(stats.pearsonr(y, x)[0])
        if round(r_all, 4) != row[prot]["r"] or len(d) != row[prot]["n_heldout"]:
            raise SystemExit(f"{prot}: per-donor values do not reproduce the recorded r/n; stopping")
        Z = np.column_stack([pd.to_numeric(md.reindex(d.index)[c], errors="coerce").to_numpy(float)
                             for c in COVARIATES])
        ok = np.isfinite(Z).all(1) & np.isfinite(x) & np.isfinite(y)
        pc = partial_corr(x[ok], y[ok], Z[ok])
        xc = ols_t_crosscheck(x[ok], y[ok], Z[ok])
        if not np.isclose(xc["t"], pc["t"], rtol=1e-8, atol=1e-10):
            raise SystemExit(f"{prot}: partial-correlation t disagrees with the OLS t")
        r_cc, p_cc = stats.pearsonr(y[ok], x[ok])
        ctx = {}
        for c, nm in ((0, "cogn_global"), (1, "gpath")):
            ctx[f"r_serum_prediction_with_{nm}"] = float(stats.pearsonr(x[ok], Z[ok, c])[0])
            ctx[f"r_measured_with_{nm}"] = float(stats.pearsonr(y[ok], Z[ok, c])[0])
        out_rows[prot] = {
            "n_scoring_donors": int(len(d)), "r_recorded": row[prot]["r"],
            "q_BH_recorded": row[prot]["q_BH"], "r_recomputed_all_scoring_donors": r_all,
            "n_complete_cases": int(ok.sum()),
            "dropped_for_missing_covariate": sorted(d.index[~ok].astype(str).tolist()),
            "r_unconditioned_same_donors": float(r_cc), "p_unconditioned_same_donors": float(p_cc),
            "partial_given_cognition_pathology_age": pc,
            "ols_crosscheck_of_t": xc,
            "context_correlations_same_donors": ctx}

    # (c) the [57] target, and the named alternative
    oof = oof_copath_target()
    vgf = per[per["protein"] == "VGF"].set_index("individualID")["serum_prediction"]
    both = [i for i in vgf.index if i in oof.index and np.isfinite(oof[i])]
    c57 = {"target": "out-of-fold co-pathology-adjusted cognitive target over the 516 modelling "
                     "donors (vgf_covariate_robustness.py; number_sources 0.2695 and 0.2831)",
           "n_vgf_scoring_donors": int(len(vgf)), "n_with_both": len(both),
           "n_vgf_scoring_donors_inside_the_516": int(sum(i in oof.index for i in vgf.index))}
    if len(both) >= 3:
        r, p = stats.pearsonr(vgf[both], oof[both])
        c57.update({"r": float(r), "p": float(p)})
    else:
        c57["r"] = None
        c57["why_none"] = ("serum predictions are scored only on donors outside the 516 and the "
                           "out-of-fold target exists only inside them, so the two never share a donor")
    alt_target, alt_check = heldout_metabolon_target()
    if not alt_check["reproduces"]:
        raise SystemExit(f"heldout target reconstruction does not reproduce 0.3897: {alt_check}")
    shared = [i for i in vgf.index if i in alt_target.index]
    ra, pa = stats.pearsonr(vgf[shared], alt_target[shared])
    c_alt = {"target": "pathology-adjusted cognition for donors outside the 516: cogn_global minus its "
                       "least-squares fit on the seven co-pathology axes, two binarized axes and "
                       "missingness indicators, fitted on the 253 Metabolon donors inside the 516 "
                       "(serum_heldout_corrected.py, the target of manuscript r 0.3897)",
             "reconstruction_check": alt_check, "n_with_both": len(shared),
             "r": float(ra), "p": float(pa),
             "note": "a different target from (c): fitted on one training sample and applied, not "
                     "cross-fitted; it is the pathology-adjusted cognition the serum-to-cognition "
                     "result is scored against in the same outside-cohort donors"}

    inputs = [out_dir / "serum_predicts_brain_proteins_sexadj_per_donor.csv",
              out_dir / "serum_predicts_brain_proteins_sexadj.json", CANONICAL, METADATA, SPLITS,
              HELDOUT_JSON, ROOT / "scripts/connection/modalities/serum_predicts_brain_proteins.py",
              ROOT / "scripts/connection/modalities/serum_heldout_corrected.py"]
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        head = None
    result = {
        "question": "whether serum-predicted brain protein abundance tracks measured brain abundance "
                    "beyond terminal cognition, global pathology and age, and whether serum-predicted "
                    "VGF tracks pathology-adjusted cognition",
        "population": "ROSMAP donors carrying Metabolon serum and SRM round-1 brain protein, outside "
                      "the 516 tissue-modelling donors (scoring donors of EXP-171); ridge fitted on "
                      "250 donors inside the 516",
        "measured_scale": "SRM abundance sex-residualised on a training-donor fit (ADJUST_SEX=1), the "
                          "scale the recorded r is computed on",
        "covariates": {"cogn_global": "terminal global cognition (equals RADC cogn_global_lv in "
                                      "dataset_810 for 3,577 of 3,581 donors; max abs difference 5e-15)",
                       "gpath": "global AD pathology", "age_death": "age at death, project metadata"},
        "method": "partial Pearson: both variables residualised on intercept + covariates by least "
                  "squares; analytic two-sided t on n-2-k df; complete cases; cross-checked against "
                  "the OLS t of the prediction",
        "reproduction": {"rerun_equals_canonical_parsed": True, "supported_proteins": supported},
        "a_and_b_partial_correlations": out_rows,
        "c_oof_copath_target": c57,
        "c_alternative_heldout_pathology_adjusted_target": c_alt,
        "provenance": {"producer_command": "ADJUST_SEX=1 python scripts/connection/modalities/"
                                           "serum_predicts_brain_proteins.py --out-dir " +
                                           str(out_dir.relative_to(ROOT)),
                       "script": str(Path(__file__).resolve().relative_to(ROOT)),
                       "script_sha256": sha(Path(__file__)), "git_head": head,
                       "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
                       "written_utc": datetime.now(timezone.utc).isoformat()},
    }
    (out_dir / "serum_vgf_conditioning.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: {"n": v["n_complete_cases"], "r": round(v["r_unconditioned_same_donors"], 4),
                          "partial": round(v["partial_given_cognition_pathology_age"]["r"], 4),
                          "p": v["partial_given_cognition_pathology_age"]["p_two_sided"]}
                      for k, v in out_rows.items()}, indent=1))
    print(json.dumps({"c": c57, "c_alt": {k: c_alt[k] for k in ("n_with_both", "r", "p")},
                      "alt_check": alt_check}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Conditioning of the serum prediction of brain proteins.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="directory holding the producer rerun; the result is written there")
    main(ap.parse_args().out_dir)
