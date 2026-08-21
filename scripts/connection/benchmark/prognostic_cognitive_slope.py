"""Does the serum resilience signal predict the RATE of subsequent cognitive decline?

WHY THIS IS NOT A REPEAT OF THE CONVERSION ARM. EXP-225 and EXP-226 asked the same forward question with
a BINARY outcome, conversion to dementia, and got 45 events. At 45 events that design resolves only
HR <= 0.673 at 80 percent power, and the two observed effects were 0.8619 and 0.8618. **The design could
not have seen an effect of the size actually present**, so "not resolvable" was a statement about the
instrument, not about biology.

The fix is not more donors. It is a CONTINUOUS outcome, which uses every visit rather than collapsing a
trajectory to one bit:

    serum donors with >= 2 post-draw cogn_global visits   289
    serum donors with >= 3 post-draw visits               177   <- primary cohort
    serum donors with >= 4 post-draw visits               112   <- sensitivity
    unimpaired at draw AND >= 3 post-draw visits          100   <- stricter secondary

    detectable partial r at 80% power   n=177 -> 0.213 ; n=112 -> 0.269 ; n=100 -> 0.286
    the binary Cox at 45 events         HR <= 0.673, a far larger effect

THE OUTCOME. Per-donor OLS slope of `cogn_global` on `age_at_visit`, over POST-DRAW visits only. Negative
means declining. Restricting to visits after the blood draw is what makes this prospective: a slope that
included pre-draw visits would be partly explained by the state the draw itself measured.

THE PREDICTORS ARE ALREADY BUILT AND ALREADY VALIDATED, which is what keeps this from being a fishing
expedition on a new outcome:

  * the pre-specified TRYPTOPHAN axis, 28 metabolites, entirely fit-free;
  * the cross-fitted SERUM RESILIENCE SIGNATURE, whose out-of-fold Spearman against the residual is
    +0.2582 (p 3.23e-05), cross-fitted so no overlap donor scores itself.

Neither was built against this outcome, so nothing here is selected on it.

THE COVARIATES, and why each is not optional. **Cognition AT the draw** is the real baseline: it carries
the signal (HR 0.4766 in the conversion arm) and without it a serum score that merely reads current
cognition would look prognostic. **Number of post-draw visits** enters because slope precision varies
with visit count, so a slope from three visits is a noisier measurement than one from ten and the two
should not be pooled as though equal. Age at draw, sex and education complete the block.

`educ` and `msex` are NOT columns of the longitudinal table. They are joined from `ROSMAP_clinical.csv`
on `projid`, and the join aborts if it drops more than 20 percent of donors: a silent collapse to zero
looks exactly like a clean run, and that has already happened once in this project.

WHAT IS REPORTED. The partial correlation of each serum score with slope given the covariate block, its
p, and **the detectable effect at this n beside it**, always, so a null is never mistaken for an absence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
SER = B / "serum_metabolomics_metabolon"
LONG = B / "metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv"
TARGET = ROOT / "outputs/canonical/cogn_residual/copath_all/cache/residual_target_fold0.npz"
OUT = ROOT / "outputs/canonical/cogn_residual/prognostic_cognitive_slope.json"

PATHWAY = "Tryptophan Metabolism"
MIN_VISITS = 3
K = 5
ALPHAS = np.logspace(1, 6, 24)
SEED = 42


def zlog_with(M: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """log then z-score, with the fill and the scaling taken from the fit rows only."""
    M = M.copy()
    for j in range(M.shape[1]):
        col = M[fit_mask, j]
        g = col[np.isfinite(col) & (col > 0)]
        fill = (g.min() / 2.0) if g.size else 1.0
        bad = (~np.isfinite(M[:, j])) | (M[:, j] <= 0)
        M[bad, j] = fill
    M = np.log(M)
    mu, sd = M[fit_mask].mean(0), M[fit_mask].std(0)
    sd[sd == 0] = 1.0
    return (M - mu) / sd


def main() -> int:
    lg = pd.read_csv(LONG, low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    i2p = {str(i): int(p) for i, p in zip(clin["individualID"].astype(str), clin["projid"])
           if pd.notna(p)}
    demo = clin.drop_duplicates("projid").set_index("projid")
    for c in ("educ", "msex"):
        if c not in demo.columns:
            raise SystemExit(f"{c} missing from ROSMAP_clinical.csv; the demographic join has moved")

    bs = pd.read_csv(SER / "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    draw = bs.drop_duplicates("individualID").set_index("individualID")["visitNumber"]
    ser = pd.read_csv(SER / "SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
                      low_memory=False)
    ser["ID"] = ser["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    ser = ser[ser["ID"].notna()].drop_duplicates("ID").set_index("ID")

    meta = pd.DataFrame(index=ser.index)
    meta["projid"] = [i2p.get(i) for i in ser.index]
    meta["fu_draw"] = pd.to_numeric([draw.get(i) for i in ser.index], errors="coerce")
    meta = meta.dropna(subset=["projid", "fu_draw"])
    meta["projid"] = meta["projid"].astype(int)

    lg = lg[lg["projid"].isin(set(meta["projid"]))]
    J = lg.merge(meta.reset_index()[["ID", "projid", "fu_draw"]], on="projid")
    at = J[J["fu_year"] == J["fu_draw"]].drop_duplicates("projid").set_index("projid")

    rows = []
    for pid, g in J[J["fu_year"] > J["fu_draw"]].groupby("projid"):
        g = g.dropna(subset=["cogn_global", "age_at_visit"]).sort_values("fu_year")
        if len(g) < MIN_VISITS or pid not in at.index:
            continue
        a = at.loc[pid]
        x = g["age_at_visit"].to_numpy(float)
        y = g["cogn_global"].to_numpy(float)
        if np.std(x) == 0:
            continue
        slope = float(np.polyfit(x, y, 1)[0])
        rows.append({"ID": a["ID"], "projid": int(pid), "slope": slope, "n_visits": int(len(g)),
                     "cogn_draw": float(a["cogn_global"]) if pd.notna(a["cogn_global"]) else np.nan,
                     "age_draw": float(a["age_at_visit"]),
                     "dcfdx_draw": float(a["dcfdx"]) if pd.notna(a["dcfdx"]) else np.nan,
                     "educ": pd.to_numeric(demo["educ"].get(int(pid)), errors="coerce"),
                     "msex": pd.to_numeric(demo["msex"].get(int(pid)), errors="coerce")})
    raw = pd.DataFrame(rows)
    d = raw.dropna(subset=["slope", "cogn_draw", "age_draw", "educ", "msex"]).reset_index(drop=True)
    if len(d) < 0.8 * len(raw):
        raise SystemExit(f"covariate join dropped {len(raw)-len(d)} of {len(raw)} donors; check "
                         "educ/msex before trusting anything downstream")
    print(f"serum donors with >= {MIN_VISITS} post-draw visits: {len(raw)}; "
          f"after the covariate join: {len(d)}")
    print(f"  slope: median {d['slope'].median():+.4f}/yr, "
          f"IQR [{d['slope'].quantile(.25):+.4f}, {d['slope'].quantile(.75):+.4f}], "
          f"{int((d['slope']<0).sum())} of {len(d)} declining")
    print(f"  post-draw visits: median {d['n_visits'].median():.0f}, max {d['n_visits'].max():.0f}")

    # ---- predictor 1: the pre-specified tryptophan axis, fit-free
    ann = pd.read_excel(SER / "DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",
                        sheet_name="Chemical Annotation")
    ann["CHEM_ID"] = ann["CHEM_ID"].astype(str).str.strip()
    sub = dict(zip(ann["CHEM_ID"], ann["SUB_PATHWAY"].astype(str)))
    num_cols = [c for c in ser.select_dtypes(include=[np.number]).columns]
    members = [c for c in num_cols if sub.get(str(c), "") == PATHWAY]
    print(f"\npre-specified '{PATHWAY}': {len(members)} of {len(num_cols)} assayed metabolites")

    # ---- predictor 2: the cross-fitted serum resilience signature (fit to the RESIDUAL, never to slope)
    z = np.load(TARGET, allow_pickle=True)
    resid = dict(zip([str(s) for s in z["subject_ids"]], np.asarray(z["target"], float)))
    fit_ids = [i for i in ser.index if i in resid]
    cohort = list(d["ID"])
    union = fit_ids + [i for i in cohort if i not in set(fit_ids)]
    is_fit = np.array([i in set(fit_ids) for i in union])
    M = zlog_with(ser.loc[union, num_cols].to_numpy(float), is_fit)
    pos = {i: k for k, i in enumerate(union)}
    Xfit = M[[pos[i] for i in fit_ids]]
    yfit = np.array([resid[i] for i in fit_ids], float)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(fit_ids))
    oof = np.full(len(fit_ids), np.nan)
    per_model = []
    Xco = M[[pos[i] for i in cohort]]
    for f in np.array_split(order, K):
        tr = np.setdiff1d(order, f)
        m = RidgeCV(alphas=ALPHAS).fit(Xfit[tr], yfit[tr])
        oof[f] = m.predict(Xfit[f])
        per_model.append(m.predict(Xco))
    per_model = np.array(per_model)
    rho = stats.spearmanr(oof, yfit)
    print(f"signature validity, out-of-fold vs the residual: Spearman {rho.statistic:+.4f} "
          f"(p {rho.pvalue:.2e}), n {len(fit_ids)}")
    fpos = {i: k for k, i in enumerate(fit_ids)}
    sig = np.array([oof[fpos[i]] if i in fpos else per_model[:, k].mean()
                    for k, i in enumerate(cohort)])

    trp = zlog_with(ser.loc[cohort, members].to_numpy(float),
                    np.ones(len(cohort), dtype=bool)).mean(1)

    d["trp"] = (trp - trp.mean()) / (trp.std() or 1.0)
    d["sig"] = (sig - sig.mean()) / (sig.std() or 1.0)

    base = ["cogn_draw", "age_draw", "educ", "msex", "n_visits"]
    res = {"n": int(len(d)), "min_visits": MIN_VISITS,
           "slope_median": float(d["slope"].median()),
           "n_declining": int((d["slope"] < 0).sum()),
           "signature_validity_spearman": float(rho.statistic),
           "signature_validity_p": float(rho.pvalue), "n_signature_fit": len(fit_ids),
           "n_tryptophan_members": len(members)}

    print(f"\n{'predictor':<12}{'beta':>10}{'partial r':>12}{'p':>10}{'detectable r':>14}")
    det = 2.8 / np.sqrt(len(d) - len(base) - 2)
    for name in ("trp", "sig"):
        X = sm.add_constant(d[base + [name]].to_numpy(float))
        fit = sm.OLS(d["slope"].to_numpy(float), X).fit()
        t = float(fit.tvalues[-1])
        dof = int(fit.df_resid)
        pr = float(t / np.sqrt(t ** 2 + dof))
        print(f"{name:<12}{float(fit.params[-1]):>+10.5f}{pr:>+12.4f}"
              f"{float(fit.pvalues[-1]):>10.4f}{det:>14.4f}")
        res[name] = {"beta": float(fit.params[-1]), "partial_r": pr,
                     "p": float(fit.pvalues[-1]), "t": t, "df_resid": dof,
                     "detectable_partial_r_80pct": float(det),
                     "resolvable": bool(abs(pr) >= det)}

    base_fit = sm.OLS(d["slope"].to_numpy(float),
                      sm.add_constant(d[base].to_numpy(float))).fit()
    res["baseline_r2"] = float(base_fit.rsquared)
    res["baseline_cogn_draw_p"] = float(base_fit.pvalues[1])
    print(f"\n  covariate block alone: R2 {base_fit.rsquared:.4f}; cognition-at-draw p "
          f"{base_fit.pvalues[1]:.4g} (a REAL baseline, unlike a demographics-only one)")
    print(f"  detectable partial r at 80% power, n={len(d)}: {det:.4f}. Any |partial r| below this "
          f"is NOT RESOLVABLE, never 'no effect'.")

    res["bounds"] = ("Slope uses POST-DRAW visits only, so it is prospective. Visit count enters the "
                     "covariate block because slope precision varies with it. Both serum scores were "
                     "built against the residual, never against slope. dcfdx at draw is carried per "
                     "donor so the stricter unimpaired-only cohort can be cut without a re-run.")
    res["dcfdx_draw_available"] = int(d["dcfdx_draw"].notna().sum())
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
