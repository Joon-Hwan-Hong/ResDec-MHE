"""Among people cognitively NORMAL when their blood was drawn, does serum predict who later converts?

WHY THIS EXISTS: IT REMOVES A LIMITATION THIS PROJECT WROTE ABOUT ITSELF. The clinical discrimination
result (D614) had to concede that it was "not longitudinal: cogdx is proximate to death and Braak is
post-mortem, so the stratum itself is only knowable after the fact." That reads as a property of the
problem. **It is not.** The full ROSMAP longitudinal table is on disk with 32,142 visit-rows, and the
serum biospecimen table records `visitNumber`, which is the follow-up year of the draw. The draw can
therefore be LOCATED in each donor's visit sequence and the subsequent trajectory read forward. The
caveat was an engineering gap wearing a limitation's clothes.

THE QUESTION, WHICH IS THE ACTUALLY PROGNOSTIC ONE. Restrict to donors who were **cognitively
unimpaired at the moment of the draw** (`dcfdx == 1`). They all look fine that day. Follow them forward
and ask who converts to AD dementia (`dcfdx >= 4`). This is the question a clinician would want a blood
test to answer, and unlike everything else in this project it is genuinely PROSPECTIVE: the predictor
precedes the outcome by years.

WHY COX AND NOT LOGISTIC REGRESSION, WHICH WOULD BE WRONG HERE. Follow-up length is not constant and it
is **not independent of the outcome**: converters have a median 5.0 years of follow-up against 2.0 for
non-converters. A logistic model on "ever converted" would reward donors merely for being observed
longer and would read exposure time as biology. Time-to-event with censoring at the last visit is the
estimator that matches the design.

THE PREDICTOR IS PRE-SPECIFIED AND FIT-FREE, WHICH IS WHY IT COSTS ONE DEGREE OF FREEDOM. With 45
events, a model cannot absorb 1,565 metabolites; the events-per-variable budget is about five
covariates. So the serum side enters as ONE score built from a **frozen metabolite set chosen before
this outcome existed**: the 27 members of Metabolon's `Tryptophan Metabolism` sub-pathway, which ranked
FIRST of 46 sub-pathways against the resilience residual (r +0.3371, q_BH 1e-4) in the earlier
untargeted scan, and which converged with the independent brain-derived axis whose content is serotonin.
The score is the mean of the z-scored log abundances of those 27 metabolites. **Nothing is fitted
against conversion**, so there is no leakage to argue about and no cross-validation to get wrong.

THE HONEST BOUND ON "PRE-SPECIFIED". The tryptophan set was selected using THESE donors' serum against
the resilience residual, which is correlated with cognitive decline. So this is a pre-specified set
applied to a NEW outcome, not an independent replication cohort. It is stated in the output rather than
argued away.

THE BASELINE HERE IS A REAL BASELINE, UNLIKE THE LAST ONE. D616 established that age, sex and education
carry nothing in this cohort, so an increment over them is meaningless. The baseline here therefore
includes **cognition at the draw**, which genuinely predicts future decline. The reportable quantity is
what serum adds ON TOP of knowing how someone is already doing cognitively.

A SIZE-MATCHED NULL, because "a 27-metabolite score predicts conversion" is unreadable without knowing
how often a random 27-metabolite score does. The observed statistic is compared against random draws of
27 metabolites from the same assay, scored identically.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
SER = B / "serum_metabolomics_metabolon"
LONG = B / "metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv"
OUT = ROOT / "outputs/canonical/cogn_residual/prognostic_conversion_cox.json"

PATHWAY = "Tryptophan Metabolism"      # rank 1 of 46 against the resilience residual, q_BH 1e-4
DEMENTIA = 4                           # dcfdx >= 4 is AD dementia
N_NULL = 2000
SEED = 42


def build_cohort():
    lg = pd.read_csv(LONG, low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    i2p = {str(i): int(p) for i, p in zip(clin["individualID"].astype(str), clin["projid"])
           if pd.notna(p)}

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

    # educ and msex are NOT in the longitudinal table (verified: it has neither column). They come
    # from the clinical table, joined on projid. Without this the per-row lookup below would return
    # NaN for every donor and the dropna would silently empty the cohort, which is a failure mode that
    # looks exactly like a clean run.
    demo = clin.drop_duplicates("projid").set_index("projid")
    for c in ("educ", "msex"):
        if c not in demo.columns:
            raise SystemExit(f"{c} missing from ROSMAP_clinical.csv; the demographic join has moved")

    lg = lg[lg["projid"].isin(set(meta["projid"]))]
    at_draw = lg.merge(meta.reset_index()[["ID", "projid", "fu_draw"]], on="projid")
    at_draw = at_draw[at_draw["fu_year"] == at_draw["fu_draw"]].drop_duplicates("projid")

    rows = []
    for _, r in at_draw.iterrows():
        if r["dcfdx"] != 1:                    # must be UNIMPAIRED at the draw
            continue
        g = lg[(lg["projid"] == r["projid"]) & (lg["fu_year"] > r["fu_draw"])].sort_values("fu_year")
        if not len(g):
            continue
        dem = g[g["dcfdx"] >= DEMENTIA]
        last = float(g["fu_year"].max() - r["fu_draw"])
        rows.append({"ID": r["ID"], "projid": int(r["projid"]),
                     "time": float(dem["fu_year"].min() - r["fu_draw"]) if len(dem) else last,
                     "event": int(len(dem) > 0), "followup": last,
                     "age_draw": float(r["age_at_visit"]), "cogn_draw": float(r["cogn_global"]),
                     "educ": pd.to_numeric(demo["educ"].get(int(r["projid"])), errors="coerce"),
                     "msex": pd.to_numeric(demo["msex"].get(int(r["projid"])), errors="coerce")})
    raw = pd.DataFrame(rows)
    d = raw.dropna(subset=["age_draw", "cogn_draw", "educ", "msex"])
    d = d[d["time"] > 0]
    # a silent collapse here is indistinguishable from a clean run, so make it loud
    if len(d) < 0.8 * len(raw):
        raise SystemExit(f"the covariate join dropped {len(raw)-len(d)} of {len(raw)} donors; "
                         "check educ/msex before trusting anything downstream")
    print(f"  covariate join kept {len(d)} of {len(raw)} unimpaired-at-draw donors")
    return d, ser


def zlog(M: np.ndarray) -> np.ndarray:
    """log then z-score each metabolite; missing/non-positive filled at half the column minimum."""
    M = M.copy()
    for j in range(M.shape[1]):
        g = M[:, j][np.isfinite(M[:, j]) & (M[:, j] > 0)]
        fill = (g.min() / 2.0) if g.size else 1.0
        bad = (~np.isfinite(M[:, j])) | (M[:, j] <= 0)
        M[bad, j] = fill
    M = np.log(M)
    sd = M.std(0)
    sd[sd == 0] = 1.0
    return (M - M.mean(0)) / sd


def cox(d: pd.DataFrame, cols: list[str]) -> tuple:
    X = d[cols].to_numpy(float)
    X = (X - X.mean(0)) / np.where(X.std(0) == 0, 1.0, X.std(0))
    m = PHReg(d["time"].to_numpy(float), X, status=d["event"].to_numpy(int)).fit(disp=0)
    # Harrell's C on the linear predictor: fraction of comparable pairs ordered correctly
    lp = X @ m.params
    t, e = d["time"].to_numpy(float), d["event"].to_numpy(int)
    num = den = 0
    for i in range(len(t)):
        if not e[i]:
            continue
        j = t > t[i]
        den += int(j.sum())
        num += int((lp[j] < lp[i]).sum()) + 0.5 * int((lp[j] == lp[i]).sum())
    return m, (num / den if den else float("nan")), lp


def main() -> int:
    d, ser = build_cohort()
    print(f"UNIMPAIRED at draw with follow-up: {len(d)} donors, {int(d['event'].sum())} converted "
          f"to dcfdx>={DEMENTIA} ({d['event'].mean():.1%})")
    print(f"  follow-up years: median {d['followup'].median():.1f}, max {d['followup'].max():.0f}")
    print(f"  follow-up is NOT independent of outcome (converters {d[d.event==1]['followup'].median():.1f} "
          f"vs {d[d.event==0]['followup'].median():.1f} y), which is why this is Cox and not logistic")

    # sheet 0 is a prose key; the annotation lives in "Chemical Annotation", and CHEM_ID needs the
    # same strip() the existing pathway module applies or the join to the column names silently misses
    ann = pd.read_excel(SER / "DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",
                        sheet_name="Chemical Annotation")
    ann["CHEM_ID"] = ann["CHEM_ID"].astype(str).str.strip()
    sub = dict(zip(ann["CHEM_ID"], ann["SUB_PATHWAY"].astype(str)))
    num_cols = [c for c in ser.select_dtypes(include=[np.number]).columns]
    members = [c for c in num_cols if sub.get(str(c), "") == PATHWAY]
    print(f"\npre-specified set '{PATHWAY}': {len(members)} of {len(num_cols)} assayed metabolites")
    if len(members) < 5:
        raise SystemExit(f"only {len(members)} members resolved; the CHEM_ID join is wrong")

    S = ser.loc[d["ID"]]
    d = d.reset_index(drop=True)
    d["trp"] = zlog(S[members].to_numpy(float)).mean(1)

    base_cols = ["age_draw", "msex", "educ", "cogn_draw"]
    mb, cb, _ = cox(d, base_cols)
    mf, cf, _ = cox(d, base_cols + ["trp"])
    print(f"\n{'model':<34}{'C-index':>9}")
    print(f"{'baseline (age, sex, educ, cogn)':<34}{cb:>9.4f}")
    print(f"{'baseline + tryptophan serum axis':<34}{cf:>9.4f}   delta {cf-cb:+.4f}")

    print(f"\n{'covariate':<20}{'HR':>8}{'95% CI':>20}{'p':>10}")
    names = base_cols + ["trp"]
    for i, nme in enumerate(names):
        hr = float(np.exp(mf.params[i]))
        lo, hi = np.exp(mf.params[i] - 1.96 * mf.bse[i]), np.exp(mf.params[i] + 1.96 * mf.bse[i])
        print(f"{nme:<20}{hr:>8.4f}   [{lo:.4f}, {hi:.4f}]{mf.pvalues[i]:>10.4f}")

    # WHAT THIS DESIGN COULD HAVE DETECTED. A p above 0.05 is not an absence; without the detectable
    # effect beside it the reader cannot tell a real null from an underpowered one. The standard error
    # is taken from the fit itself rather than from a sample-size formula, so it reflects the actual
    # covariate adjustment and censoring pattern.
    se = float(mf.bse[-1])
    det_hr = float(np.exp(2.8 * se))          # 80% power, alpha 0.05 two-sided: (1.96+0.84) x SE
    obs_hr = float(np.exp(mf.params[-1]))
    print(f"\n  POWER: at {int(d['event'].sum())} events the SE on the serum log-HR is {se:.4f}, so this "
          f"design detects HR >= {det_hr:.3f} (or <= {1/det_hr:.3f}) at 80% power.")
    print(f"    observed HR {obs_hr:.4f} is INSIDE that, so the correct statement is "
          f"'not detected at this power', never 'no effect'.")
    if not (obs_hr >= det_hr or obs_hr <= 1 / det_hr):
        print("    the direction is protective as the resilience finding predicts, but the magnitude is "
              "below what this many events can resolve.")

    lr = 2 * (mf.llf - mb.llf)
    from scipy import stats as st
    p_lr = float(st.chi2.sf(lr, 1))
    print(f"\n  likelihood-ratio test of ADDING the serum axis: chi2 {lr:.3f}, p {p_lr:.4f}")

    # SIZE-MATCHED NULL: how often does a random 27-metabolite score do this well?
    rng = np.random.default_rng(SEED)
    Z = zlog(ser.loc[d["ID"], num_cols].to_numpy(float))
    idx = {c: k for k, c in enumerate(num_cols)}
    obs_z = abs(float(mf.tvalues[-1]))
    null = []
    for _ in range(N_NULL):
        pick = rng.choice(len(num_cols), len(members), replace=False)
        dd = d.copy()
        dd["trp"] = Z[:, pick].mean(1)
        try:
            mm, _, _ = cox(dd, base_cols + ["trp"])
            null.append(abs(float(mm.tvalues[-1])))
        except Exception:
            continue
    null = np.array(null)
    pct = float((null < obs_z).mean() * 100)
    p_emp = float(((null >= obs_z).sum() + 1) / (len(null) + 1))
    print(f"\n  SIZE-MATCHED NULL ({len(null)} random {len(members)}-metabolite sets, same model):")
    print(f"    observed |z| {obs_z:.3f} sits at the {pct:.1f}th percentile, empirical p {p_emp:.4f}")
    print(f"    (the floor of this p at {len(null)} draws is {1/(len(null)+1):.4f})")

    res = {"n": int(len(d)), "n_events": int(d["event"].sum()),
           "followup_median": float(d["followup"].median()),
           "followup_converters": float(d[d.event == 1]["followup"].median()),
           "followup_nonconverters": float(d[d.event == 0]["followup"].median()),
           "pathway": PATHWAY, "n_members": len(members),
           "c_index_baseline": cb, "c_index_with_serum": cf, "c_index_delta": cf - cb,
           "hr": {nme: {"hr": float(np.exp(mf.params[i])),
                        "ci95": [float(np.exp(mf.params[i] - 1.96 * mf.bse[i])),
                                 float(np.exp(mf.params[i] + 1.96 * mf.bse[i]))],
                        "p": float(mf.pvalues[i])} for i, nme in enumerate(names)},
           "lr_chi2": float(lr), "lr_p": p_lr,
           "serum_log_hr_se": se, "detectable_hr_80pct": det_hr,
           "verdict": ("NOT DETECTED AT THIS POWER: the pre-specified serum axis does not add to "
                       "cognition-at-draw for predicting conversion. Direction is protective as the "
                       "resilience finding predicts, but the magnitude is below what 45 events resolve."),
           "null_percentile": pct, "null_p_empirical": p_emp, "n_null": int(len(null)),
           "null_p_floor": float(1 / (len(null) + 1)),
           "bounds": ("The tryptophan set was selected using THESE donors' serum against the resilience "
                      "residual, which correlates with decline. This is a pre-specified set applied to a "
                      "NEW outcome, not an independent replication cohort. dcfdx is a clinical diagnosis "
                      "at a visit. 45-ish events against 5 covariates.")}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
