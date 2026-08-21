"""Is the serum resilience signal just a sicker-person-drawn-nearer-death signature?

THE ATTACK THIS ANSWERS. EXP-222 found that serum separates donors who died cognitively normal from
those who died with AD dementia, within the Braak IV-VI stratum, at AUC 0.6415 against a baseline that
sits at chance. The obvious way for that to be uninteresting is TIMING. Serum is drawn at a study
visit, not at death. If the donors who go on to develop dementia are drawn later in their illness, or
older, or nearer to death, then a general "sick and declining" serum profile reproduces the result with
no resilience biology in it at all.

WHY THIS IS A REAL RISK AND NOT A RITUAL CHECK. The draws span a wide window: median 3.63 years before
death, IQR 2.27 to 5.86. That is enough room for systematic timing differences to carry a large signal,
and a metabolome is exactly the kind of assay that reports acute illness.

THE COVARIATES, RECONSTRUCTED RATHER THAN ASSUMED. The biospecimen table records `samplingAge` as
"missing" for every serum sample, so the draw age is not directly available. It is recoverable:
`visitNumber` is the ROSMAP follow-up year of the draw, so

    age at draw       = age_bl + visitNumber
    years to death    = age_death - age at draw

Both are then entered as covariates. `fastingState` is "missing" for all 209 donors in this stratum, so
fasting cannot be adjusted for and that is stated as an unadjusted residual rather than passed over.

THE TEST. Rebuild the EXP-222 comparison with an EXPANDED baseline: age at death, sex, education, PLUS
age at draw and years from draw to death. If the serum increment over THAT baseline collapses, the
original result was timing. If it survives, timing does not explain it.

    SURVIVES   the paired increment over the expanded baseline keeps its sign and its CI excludes zero
    BREAKS     the increment falls toward zero or its CI covers zero once timing is adjusted

Marginal group differences are reported alongside, because an adjusted model can hide a confound that a
simple comparison shows plainly, and vice versa. Same folds, same seed, same train-only serum QC as
EXP-222 so the numbers are comparable to it directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
OUT = ROOT / "outputs/canonical/cogn_residual/clinical_discrimination_confounds.json"

BRAAK_MIN = 4
N_FOLDS = 5
N_BOOT = 2000
SEED = 42


def main() -> int:
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")

    bs = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    vis = bs.drop_duplicates("individualID").set_index("individualID")

    ser = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED "
                          "Aug2025 PEAK AREA DATA.csv", low_memory=False)
    ser["ID"] = ser["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    ser = ser[ser["ID"].notna()].drop_duplicates("ID").set_index("ID")
    ser = ser[list(ser.select_dtypes(include=[np.number]).columns)]

    d = md[md.index.isin(ser.index) & md.index.isin(vis.index)].copy()
    braak = pd.to_numeric(d["braaksc"], errors="coerce")
    cogdx = pd.to_numeric(d["cogdx"], errors="coerce")
    keep = (braak >= BRAAK_MIN) & ((cogdx == 1) | (cogdx >= 4))
    d = d[keep]
    y = (pd.to_numeric(d["cogdx"], errors="coerce") == 1).astype(int).to_numpy()

    age_bl = pd.to_numeric(d["age_bl"], errors="coerce")
    age_death = pd.to_numeric(d["age_death"], errors="coerce")
    visit = pd.to_numeric(vis.loc[d.index, "visitNumber"], errors="coerce")
    age_draw = (age_bl + visit).to_numpy(float)
    yrs_to_death = (age_death.to_numpy(float) - age_draw)
    sex = pd.to_numeric(d["msex"], errors="coerce").to_numpy(float)
    edu = pd.to_numeric(d["educ"], errors="coerce").to_numpy(float)

    fasting = vis.loc[d.index, "fastingState"].astype(str)
    n_fasting_known = int((~fasting.str.lower().isin(["missing", "nan", ""])).sum())

    print(f"stratum: {len(y)} donors | resilient {int(y.sum())} | vulnerable {int((1-y).sum())}")
    print(f"draw-to-death: median {np.nanmedian(yrs_to_death):.2f} y, "
          f"IQR {np.nanpercentile(yrs_to_death,25):.2f}-{np.nanpercentile(yrs_to_death,75):.2f}")
    print(f"fastingState known for {n_fasting_known} of {len(y)} donors")

    print("\nMARGINAL group differences in the timing covariates:")
    marg = {}
    for name, v in (("years from draw to death", yrs_to_death), ("age at draw", age_draw),
                    ("age at death", age_death.to_numpy(float))):
        ok = np.isfinite(v)
        u = stats.mannwhitneyu(v[ok & (y == 1)], v[ok & (y == 0)])
        print(f"  {name:<26} resilient median {np.nanmedian(v[y==1]):>6.2f}   "
              f"vulnerable {np.nanmedian(v[y==0]):>6.2f}   Mann-Whitney p {u.pvalue:.4f}")
        marg[name] = {"median_resilient": float(np.nanmedian(v[y == 1])),
                      "median_vulnerable": float(np.nanmedian(v[y == 0])),
                      "mannwhitney_p": float(u.pvalue)}

    base_narrow = np.column_stack([age_death.to_numpy(float), sex, edu])
    base_wide = np.column_stack([age_death.to_numpy(float), sex, edu, age_draw, yrs_to_death])
    for M in (base_narrow, base_wide):
        bad = ~np.isfinite(M)
        if bad.any():
            M[bad] = np.take(np.nanmedian(M, axis=0), np.where(bad)[1])

    A = ser.loc[d.index].to_numpy(float)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    scores = {k: np.full(len(y), np.nan) for k in
              ("base_narrow", "base_wide", "serum_plus_narrow", "serum_plus_wide")}

    for tr, te in skf.split(A, y):
        M = A.copy()
        for j in range(M.shape[1]):                      # train-only imputation, as EXP-222
            g = M[tr, j][np.isfinite(M[tr, j]) & (M[tr, j] > 0)]
            fill = (g.min() / 2.0) if g.size else 1.0
            for blk in (tr, te):
                bad = blk[(~np.isfinite(M[blk, j])) | (M[blk, j] <= 0)]
                if bad.size:
                    M[bad, j] = fill
        M = np.log(np.clip(M, 1e-12, None))
        M = M[:, np.isfinite(M[tr]).all(0) & (M[tr].std(0) > 0)]
        mu, sd = M[tr].mean(0), M[tr].std(0)
        sd[sd == 0] = 1.0
        M = (M - mu) / sd

        def norm(X):
            m, s = X[tr].mean(0), X[tr].std(0)
            s[s == 0] = 1.0
            return (X - m) / s

        Bn, Bw = norm(base_narrow), norm(base_wide)
        for key, X, C in (("base_narrow", Bn, 1.0), ("base_wide", Bw, 1.0),
                          ("serum_plus_narrow", np.column_stack([M, Bn]), 0.01),
                          ("serum_plus_wide", np.column_stack([M, Bw]), 0.01)):
            clf = LogisticRegression(penalty="l2", C=C, max_iter=5000, solver="lbfgs")
            clf.fit(X[tr], y[tr])
            scores[key][te] = clf.predict_proba(X[te])[:, 1]

    print(f"\n{'arm':<34}{'AUC':>8}")
    aucs = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}
    for k in ("base_narrow", "base_wide", "serum_plus_narrow", "serum_plus_wide"):
        print(f"{k:<34}{aucs[k]:>8.4f}")

    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    res = {"auc": aucs, "marginal": marg, "n": int(len(y)),
           "n_resilient": int(y.sum()), "n_fasting_known": n_fasting_known}
    print()
    for label, a, b in (("serum increment over NARROW baseline (EXP-222)", "serum_plus_narrow", "base_narrow"),
                        ("serum increment over TIMING-ADJUSTED baseline", "serum_plus_wide", "base_wide")):
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(N_BOOT):
            i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
            if len(np.unique(y[i])) < 2:
                continue
            diffs.append(roc_auc_score(y[i], scores[a][i]) - roc_auc_score(y[i], scores[b][i]))
        dd = np.array(diffs)
        lo, hi = np.percentile(dd, [2.5, 97.5])
        p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
        print(f"  {label}: {dd.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}] p {p:.4f}")
        res[label] = {"mean": float(dd.mean()), "ci95": [float(lo), float(hi)], "p": float(p)}

    narrow = res["serum increment over NARROW baseline (EXP-222)"]
    wide = res["serum increment over TIMING-ADJUSTED baseline"]
    survives = wide["ci95"][0] > 0 and wide["mean"] > 0
    retained = wide["mean"] / narrow["mean"] if narrow["mean"] else float("nan")
    print(f"\n  VERDICT: {'SURVIVES' if survives else 'BREAKS'} - the timing-adjusted increment retains "
          f"{retained:.0%} of the unadjusted one")
    res["verdict"] = "SURVIVES" if survives else "BREAKS"
    res["fraction_retained"] = float(retained)
    res["unadjusted_residual"] = ("fastingState is 'missing' for every donor in this stratum, so fasting "
                                  "status is NOT adjusted for and remains a possible technical confound.")
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
