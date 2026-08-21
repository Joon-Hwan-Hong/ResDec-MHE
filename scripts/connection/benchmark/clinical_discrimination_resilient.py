"""Among people who already have substantial AD pathology, can an ante-mortem blood test tell who stayed cognitively normal?

WHY THIS EXISTS. Every efficacy number in this project is an R2 against a continuous residual. R2 is
not a clinical quantity: nobody stratifies a patient with a variance-explained figure, and a reviewer
asking "is this clinically useful" is asking about DISCRIMINATION, not variance. The 2026-08-21 goal
audit named exactly this gap: no clinical outcome, no decision threshold, no stratification. This is
that measurement.

THE CLINICAL QUESTION, in the form a clinician would pose it. Restrict to donors who already carry
substantial tau pathology (Braak IV to VI). Within that group some die cognitively normal and some die
with AD dementia. **That contrast IS cognitive resilience, stated clinically rather than as a residual.**
Ask whether serum measured while they were alive separates the two.

    Braak IV-VI with a cogdx        272 donors
      cogdx == 1, no impairment      53   RESILIENT
      cogdx >= 4, AD dementia       156   VULNERABLE
      cogdx 2-3, MCI                 63   EXCLUDED from the binary contrast

The MCI group is dropped deliberately rather than folded into either arm: it is the ambiguous middle,
and forcing it to a side would define the outcome to suit the predictor.

THE COMPARISON THAT DECIDES WHETHER IT IS USEFUL. A blood marker is only interesting if it beats what
the clinic already has for free. Every arm here is scored against a baseline of **age at death, sex and
education**, which cost nothing to obtain. The reportable quantity is the INCREMENT in AUC, not the AUC.

WHY AUC AND NOT R2. AUC is the probability that a randomly chosen resilient donor scores above a
randomly chosen vulnerable one. It maps onto a decision, it is invariant to how the score is scaled,
and it is what a screening question needs. Sensitivity and specificity at a fixed operating point are
reported beside it because an AUC alone does not tell you what happens when you actually pick a
threshold.

HELD OUT BY DONOR, and the serum QC follows the discipline established for these arms: imputation and
log transform computed on TRAINING donors only within each fold (the raw peak areas were a bug once
already, EXP-151/D522).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
OUT = ROOT / "outputs/canonical/cogn_residual/clinical_discrimination_resilient.json"

BRAAK_MIN = 4          # Braak IV-VI: substantial neurofibrillary pathology
N_FOLDS = 5
N_BOOT = 2000
SEED = 42


def load_metadata() -> pd.DataFrame:
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    return md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")


def load_serum() -> pd.DataFrame:
    d = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED "
                        "Aug2025 PEAK AREA DATA.csv", low_memory=False)
    bs = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    d["ID"] = d["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    d = d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
    return d[[c for c in d.select_dtypes(include=[np.number]).columns]]


def auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """AUC with a stratified bootstrap interval, resampling cases and controls separately so every
    draw keeps the observed prevalence."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    obs = roc_auc_score(y, s)
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        if len(np.unique(y[i])) < 2:
            continue
        draws.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def main() -> int:
    md = load_metadata()
    serum = load_serum()
    d = md[md.index.isin(serum.index)].copy()

    braak = pd.to_numeric(d.get("braaksc"), errors="coerce")
    cogdx = pd.to_numeric(d.get("cogdx"), errors="coerce")
    high = braak >= BRAAK_MIN
    resilient = high & (cogdx == 1)
    vulnerable = high & (cogdx >= 4)
    keep = resilient | vulnerable
    d = d[keep]
    y = resilient[keep].to_numpy().astype(int)
    print(f"Braak >= {BRAAK_MIN} with serum and a cogdx: {int(high.sum())}")
    print(f"  RESILIENT  (cogdx == 1): {int(y.sum())}")
    print(f"  VULNERABLE (cogdx >= 4): {int((1 - y).sum())}")
    print(f"  MCI excluded            : {int((high & cogdx.isin([2, 3])).sum())}")
    print(f"  prevalence of resilience in this pathology stratum: {y.mean():.3f}")

    donors = list(d.index)
    A = serum.loc[donors].to_numpy(float)
    age = pd.to_numeric(d["age_death"], errors="coerce").to_numpy(float)
    sex = pd.to_numeric(d["msex"], errors="coerce").to_numpy(float)
    edu = pd.to_numeric(d["educ"], errors="coerce").to_numpy(float)
    base = np.column_stack([age, sex, edu])
    if not np.isfinite(base).all():
        med = np.nanmedian(base, axis=0)
        bad = ~np.isfinite(base)
        base[bad] = np.take(med, np.where(bad)[1])
        print("  note: imputed a small number of missing baseline covariates at the median")

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    score_serum = np.full(len(y), np.nan)
    score_base = np.full(len(y), np.nan)
    score_both = np.full(len(y), np.nan)
    base_coefs = []

    for tr, te in skf.split(A, y):
        M = A.copy()
        # log + impute on TRAIN donors only, per the discipline these arms established
        for j in range(M.shape[1]):
            g = M[tr, j][np.isfinite(M[tr, j]) & (M[tr, j] > 0)]
            fill = (g.min() / 2.0) if g.size else 1.0
            for blk in (tr, te):
                bad = blk[(~np.isfinite(M[blk, j])) | (M[blk, j] <= 0)]
                if bad.size:
                    M[bad, j] = fill
        M = np.log(np.clip(M, 1e-12, None))
        ok = np.isfinite(M[tr]).all(0) & (M[tr].std(0) > 0)
        M = M[:, ok]
        mu, sd = M[tr].mean(0), M[tr].std(0)
        sd[sd == 0] = 1.0
        M = (M - mu) / sd

        bmu, bsd = base[tr].mean(0), base[tr].std(0)
        bsd[bsd == 0] = 1.0
        Bn = (base - bmu) / bsd

        for name, X, out in (("serum", M, score_serum),
                             ("base", Bn, score_base),
                             ("both", np.column_stack([M, Bn]), score_both)):
            C = 0.01 if name != "base" else 1.0     # serum is high-dimensional; shrink hard
            clf = LogisticRegression(penalty="l2", C=C, max_iter=5000, solver="lbfgs")
            clf.fit(X[tr], y[tr])
            out[te] = clf.predict_proba(X[te])[:, 1]
            if name == "base":
                base_coefs.append(clf.coef_[0].copy())

    # DOES THE BASELINE CARRY ANY SIGNAL AT ALL? This has to be asked before any increment over it is
    # quoted. A logistic fit on covariates that carry nothing produces an out-of-fold score whose AUC
    # scatters around 0.5, and a realised value BELOW 0.5 is a downward fluctuation, not inverse
    # information. Quoting "increment over baseline" against such a value inflates the increment by
    # however far the fluctuation fell. So: each covariate's own marginal AUC, and whether the fitted
    # coefficients even keep their sign across folds.
    print("\nIS THE BASELINE A REAL BASELINE? marginal AUC of each covariate on its own:")
    marg = {}
    for j, cname in enumerate(("age_death", "msex", "educ")):
        v = base[:, j]
        a_ = roc_auc_score(y, v)
        r_ = stats.pointbiserialr(y, v)
        print(f"  {cname:<12} AUC {a_:.4f}   r {r_.statistic:+.4f}   p {r_.pvalue:.4f}")
        marg[cname] = {"auc": float(a_), "r": float(r_.statistic), "p": float(r_.pvalue)}
    signs = np.array(base_coefs)
    stable = [bool(abs(np.sign(signs[:, j]).sum()) == N_FOLDS) for j in range(signs.shape[1])]
    print(f"  coefficient sign stable across all {N_FOLDS} folds: "
          f"{dict(zip(('age_death','msex','educ'), stable))}")
    no_signal = all(m["p"] > 0.05 for m in marg.values())
    if no_signal:
        print("  -> NO covariate reaches p<0.05 on its own. The fitted baseline is a NOISE FIT: its")
        print("     expected AUC is 0.500, so quote the arm against CHANCE, not against its realised value.")

    print(f"\n{'arm':<28}{'AUC':>8}{'95% CI':>20}{'increment over base':>22}")
    res = {}
    a_b, lo_b, hi_b = auc_ci(y, score_base)
    for name, s in (("age + sex + education", score_base),
                    ("serum metabolome", score_serum),
                    ("serum + baseline", score_both)):
        a, lo, hi = auc_ci(y, s)
        inc = "" if name.startswith("age") else f"{a - a_b:+.4f}"
        print(f"{name:<28}{a:>8.4f}   [{lo:.4f}, {hi:.4f}]{inc:>22}")
        res[name] = {"auc": a, "ci95": [lo, hi],
                     "increment_over_baseline": (None if name.startswith("age") else a - a_b),
                     "excess_over_chance": a - 0.5,
                     "ci_excludes_chance": bool(lo > 0.5 or hi < 0.5)}

    # A bootstrap of the DIFFERENCE, because two overlapping CIs do not test a difference.
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(roc_auc_score(y[i], score_both[i]) - roc_auc_score(y[i], score_base[i]))
    dlo, dhi = np.percentile(diffs, [2.5, 97.5])
    p_two = 2 * min((np.array(diffs) <= 0).mean(), (np.array(diffs) >= 0).mean())
    print(f"\n  PAIRED bootstrap of (serum+baseline) - baseline: {np.mean(diffs):+.4f} "
          f"CI [{dlo:+.4f}, {dhi:+.4f}], p {p_two:.4f}")
    res["paired_difference_both_minus_base"] = {"mean": float(np.mean(diffs)),
                                                "ci95": [float(dlo), float(dhi)], "p": float(p_two)}

    # What a threshold would actually do, since an AUC alone hides that.
    #
    # BOTH DIRECTIONS ARE REPORTED, and the reason is not even-handedness for its own sake. At a
    # resilience prevalence of 0.254 a HIGH-SENSITIVITY threshold flags most of the stratum, so its
    # PPV is pinned near the prevalence no matter how good the score is: that operating point answers
    # "who can I rule out", not "who is enriched". The HIGH-SPECIFICITY direction is the one a trial
    # enrichment would use, and it is where a real score separates from prevalence. Reporting only
    # the sensitivity side understates the marker; reporting only the specificity side overstates it.
    best = score_both if res["serum + baseline"]["auc"] >= res["serum metabolome"]["auc"] else score_serum
    fpr, tpr, thr = roc_curve(y, best)
    targets = [("sensitivity", t_) for t_ in (0.80, 0.90)] + [("specificity", t_) for t_ in (0.80, 0.90)]
    for kind, target in targets:
        i = (int(np.argmin(np.abs(tpr - target))) if kind == "sensitivity"
             else int(np.argmin(np.abs((1 - fpr) - target))))
        spec = 1 - fpr[i]
        flagged_mask = best >= thr[i]
        flagged = float(flagged_mask.mean())
        # PPV, not "number needed to screen". The first draft printed NNS as
        # (1/fraction_flagged) * prevalence, which returns values BELOW 1 and is meaningless: you
        # cannot screen fewer than one person to find one case. PPV is the quantity a clinician
        # reads off an operating point, and NNS is then simply 1/PPV.
        ppv = float(y[flagged_mask].mean()) if flagged_mask.any() else float("nan")
        nns = float(1.0 / ppv) if ppv > 0 else float("inf")
        lift = ppv / y.mean() if y.mean() > 0 else float("nan")
        print(f"  targeting {kind:<11} sens {tpr[i]:.2f} spec {spec:.2f}  flags {flagged:>3.0%}  "
              f"PPV {ppv:.3f} ({lift:.2f}x the {y.mean():.3f} prevalence)  NNS {nns:.1f}")
        res.setdefault("operating_points", []).append(
            {"targeted": kind, "sensitivity": float(tpr[i]), "specificity": float(spec),
             "fraction_flagged": flagged, "ppv": ppv, "ppv_lift_over_prevalence": float(lift),
             "nns": nns, "baseline_prevalence": float(y.mean())})

    res["baseline_is_a_noise_fit"] = bool(no_signal)
    res["baseline_marginals"] = marg
    res["baseline_coef_sign_stable"] = dict(zip(("age_death", "msex", "educ"), stable))
    res.update({"n_resilient": int(y.sum()), "n_vulnerable": int((1 - y).sum()),
                "braak_min": BRAAK_MIN, "prevalence": float(y.mean()),
                "n_mci_excluded": int((high & cogdx.isin([2, 3])).sum()),
                "note": ("Discrimination within a HIGH-PATHOLOGY stratum: who stays cognitively normal "
                         "despite Braak IV-VI. MCI excluded rather than assigned. Baseline is age, sex "
                         "and education, which the clinic already has.")})
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
