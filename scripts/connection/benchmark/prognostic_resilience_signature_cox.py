"""Does the serum signature of post-mortem resilience predict, years ahead, who converts to dementia?

THE QUESTION THIS ASKS THAT THE PRE-SPECIFIED PROBE DID NOT. EXP-225 tested ONE frozen axis
(tryptophan metabolism) and did not detect it at 45 events. That leaves the broader and more important
question open: the project has established that serum carries a signature of the RESILIENCE RESIDUAL,
a quantity defined entirely from post-mortem pathology and end-of-life cognition. **If that signature
is real biology rather than a death-adjacent artifact, it should run FORWARD in time** and mark, among
people who are cognitively normal today, who goes on to develop dementia. That is the single strongest
claim available to this project, and it is falsifiable in one model.

THE LEAKAGE PROBLEM, AND THE CROSS-FITTING THAT SOLVES IT. The two cohorts overlap:

    snRNA donors with a residual target                        516
    of those, with serum (the set a signature can be fit on)   253
    prognostic cohort (unimpaired at draw, with follow-up)     213
    donors in BOTH                                             124   <- the leakage hazard
    prognostic donors NOT in the snRNA cohort                   89

Fitting the signature on all 253 and scoring all 213 would let 124 donors inform their own score.
Fitting only on the 129 disjoint donors would be clean but throws away half the fitting data and leaves
too few events. **Cross-fitting gets both:** the 253 are split into K folds, each fold scored by a model
fit on the others, so every overlap donor's score comes from a model that never saw them. The 89
outsiders were in no fit at all and are scored by the average of the K models.

NOTHING IN THE FITTING STAGE TOUCHES CONVERSION. The signature is fit to the RESIDUAL, a post-mortem
quantity. Conversion is never a target, only an outcome. So there is no circularity to argue about.

THE SCORE IS VALIDATED BEFORE IT IS USED, which is the lesson of D616 applied to a predictor rather
than a baseline. A score that carries nothing would produce an uninterpretable null: the reader could
not tell "resilience biology does not run forward" from "the score was noise". So the out-of-fold
correlation between the signature and the residual is reported FIRST, and if it fails the prognostic
test is not worth reading.

THE OUTCOME AND ESTIMATOR are exactly those of EXP-225, reusing its cohort builder so the two results
are directly comparable: time from draw to first `dcfdx >= 4`, censored at the last visit, Cox with age
at draw, sex, education and cognition at draw. Follow-up is not independent of outcome, which is why
this is not a logistic model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prognostic_conversion_cox import build_cohort, cox   # noqa: E402  same cohort, by construction

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
TARGET = ROOT / "outputs/canonical/cogn_residual/copath_all/cache/residual_target_fold0.npz"
OUT = ROOT / "outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json"

K = 5
ALPHAS = np.logspace(1, 6, 24)     # serum is high-dimensional at n~200; shrink hard
N_PERM = 2000
SEED = 42


def main() -> int:
    d, ser = build_cohort()
    prog_ids = list(d["ID"])
    print(f"prognostic cohort: {len(d)} donors, {int(d['event'].sum())} conversions")

    z = np.load(TARGET, allow_pickle=True)
    resid = dict(zip([str(s) for s in z["subject_ids"]], np.asarray(z["target"], float)))
    fit_ids = [i for i in ser.index if i in resid]
    print(f"signature fitting set (snRNA residual AND serum): {len(fit_ids)}")
    overlap = set(fit_ids) & set(prog_ids)
    print(f"  overlap with the prognostic cohort: {len(overlap)}  "
          f"(cross-fitted, so none scores itself)")
    print(f"  prognostic donors in NO fit at all:  {len(set(prog_ids) - set(fit_ids))}")

    # ONE transform, with its constants taken from the FITTING set only. Standardising the two
    # matrices separately would hand the ridge model a differently-scaled input at transfer time and
    # its coefficients would not mean the same thing; the imputation fill has the same problem. So the
    # fill and the z-scaling are computed on the fitting rows and APPLIED to both.
    num_cols = list(ser.select_dtypes(include=[np.number]).columns)
    union = fit_ids + [i for i in prog_ids if i not in set(fit_ids)]
    M = ser.loc[union, num_cols].to_numpy(float)
    is_fit = np.array([i in set(fit_ids) for i in union])
    for j in range(M.shape[1]):
        col = M[is_fit, j]
        g = col[np.isfinite(col) & (col > 0)]
        fill = (g.min() / 2.0) if g.size else 1.0
        bad = (~np.isfinite(M[:, j])) | (M[:, j] <= 0)
        M[bad, j] = fill
    M = np.log(M)
    mu, sd = M[is_fit].mean(0), M[is_fit].std(0)
    sd[sd == 0] = 1.0
    M = (M - mu) / sd
    pos = {i: k for k, i in enumerate(union)}
    Xfit = M[[pos[i] for i in fit_ids]]
    yfit = np.array([resid[i] for i in fit_ids], float)
    Xprog = M[[pos[i] for i in prog_ids]]

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(fit_ids))
    folds = np.array_split(order, K)

    oof = np.full(len(fit_ids), np.nan)
    prog_from_models = []
    for f in folds:
        tr = np.setdiff1d(order, f)
        m = RidgeCV(alphas=ALPHAS).fit(Xfit[tr], yfit[tr])
        oof[f] = m.predict(Xfit[f])
        prog_from_models.append(m.predict(Xprog))
    prog_from_models = np.array(prog_from_models)

    # DOES THE SIGNATURE CARRY SIGNAL? Reported before it is used for anything.
    rho = stats.spearmanr(oof, yfit)
    pear = stats.pearsonr(oof, yfit)
    print(f"\nSIGNATURE VALIDITY, out-of-fold against the residual it was fit to:")
    print(f"  Spearman {rho.statistic:+.4f} (p {rho.pvalue:.2e})   Pearson {pear.statistic:+.4f} "
          f"(p {pear.pvalue:.2e})   n {len(fit_ids)}")
    if rho.pvalue > 0.05:
        print("  -> the signature does NOT reproduce the residual out-of-fold. A prognostic null from")
        print("     this score would be uninterpretable, so the Cox stage is reported but NOT relied on.")

    # every prognostic donor gets a score from models that never saw them
    id_pos = {i: k for k, i in enumerate(fit_ids)}
    score = np.empty(len(prog_ids))
    for k, i in enumerate(prog_ids):
        score[k] = oof[id_pos[i]] if i in id_pos else prog_from_models[:, k].mean()
    d = d.reset_index(drop=True)
    d["sig"] = (score - score.mean()) / (score.std() if score.std() else 1.0)

    base_cols = ["age_draw", "msex", "educ", "cogn_draw"]
    mb, cb, _ = cox(d, base_cols)
    mf, cf, _ = cox(d, base_cols + ["sig"])
    print(f"\n{'model':<40}{'C-index':>9}")
    print(f"{'baseline (age, sex, educ, cogn at draw)':<40}{cb:>9.4f}")
    print(f"{'baseline + serum resilience signature':<40}{cf:>9.4f}   delta {cf-cb:+.4f}")

    print(f"\n{'covariate':<14}{'HR':>9}{'95% CI':>22}{'p':>10}")
    names = base_cols + ["sig"]
    for i, nme in enumerate(names):
        hr = float(np.exp(mf.params[i]))
        lo, hi = float(np.exp(mf.params[i] - 1.96 * mf.bse[i])), float(np.exp(mf.params[i] + 1.96 * mf.bse[i]))
        print(f"{nme:<14}{hr:>9.4f}   [{lo:>6.4f}, {hi:>6.4f}]{mf.pvalues[i]:>10.4f}")

    lr = 2 * (mf.llf - mb.llf)
    p_lr = float(stats.chi2.sf(lr, 1))
    se = float(mf.bse[-1])
    det = float(np.exp(2.8 * se))
    obs = float(np.exp(mf.params[-1]))
    print(f"\n  likelihood-ratio test of adding the signature: chi2 {lr:.3f}, p {p_lr:.4f}")
    print(f"  POWER: SE on the log-HR is {se:.4f} at {int(d['event'].sum())} events, so this design "
          f"resolves HR >= {det:.3f} or <= {1/det:.3f} at 80% power; observed {obs:.4f}"
          f"{' (INSIDE, so not resolvable)' if 1/det < obs < det else ' (OUTSIDE, so resolvable)'}")

    # PERMUTATION NULL on the score, holding the covariates and the censoring pattern fixed
    rngp = np.random.default_rng(SEED)
    obs_z = abs(float(mf.tvalues[-1]))
    null = []
    for _ in range(N_PERM):
        dd = d.copy()
        dd["sig"] = rngp.permutation(d["sig"].to_numpy())
        try:
            mm, _, _ = cox(dd, base_cols + ["sig"])
            null.append(abs(float(mm.tvalues[-1])))
        except Exception:
            continue
    null = np.array(null)
    p_emp = float(((null >= obs_z).sum() + 1) / (len(null) + 1))
    print(f"  permutation null ({len(null)} shuffles of the score): observed |z| {obs_z:.3f}, "
          f"{(null < obs_z).mean()*100:.1f}th percentile, p {p_emp:.4f} "
          f"(floor {1/(len(null)+1):.4f})")

    res = {"n_prognostic": int(len(d)), "n_events": int(d["event"].sum()),
           "n_fitting_set": len(fit_ids), "n_overlap_crossfitted": len(overlap),
           "n_prognostic_in_no_fit": len(set(prog_ids) - set(fit_ids)),
           "signature_validity": {"spearman": float(rho.statistic), "spearman_p": float(rho.pvalue),
                                  "pearson": float(pear.statistic), "pearson_p": float(pear.pvalue)},
           "c_index_baseline": cb, "c_index_with_signature": cf, "c_index_delta": cf - cb,
           "hr": {n: {"hr": float(np.exp(mf.params[i])),
                      "ci95": [float(np.exp(mf.params[i] - 1.96 * mf.bse[i])),
                               float(np.exp(mf.params[i] + 1.96 * mf.bse[i]))],
                      "p": float(mf.pvalues[i])} for i, n in enumerate(names)},
           "lr_chi2": float(lr), "lr_p": p_lr,
           "log_hr_se": se, "detectable_hr_80pct": det, "resolvable": bool(not (1/det < obs < det)),
           "perm_p": p_emp, "n_perm": int(len(null)), "perm_floor": float(1/(len(null)+1)),
           "design": ("Signature fit to the POST-MORTEM residual, never to conversion. Cross-fitted over "
                      "the 253 snRNA-and-serum donors so no overlap donor scores itself; the 89 "
                      "prognostic donors outside that set were in no fit at all.")}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
