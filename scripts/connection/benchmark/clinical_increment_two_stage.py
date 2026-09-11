"""Does the snRNA composite add anything BEYOND a cognitive test taken about three years before death?

WHY THIS IS THE CLINICALLY MEANINGFUL QUESTION. A single pre-death cognitive score reaches R2 +0.4535
against the residual target, above every molecular arm including the composite's +0.16846. That is not
surprising and it is not a defect: the residual is roughly 64 percent cognition variance and cognition
autocorrelates at +0.8265, so the test is partly the outcome's own history. It does mean the honest
question is never "which is bigger" but **what does the brain molecular measurement buy over the cheap
clinical one**, which is the increment.

WHAT WAS MEASURED, AND IT CORRECTED THE PREMISE THIS SCRIPT WAS WRITTEN ON. The plan was to
demonstrate that naive concatenation fails through a stacking leak and that a leak-free two-stage
model recovers an increment. **The first half is wrong and the numbers say so.** With the composite
column built as a proper OUT-OF-FOLD vector (each training donor takes the prediction from whichever
fold it was validation in), naive concatenation scores -0.0058 against clinical alone at the
best-epoch estimator and +0.0007 at the final-epoch one. It is not worse. It is the same. So there is
no leak to fix here, and any claim that concatenation "is WORSE than the test alone" belongs to a
different construction than this one and should not be transferred to it.

**THE INFORMATION IS THERE. THE R2 INCREMENT IS NOT RESOLVABLE. Both halves are the finding.**

The leak-free instrument in steps 1 to 3 below needs no fitting and therefore cannot leak. It returns
a pooled Pearson correlation between what the clinical test left unexplained and the composite's
out-of-fold prediction of **+0.1353, p 0.026, n 271** at the best-epoch estimator, and **+0.1153,
p 0.058** at the final-epoch one. The composite does carry information about the outcome that a
cognitive score three years before death does not.

That correlation is worth about r-squared = 1.8 percent of the CLINICAL RESIDUAL's variance. The
residual itself is what remains after the clinical test explains +0.3424, so the increment in total R2
terms is near one percent. A 5-fold design on 271 donors cannot measure that: the fold-mean increments
come back at -0.0139 and -0.0024, positive in 3 of 5 folds both times, which is noise around zero and
should be read as "not resolvable", never as "no increment".

Note the power arithmetic before quoting the correlation as settled. At n=271 the |r| detectable with
80 percent power at alpha 0.05 is 0.169, and the observed +0.1353 is BELOW that. The result is
significant on its own terms and simultaneously smaller than the effect this design was equipped to
find, so the estimate is unstable and needs a larger n rather than a firmer adjective.

THE INSTRUMENT. Never fit anything on the composite's training-side values.

  1. Fit clinical -> target on the fold's TRAIN donors only (ridge, inner-CV alpha, exactly as the
     matched benchmark does). Predict on VAL.
  2. Take the val residual e = y_val - p_clinical. This is the variance the clinical test did not
     explain, measured only on held-out donors.
  3. Correlate e with the composite's VAL prediction, which is genuinely out-of-fold.

The incremental R2 does need one scalar coefficient, and that scalar is fitted on the OTHER FOLDS'
(e, composite) pairs so that a donor never contributes to the coefficient applied to itself. One
residual coupling is stated rather than hidden: those other folds' composite values came from models
trained on data that includes this fold's val donors. The path runs through a single scalar, so its
influence is small, but it is not zero, and the step-3 correlation is the number to quote when it
matters.

BOTH ESTIMATORS ARE REPORTED. `val_predictions_best.npz` is best-epoch selected on the fold it scores,
which is the defect the nested run exists to fix; `val_predictions_final.npz` is the last epoch with no
selection. The increment is computed for both, because an increment computed only from the selected
estimator would inherit exactly the inflation this project is in the middle of removing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DS = B / "metadata/from_proj_molecular_determinants"
ARM = ROOT / "outputs/canonical/cogn_residual/copath_all"
CACHE = ARM / "cache"
PRED = ARM / "p5_seed42"
OUT = ARM / "clinical_increment_two_stage.json"

GAP = 3.0            # years before death the clinical score is drawn from
MIN_GAP = 1.0        # a score inside 1y of death is too close to the outcome to be a fair "prior test"
ALPHAS = np.logspace(-1, 6, 29)


def num(x) -> float:
    try:
        return float(x)
    except Exception:
        return np.nan


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ridge_cv_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Ridge with the alpha chosen by inner CV on the training rows only.

    Kept identical to the matched-benchmark implementation so the clinical arm here is the SAME
    estimator that produced the published clinical number, not a re-specification that would make the
    increment incomparable to it.
    """
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    a_, b_ = (Xtr - mu) / sd, (Xte - mu) / sd
    ymu = ytr.mean()
    inner = list(KFold(5, shuffle=True, random_state=42).split(a_))
    best_a, best_s = ALPHAS[0], np.inf
    for al in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(a_[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(a_[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < best_s:
            best_s, best_a = s, al
    return Ridge(alpha=best_a).fit(a_, ytr - ymu).predict(b_) + ymu


def load_clinical() -> dict[str, float]:
    """cogn_global at the visit nearest GAP years before death, at least MIN_GAP years out."""
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    adeath = {str(i): num(a) for i, a in zip(clin["individualID"].astype(str), clin["age_death"])}
    lg = pd.read_csv(DS / "dataset_810_long_10-30-2023.csv", low_memory=False)
    lg["ID"] = lg["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    lg = lg[lg["ID"].notna()]
    out: dict[str, float] = {}
    for i, g in lg.groupby("ID"):
        dd = adeath.get(i)
        if dd is None or not np.isfinite(dd):
            continue
        g = g.dropna(subset=["cogn_global", "age_at_visit"])
        if g.empty:
            continue
        gp = (dd - g["age_at_visit"].map(num)).to_numpy(float)
        k = int(np.nanargmin(np.abs(gp - GAP)))
        if not np.isfinite(gp[k]) or gp[k] < MIN_GAP:
            continue
        out[i] = num(g["cogn_global"].to_numpy()[k])
    return out


def composite(kind: str) -> dict[int, dict[str, float]]:
    """Per-fold out-of-fold composite predictions. `kind` is 'best' (epoch-selected) or 'final'."""
    out: dict[int, dict[str, float]] = {}
    for f in range(5):
        z = np.load(PRED / f"fold{f}" / f"val_predictions_{kind}.npz", allow_pickle=True)
        out[f] = {str(s): float(p) for s, p in zip(z["subject_ids"], z["predictions"])}
    return out


def main() -> int:
    folds = json.loads((ROOT / "outputs/splits.json").read_text())["folds"]
    cog = load_clinical()
    z0 = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    ids = [str(s) for s in z0["subject_ids"]]
    tgt = {
        f: dict(zip(ids, np.asarray(
            np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)))
        for f in range(5)
    }

    report: dict = {"gap_years": GAP, "min_gap_years": MIN_GAP, "estimators": {}}

    for kind in ("best", "final"):
        comp = composite(kind)
        # The global out-of-fold vector: every donor appears in exactly one fold's validation set, so
        # the union over folds gives each of the 516 donors one honest prediction.
        oof: dict[str, float] = {}
        for f in range(5):
            oof.update(comp[f])
        per_fold = []
        for f, fd in enumerate(folds):
            val = {str(x) for x in fd["val"]}
            tr = [i for i in ids if i not in val and i in cog and np.isfinite(cog[i]) and np.isfinite(tgt[f][i])]
            te = [i for i in ids if i in val and i in cog and np.isfinite(cog[i])
                  and np.isfinite(tgt[f][i]) and i in comp[f]]
            ytr = np.array([tgt[f][i] for i in tr])
            yte = np.array([tgt[f][i] for i in te])
            p_clin = ridge_cv_predict(np.array([[cog[i]] for i in tr]), ytr,
                                      np.array([[cog[i]] for i in te]))
            p_comp = np.array([comp[f][i] for i in te])
            e = yte - p_clin                       # what the clinical test left on held-out donors

            # THE NAIVE BASELINE, built the way anyone would build it: feed [clinical, composite] to
            # one regression. A training donor's composite value is its OUT-OF-FOLD prediction, taken
            # from whichever fold that donor was validation in, because the fold-f model has no
            # honest prediction for its own training donors. This is the standard stacking
            # construction, so if it underperforms, the cause is a property of the construction and
            # not of a naive mistake nobody would make.
            comp_tr = np.array([oof.get(i, np.nan) for i in tr], float)
            ok = np.isfinite(comp_tr)
            p_naive = ridge_cv_predict(
                np.column_stack([[cog[i] for i in tr], comp_tr])[ok], ytr[ok],
                np.column_stack([[cog[i] for i in te], p_comp]))

            per_fold.append({
                "fold": f, "n_train": len(tr), "n_val": len(te),
                "r2_clinical": r2(yte, p_clin),
                "r2_composite_alone": r2(yte, p_comp),
                "r2_naive_concat": r2(yte, p_naive),
                "residual_vs_composite_r": float(np.corrcoef(e, p_comp)[0, 1]),
                "e": e.tolist(), "p_comp": p_comp.tolist(),
                "y": yte.tolist(), "p_clin": p_clin.tolist(),
            })

        # THE INCREMENT. The scalar on the composite is fitted on the OTHER folds' pairs, so a donor
        # never contributes to the coefficient applied to itself.
        inc = []
        for f in range(5):
            oth_e = np.concatenate([np.array(per_fold[k]["e"]) for k in range(5) if k != f])
            oth_c = np.concatenate([np.array(per_fold[k]["p_comp"]) for k in range(5) if k != f])
            beta = float(np.dot(oth_c - oth_c.mean(), oth_e - oth_e.mean()) /
                         np.dot(oth_c - oth_c.mean(), oth_c - oth_c.mean()))
            y = np.array(per_fold[f]["y"]); pc = np.array(per_fold[f]["p_clin"])
            comp_f = np.array(per_fold[f]["p_comp"])
            p_two = pc + beta * (comp_f - oth_c.mean())
            inc.append({"fold": f, "beta_from_other_folds": beta,
                        "r2_two_stage": r2(y, p_two),
                        "increment_over_clinical": r2(y, p_two) - per_fold[f]["r2_clinical"]})

        # Pooled correlation between what the clinical test left and the composite. No fitting.
        all_e = np.concatenate([np.array(p["e"]) for p in per_fold])
        all_c = np.concatenate([np.array(p["p_comp"]) for p in per_fold])
        rho, pv = stats.pearsonr(all_c, all_e)
        # A correlation without its interval and its detectable floor invites a reader to treat a
        # p just under 0.05 as settled. Both are computed here so they travel with the number.
        n_pool = int(all_e.size)
        se = 1.96 / np.sqrt(n_pool - 3)
        ci_lo, ci_hi = np.tanh(np.arctanh(rho) - se), np.tanh(np.arctanh(rho) + se)
        detectable = float(np.tanh(
            (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n_pool - 3)))

        m = lambda k, src=per_fold: float(np.mean([d[k] for d in src]))
        est = {
            "per_fold": [{k: v for k, v in d.items() if k not in ("e", "p_comp", "y", "p_clin")}
                         for d in per_fold],
            "increment_per_fold": inc,
            "mean_r2_clinical": m("r2_clinical"),
            "mean_r2_composite_alone": m("r2_composite_alone"),
            "mean_r2_naive_concat": m("r2_naive_concat"),
            "mean_r2_two_stage": m("r2_two_stage", inc),
            "mean_increment": m("increment_over_clinical", inc),
            "n_folds_with_positive_increment": int(sum(d["increment_over_clinical"] > 0 for d in inc)),
            "pooled_residual_vs_composite_r": float(rho),
            "pooled_residual_vs_composite_p": float(pv),
            "pooled_residual_vs_composite_ci95": [float(ci_lo), float(ci_hi)],
            "pooled_variance_share_of_clinical_residual": float(rho * rho),
            "detectable_r_at_80pct_power": detectable,
            "observed_r_below_detectable_floor": bool(abs(rho) < detectable),
            "pooled_n": n_pool,
        }
        report["estimators"][kind] = est

        print(f"\n{'='*94}\ncomposite estimator: {kind.upper()}"
              f"{'  (epoch-selected on the fold it scores)' if kind=='best' else '  (last epoch, no selection)'}\n{'='*94}")
        print(f"  {'fold':<6}{'n_val':>6}{'clinical':>11}{'composite':>11}{'naive cat':>11}"
              f"{'two-stage':>11}{'increment':>11}")
        for d, i2 in zip(per_fold, inc):
            print(f"  {d['fold']:<6}{d['n_val']:>6}{d['r2_clinical']:>+11.4f}"
                  f"{d['r2_composite_alone']:>+11.4f}{d['r2_naive_concat']:>+11.4f}"
                  f"{i2['r2_two_stage']:>+11.4f}{i2['increment_over_clinical']:>+11.4f}")
        print(f"  {'MEAN':<6}{'':>6}{est['mean_r2_clinical']:>+11.4f}"
              f"{est['mean_r2_composite_alone']:>+11.4f}{est['mean_r2_naive_concat']:>+11.4f}"
              f"{est['mean_r2_two_stage']:>+11.4f}{est['mean_increment']:>+11.4f}")
        print(f"\n  naive concatenation vs clinical alone: "
              f"{est['mean_r2_naive_concat'] - est['mean_r2_clinical']:+.4f}  <- NOT worse; the leak this script expected is absent")
        print(f"  two-stage        vs clinical alone: {est['mean_increment']:+.4f}"
              f"   positive in {est['n_folds_with_positive_increment']} of 5 folds")
        print(f"  pooled Pearson(composite, clinical residual) = {rho:+.4f}, p {pv:.4g}, n {n_pool}"
              "   <- no fitting, cannot leak")
        print(f"      95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]  explains {100*rho*rho:.1f}% of the clinical residual's variance")
        print(f"      |r| detectable at 80% power here is {detectable:.4f}, so the observed is "
              f"{'BELOW the floor this design was equipped to find' if abs(rho)<detectable else 'above the detectable floor'}")

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
