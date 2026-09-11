"""Does a donor-level score read cognition measured years before death, or only at death?

WHAT `--score` SELECTS, AND WHY ONE INSTRUMENT HAS TO CARRY BOTH. The question below was written of
the brain model. It is the same question of blood, and the file's own docstring named the companion
it never ran: "A flat brain curve beside a falling blood curve separates a trait from a state."
Running the two through two instruments would confound the answer with the instrument, so `--score`
chooses the score and everything downstream is identical code.

  * `--score brain`   the deployed model's out-of-fold prediction, 516 donors. The default, and the
                      arm that writes `outputs/canonical/brain_signal_in_time.json`.
  * `--score blood_stacked`  the out-of-fold FIVE-PLATFORM blood score, 346 donors, READ from
                      `outputs/canonical/blood_defined_resilience_stacked/...csv`. One ridge per
                      platform on its FULL panel, stacked with a per-platform missingness bit, so a
                      donor carrying two platforms and a donor carrying five are both scored. This
                      is the arm about BLOOD; the one below is an arm about one platform.
  * `--score blood`   the out-of-fold serum metabolome score, 253 donors, READ from
                      `outputs/canonical/blood_defined_resilience/blood_defined_residual_per_subject.csv`
                      rather than refitted here. That producer fits a ridge on each fold's training
                      donors through the deployed serum arm's own `prepared` and `fitpred`, against a
                      co-pathology residual fitted ONCE over the 253 rather than per fold, and it
                      removes the fold's training-mean offset. Its folds are the model's own
                      `outputs/splits.json` partition, which is the same partition the nested brain
                      predictions come from, asserted here rather than assumed.

THE COMPOSITION CONTROL ACROSS ARMS IS THE POINT, NOT A CAVEAT. The brain curve is over 516 donors
and the serum score exists for 253. Two curves on two donor sets are two cohorts, not two
measurements, and a difference between them would be unreadable. So either blood source emits THREE
curves in one artifact: blood on its own donors, the brain prediction on exactly those same donors,
and the brain prediction on all 516. The blood-versus-brain reading is the first pair; the third
says how much of any gap is the restriction.

AND THE CONTRAST GETS ITS OWN NULL. Reporting that one curve clears its detectable r while the
other does not is never a test that the two differ. `paired_contrast` resamples the donors ONCE per
draw and recomputes BOTH curves on that resample, so the per-bin brain-minus-blood gap and the
difference of the two arms' slopes across lag each carry a 95 percent interval. An interval
covering zero says the contrast is unresolved at this cohort size, which is a measurement of the
cohort and not a failure of the arm.

THE QUESTION AND WHY IT IS THE ONE WORTH ASKING. Every single-nucleus measurement in this project
sits at one instant, death. The model is fitted to predict the cognitive composite at the last visit
and is evaluated there. **Nothing in the paper says what that prediction is a prediction OF in time.**
A model fitted on tissue taken at death could be reading a terminal state, agonal or otherwise,
rather than a durable property of the donor, and that is the strongest objection to the work that
nobody has yet put to it.

ROSMAP can answer it and no other cohort here can. `dataset_810_long` holds 31,205 cognitive
composites over 3,771 donors; for the 516 modelling donors it holds 3,975 visits with both a date and
a composite, a median of 7 per donor, running from the year of death back 21.66 years. So each
donor's out-of-fold prediction can be read against their own cognition at a sequence of earlier
times.

THE COMPANION RESULT THIS MIRRORS. EXP-348 asked the same of blood and found decay: the
serum-to-resilience association falls from +0.4383 in the third of donors drawn a median of 1.70
years before death to +0.2158 in the third drawn 6.23 years before. The two answers together say what
each measurement IS. A flat brain curve beside a falling blood curve separates a trait from a state.

THE TRAP, AND IT IS LARGE HERE. The composite's spread across donors SHRINKS as visits move back:
1.046 at half a year before death against 0.524 at twenty. Cognition fans out as people decline, so a
correlation falls with lag for that reason alone. **Three instruments separate that from signal
decay, and none of them is a caveat.**

  1. **THE COGNITION AUTOCORRELATION, and this is the one that decides the result.** The model was
     fitted on the composite at death. If a donor's composite at lag L already correlates with their
     composite at death at 0.9, then any predictor of the latter predicts the former at about 0.9
     times its death correlation, for free. So each lag carries `r(composite at death, composite at
     L)`, the correlation a pure pass-through would produce, and the PARTIAL correlation of the
     prediction with the composite at L holding the death composite fixed. **A partial near zero
     means the model reads nothing about that earlier time beyond what it reads about death.**
  2. **A COMPOSITION control.** At every lag, the same donors are also scored against their
     death-time composite. Donor sets differ between lags because follow-up differs, so if the
     death-time curve is flat or rising while the at-lag curve falls, the fall is about time and not
     about who is present.
  3. **A fixed-donor curve**, over the donors present at every lag, which removes composition
     entirely at the cost of donors.

**THE SLOPE IS REPORTED AND IS NOT ONE OF THOSE INSTRUMENTS.** A first version of this file claimed
the regression slope separates a shrinking relationship from a shrinking spread. It does not: the
within-fold slope equals `r x sd(composite) / sd(prediction)` and reproduces that identity to
rounding in every bin, so it is the correlation restated with the spreads folded in. It is kept
because it is the interpretable quantity, composite units per unit of prediction, and it is labelled
as what it is.

PARTIAL COVERAGE IS THE SAMPLE, NOT A DEFECT. Follow-up length varies, so later lags rest on fewer
donors. Every lag is reported on its own donors with the correlation that design could detect beside
it, and no lag is dropped for being small or given a pass or fail verdict.

TWO ESTIMANDS, RUN TOGETHER BECAUSE THEY ASSUME DIFFERENT THINGS.
  * **Composite at the visit** is what was actually measured, and it changes meaning across time in
    the honest way: at ten years out it is the cognition of a less impaired person.
  * **Residual at the visit**, subtracting the donor's death-time neuropathology, holds the estimand
    fixed and buys that with an assumption worth stating plainly: pathology ACCUMULATES, so
    death-time burden over-subtracts at long lags and this arm is conservative there by construction.

SCORING IS WITHIN FOLD, aggregated by Fisher z, reusing `fold_scored_r`. Pooling out-of-fold
predictions across folds is what this project has measured going wrong before. Both scores are
out-of-fold on the SAME five folds, so within-fold scoring means the same thing in every arm.

THE ESTIMANDS THE TWO SCORES WERE FITTED ON DIFFER, and that is stated once here rather than
repeated. The brain prediction was fitted on `cogn_global` at the last visit. The serum score was
fitted on that composite residualised on the co-pathology design. Both are anchored at death, which
is what this instrument conditions on, so the partial holding the death composite fixed asks the
same question of both. The bins carry the composite estimand and the residual estimand side by side
for both arms, so a reader never has to take the alignment on trust.

RUN: .venv/bin/python -u scripts/connection/temporal/brain_signal_in_time.py
     .venv/bin/python -u scripts/connection/temporal/brain_signal_in_time.py --score blood_stacked
     .venv/bin/python -u scripts/connection/temporal/brain_signal_in_time.py --score blood
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import pathology_design  # noqa: E402

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
LONG = B / "metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv"
CLIN = B / "metadata/synapse_canonical/ROSMAP_clinical.csv"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
NESTED = ROOT / "outputs/audit_nested_v2"
BLOOD = ROOT / ("outputs/canonical/blood_defined_resilience/"
                "blood_defined_residual_per_subject.csv")
BLOOD_STACKED = ROOT / ("outputs/canonical/blood_defined_resilience_stacked/"
                        "blood_defined_residual_per_subject.csv")
OUT = ROOT / "outputs/canonical/brain_signal_in_time.json"
OUT_BLOOD = ROOT / "outputs/canonical/blood_signal_in_time.json"
OUT_BLOOD_STACKED = ROOT / "outputs/canonical/blood_stacked_signal_in_time.json"
SEEDS, N_FOLDS = ("seed21", "seed42"), 5
# Bins of years before death. A donor contributes the visit nearest each bin's centre, from INSIDE
# the bin, so no observation is stretched to a lag it does not have.
BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 7.0),
        (7.0, 10.0), (10.0, 15.0), (15.0, 22.0)]
N_NULL = 200
SEED = 42
N_BOOT = 2000
BOOT_SEED = 7

# Shared prose. Every arm answers the same question with the same instrument, so the sentences that
# describe the instrument are one object rather than one copy per arm.
THE_TRAP = ("the composite's spread across donors shrinks as visits move back, so a correlation "
            "falls with lag for that reason alone. The slope, the composition control and the "
            "fixed-donor curve separate that from signal decay.")
SCORING = "Pearson within each of the 5 folds, Fisher-z aggregated, never pooled"
WHY_IT_MATTERS = ("a model fitted on tissue taken at death could be reading a terminal state rather "
                  "than a durable property of the donor; a flat curve refutes that and a falling "
                  "one changes the claim honestly")
COMPANION = ("EXP-348 asked the same of blood and found decay, from +0.4383 at a median 1.70 years "
             "before death to +0.2158 at 6.23")

BRAIN_META = {
    "question": "Whether the brain model's out-of-fold prediction reads the donor's cognition at "
                "visits years before death, or only the composite at the last visit it was "
                "fitted on.",
    "why_it_matters": WHY_IT_MATTERS,
    "companion": COMPANION,
    "prediction_source": "outputs/audit_nested_v2, the nested deployable arm, mean of 2 seeds; "
                         "the target it was fitted on is cogn_global at the last visit",
}
BLOOD_META = {
    "question": "Whether the out-of-fold serum metabolome score reads the donor's cognition at "
                "visits years before death, or only the composite at the last visit the residual "
                "it was fitted on is anchored to.",
    "why_it_matters": "the manuscript reports that the serum association weakens as the draw moves "
                      "further from death and calls the assay state-like. That decay was measured "
                      "against a quantity defined at death, so the cognition autocorrelation is an "
                      "alternative explanation for it that nothing has yet held fixed",
    "companion": "the brain arm of this same producer, run on the same folds and, in the "
                 "restricted arm, on the same donors",
    "prediction_source": "outputs/canonical/blood_defined_resilience/"
                         "blood_defined_residual_per_subject.csv, the out-of-fold serum metabolome "
                         "ridge prediction of the co-pathology resilience residual, on the model's "
                         "own five folds, with the fold's training-mean offset removed",
}
BLOOD_STACKED_META = {
    "question": "Whether the out-of-fold five-platform blood score reads the donor's cognition at "
                "visits years before death, or only the composite the residual it was fitted on is "
                "anchored to.",
    "why_it_matters": BLOOD_META["why_it_matters"] + ". A curve built from the serum metabolome "
                      "alone is a curve about one platform over the 253 donors carrying it; this "
                      "one is the union of five platforms over 346",
    "companion": "the metabolome-only arm of this same producer, over the 253 donors carrying that "
                 "one platform",
    "prediction_source": "outputs/canonical/blood_defined_resilience_stacked/"
                         "blood_defined_residual_per_subject.csv, a ridge per platform on its FULL "
                         "panel, stacked with a missingness bit each, out of fold on the model's "
                         "own five folds against the same fixed co-pathology residual",
}
BLOOD_ALL_META = {
    "question": BLOOD_META["question"],
    "why_it_matters": BLOOD_META["why_it_matters"],
    "companion": "the paired arms above, which are restricted to the donors both scores cover; "
                 "this one keeps every donor carrying a serum score and is therefore not the "
                 "brain arm's comparator",
    "prediction_source": BLOOD_META["prediction_source"] + "; every donor it covers, including "
                         "any without a model prediction",
}
BRAIN_RESTRICTED_META = {
    "question": BRAIN_META["question"] + " Restricted to exactly the donors the serum score "
                "covers, so the brain and blood curves are two measurements rather than two "
                "cohorts.",
    "why_it_matters": WHY_IT_MATTERS,
    "companion": "the blood arm of this same producer, on these same donors and these same folds",
    "prediction_source": BRAIN_META["prediction_source"] + "; restricted to the donors carrying a "
                         "serum metabolome",
}


def oof_predictions() -> tuple[dict[str, float], dict[str, int]]:
    """Each donor's out-of-fold prediction, averaged over seeds, and the fold that held it out.

    The two seeds hold the same donor out in the same fold, which is asserted rather than assumed:
    if they did not, averaging would mix a held-out prediction with an in-fold one.
    """
    pred: dict[str, list[float]] = {}
    fold: dict[str, int] = {}
    for seed in SEEDS:
        for f in range(N_FOLDS):
            z = np.load(NESTED / seed / f"fold{f}" / "val_predictions_best.npz", allow_pickle=True)
            for sid, p in zip((str(s) for s in z["subject_ids"]), z["predictions"]):
                if sid in fold and fold[sid] != f:
                    raise RuntimeError(f"{sid} is held out in fold {fold[sid]} for one seed and "
                                       f"fold {f} for another; averaging them would mix a "
                                       f"held-out prediction with an in-fold one.")
                fold[sid] = f
                pred.setdefault(sid, []).append(float(p))
    return {k: float(np.mean(v)) for k, v in pred.items()}, fold


def blood_scores(path: Path = None) -> tuple[dict[str, float], dict[str, int]]:
    """The canonical out-of-fold serum score and its fold, READ rather than refitted here.

    `build_blood_defined_resilience_score.py` is the producer. It fits a ridge on each fold's
    training donors through the deployed serum arm's own `prepared` and `fitpred`, against a
    co-pathology residual fitted once over these donors rather than per fold, removes the fold's
    training-mean offset, and asserts that a constant-per-fold predictor then ranks nobody. Its
    folds are `outputs/splits.json`, the model's own partition.

    `serum_signal_vs_draw_interval.py` builds a serum score too, but not as anything a caller can
    reach: it is assembled inline in that file's `main()`, over its own `KFold` partition, against
    a target refitted inside each fold. Importing it is not possible without running its whole
    analysis, and its per-fold target is the shape this project has already measured going wrong
    when scores are read across folds. The artifact above is the same measurement built once, on
    the folds this instrument scores within.
    """
    path = BLOOD if path is None else path
    df = pd.read_csv(path, low_memory=False)
    ids = df["ROSMAP_IndividualID"].astype(str)
    if ids.duplicated().any():
        raise RuntimeError(f"{int(ids.duplicated().sum())} donor(s) appear twice in {path.name}; "
                           f"a donor-level score must carry one value per donor")
    s = pd.to_numeric(df["blood_score"], errors="coerce").to_numpy(float)
    f = pd.to_numeric(df["fold"], errors="coerce").to_numpy(float)
    if not (np.isfinite(s).all() and np.isfinite(f).all()):
        raise RuntimeError(f"{path.name} carries a non-finite score or fold; the producer writes "
                           f"one out-of-fold value per donor and refuses to finish without it")
    return ({i: float(v) for i, v in zip(ids, s)},
            {i: int(v) for i, v in zip(ids, f)})


def visits(donors: set[str]) -> pd.DataFrame:
    """One row per (donor, visit) with years before death and the composite measured there."""
    lg = pd.read_csv(LONG, low_memory=False)
    cl = pd.read_csv(CLIN, low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(cl["projid"], cl["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    lg["ID"] = lg["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    ad = pd.to_numeric(md["age_death"], errors="coerce")
    v = lg[lg["ID"].isin(donors)].copy()
    v["age_at_visit"] = pd.to_numeric(v["age_at_visit"], errors="coerce")
    v["composite"] = pd.to_numeric(v["cogn_global"], errors="coerce")
    v["lag"] = v["ID"].map(ad) - v["age_at_visit"]
    return v.dropna(subset=["lag", "composite"])[["ID", "fu_year", "lag", "composite"]]


def burden_stratified_residual(p, y_resid, folds, burden, edges):
    """`r(prediction, residual-at-this-lag)` inside each tertile of DEATH-TIME pathology burden.

    WHY THIS EXISTS. The residual at a lag subtracts the burden measured at DEATH, because that is
    the only burden this cohort assays. Pathology accumulates, so the subtraction is too large at
    long lags and the raw curve falls for that reason as well as for any real one. **The bias is not
    uniform**: it is the gap between a donor's death-time burden and their burden at the lag, which
    is near zero for a donor who died with little pathology and large for one who accumulated most.
    Conditioning on burden therefore separates the arithmetic from the signal, and calling the two
    inseparable was wrong (EXP-405 addendum).

    A tertile that contributes fewer than three folds is reported with its fold count rather than
    silently averaged over one fold, since `fold_scored` drops a fold under five donors.
    """
    # `burden` here is the cognition PREDICTED FROM pathology, so it runs the other way: a donor
    # carrying heavy pathology has a LOW value. The strata are named for the pathology, not for the
    # number, because naming them for the number inverts every reading taken from them.
    out = []
    lo, hi = edges
    for name, m in (("high_pathology", burden <= lo),
                    ("mid_pathology", (burden > lo) & (burden <= hi)),
                    ("low_pathology", burden > hi)):
        n = int(m.sum())
        row = {"stratum": name, "n": n,
               "detectable_r_80pct": round(float(detectable(n)), 4),
               # range restriction is the competing explanation for any collapse inside a stratum,
               # so the spread of what is being predicted is reported beside the correlation
               "composite_sd": None if n == 0 else round(float(np.std(y_resid[m])), 4),
               "burden_mean": None if n == 0 else round(float(np.mean(burden[m])), 4)}
        if n < 15:
            out.append({**row, "r": None, "n_folds": 0})
            continue
        r, per = fold_scored(p[m], y_resid[m], folds[m])
        out.append({**row, "r": None if not np.isfinite(r) else round(float(r), 4),
                    "n_folds": len(per)})
    return out


def fold_scored(pred: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[float, list[float]]:
    """Pearson r within each fold, Fisher-z aggregated. Never pooled across folds."""
    rs = []
    for f in sorted(set(folds.tolist())):
        m = folds == f
        if m.sum() < 5 or pred[m].std() == 0 or y[m].std() == 0:
            continue
        rs.append(float(np.corrcoef(pred[m], y[m])[0, 1]))
    if not rs:
        return float("nan"), []
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999))))), \
        [round(v, 4) for v in rs]


def fold_slope(pred: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    """Mean within-fold slope of y on the prediction, in composite units per unit of prediction.

    NOT an independent instrument. Within a fold the slope is exactly `r * sd(y) / sd(pred)`, so it
    carries no information the correlation and the two spreads do not already carry. It is reported
    because it is the interpretable scale, and it is labelled rather than leaned on.
    """
    sl = []
    for f in sorted(set(folds.tolist())):
        m = folds == f
        if m.sum() >= 5 and pred[m].std() > 0:
            sl.append(float(np.polyfit(pred[m], y[m], 1)[0]))
    return float(np.mean(sl)) if sl else float("nan")


def partial_r_detail(x: np.ndarray, y: np.ndarray, z: np.ndarray, folds: np.ndarray,
                     extra: np.ndarray | None = None) -> dict:
    """Within-fold partial correlation of x with y holding z fixed, Fisher-z aggregated.

    Here x is the prediction, y the composite at an earlier visit and z the composite at death. The
    model was fitted on z, so this asks what it reads about the earlier time that is not already in
    the later one.

    THE MINIMUM FOLD SIZE IS THE DESIGN'S WIDTH PLUS FIVE, NOT A FIXED SIX. A partial correlation
    computed on one residual degree of freedom is plus or minus one by construction, so a fold with
    six donors against the five-column demographic design reports a number that is a property of
    the design and not a measurement. The deepest bin of the 253-donor arms did exactly that, at
    +0.9993 and -0.9940. The guard is written against `len(cols)` so it tightens automatically when
    a caller adds a covariate.

    THE INTERVAL IS RETURNED WITH THE ESTIMATE. A partial correlation controlling k variables has
    Fisher-z standard error `1/sqrt(n - k - 3)`, and this estimator is the MEAN of F such z values,
    so its standard error is `sqrt(sum_f 1/(n_f - k - 3)) / F` rather than the pooled-n form. The
    two are close here and the within-fold one is the one the estimator earns.
    """
    rs: list[float] = []
    ns: list[int] = []
    ncols = 2 if extra is None else 2 + extra.shape[1]
    for f in sorted(set(folds.tolist())):
        m = folds == f
        cols = [np.ones(m.sum()), z[m]]
        if extra is not None:
            cols += [extra[m, j] for j in range(extra.shape[1])]
        if m.sum() < len(cols) + 5:
            continue
        Z = np.column_stack(cols)
        rx = x[m] - Z @ np.linalg.lstsq(Z, x[m], rcond=None)[0]
        ry = y[m] - Z @ np.linalg.lstsq(Z, y[m], rcond=None)[0]
        if rx.std() > 0 and ry.std() > 0:
            rs.append(float(np.corrcoef(rx, ry)[0, 1]))
            ns.append(int(m.sum()))
    k = ncols - 1
    if not rs:
        return {"r": float("nan"), "se": float("nan"), "ci95": [float("nan"), float("nan")],
                "n_per_fold": [], "n_controlled": k, "residual_df": 0, "folds_used": 0}
    zbar = float(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999))))
    se = float(np.sqrt(sum(1.0 / max(n - k - 3, 1) for n in ns)) / len(ns))
    return {"r": float(np.tanh(zbar)), "se": se,
            "ci95": [float(np.tanh(zbar - 1.959964 * se)), float(np.tanh(zbar + 1.959964 * se))],
            "n_per_fold": ns, "n_controlled": k,
            "residual_df": int(sum(n - ncols for n in ns)), "folds_used": len(ns)}


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray, folds: np.ndarray,
              extra: np.ndarray | None = None) -> float:
    """`partial_r_detail`'s point estimate, for callers that want only the number."""
    return partial_r_detail(x, y, z, folds, extra)["r"]


def detectable(n: int) -> float:
    return float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(max(n, 4) - 3)))


def _z(r: float) -> float:
    return float(np.arctanh(np.clip(r, -0.999999, 0.999999)))


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of y on x, or nan when fewer than three points carry it."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def _ci(v: np.ndarray) -> dict:
    """Percentile interval of a bootstrap distribution, with how many draws carried it.

    The usability bar is a FRACTION of the draws as well as an absolute floor, so whether a bin is
    called estimable does not depend on how many draws were asked for.
    """
    ok = np.isfinite(v)
    if ok.sum() < max(100, 0.5 * v.size):
        return {"estimable": False, "n_draws_usable": int(ok.sum()), "n_draws": int(v.size),
                "why": "fewer than half the resamples, or fewer than 100, produced a finite value "
                       "at this depth, so the interval is not estimable here; the point estimate "
                       "stands with its n"}
    return {"estimable": True, "n_draws_usable": int(ok.sum()),
            "ci95": [round(float(np.percentile(v[ok], 2.5)), 4),
                     round(float(np.percentile(v[ok], 97.5)), 4)],
            "bootstrap_sd": round(float(np.std(v[ok])), 4)}


def paired_contrast(vis: pd.DataFrame, a: dict[str, float], b: dict[str, float],
                    fold: dict[str, int], donors, death_cog: pd.Series,
                    names: tuple[str, str], n_boot: int, seed: int) -> dict:
    """The GAP between two scores' curves on ONE donor set, with a paired bootstrap interval.

    WHY THIS EXISTS AND WHY THE ARM IS INCOMPLETE WITHOUT IT. Reporting that one curve clears its
    detectable r and the other does not is never a test that the two differ, and this project has
    been burned by that shape more than once. The quantity a contrast claim needs is the gap, with
    a null of the GAP.

    THE BOOTSTRAP IS PAIRED, AND THAT IS WHERE ITS POWER COMES FROM. The same donor carries both
    scores, so one resample of the donors serves both arms and both curves are recomputed on it.
    The gap's sampling distribution is then much tighter than the difference of two independently
    resampled curves, because the target's own sampling variation is shared and cancels. One
    resample also serves EVERY lag bin, so the trend across bins is coherent draw by draw rather
    than assembled from eight independent intervals.

    WHAT IS REPORTED. Per bin, the brain-minus-blood gap in the raw correlation and in the partial,
    each with a 95 percent interval. Across bins, each arm's own slope of Fisher z against median
    lag, which is what "the curve falls with lag" actually claims, and the difference of those two
    slopes, which is what "one curve falls and the other does not" actually claims. An interval
    covering zero is unresolved at this cohort size and is a measurement of that size, not a
    failure of the arm.

    THIN BINS ARE THE SAMPLE. No bin is dropped. A bin whose resamples cannot carry the estimator
    is reported with `estimable: false` and its donor count, beside the detectable r that says what
    depth of follow-up would have been needed.
    """
    dl = sorted(donors)
    n = len(dl)
    pos = {d: i for i, d in enumerate(dl)}
    rng = np.random.default_rng(seed)

    prepared = []
    for lo, hi in BINS:
        pick = bin_pick(vis, lo, hi)
        if pick.empty:
            continue
        ids_b = pick["ID"].tolist()
        lut = np.full(n, -1, dtype=int)
        for j, d in enumerate(ids_b):
            lut[pos[d]] = j
        prepared.append({
            "years_before_death": [lo, hi],
            "median_lag": round(float(pick["lag"].median()), 2),
            "n_donors": len(ids_b),
            "detectable_r_80pct": round(detectable(len(ids_b)), 4),
            "pa": np.array([a[i] for i in ids_b]),
            "pb": np.array([b[i] for i in ids_b]),
            "y": np.array([float(v) for v in pick["composite"]]),
            "yd": death_cog.loc[ids_b].to_numpy(float),
            "f": np.array([fold[i] for i in ids_b]),
            "lut": lut,
        })

    def stats_on(bn: dict, sel: np.ndarray) -> tuple[float, float, float, float]:
        pa, pb = bn["pa"][sel], bn["pb"][sel]
        y, yd, f = bn["y"][sel], bn["yd"][sel], bn["f"][sel]
        return (fold_scored(pa, y, f)[0], fold_scored(pb, y, f)[0],
                partial_r(pa, y, yd, f), partial_r(pb, y, yd, f))

    point = []
    for bn in prepared:
        sel = np.arange(bn["n_donors"])
        ra, rb, qa, qb = stats_on(bn, sel)
        point.append({"raw_a": ra, "raw_b": rb, "partial_a": qa, "partial_b": qb})

    # WHICH BINS RESOLVE, decided LEAVE-ONE-BIN-OUT so a bin cannot license itself. A bin resolves
    # when the correlation its donor count could detect at 80 percent power is smaller than the
    # largest partial either arm reaches in any OTHER bin. A bin that fails this is unresolved at
    # that depth of follow-up, which is a fact about follow-up and not an absence of signal.
    mags = [max(abs(v) for v in (p["partial_a"], p["partial_b"]) if np.isfinite(v))
            if any(np.isfinite(v) for v in (p["partial_a"], p["partial_b"])) else float("nan")
            for p in point]
    resolves = []
    for i, bn in enumerate(prepared):
        others = [mags[j] for j in range(len(mags)) if j != i and np.isfinite(mags[j])]
        ref = max(others) if others else float("nan")
        resolves.append(bool(np.isfinite(ref) and bn["detectable_r_80pct"] < ref))
    keep = np.array([i for i, ok in enumerate(resolves) if ok], dtype=int)
    lags = np.array([bn["median_lag"] for bn in prepared], float)

    B = len(prepared)
    gap_raw = np.full((n_boot, B), np.nan)
    gap_part = np.full((n_boot, B), np.nan)
    sl_raw_a = np.full(n_boot, np.nan); sl_raw_b = np.full(n_boot, np.nan)
    sl_part_a = np.full(n_boot, np.nan); sl_part_b = np.full(n_boot, np.nan)
    for t in range(n_boot):
        draw = rng.integers(0, n, n)
        za_r = np.full(B, np.nan); zb_r = np.full(B, np.nan)
        za_p = np.full(B, np.nan); zb_p = np.full(B, np.nan)
        for i, bn in enumerate(prepared):
            rows = bn["lut"][draw]
            sel = rows[rows >= 0]
            if sel.size < 10:
                continue
            ra, rb, qa, qb = stats_on(bn, sel)
            if np.isfinite(ra) and np.isfinite(rb):
                gap_raw[t, i] = ra - rb
                za_r[i], zb_r[i] = _z(ra), _z(rb)
            if np.isfinite(qa) and np.isfinite(qb):
                gap_part[t, i] = qa - qb
                za_p[i], zb_p[i] = _z(qa), _z(qb)
        if keep.size >= 3:
            sl_raw_a[t] = _ols_slope(lags[keep], za_r[keep])
            sl_raw_b[t] = _ols_slope(lags[keep], zb_r[keep])
            sl_part_a[t] = _ols_slope(lags[keep], za_p[keep])
            sl_part_b[t] = _ols_slope(lags[keep], zb_p[keep])

    bins_out = []
    for i, bn in enumerate(prepared):
        p = point[i]
        bins_out.append({
            "years_before_death": bn["years_before_death"],
            "median_lag": bn["median_lag"],
            "n_donors": bn["n_donors"],
            "detectable_r_80pct": bn["detectable_r_80pct"],
            "resolves_at_this_depth": resolves[i],
            f"raw_r_{names[0]}": round(p["raw_a"], 4),
            f"raw_r_{names[1]}": round(p["raw_b"], 4),
            "gap_raw_r": round(p["raw_a"] - p["raw_b"], 4),
            "gap_raw_r_bootstrap": _ci(gap_raw[:, i]),
            f"partial_{names[0]}": round(p["partial_a"], 4),
            f"partial_{names[1]}": round(p["partial_b"], 4),
            "gap_partial": round(p["partial_a"] - p["partial_b"], 4),
            "gap_partial_bootstrap": _ci(gap_part[:, i]),
        })

    def trend(sa: np.ndarray, sb: np.ndarray, pa: list[float], pb: list[float]) -> dict:
        za = np.array([_z(v) for v in pa]); zb = np.array([_z(v) for v in pb])
        return {
            f"slope_{names[0]}": round(_ols_slope(lags[keep], za[keep]), 5) if keep.size >= 3 else None,
            f"slope_{names[0]}_bootstrap": _ci(sa),
            f"slope_{names[1]}": round(_ols_slope(lags[keep], zb[keep]), 5) if keep.size >= 3 else None,
            f"slope_{names[1]}_bootstrap": _ci(sb),
            "difference_of_slopes": round(_ols_slope(lags[keep], za[keep])
                                          - _ols_slope(lags[keep], zb[keep]), 5)
                                    if keep.size >= 3 else None,
            "difference_of_slopes_bootstrap": _ci(sa - sb),
        }

    return {
        "what": f"the gap between the {names[0]} and {names[1]} curves on the SAME donors, with a "
                f"paired bootstrap over donors that recomputes BOTH curves on every resample",
        "why_paired": "the same donor carries both scores, so one resample serves both arms and the "
                      "target's own sampling variation cancels out of the difference. An unpaired "
                      "difference of two independently resampled curves is much wider and is not "
                      "the null this contrast needs",
        "why_a_gap_at_all": "comparing one curve's significance with another's is never a test that "
                            "the two differ",
        "n_donors": n,
        "n_boot": n_boot,
        "seed": seed,
        "bins_used_for_the_trend": [prepared[i]["years_before_death"] for i in keep],
        "how_a_bin_is_judged_to_resolve": "leave-one-bin-out: a bin resolves when the correlation "
                                          "its donor count could detect at 80 percent power is "
                                          "smaller than the largest partial either arm reaches in "
                                          "any OTHER bin. An unresolved bin is a statement about "
                                          "depth of follow-up in these donors, and it is reported "
                                          "with its detectable r rather than dropped",
        "bins": bins_out,
        "trend_in_the_raw_correlation": trend(sl_raw_a, sl_raw_b,
                                              [p["raw_a"] for p in point],
                                              [p["raw_b"] for p in point]),
        "trend_in_the_partial": trend(sl_part_a, sl_part_b,
                                      [p["partial_a"] for p in point],
                                      [p["partial_b"] for p in point]),
        "how_to_read_a_slope": "Fisher z of the statistic per YEAR of lag, fitted across the bins "
                               "that resolve. Negative means the curve weakens as the cognitive "
                               "measurement moves back from death",
    }


def _interval(d: dict) -> dict:
    """A partial's interval written beside it, with the standard error and the df it used.

    A number that lives only in a report has no source, so every partial this file prints carries
    its interval INTO the artifact rather than leaving a reader to re-derive it.
    """
    finite = np.isfinite(d["r"])
    return {"ci95": [round(d["ci95"][0], 4), round(d["ci95"][1], 4)] if finite else None,
            "fisher_z_se": round(d["se"], 4) if finite else None,
            "n_controlled": d["n_controlled"],
            "n_per_fold": d["n_per_fold"],
            "folds_used": d["folds_used"],
            "residual_df": d["residual_df"],
            "se_formula": "sqrt(sum_f 1/(n_f - k - 3)) / F, the standard error of a MEAN of F "
                          "within-fold Fisher z values, not the pooled-n form"}


def bin_pick(vis: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """The one visit each donor contributes to the bin: the one nearest the bin's centre.

    The visit is taken from INSIDE the bin, so no observation is stretched to a lag it does not
    have. This is one function rather than one copy per caller because the curve, the fixed-donor
    curve and the paired contrast must all select the same visits; two copies of this rule would
    let a contrast be computed over donors the curve never scored.
    """
    centre = (lo + hi) / 2.0
    sub = vis[(vis["lag"] >= lo) & (vis["lag"] < hi)].copy()
    if sub.empty:
        return sub
    sub["dev"] = (sub["lag"] - centre).abs()
    return sub.sort_values("dev").drop_duplicates("ID")


def assert_shared_folds(a: dict[str, int], b: dict[str, int], donors) -> None:
    """Refuse to score two arms whose out-of-fold partitions disagree for any shared donor.

    Scoring is within fold and aggregated by Fisher z. Two arms whose folds disagreed would be
    aggregating over different groupings, so the difference between their curves would carry the
    partition as well as the measurement. Both producers read `outputs/splits.json`, which is what
    makes this checkable rather than assumable.
    """
    clash = sorted(d for d in donors if a[d] != b[d])
    if clash:
        raise RuntimeError(
            f"{len(clash)} donor(s), first {clash[0]}, sit in fold {a[clash[0]]} for one score and "
            f"fold {b[clash[0]]} for the other. Within-fold scoring would then aggregate the two "
            f"arms over different groupings.")


def arm_report(meta: dict, pred: dict[str, float], fold: dict[str, int], donors: set[str],
               md: pd.DataFrame, death_cog: pd.Series, n_null: int, label: str = "") -> dict:
    """The whole curve for ONE donor-level score over ONE donor set.

    Every constant that could differ between arms is estimated inside here on `donors` alone: the
    pathology design behind the residual estimand, the demographic adjustment, the permutation
    null's generator. An arm restricted to a sub-cohort is therefore that sub-cohort's own
    measurement and never the full cohort's constants applied to a subset of donors. The generator
    is fresh at `SEED` for every arm, so an arm's numbers do not depend on how many arms ran first.
    """
    rng = np.random.default_rng(SEED)
    print(f"{label}donors with an out-of-fold score: {len(donors)}")

    # The death-time pathology design, used for the residual estimand. Fitted ONCE on the donors
    # scored here, exactly as the deployed residual is fitted on its own cohort.
    ids = sorted(donors)
    P, pnames = pathology_design(md.loc[ids])
    yc = death_cog.loc[ids].to_numpy(float)
    ols = LinearRegression().fit(P, yc)
    beta = {i: float(v) for i, v in zip(ids, ols.predict(P))}
    print(f"{label}death-time pathology design: {len(pnames)} columns, R2 {ols.score(P, yc):.4f} "
          f"of cognition at death")

    demo = md.loc[ids, ["educ", "age_death", "msex"]].apply(pd.to_numeric, errors="coerce")
    demo = demo.fillna(demo.mean())
    if not np.isfinite(demo.to_numpy(float)).all():
        raise RuntimeError("education, age at death or sex is non-numeric for some donor after "
                           "mean-filling; refusing to adjust on a column that is not there")

    vis = visits(donors)
    print(f"{label}visits with a date and a composite: {len(vis)} over {vis['ID'].nunique()} "
          f"donors, lags {vis['lag'].min():.2f} to {vis['lag'].max():.2f} y")

    report = {
        "question": meta["question"],
        "why_it_matters": meta["why_it_matters"],
        "companion": meta["companion"],
        "the_trap": THE_TRAP,
        "scoring": SCORING,
        "prediction_source": meta["prediction_source"],
        "n_donors_with_a_prediction": len(donors),
        "n_visits": int(len(vis)),
        "bins": [],
    }

    # Tertile edges are taken ONCE over every scored donor, so a stratum means the same burden in
    # every lag bin. Cutting inside each bin would let the same donor change stratum with lag.
    _all_beta = np.array([beta[i] for i in sorted(donors)], float)
    burden_edges = (float(np.quantile(_all_beta, 1 / 3)), float(np.quantile(_all_beta, 2 / 3)))

    per_bin_ids: list[set[str]] = []
    for lo, hi in BINS:
        pick = bin_pick(vis, lo, hi)
        if pick.empty:
            continue
        ids_b = pick["ID"].tolist()
        per_bin_ids.append(set(ids_b))
        p = np.array([pred[i] for i in ids_b])
        y = np.array([float(x) for x in pick["composite"]])
        f = np.array([fold[i] for i in ids_b])
        y_death = death_cog.loc[ids_b].to_numpy(float)
        y_resid = y - np.array([beta[i] for i in ids_b])

        r_at, per_fold = fold_scored(p, y, f)
        r_death, _ = fold_scored(p, y_death, f)
        r_res, _ = fold_scored(p, y_resid, f)
        burden_b = np.array([beta[i] for i in ids_b])
        r_res_by_burden = burden_stratified_residual(p, y_resid, f, burden_b, burden_edges)
        r_auto, _ = fold_scored(y_death, y, f)
        dpart = partial_r_detail(p, y, y_death, f)
        dpart_dem = partial_r_detail(p, y, y_death, f, extra=demo.loc[ids_b].to_numpy(float))
        r_partial, r_partial_dem = dpart["r"], dpart_dem["r"]
        # ONE PERMUTED VECTOR SERVES BOTH STATISTICS. The raw correlation's null was here already;
        # the PARTIAL needs its own, because the sd of a permuted raw r is not the sd of a permuted
        # partial and reading one against the other would be the wrong reference. Drawing both from
        # the same permutation keeps the raw null's stored values unchanged and costs one extra
        # partial per draw.
        nulls = np.empty(n_null)
        nulls_partial = np.empty(n_null)
        for j in range(n_null):
            q = rng.permutation(p)
            nulls[j] = fold_scored(q, y, f)[0]
            nulls_partial[j] = partial_r(q, y, y_death, f)
        null_pm, null_ps = float(np.nanmean(nulls_partial)), float(np.nanstd(nulls_partial))

        row = {
            "years_before_death": [lo, hi],
            "n_donors": len(ids_b),
            "median_lag": round(float(pick["lag"].median()), 2),
            "composite_sd": round(float(y.std()), 4),
            "prediction_sd": round(float(p.std()), 4),
            "r_prediction_vs_composite_at_this_lag": round(r_at, 4),
            "per_fold": per_fold,
            "slope_of_composite_on_prediction": round(fold_slope(p, y, f), 4),
            "r_prediction_vs_residual_at_this_lag": round(r_res, 4),
            "r_vs_residual_by_death_time_burden": r_res_by_burden,
            "composition_control_r_vs_death_composite_same_donors": round(r_death, 4),
            "cognition_autocorrelation_death_vs_this_lag": round(r_auto, 4),
            "r_a_pure_pass_through_would_give": round(r_death * r_auto, 4),
            "partial_r_holding_the_death_composite_fixed": round(r_partial, 4),
            "partial_r_interval": _interval(dpart),
            "same_also_holding_education_age_and_sex_fixed": round(r_partial_dem, 4),
            "same_also_holding_education_age_and_sex_interval": _interval(dpart_dem),
            "detectable_r_80pct": round(detectable(len(ids_b)), 4),
            "no_information_null": {"n_draws": n_null,
                                    "mean": round(float(np.nanmean(nulls)), 4),
                                    "sd": round(float(np.nanstd(nulls)), 4)},
            "no_information_null_of_the_partial": {
                "n_draws": n_null, "mean": round(null_pm, 4), "sd": round(null_ps, 4),
                "what": "the same permuted score put through the partial rather than the raw "
                        "correlation, because a permuted raw r and a permuted partial do not "
                        "share a spread",
                "z_of_the_partial_over_this_null": (
                    None if not (np.isfinite(r_partial) and null_ps > 0)
                    else round((r_partial - null_pm) / null_ps, 2)),
            },
        }
        report["bins"].append(row)
        print(f"  {lo:>4.1f} to {hi:>4.1f} y  n {row['n_donors']:3d}  median {row['median_lag']:5.2f}"
              f"  r {row['r_prediction_vs_composite_at_this_lag']:+.4f}"
              f"  slope {row['slope_of_composite_on_prediction']:+.4f}"
              f"  sd(cog) {row['composite_sd']:.3f}"
              f"  autocorr {row['cognition_autocorrelation_death_vs_this_lag']:+.4f}"
              f"  pass-through {row['r_a_pure_pass_through_would_give']:+.4f}"
              f"  partial {row['partial_r_holding_the_death_composite_fixed']:+.4f}"
              f"  +demo {row['same_also_holding_education_age_and_sex_fixed']:+.4f}"
              f"  detects {row['detectable_r_80pct']:.4f}"
              f"  partial CI {row['partial_r_interval']['ci95']}"
              f"  z vs its null {row['no_information_null_of_the_partial']['z_of_the_partial_over_this_null']}")

    # The same curve on the donors present in every bin, which removes composition at the cost of
    # donors. The intersection over ALL bins is set by the DEEPEST one, so it is reported as a cost
    # curve: the deepest bin is dropped one at a time and each surviving set carries the correlation
    # it could resolve. A single intersection cannot say whether it bounds the partials it is aimed
    # at, and this control exists to bound them.
    report["fixed_donor_curve"] = {
        "what": ("the curve on donors present in every bin, at each depth of follow-up. The "
                 "intersection is set by the deepest bin included, so the whole cost curve is "
                 "reported and the reader picks the depth"),
        "how_to_read": ("this control bounds composition only where its detectable correlation is "
                        "smaller than the partial in question; where it is larger, composition is "
                        "an open alternative and not an excluded one"),
        "by_depth": [], "n_donors": None, "bins": []}
    for cut in range(len(per_bin_ids), 1, -1):
        inter = set.intersection(*per_bin_ids[:cut])
        report["fixed_donor_curve"]["by_depth"].append(
            {"deepest_bin_included": list(BINS[cut - 1]), "n_bins": cut, "n_donors": len(inter),
             "detectable_r_80pct": round(float(detectable(len(inter))), 4)})
    for row in report["fixed_donor_curve"]["by_depth"]:
        lo, hi = row["deepest_bin_included"]
        print(f"    through {lo:>4.1f} to {hi:>4.1f} y ({row['n_bins']} bins)  "
              f"n {row['n_donors']:3d}  detects {row['detectable_r_80pct']:.4f}")

    fixed = set.intersection(*per_bin_ids) if per_bin_ids else set()
    report["fixed_donor_curve"]["n_donors"] = len(fixed)
    print(f"\n  donors present in every bin: {len(fixed)}")
    for lo, hi in BINS:
        pick = bin_pick(vis[vis["ID"].isin(fixed)], lo, hi)
        if pick.empty:
            continue
        ids_b = pick["ID"].tolist()
        p = np.array([pred[i] for i in ids_b])
        y = np.array([float(x) for x in pick["composite"]])
        f = np.array([fold[i] for i in ids_b])
        r_at, _ = fold_scored(p, y, f)
        row = {"years_before_death": [lo, hi], "n_donors": len(ids_b),
               "median_lag": round(float(pick["lag"].median()), 2),
               "composite_sd": round(float(y.std()), 4),
               "r": round(r_at, 4),
               "slope": round(fold_slope(p, y, f), 4),
               "detectable_r_80pct": round(detectable(len(ids_b)), 4)}
        report["fixed_donor_curve"]["bins"].append(row)
        print(f"    {lo:>4.1f} to {hi:>4.1f} y  n {row['n_donors']:3d}  r {row['r']:+.4f}  "
              f"slope {row['slope']:+.4f}  sd(cog) {row['composite_sd']:.3f}  "
              f"detects {row['detectable_r_80pct']:.4f}")

    # WHAT THE PARTIAL MEANS, TESTED. At a fixed death composite, a higher prediction going with a
    # higher EARLIER composite says the model reads where the donor started, not only where they
    # ended, which is what a cognitive-reserve reading would predict and what a terminal-state
    # reading cannot produce. Two direct measurements of that, on the donors who can carry them.
    per = vis.sort_values("lag").groupby("ID")
    earliest = per["composite"].last()
    n_visits = per.size()
    slope = {}
    for did, g in vis.groupby("ID"):
        if len(g) >= 3 and g["lag"].std() > 0:
            slope[did] = float(np.polyfit(g["lag"], g["composite"], 1)[0])
    sl_ids = [i for i in ids if i in slope]
    fa = np.array([fold[i] for i in sl_ids])
    ps = np.array([pred[i] for i in sl_ids])
    ys = np.array([slope[i] for i in sl_ids])
    yds = death_cog.loc[sl_ids].to_numpy(float)
    r_slope, _ = fold_scored(ps, ys, fa)
    # The slope arm needs the same pass-through control the lag bins have. A donor who ends high
    # probably declined less, so a prediction correlating with the death composite correlates with
    # the slope for free. This asks what is left after that.
    d_slope_partial = partial_r_detail(ps, ys, yds, fa)
    d_slope_demo = partial_r_detail(ps, ys, yds, fa, extra=demo.loc[sl_ids].to_numpy(float))
    r_slope_partial, r_slope_demo = d_slope_partial["r"], d_slope_demo["r"]
    r_slope_autocorr, _ = fold_scored(yds, ys, fa)
    e_ids = [i for i in ids if i in earliest.index]
    fe = np.array([fold[i] for i in e_ids])
    pe = np.array([pred[i] for i in e_ids])
    ye = earliest.loc[e_ids].to_numpy(float)
    yd = death_cog.loc[e_ids].to_numpy(float)
    r_earliest, _ = fold_scored(pe, ye, fe)
    d_earliest = partial_r_detail(pe, ye, yd, fe)
    report["what_the_partial_means"] = {
        "prediction_vs_the_donors_earliest_composite": {
            "n": len(e_ids), "r": round(r_earliest, 4),
            "partial_holding_the_death_composite": round(d_earliest["r"], 4),
            "partial_interval": _interval(d_earliest),
            "detectable_r_80pct": round(detectable(len(e_ids)), 4),
            "median_lag_of_that_visit": round(float(vis.groupby("ID")["lag"].max()
                                                    .loc[e_ids].median()), 2)},
        "prediction_vs_the_donors_own_decline_slope": {
            "n": len(sl_ids), "r": round(r_slope, 4),
            "death_composite_vs_slope": round(r_slope_autocorr, 4),
            "partial_holding_the_death_composite": round(r_slope_partial, 4),
            "partial_interval": _interval(d_slope_partial),
            "same_also_holding_education_age_and_sex": round(r_slope_demo, 4),
            "same_also_holding_education_age_and_sex_interval": _interval(d_slope_demo),
            "detectable_r_80pct": round(detectable(len(sl_ids)), 4),
            "sign_note": "lag counts BACKWARD from death, so a POSITIVE slope of composite on lag "
                         "is a donor who was better earlier, that is, who declined",
            "requires": "at least 3 visits with a lag and a composite"},
        "how_to_read_it": "a prediction that reads the earliest composite beyond the death "
                          "composite is reading where the donor started. A terminal-state readout "
                          "cannot do that; a durable-property readout is exactly what does.",
    }
    w = report["what_the_partial_means"]
    print(f"\n  prediction vs earliest composite (median lag "
          f"{w['prediction_vs_the_donors_earliest_composite']['median_lag_of_that_visit']} y): "
          f"n {w['prediction_vs_the_donors_earliest_composite']['n']}, "
          f"r {w['prediction_vs_the_donors_earliest_composite']['r']:+.4f}, partial "
          f"{w['prediction_vs_the_donors_earliest_composite']['partial_holding_the_death_composite']:+.4f}, "
          f"detects {w['prediction_vs_the_donors_earliest_composite']['detectable_r_80pct']:.4f}")
    print(f"  prediction vs the donor's own decline slope: "
          f"n {w['prediction_vs_the_donors_own_decline_slope']['n']}, "
          f"r {w['prediction_vs_the_donors_own_decline_slope']['r']:+.4f}, "
          f"death-composite-vs-slope {w['prediction_vs_the_donors_own_decline_slope']['death_composite_vs_slope']:+.4f}, "
          f"partial {w['prediction_vs_the_donors_own_decline_slope']['partial_holding_the_death_composite']:+.4f}, "
          f"+demo {w['prediction_vs_the_donors_own_decline_slope']['same_also_holding_education_age_and_sex']:+.4f}, "
          f"detects {w['prediction_vs_the_donors_own_decline_slope']['detectable_r_80pct']:.4f}")

    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", choices=("brain", "blood", "blood_stacked"), default="brain",
                    help="which donor-level score to put on the clock: the deployed model's "
                         "out-of-fold prediction, the out-of-fold serum metabolome score over the "
                         "253 donors carrying that one platform, or the stacked five-platform "
                         "score over the 346 carrying at least one blood assay")
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--n-boot", type=int, default=N_BOOT,
                    help="paired bootstrap draws behind the brain-minus-blood gap and its trend")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the artifact here instead of this score's default path")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    death_cog = pd.to_numeric(md["cogn_global"], errors="coerce")

    if args.score == "brain":
        pred, fold = oof_predictions()
        report = arm_report(BRAIN_META, pred, fold, set(pred), md, death_cog, args.n_null)
        out = args.out or OUT
    else:
        src = BLOOD_STACKED if args.score == "blood_stacked" else BLOOD
        blood, bfold = blood_scores(src)
        meta_blood = BLOOD_STACKED_META if args.score == "blood_stacked" else BLOOD_META
        pred, fold = oof_predictions()
        shared = sorted(set(blood) & set(pred))
        assert_shared_folds(bfold, fold, shared)
        uncovered = sorted(set(blood) - set(pred))
        print(f"serum score {len(blood)} donors, model prediction {len(pred)}, both {len(shared)}"
              + (f", {len(uncovered)} with a serum score and no model prediction" if uncovered
                 else ""))
        # THE PAIRED ARMS ARE BOTH BUILT ON `shared`, not one on the serum donors and one on the
        # intersection. Every serum donor carries a model prediction today, so the two are the same
        # set, and building both from one variable is what keeps them the same set if that ever
        # stops being true. A serum donor outside the model cohort would then appear in its own
        # extra arm rather than silently widening one side of the comparison.
        arms = {
            "blood": arm_report(meta_blood, blood, bfold, set(shared), md, death_cog,
                                args.n_null, label="[blood] "),
            "brain_on_the_blood_donors": arm_report(BRAIN_RESTRICTED_META, pred, fold,
                                                    set(shared), md, death_cog, args.n_null,
                                                    label="[brain|blood donors] "),
            "brain_all_donors": arm_report(BRAIN_META, pred, fold, set(pred), md, death_cog,
                                           args.n_null, label="[brain] "),
        }
        if uncovered:
            arms["blood_all_its_own_donors"] = arm_report(
                BLOOD_ALL_META, blood, bfold, set(blood), md, death_cog, args.n_null,
                label="[blood|every serum donor] ")
        # THE GUARD BINDS THE DICT THAT SHIPS, and until 2026-09-09 it did not. `arms` was built
        # here correctly and then a SECOND, differently-argued copy was built inline in `report`,
        # so the guard checked an object nobody read while the artifact carried the other one. The
        # shipped copy passed `set(blood)` where this one passes `set(shared)`, which is the exact
        # asymmetry the comment above says building both from one variable prevents, and
        # `BLOOD_META` where this one passes `meta_blood`, so the stacked arm's artifact described
        # itself as the 253-donor metabolome score. There is now one dict and `report` uses it.
        if (arms["blood"]["n_donors_with_a_prediction"]
                != arms["brain_on_the_blood_donors"]["n_donors_with_a_prediction"]):
            raise RuntimeError("the two paired arms ended on different donor counts; the "
                               "blood-versus-brain reading would then be two cohorts again")

        # THE CONTRAST. Reporting that one curve clears its detectable r and the other does not is
        # not a test that they differ, so the gap gets its own paired null.
        vis_shared = visits(set(shared))
        contrast = paired_contrast(vis_shared, pred, blood, fold, set(shared), death_cog,
                                   ("brain", "blood"), args.n_boot, BOOT_SEED)
        # A CONTRAST OF AN ARM WITH ITSELF MUST BE EXACTLY ZERO WITH A ZERO-WIDTH INTERVAL. That is
        # what says the pairing is real: two independently resampled copies of one arm would give a
        # non-zero gap and a wide interval, which is the defect this control exists to catch.
        selfc = paired_contrast(vis_shared, pred, pred, fold, set(shared), death_cog,
                                ("brain", "brain_again"), 200, BOOT_SEED)
        worst = max(abs(b["gap_partial"]) for b in selfc["bins"])
        widest = max((abs(b["gap_partial_bootstrap"].get("bootstrap_sd", 0.0))
                      for b in selfc["bins"] if b["gap_partial_bootstrap"]["estimable"]),
                     default=0.0)
        if worst > 0 or widest > 0:
            raise RuntimeError(f"an arm contrasted with itself gave a gap of {worst:g} and a "
                               f"bootstrap spread of {widest:g}; the resample is not shared "
                               f"between the two sides and no gap interval here is paired")
        contrast["pairing_control"] = {
            "what": "the same machinery run with one arm against a copy of itself",
            "largest_gap": worst, "largest_bootstrap_sd": widest,
            "why": "an unpaired implementation resamples the two sides separately and cannot "
                   "return exactly zero here",
        }
        for b in contrast["bins"]:
            g = b["gap_partial_bootstrap"]
            print(f"  gap at {b['median_lag']:5.2f} y  n {b['n_donors']:3d}  "
                  f"brain {b['partial_brain']:+.4f} - blood {b['partial_blood']:+.4f} = "
                  f"{b['gap_partial']:+.4f}  "
                  + (f"CI {g['ci95']}" if g["estimable"] else f"interval not estimable ({g['n_draws_usable']} draws)")
                  + f"  {'resolves' if b['resolves_at_this_depth'] else 'UNRESOLVED at this depth'}"
                  f" (detects {b['detectable_r_80pct']:.4f})")
        for k in ("trend_in_the_raw_correlation", "trend_in_the_partial"):
            t = contrast[k]
            print(f"  {k}: brain {t['slope_brain']}, blood {t['slope_blood']}, "
                  f"difference {t['difference_of_slopes']} "
                  f"CI {t['difference_of_slopes_bootstrap'].get('ci95')}")
        report = {
            "blood_score": args.score,
            "question": "Whether the out-of-fold blood score reads the donor's cognition at visits "
                        "years before death, read beside the brain model put through the same "
                        "instrument on the same folds and on the same donors.",
            "why_three_curves": "the serum score exists for the donors carrying a metabolome and "
                                "the model's prediction for every modelling donor. Two curves on "
                                "two donor sets are two cohorts rather than two measurements, so "
                                "the brain arm is reported both restricted to exactly the serum "
                                "donors, which is the comparison, and over all of its own donors, "
                                "which says what the restriction costs.",
            "the_alternative_this_tests": "the manuscript calls the serum assay state-like because "
                                          "its association with a death-anchored residual weakens "
                                          "as the draw moves back. Cognition itself decorrelates "
                                          "over the same interval, so the partial holding the "
                                          "death composite fixed asks what is left of that decay "
                                          "once the outcome's own autocorrelation is held.",
            "folds": "both scores are out of fold on the model's own outputs/splits.json "
                     "partition, checked donor by donor rather than assumed",
            "n_donors": {"serum_score": len(blood), "model_prediction": len(pred),
                         "both": len(shared),
                         "serum_score_without_a_model_prediction": len(uncovered)},
            "contrast": contrast,
            "arms": arms,
        }
        out = args.out or (OUT_BLOOD_STACKED if args.score == "blood_stacked" else OUT_BLOOD)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {out}")


if __name__ == "__main__":
    main()
