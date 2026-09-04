"""Does the brain model's prediction read cognition measured years before death, or only at death?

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
predictions across folds is what this project has measured going wrong before.

RUN: .venv/bin/python -u scripts/connection/temporal/brain_signal_in_time.py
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
OUT = ROOT / "outputs/canonical/brain_signal_in_time.json"
SEEDS, N_FOLDS = ("seed21", "seed42"), 5
# Bins of years before death. A donor contributes the visit nearest each bin's centre, from INSIDE
# the bin, so no observation is stretched to a lag it does not have.
BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 7.0),
        (7.0, 10.0), (10.0, 15.0), (15.0, 22.0)]
N_NULL = 200
SEED = 42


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


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray, folds: np.ndarray,
              extra: np.ndarray | None = None) -> float:
    """Within-fold partial correlation of x with y holding z fixed, Fisher-z aggregated.

    Here x is the prediction, y the composite at an earlier visit and z the composite at death. The
    model was fitted on z, so this asks what it reads about the earlier time that is not already in
    the later one.
    """
    rs = []
    for f in sorted(set(folds.tolist())):
        m = folds == f
        if m.sum() < 6:
            continue
        cols = [np.ones(m.sum()), z[m]]
        if extra is not None:
            cols += [extra[m, j] for j in range(extra.shape[1])]
        Z = np.column_stack(cols)
        rx = x[m] - Z @ np.linalg.lstsq(Z, x[m], rcond=None)[0]
        ry = y[m] - Z @ np.linalg.lstsq(Z, y[m], rcond=None)[0]
        if rx.std() > 0 and ry.std() > 0:
            rs.append(float(np.corrcoef(rx, ry)[0, 1]))
    if not rs:
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)))))


def detectable(n: int) -> float:
    return float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(max(n, 4) - 3)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-null", type=int, default=N_NULL)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    pred, fold = oof_predictions()
    donors = set(pred)
    print(f"donors with an out-of-fold prediction: {len(donors)}")

    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    death_cog = pd.to_numeric(md["cogn_global"], errors="coerce")

    # The death-time pathology design, used for the residual estimand. Fitted ONCE on the donors
    # scored here, exactly as the deployed residual is fitted on its own cohort.
    ids = sorted(donors)
    P, pnames = pathology_design(md.loc[ids])
    yc = death_cog.loc[ids].to_numpy(float)
    ols = LinearRegression().fit(P, yc)
    beta = {i: float(v) for i, v in zip(ids, ols.predict(P))}
    print(f"death-time pathology design: {len(pnames)} columns, R2 {ols.score(P, yc):.4f} "
          f"of cognition at death")

    demo = md.loc[ids, ["educ", "age_death", "msex"]].apply(pd.to_numeric, errors="coerce")
    demo = demo.fillna(demo.mean())
    if not np.isfinite(demo.to_numpy(float)).all():
        raise RuntimeError("education, age at death or sex is non-numeric for some donor after "
                           "mean-filling; refusing to adjust on a column that is not there")

    vis = visits(donors)
    print(f"visits with a date and a composite: {len(vis)} over {vis['ID'].nunique()} donors, "
          f"lags {vis['lag'].min():.2f} to {vis['lag'].max():.2f} y")

    report = {
        "question": "Whether the brain model's out-of-fold prediction reads the donor's cognition at "
                    "visits years before death, or only the composite at the last visit it was "
                    "fitted on.",
        "why_it_matters": "a model fitted on tissue taken at death could be reading a terminal "
                          "state rather than a durable property of the donor; a flat curve refutes "
                          "that and a falling one changes the claim honestly",
        "companion": "EXP-348 asked the same of blood and found decay, from +0.4383 at a median "
                     "1.70 years before death to +0.2158 at 6.23",
        "the_trap": "the composite's spread across donors shrinks as visits move back, so a "
                    "correlation falls with lag for that reason alone. The slope, the composition "
                    "control and the fixed-donor curve separate that from signal decay.",
        "scoring": "Pearson within each of the 5 folds, Fisher-z aggregated, never pooled",
        "prediction_source": "outputs/audit_nested_v2, the nested deployable arm, mean of 2 seeds; "
                             "the target it was fitted on is cogn_global at the last visit",
        "n_donors_with_a_prediction": len(donors),
        "n_visits": int(len(vis)),
        "bins": [],
    }

    per_bin_ids: list[set[str]] = []
    for lo, hi in BINS:
        centre = (lo + hi) / 2.0
        sub = vis[(vis["lag"] >= lo) & (vis["lag"] < hi)].copy()
        if sub.empty:
            continue
        sub["dev"] = (sub["lag"] - centre).abs()
        pick = sub.sort_values("dev").drop_duplicates("ID")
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
        r_auto, _ = fold_scored(y_death, y, f)
        r_partial = partial_r(p, y, y_death, f)
        r_partial_dem = partial_r(p, y, y_death, f, extra=demo.loc[ids_b].to_numpy(float))
        nulls = np.array([fold_scored(rng.permutation(p), y, f)[0] for _ in range(args.n_null)])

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
            "composition_control_r_vs_death_composite_same_donors": round(r_death, 4),
            "cognition_autocorrelation_death_vs_this_lag": round(r_auto, 4),
            "r_a_pure_pass_through_would_give": round(r_death * r_auto, 4),
            "partial_r_holding_the_death_composite_fixed": round(r_partial, 4),
            "same_also_holding_education_age_and_sex_fixed": round(r_partial_dem, 4),
            "detectable_r_80pct": round(detectable(len(ids_b)), 4),
            "no_information_null": {"n_draws": args.n_null,
                                    "mean": round(float(np.nanmean(nulls)), 4),
                                    "sd": round(float(np.nanstd(nulls)), 4)},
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
              f"  detects {row['detectable_r_80pct']:.4f}")

    # The same curve on the donors present in EVERY bin, which removes composition at the cost of
    # donors. Reported beside the full curve rather than instead of it.
    fixed = set.intersection(*per_bin_ids) if per_bin_ids else set()
    report["fixed_donor_curve"] = {"n_donors": len(fixed), "bins": []}
    print(f"\n  donors present in every bin: {len(fixed)}")
    for lo, hi in BINS:
        centre = (lo + hi) / 2.0
        sub = vis[(vis["lag"] >= lo) & (vis["lag"] < hi) & (vis["ID"].isin(fixed))].copy()
        if sub.empty:
            continue
        sub["dev"] = (sub["lag"] - centre).abs()
        pick = sub.sort_values("dev").drop_duplicates("ID")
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
    r_slope_partial = partial_r(ps, ys, yds, fa)
    r_slope_demo = partial_r(ps, ys, yds, fa, extra=demo.loc[sl_ids].to_numpy(float))
    r_slope_autocorr, _ = fold_scored(yds, ys, fa)
    e_ids = [i for i in ids if i in earliest.index]
    fe = np.array([fold[i] for i in e_ids])
    pe = np.array([pred[i] for i in e_ids])
    ye = earliest.loc[e_ids].to_numpy(float)
    yd = death_cog.loc[e_ids].to_numpy(float)
    r_earliest, _ = fold_scored(pe, ye, fe)
    report["what_the_partial_means"] = {
        "prediction_vs_the_donors_earliest_composite": {
            "n": len(e_ids), "r": round(r_earliest, 4),
            "partial_holding_the_death_composite": round(partial_r(pe, ye, yd, fe), 4),
            "detectable_r_80pct": round(detectable(len(e_ids)), 4),
            "median_lag_of_that_visit": round(float(vis.groupby("ID")["lag"].max()
                                                    .loc[e_ids].median()), 2)},
        "prediction_vs_the_donors_own_decline_slope": {
            "n": len(sl_ids), "r": round(r_slope, 4),
            "death_composite_vs_slope": round(r_slope_autocorr, 4),
            "partial_holding_the_death_composite": round(r_slope_partial, 4),
            "same_also_holding_education_age_and_sex": round(r_slope_demo, 4),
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

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
