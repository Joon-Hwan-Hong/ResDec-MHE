"""The cohort-constant rate reference, fitted OUT OF FOLD, beside the in-sample value on record.

WHAT THIS CORRECTS. `+0.0913` is quoted in EXP-387 and EXP-390 as "the best cohort-constant rate,
no information about any donor", and the arm's donor-specific part at +0.0635 is read as sitting
below it. That number is a hardcoded literal in three files with no producer, and the design
document that introduced it says what it is: "the BEST COHORT-CONSTANT rate", measured "on the
cohort". Best means fitted to minimise error on the very data it is then scored on, and on the
cohort means all 516 donors at once.

WHY THAT IS NOT A BAR THE ARM CAN BE READ AGAINST. The arm's +0.0635 is a fold-mean of per-fold
values on roughly 103 HELD-OUT donors each, scored under that fold's own refit target.
`trajectory_floor_gap.py`'s own docstring requires exactly that discipline and says why: the target
is refit per fold, so a donor's target carries a fold-specific level and a fold-specific rate, and
this project has already had a constant-per-fold predictor score a pooled -0.2403 and invert an
arm's sign. Comparing an in-sample constant on 516 against an out-of-fold fold-mean is the same
class of error one step removed: **an in-sample best constant is an upper bound on what a constant
achieves out of sample, so the bar is too high, in the direction that makes the arm look worse.**

WHAT THIS COMPUTES. For each fold, the best constant rate is fitted on that fold's TRAINING donors
under that fold's own target, then scored on that fold's HELD-OUT donors, and the readings are
fold-averaged. That is the same construction the arm is scored under, so the two are comparable.

THE METRIC IS NOT REIMPLEMENTED. Scoring goes through `trajectory_floor_gap._score`, which calls
`src.training.trajectory_loss.within_donor_r2`. Only the FITTING of the constant is new, and it is
the closed-form least-squares slope of the demeaned target on the demeaned lag, which is what "the
best constant rate" means under a squared-error metric.

THE VALIDITY GATE. Fitting on all 516 and scoring on the same 516 must reproduce the published
+0.0913 and its +0.03695 units per forward year. If it does not, this implementation is measuring
something other than the quantity on record and no comparison follows.

RUN: .venv/bin/python -u scripts/audit/trajectory_cohort_constant_reference.py \
       --arm outputs/canonical/trajectory_copath_all/p5_seed42 \
       --visit-cache <the visit cache> --out-json outputs/canonical/trajectory_cohort_constant_reference.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/audit"))

from trajectory_floor_gap import _fold_of, _load_arm, _score  # noqa: E402

PUBLISHED_IN_SAMPLE_R2 = 0.0913
PUBLISHED_IN_SAMPLE_RATE = 0.03695


def _visits_from_one_fold(cache: Path, fold: int, ids: list[str]) -> dict:
    """Every named donor's visit record as FOLD `fold` defines it.

    `trajectory_floor_gap._visits` deliberately takes each donor from the fold that held them out,
    which is right for scoring an arm. Fitting a constant on a fold's TRAINING donors needs the
    opposite: those donors under THAT fold's target, which every fold's cache carries because each
    holds all 516.
    """
    z = np.load(cache / f"trajectory_target_fold{fold}.npz", allow_pickle=True)
    if bool(z["lags_permuted_within_donor"]):
        raise ValueError(f"fold {fold} of {cache} is a lag-PERMUTED cache; the reference is fitted "
                         "and scored on the REAL visit record")
    index = {str(s): i for i, s in enumerate(z["subject_ids"])}
    off = z["visit_offsets"]
    out = {}
    for sid in ids:
        i = index.get(sid)
        if i is None:
            raise KeyError(f"{sid} is absent from fold {fold}'s cache, which should carry all 516")
        lo, hi = int(off[i]), int(off[i + 1])
        out[sid] = (z["visit_lag"][lo:hi], z["visit_target"][lo:hi])
    return out


def best_constant_rate(ids: list[str], visits: dict) -> float:
    """The constant rate minimising squared error under the within-donor metric.

    The metric demeans within donor, so a constant LEVEL contributes nothing and the only free
    parameter is the slope on lag. Its least-squares value is the pooled covariance of the demeaned
    target with the demeaned lag over the demeaned lag's own sum of squares.

    THE SIGN IS NOT COSMETIC. `within_donor_r2` states that its demeaned prediction is
    `-rate_i * (t - tbar_i)`, so `rate` is per FORWARD year while `visit_lag` counts years BEFORE
    death. The least-squares slope on lag is therefore the NEGATIVE of the rate the metric wants,
    and passing the unnegated value scores -0.2740 where the published in-sample figure is +0.0913.
    The validity gate caught exactly that, which is what it is for.
    """
    num = den = 0.0
    for sid in ids:
        lag, tgt = np.asarray(visits[sid][0], float), np.asarray(visits[sid][1], float)
        if lag.size < 2:
            continue
        dl, dt = lag - lag.mean(), tgt - tgt.mean()
        num += float((dl * dt).sum())
        den += float((dl * dl).sum())
    if den <= 0:
        return 0.0
    return -num / den                      # lag runs backward; the metric's rate is per forward year


def score_constant(ids: list[str], c: float, visits: dict, fold_of: dict) -> float:
    """Score a constant-rate predictor with the arm's own metric, unchanged."""
    arm = {s: (0.0, c, fold_of[s]) for s in ids}
    return float(_score(ids, arm, visits))


def oracle_rates(ids: list[str], visits: dict, rng: np.random.Generator | None = None) -> dict:
    """Each donor's OWN least-squares rate, fitted on that donor's own outcome.

    The ceiling the trajectory design is read against: a per-donor straight line that has seen the
    donor it predicts. Passing `rng` permutes each donor's own lags before fitting, which is the
    design's companion floor and lands below zero because a line fitted to a scrambled design
    overfits in the wrong direction. The sign convention is `best_constant_rate`'s.
    """
    out = {}
    for sid in ids:
        lag, tgt = np.asarray(visits[sid][0], float), np.asarray(visits[sid][1], float)
        if lag.size < 2:
            out[sid] = 0.0
            continue
        if rng is not None:
            lag = rng.permutation(lag)
        dl, dt = lag - lag.mean(), tgt - tgt.mean()
        den = float((dl * dl).sum())
        out[sid] = 0.0 if den <= 0 else -float((dl * dt).sum()) / den
    return out


def score_per_donor(ids: list[str], rates: dict, visits: dict, fold_of: dict) -> float:
    """Score a predictor carrying one rate PER DONOR with the arm's own metric, unchanged."""
    arm = {s: (0.0, rates[s], fold_of[s]) for s in ids}
    return float(_score(ids, arm, visits))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--visit-cache", type=Path, required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permuted-lag draws behind the oracle floor")
    ap.add_argument("--npz-name", default="val_predictions_final.npz")
    ap.add_argument("--out-json", type=Path,
                    default=ROOT / "outputs/canonical/trajectory_cohort_constant_reference.json")
    args = ap.parse_args()

    arm = _load_arm(args.arm, args.n_folds, args.npz_name)
    fold_of = _fold_of(arm)
    ids_all = sorted(fold_of)
    print(f"{len(ids_all)} donors carry a prediction, across {args.n_folds} folds\n")

    # ---- the validity gate: reproduce the published in-sample value --------------------------- #
    v0 = _visits_from_one_fold(args.visit_cache, 0, ids_all)
    c_in = best_constant_rate(ids_all, v0)
    r2_in = score_constant(ids_all, c_in, v0, fold_of)
    print("VALIDITY GATE, fitted on all donors and scored on the same donors, fold 0's cache")
    print(f"  best constant rate  {c_in:+.5f} units per forward year   (on record: "
          f"{PUBLISHED_IN_SAMPLE_RATE:+.5f})")
    print(f"  within-donor R2     {r2_in:+.4f}                          (on record: "
          f"{PUBLISHED_IN_SAMPLE_R2:+.4f})")
    ok = abs(r2_in - PUBLISHED_IN_SAMPLE_R2) <= 0.0051
    print(f"  {'REPRODUCES' if ok else 'DOES NOT REPRODUCE'} the published in-sample value\n")

    # ---- the oracle ceiling and its permuted floor, the two constants the design quotes ------- #
    with_two = [s for s in ids_all if len(v0[s][0]) >= 2]
    oracle_r2 = score_per_donor(with_two, oracle_rates(with_two, v0), v0, fold_of)
    # One permuted draw is not a floor. The design document records -0.1015 from a single draw; at
    # this many donors the draw-to-draw spread is what says whether that number means anything.
    perms = [score_per_donor(with_two, oracle_rates(with_two, v0, np.random.default_rng(i)),
                             v0, fold_of)
             for i in range(args.n_perm)]
    n_visits = sum(len(v0[s][0]) for s in with_two)
    print("THE ORACLE CEILING, a per-donor line fitted on that donor's own outcome")
    print(f"  {len(with_two)} donors with two or more visits, {n_visits} visits")
    print(f"  oracle line on the true lags        {oracle_r2:+.4f}   "
          f"(the design document records +0.5324)")
    print(f"  the same line on permuted lags      {np.mean(perms):+.4f} "
          f"[{np.min(perms):+.4f}, {np.max(perms):+.4f}] over {args.n_perm} draws   "
          f"(the design document records -0.1015 from one draw)\n")

    # ---- the matched reference: fitted out of fold, scored on held-out donors ----------------- #
    per_fold, rows = {}, []
    for f in range(args.n_folds):
        held = [s for s in ids_all if fold_of[s] == f]
        train = [s for s in ids_all if fold_of[s] != f]
        vf = _visits_from_one_fold(args.visit_cache, f, ids_all)
        c_f = best_constant_rate(train, vf)
        r2_held = score_constant(held, c_f, vf, fold_of)
        r2_train_insample = score_constant(train, c_f, vf, fold_of)
        per_fold[str(f)] = {"n_train": len(train), "n_held_out": len(held),
                            "constant_rate": round(c_f, 5),
                            "within_donor_r2_held_out": round(r2_held, 4),
                            "within_donor_r2_in_sample_on_train": round(r2_train_insample, 4)}
        rows.append(r2_held)
        print(f"  fold {f}: fitted on {len(train):3d} train donors at rate {c_f:+.5f}, "
              f"scored on {len(held):3d} held out -> {r2_held:+.4f} "
              f"(in sample on its own train donors {r2_train_insample:+.4f})")

    fold_mean = float(np.mean(rows))
    print(f"\n  OUT-OF-FOLD cohort-constant reference, fold mean : {fold_mean:+.4f}")
    print(f"  the value on record, in sample on all donors     : {PUBLISHED_IN_SAMPLE_R2:+.4f}")
    print(f"  difference                                       : {fold_mean - PUBLISHED_IN_SAMPLE_R2:+.4f}")

    out = {
        "oracle_ceiling": {
            "what": ("a per-donor straight line fitted on that donor's own outcome, scored with the "
                     "arm's own within-donor metric. It is what the design document quotes as the "
                     "ceiling; before this producer the figure existed only as prose."),
            "n_donors_with_two_or_more_visits": len(with_two),
            "n_visits": n_visits,
            "within_donor_r2": round(oracle_r2, 4),
            "within_donor_r2_permuted_lags": {
                "mean": round(float(np.mean(perms)), 4),
                "min": round(float(np.min(perms)), 4),
                "max": round(float(np.max(perms)), 4),
                "n_draws": args.n_perm,
                "why_not_one_draw": ("a single permuted draw is one sample of the floor, and the "
                                     "spread across draws is what says whether its value carries"),
            },
            "recorded_in_the_design_document": {"oracle": 0.5324,
                                                "permuted_from_one_draw": -0.1015},
        },
        "what_this_is": ("the best cohort-constant rate as a bar the arm can be read against: "
                         "fitted on each fold's TRAINING donors under that fold's own target and "
                         "scored on that fold's HELD-OUT donors, then fold-averaged, which is the "
                         "construction the arm itself is scored under"),
        "validity_gate": {"fitted_and_scored_on_all_donors": {
            "constant_rate": round(c_in, 5), "within_donor_r2": round(r2_in, 4),
            "published_rate": PUBLISHED_IN_SAMPLE_RATE, "published_r2": PUBLISHED_IN_SAMPLE_R2,
            "reproduces": bool(ok)}},
        "out_of_fold_reference": {"within_donor_r2_fold_mean": round(fold_mean, 4),
                                  "per_fold": per_fold},
        "in_sample_value_on_record": PUBLISHED_IN_SAMPLE_R2,
        "how_to_read": ("an in-sample best constant is an UPPER BOUND on what a constant achieves "
                        "out of sample, so quoting it as the bar overstates the bar in the "
                        "direction that makes the arm look worse"),
        "arm_root": str(args.arm), "visit_cache": str(args.visit_cache),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[WROTE] {args.out_json.relative_to(ROOT) if args.out_json.is_absolute() and args.out_json.is_relative_to(ROOT) else args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
