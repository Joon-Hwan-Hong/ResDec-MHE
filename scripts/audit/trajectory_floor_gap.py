"""The trajectory arm against its lag-permutation floor, as a gap with an interval.

WRITTEN BEFORE EITHER ARM WAS RUN. This file is the pre-registration: the comparison, the
resampling, and the way the answer is to be written are all fixed here rather than chosen once the
numbers exist.

THE COMPARISON. Both arms' RATE outputs are scored against the REAL visit record of the donors held
out from them, with the within-donor metric, which is a function of the rate output alone. The two
arms differ only in what they were TRAINED on: the floor saw each donor's own lags permuted, so it
saw every composite value, every visit count, every follow-up depth and the same cohort weighting,
and did not see which composite belonged to which time. The floor's own validation metric during
training is against its own scrambled targets and is a diagnostic, not this comparator.

WHY A GAP AND NOT TWO VERDICTS. An arm clearing a threshold beside a floor that does not is not a
test that the two differ, and this project has recorded that error twice. So the GAP is resampled
directly, over donors, with BOTH sides recomputed on every draw, and it is reported as a value with
an interval.

HOW THE ANSWER IS TO BE WRITTEN, DECIDED IN ADVANCE.

  * A gap whose interval excludes zero is evidence that the rate output carries donor-specific
    information about time.
  * A gap whose interval covers zero is UNRESOLVED AT THIS COHORT SIZE. That is a measurement of
    what 516 donors and 3,975 visits can settle. **It is never written as "the rate output is
    reading the level".** An interval admitting a five percent relative gain is a bounded null.
  * The separation in SE UNITS is printed before any sentence about whether the two differ, because
    two estimates 1.04 SE apart have already been described in this project as disagreeing.

THE REFERENCE POINTS TRAVEL WITH THE NUMBER. Measured on the cohort, the within-donor metric reads
+0.5324 for a per-donor line fitted on the donor's own outcome, +0.0913 for the best COHORT-CONSTANT
rate which uses nothing about any individual, 0.0000 for a zero rate, and -0.1015 for a per-donor
line fitted on permuted lags. A value is read against those and never against 1.0.

WHICH EPOCH'S PREDICTIONS THIS READS. Each fold's ``val_predictions_final.npz`` holds the LAST
epoch's predictions. When the run takes the full budget with every epoch saved, which is the
recommended shape, the selected epoch's predictions have to be regenerated first with
``scripts/resdec_mhe/training/reinfer_best_ckpt.py``, exactly as the deployed chain does. Reading a
last-epoch file while reporting a selected-epoch number would be two different estimators in one
sentence.

THE RATE BASE IS SHARED BY BOTH ARMS BY CONSTRUCTION, so its own contribution cancels in the gap and
what is left is what the trajectory supervision added.

SCORING IS WITHIN FOLD AND THE FOLD-MEAN IS THE READING, because the target is REFIT PER FOLD. Both
pathology designs are fitted on each fold's own training donors, so a donor's target carries a
fold-specific level and a fold-specific rate. The within-donor metric cancels the level part exactly,
since a per-donor constant vanishes under demeaning, but NOT the rate part, which enters as a slope.
This project has already had a constant-per-fold predictor score a pooled correlation of -0.2403 and
invert an arm's sign, and a permutation null did not catch it. So every value here is computed inside
one fold and averaged across folds, the bootstrap resamples donors WITHIN each fold, and the pooled
figure is reported beside the fold-mean only as the diagnostic it is: a pooled value outside the
range of its own folds is the tell that pooling is doing the work.

THE FLOOR'S OWN POSITIVE CONTROL. The permutation preserves each donor's mean target exactly, so the
floor's LEVEL reading should survive while its rate does not. If the floor's level collapses too,
the manipulation broke more than the trajectory and the comparison is uninterpretable in either
direction; that is reported as a re-specification rather than as a result.

RUN: ./py scripts/audit/trajectory_floor_gap.py --arm <arm_out> --floor <floor_out> \\
         --visit-cache <visit_cache> --out-json outputs/canonical/trajectory_floor_gap.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.training.trajectory_loss import within_donor_r2

# Measured on the 3,952 visits of the 493 donors with two or more dated visits, carried here so a
# reader of the artifact gets the scale beside the value.
#
# THE CONSTANT-RATE POINT IS TWO NUMBERS AND ONLY ONE OF THEM IS A BAR. +0.0913 is fitted IN
# SAMPLE on all 516 donors, so it is an ORACLE and an upper bound on what a constant achieves
# out of sample. An arm scored as a fold-mean of out-of-fold values is comparable only with the
# constant fitted the same way, which is +0.0777 (EXP-394). Reading the arm against +0.0913
# set the bar too high in the direction that made the arm look worse.
REFERENCE_POINTS = {
    "per_donor_line_fitted_on_the_donors_own_outcome": 0.5324,
    "cohort_constant_rate_ORACLE_fitted_in_sample_on_all_donors": 0.0913,
    "cohort_constant_rate_fitted_OUT_OF_FOLD_the_matched_bar": 0.0777,
    "a_zero_rate_for_every_donor": 0.0,
    "per_donor_line_fitted_after_permuting_that_donors_lags": -0.1015,
}


def _load_arm(root: Path, n_folds: int, npz_name: str) -> dict[str, tuple[float, float, int]]:
    """``{subject_id: (level, rate, fold)}`` from each fold's val predictions.

    ``npz_name`` names WHICH reading: `val_predictions_final.npz` is the last epoch, and
    `val_predictions_<rule>.npz` is the re-inference at the epoch that rule selected. Both arms must
    be read under the SAME rule, or the gap compares two different epoch-selection procedures rather
    than two supervisions.
    """
    out: dict[str, tuple[float, float, int]] = {}
    for f in range(n_folds):
        path = root / f"fold{f}" / npz_name
        if not path.exists():
            path = root / f"fold{f}" / "csv_logs" / npz_name
        z = np.load(path, allow_pickle=True)
        if "rate" not in z.files:
            raise KeyError(
                f"{path} carries no `rate`, so it was not written by the trajectory arm. The "
                f"`model_arm` stamp in that file says which arm produced it: "
                f"{str(z['model_arm']) if 'model_arm' in z.files else 'absent, meaning the default arm'}."
            )
        for sid, level, rate in zip(z["subject_ids"], z["predictions"], z["rate"]):
            out[str(sid)] = (float(level), float(rate), f)
    return out


def _fold_of(arm: dict[str, tuple[float, float, int]]) -> dict[str, int]:
    """Which fold held each donor out, read from the prediction files rather than assumed."""
    return {sid: v[2] for sid, v in arm.items()}


def _rate_targets(cache: Path, n_folds: int, fold_of: dict[str, int]) -> dict[str, float]:
    """The donor's own residual rate, the deployed decline arm's target, from its OWN fold.

    EVERY FOLD'S CACHE CARRIES ALL 516 DONORS, not just that fold's held-out ones, and the two
    pathology fits behind the target are refit on each fold's own training donors. So the fold a
    value is taken from is a choice and not a lookup: taking the first fold that lists a donor
    would score four donors in five against a target whose pathology coefficients were fitted on
    data that includes them, and would hand every donor the same fold's fit while the section above
    says the reading is within fold.
    """
    per: dict[str, float] = {}
    cols = {f: np.load(cache / f"trajectory_target_fold{f}.npz", allow_pickle=True)
            for f in range(n_folds)}
    index = {f: {str(s): i for i, s in enumerate(z["subject_ids"])} for f, z in cols.items()}
    for sid, f in fold_of.items():
        i = index[f].get(sid)
        if i is None:
            raise KeyError(f"{sid} is held out in fold {f} but absent from that fold's cache")
        per[sid] = float(cols[f]["rate_target"][i])
    return per


def _visits(cache: Path, n_folds: int,
            fold_of: dict[str, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The REAL visit record, per donor, taken from the fold that held that donor out.

    Same reason as `_rate_targets`: the per-visit target is the visit composite minus a
    pathology-expected LINE whose two fits are refit per fold, so a donor's visit target differs
    between folds even though their lags do not.
    """
    per: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cols: dict[int, dict] = {}
    for f in range(n_folds):
        z = np.load(cache / f"trajectory_target_fold{f}.npz", allow_pickle=True)
        if bool(z["lags_permuted_within_donor"]):
            raise ValueError(
                f"{cache} holds a lag-PERMUTED cache. Both arms are scored against the REAL visit "
                "record; scoring the floor against its own scrambled targets measures how well it "
                "fits noise, which is a diagnostic and not this comparison."
            )
        cols[f] = {"z": z, "index": {str(s): i for i, s in enumerate(z["subject_ids"])}}
    for sid, f in fold_of.items():
        i = cols[f]["index"].get(sid)
        if i is None:
            raise KeyError(f"{sid} is held out in fold {f} but absent from that fold's cache")
        z = cols[f]["z"]
        off = z["visit_offsets"]
        lo, hi = int(off[i]), int(off[i + 1])
        per[sid] = (z["visit_lag"][lo:hi], z["visit_target"][lo:hi])
    return per


def _pad(ids, arm, visits):
    """Padded tensors for a donor list, in one block."""
    v_max = max(len(visits[s][0]) for s in ids)
    n = len(ids)
    lag = torch.zeros(n, v_max)
    tgt = torch.zeros(n, v_max)
    msk = torch.zeros(n, v_max, dtype=torch.bool)
    level = torch.zeros(n)
    rate = torch.zeros(n)
    for i, s in enumerate(ids):
        L, T = visits[s]
        k = len(L)
        lag[i, :k] = torch.as_tensor(np.asarray(L, dtype=np.float32))
        tgt[i, :k] = torch.as_tensor(np.asarray(T, dtype=np.float32))
        msk[i, :k] = True
        level[i], rate[i] = arm[s][0], arm[s][1]
    return level, rate, lag, tgt, msk


def _score(ids, arm, visits) -> float:
    return within_donor_r2(*_pad(ids, arm, visits))


def _rate_corr(ids, arm, rate_target) -> float:
    """Fisher-z-able Pearson of the RATE output against the deployed decline target.

    WHY THIS GAP IS NEEDED BESIDE THE WITHIN-DONOR ONE. Both arms compose their rate as
    ``base + head`` over the SAME cached tabular base, so a correlation that the base already
    carries appears in both and is not evidence about the supervision. Reading the arm's rate
    correlation alone would credit the trajectory loss with whatever the base knew. The DIFFERENCE
    is what the supervision added, and it is resampled the same way as the other gap.

    Restricted to donors whose own slope exists, because that is what the deployed decline target
    is defined on, and their count travels with the number.
    """
    xs, ys = [], []
    for s in ids:
        y = rate_target.get(s)
        if y is None or not np.isfinite(y):
            continue
        xs.append(arm[s][1])
        ys.append(y)
    if len(xs) < 5:
        return float("nan")
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.std() == 0 or ys.std() == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def _corr_block(corr_arm, corr_floor, boot_a, boot_f, by_fold, arm, floor, rate_target) -> dict:
    """The same gap, on the rate output's correlation with the deployed decline target."""
    gap = boot_a - boot_f
    lo, hi = np.percentile(gap, [2.5, 97.5])
    se = float(gap.std(ddof=1))
    per = []
    for f, ids in by_fold.items():
        a, b = _rate_corr(ids, arm, rate_target), _rate_corr(ids, floor, rate_target)
        per.append({"fold": f, "arm": round(a, 4), "floor": round(b, 4),
                    "gap": round(a - b, 4)})
    return {
        "what": "the rate output against the deployed decline arm's target, on the donors whose "
                "own slope exists; both arms share the SAME cached rate base, so what the base "
                "already knew appears in both and cancels in this difference",
        "arm_fisher_z": round(corr_arm, 4), "arm_bootstrap_se": round(float(boot_a.std(ddof=1)), 4),
        "floor_fisher_z": round(corr_floor, 4),
        "floor_bootstrap_se": round(float(boot_f.std(ddof=1)), 4),
        "gap": round(corr_arm - corr_floor, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "bootstrap_se": round(se, 4),
        "separation_in_se_units": round(float((corr_arm - corr_floor) / se), 2) if se > 0 else None,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "folds_positive": f"{sum(1 for r in per if r['gap'] > 0)} of {len(per)}",
        "per_fold": per,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", type=Path, required=True, help="Output root of the real arm.")
    ap.add_argument("--floor", type=Path, required=True, help="Output root of the lag-permuted arm.")
    ap.add_argument("--visit-cache", type=Path, required=True,
                    help="The REAL visit cache; both arms are scored against it.")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--npz-name", default="val_predictions_final.npz",
                    help="Prediction file inside each fold dir, the SAME for both arms. Use "
                         "val_predictions_<rule>.npz to read the epoch that rule selected; the "
                         "default reads the last epoch, which is only right if no selection was "
                         "made.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    arm = _load_arm(args.arm, args.n_folds, args.npz_name)
    floor = _load_arm(args.floor, args.n_folds, args.npz_name)
    fold_of = _fold_of(arm)
    disagree = [s for s, f in _fold_of(floor).items() if fold_of.get(s, f) != f]
    if disagree:
        raise SystemExit(
            f"{len(disagree)} donors are held out in different folds by the two arms, e.g. "
            f"{disagree[:3]}; the runs are not on the same splits and the gap is not paired"
        )
    visits = _visits(args.visit_cache, args.n_folds, fold_of)
    rate_target = _rate_targets(args.visit_cache, args.n_folds, fold_of)

    ids = sorted(set(arm) & set(floor) & set(visits))
    if len(ids) < len(arm):
        print(f"[note] scoring {len(ids)} donors held by both arms and the visit cache, "
              f"of {len(arm)} in the arm and {len(floor)} in the floor")
    # Donors with one visit contribute exactly zero to both sums of the metric, so they neither
    # help nor hurt; they are kept so the resample is over the cohort the arms were trained on.
    rng = np.random.default_rng(args.seed)

    by_fold = {f: [s for s in ids if arm[s][2] == f] for f in range(args.n_folds)}
    by_fold = {f: v for f, v in by_fold.items() if len(v) >= 5}
    if not by_fold:
        raise SystemExit("no fold carries at least 5 scorable donors")

    def _fold_mean(sets: dict[int, list[str]], which) -> float:
        return float(np.mean([_score(v, which, visits) for v in sets.values()]))

    def _fold_mean_corr(sets: dict[int, list[str]], which) -> float:
        rs = [_rate_corr(v, which, rate_target) for v in sets.values()]
        rs = [r for r in rs if np.isfinite(r)]
        if not rs:
            return float("nan")
        return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)))))

    point_arm = _fold_mean(by_fold, arm)
    point_floor = _fold_mean(by_fold, floor)
    corr_arm = _fold_mean_corr(by_fold, arm)
    corr_floor = _fold_mean_corr(by_fold, floor)

    boot_arm, boot_floor = [], []
    boot_corr_arm, boot_corr_floor = [], []
    for _ in range(args.n_boot):
        # Resample WITHIN each fold, so every draw keeps the fold structure the target was fitted
        # under and no draw mixes donors whose targets came from different OLS fits.
        draw = {
            f: [v[j] for j in rng.choice(len(v), size=len(v), replace=True)]
            for f, v in by_fold.items()
        }
        boot_arm.append(_fold_mean(draw, arm))
        boot_floor.append(_fold_mean(draw, floor))
        boot_corr_arm.append(_fold_mean_corr(draw, arm))
        boot_corr_floor.append(_fold_mean_corr(draw, floor))
    boot_arm = np.array(boot_arm, dtype=float)
    boot_floor = np.array(boot_floor, dtype=float)
    gap = boot_arm - boot_floor

    se_arm, se_floor, se_gap = boot_arm.std(ddof=1), boot_floor.std(ddof=1), gap.std(ddof=1)
    lo, hi = np.percentile(gap, [2.5, 97.5])

    per_fold = []
    for f, fold_ids in by_fold.items():
        a, b = _score(fold_ids, arm, visits), _score(fold_ids, floor, visits)
        per_fold.append({"fold": f, "n": len(fold_ids), "arm": round(a, 4),
                         "floor": round(b, 4), "gap": round(a - b, 4)})

    # The pooled figure, reported ONLY as the diagnostic named in the docstring.
    pooled_arm, pooled_floor = _score(ids, arm, visits), _score(ids, floor, visits)
    fold_gaps = [r["gap"] for r in per_fold]
    pooled_outside = not (min(fold_gaps) <= pooled_arm - pooled_floor <= max(fold_gaps))

    report = {
        "what_is_compared": "both arms' RATE outputs against the REAL visit record of the donors "
                            "held out from them, with the within-donor metric, which is a function "
                            "of the rate output alone",
        "what_the_floor_changed": "each donor's own visit lags permuted within that donor, which "
                                  "holds their target values, their count, their follow-up depth "
                                  "and the cohort weighting, and destroys only which value belongs "
                                  "to which time",
        "n_donors": len(ids),
        "predictions_read": args.npz_name,
        "scoring": "within each fold, then averaged across folds, because both pathology designs "
                   "are refit per fold; the bootstrap resamples donors within fold",
        "reference_points": REFERENCE_POINTS,
        "arm": {"within_donor_r2_fold_mean": round(point_arm, 4),
                "bootstrap_se": round(float(se_arm), 4)},
        "floor": {"within_donor_r2_fold_mean": round(point_floor, 4),
                  "bootstrap_se": round(float(se_floor), 4)},
        "pooled_diagnostic": {
            "arm": round(pooled_arm, 4), "floor": round(pooled_floor, 4),
            "gap": round(pooled_arm - pooled_floor, 4),
            "pooled_gap_outside_the_range_of_its_own_folds": bool(pooled_outside),
            "what_it_means": "pooling across folds mixes donors whose targets came from different "
                             "per-fold OLS fits. A pooled gap outside the range of the per-fold "
                             "gaps is the tell that pooling is doing the work; the fold-mean above "
                             "is the reading either way.",
        },
        "gap": {
            "estimate": round(point_arm - point_floor, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "bootstrap_se": round(float(se_gap), 4),
            "separation_in_se_units": round(
                float((point_arm - point_floor) / se_gap) if se_gap > 0 else float("nan"), 2),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "folds_positive": f"{sum(1 for r in per_fold if r['gap'] > 0)} of {len(per_fold)}",
        },
        "per_fold": per_fold,
        "rate_correlation_gap": _corr_block(
            corr_arm, corr_floor, np.array(boot_corr_arm, float),
            np.array(boot_corr_floor, float), by_fold, arm, floor, rate_target,
        ),
        "how_to_read_it": (
            "An interval excluding zero is evidence that the rate output carries donor-specific "
            "information about time. An interval covering zero is UNRESOLVED at this cohort size, "
            "which is a measurement about the design and never a demonstration that the rate "
            "output reads only the level. Read both values against the reference points above and "
            "never against 1.0."
        ),
    }
    print(json.dumps(report, indent=1))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[WROTE] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
