"""Compute the per-fold, per-VISIT trajectory target: the ante-mortem record as the target space.

WHAT THIS BUILDS. One target value per (donor, dated visit) rather than one per donor. For donor i
with a visit at lag t years before death:

    target_i(t)  =  composite_i(t)  -  [ P_level_i  -  P_rate_i * t ]

where ``P_level_i = alpha_L + beta_L . P_i`` is the pathology-expected composite AT DEATH and
``P_rate_i = alpha_R + beta_R . P_i`` is the pathology-expected slope per year of FORWARD time. Both
OLS fits use the SAME design columns and are fitted on TRAINING DONORS ONLY, per fold, exactly as
``compute_residual_target.py`` does for the two scalar targets it already produces.

WHY THE SUBTRACTION IS A LINE AND NOT A CONSTANT. Subtracting a single death-time expectation at
every lag is what `scripts/connection/temporal/brain_signal_in_time.py` does for its residual
estimand, and its own docstring names the cost: pathology accumulates, so death-time burden
over-subtracts at long lags. Letting pathology predict the RATE as well as the LEVEL makes the
subtraction shrink toward the past instead of being applied flat.

THIS IS A NEW ESTIMAND AND MUST NOT BE READ AS THE DEPLOYED ONE. The pathology subtraction reduces
exactly at lag zero: ``P_level_i`` is the fitted part the deployed level target subtracts. The TARGET
does not reduce, because no donor has a visit at lag zero. The deployed level target is the composite
at the donor's LAST visit, a median 0.72 years before death and 11.87 at the furthest, treated as
though it were measured at death; 365 of 516 donors have that visit within a year and 151 do not. At
that visit the two targets differ by exactly ``P_rate_i * t_last_i``: mean 0.1537, median 0.0683,
largest 3.0485 over 516 donors against a level-residual sd of 0.9336, and mean 0.0625 over the 365
whose last visit is within a year.

THE TIME AXIS AND ITS SIGN, VERIFIED AGAINST THE DEPLOYED ARTIFACT RATHER THAN ASSUMED. ``lag``
counts BACKWARD from death and is never negative. The deployed ``slope_cogn_global`` is the OLS slope
of the composite on ``fu_year``, which counts FORWARD, so a decliner's slope is negative and forward
time is ``-lag``. Rebuilding that column here and residualising it on the same 15 columns reproduces
``panel_slope_cogn_global/cache/residual_target_fold0.npz`` to a largest absolute difference of
0.000000 over 468 donors, which is what pins the convention.

THE 48 DONORS WITHOUT A SLOPE ARE IN, AND THAT IS THE POINT. 23 donors have one dated visit and 25
have two, so ``slope_cogn_global`` does not exist for them and the decline arm drops them. The rate
FIT needs a donor's own slope; the rate PREDICTION needs only their pathology columns, so those 48
receive a pathology-expected rate and every one of their 73 visits enters the target.

THE FLOOR. ``--permute-lags-within-donor`` permutes each donor's lag vector AFTER the target is
built, which destroys which target value belongs to which time and nothing else: the donor's set of
target values, their count, the donor's mean, and the donor's multiset of lags are all preserved
exactly. Permuting BEFORE the subtraction would leave the pathology line's own time term paired to
the reported lag, handing the floor a real within-donor time signal that has nothing to do with the
trajectory, which is why the order is load-bearing and is asserted in the tests.

USAGE
-----
.venv/bin/python scripts/resdec_mhe/cogn_residual/compute_trajectory_target.py \\
    --variant-name trajectory_copath_all \\
    --axes gpath cvda_4gp2 caa_4gp arteriol_scler tdp_st4 ci_num2_gct ci_num2_mct \\
    --binarize-axes dlbdx hspath_typ --missing-policy nan \\
    --missingness-indicators --missing-fill 0.0 \\
    --out-dir outputs/canonical/cogn_residual/trajectory_copath_all/visit_cache
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.data.residualization import (  # noqa: E402
    apply_residual,
    binarize_axes,
    fit_pathology_residual,
    missingness_indicators,
)
from src.data.visit_records import (  # noqa: E402
    DEFAULT_CLINICAL_CSV,
    DEFAULT_LONG_CSV,
    donor_slopes_forward_time,
    load_visit_records,
)

# The deployed decline arm fits a slope only where at least three dated visits exist
# (configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml). The same threshold governs which
# donors enter the RATE fit here, so the two arms' rate designs are the same estimator.
MIN_VISITS_FOR_SLOPE = 3

SLOPE_COLUMN = "_trajectory_slope_forward"


def _stdev_or_zero(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) >= 2 else 0.0


def _fold_subjects(splits: dict, fold_idx: int) -> tuple[list[str], list[str]]:
    folds = splits.get("folds", splits.get("splits", []))
    f = folds[fold_idx]
    if isinstance(f, dict):
        return list(f.get("train", [])), list(f.get("val", []))
    raise ValueError(f"unknown splits format: {type(f)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute the per-fold, per-visit trajectory target.",
    )
    p.add_argument("--variant-name", required=True,
                   help="Tag recorded in summary.json (e.g. trajectory_copath_all).")
    p.add_argument("--axes", nargs="+", required=True,
                   help="Pathology variables entering BOTH the level and the rate design.")
    p.add_argument("--binarize-axes", nargs="*", default=[],
                   help="Axes entering as present/absent (>0) instead of continuous burden.")
    p.add_argument("--missing-policy", choices=["nan", "absent"], default=None,
                   help="REQUIRED with --binarize-axes. Unmeasured is not the same as absent.")
    p.add_argument("--missingness-indicators", action="store_true",
                   help="Model 'unmeasured' as its own level for every design column that has "
                        "missing values, then fill that column with --missing-fill.")
    p.add_argument("--missing-fill", type=float, default=None,
                   help="REQUIRED with --missingness-indicators. Arithmetically absorbed by the "
                        "indicator, but named by the caller rather than assumed.")
    p.add_argument("--target", default="cogn_global",
                   help="The visit-level composite column, and the level design's outcome.")
    p.add_argument("--metadata-path", type=Path, default=_ROOT / "data/metadata_ROSMAP")
    p.add_argument("--splits-path", type=Path, default=_ROOT / "outputs/splits.json")
    p.add_argument("--long-csv", type=Path, default=DEFAULT_LONG_CSV,
                   help="Longitudinal visit table holding fu_year, age_at_visit and the composite.")
    p.add_argument("--clinical-csv", type=Path, default=DEFAULT_CLINICAL_CSV,
                   help="Table carrying the projid to individualID map.")
    p.add_argument("--permute-lags-within-donor", action="store_true",
                   help="FLOOR ARM. Permute each donor's lag vector AFTER the target is built, so "
                        "which target value belongs to which time is destroyed and the donor's "
                        "target values, their count, their mean and the lag multiset are not.")
    p.add_argument("--permute-seed", type=int, default=20260909,
                   help="Seed for the floor permutation, recorded in the artifact.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--rate-cache-dir", type=Path, default=None,
        help=(
            "Also write the per-donor RATE residual in the deployed scalar-cache format, so the "
            "existing TabPFN and RF base builders can be pointed straight at it. NaN for the "
            "donors whose own slope does not exist; the base builders TRAIN on the donors who have "
            "one and PREDICT for everyone."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.metadata_path / "metadata.csv", low_memory=False)
    splits = json.loads(args.splits_path.read_text())

    folds = splits.get("folds", splits.get("splits", []))
    cohort_list = splits.get("train_val_pool")
    if cohort_list is None:
        cohort: set[str] = set()
        for f in folds:
            if isinstance(f, dict):
                for k in ("train", "val", "test"):
                    if k in f:
                        cohort.update(f[k])
        cohort_list = sorted(cohort)
    cohort = set(cohort_list)

    df_cohort = (
        metadata[metadata["ROSMAP_IndividualID"].isin(cohort)]
        .drop_duplicates("ROSMAP_IndividualID")
        .reset_index(drop=True)
    )
    cohort_ids = df_cohort["ROSMAP_IndividualID"].tolist()
    if len(cohort_ids) != len(cohort):
        raise RuntimeError(
            f"metadata/cohort mismatch: {len(cohort_ids)} vs {len(cohort)}"
        )

    # ---- the visit record, derived ONCE ---------------------------------------------------
    # Visits are a property of the donor, not of the fold. Only the two OLS fits below are per-fold,
    # and they are what keeps the target honest.
    visits = load_visit_records(
        cohort_ids, long_csv=args.long_csv, clinical_csv=args.clinical_csv,
        metadata=df_cohort, composite_column=args.target,
    )
    n_visits = int(sum(len(v.lag) for v in visits.values()))
    print(f"[trajectory] {n_visits} dated visits over {len(visits)} of {len(cohort_ids)} donors")
    missing_visits = [s for s in cohort_ids if s not in visits]
    if missing_visits:
        raise RuntimeError(
            f"{len(missing_visits)} cohort donors have no dated visit with a composite "
            f"(e.g. {sorted(missing_visits)[:5]}). A per-visit loss has nothing to score them on, "
            "so the cohort has to be decided explicitly rather than silently shrunk here."
        )

    # ---- the design columns, derived ONCE, on the full cohort ------------------------------
    axes = list(args.axes)
    if args.binarize_axes:
        if args.missing_policy is None:
            p.error(
                "--missing-policy is REQUIRED with --binarize-axes. There is no default: "
                "unmeasured is not the same as absent, and the choice must be explicit."
            )
        df_cohort = binarize_axes(df_cohort, args.binarize_axes, missing=args.missing_policy)
        for a in args.binarize_axes:
            if a in axes:
                raise ValueError(
                    f"axis {a!r} appears in BOTH --axes and --binarize-axes. It must enter either "
                    "as a continuous burden or as present/absent, not both."
                )
            axes.append(f"{a}_bin")

    # The donor's own slope on FORWARD time, which is the deployed decline target's definition.
    slopes = donor_slopes_forward_time(visits, min_visits=MIN_VISITS_FOR_SLOPE)
    df_cohort[SLOPE_COLUMN] = df_cohort["ROSMAP_IndividualID"].map(slopes)
    n_slope = int(df_cohort[SLOPE_COLUMN].notna().sum())
    print(f"[trajectory] {n_slope} of {len(cohort_ids)} donors carry a slope "
          f"({MIN_VISITS_FOR_SLOPE}+ dated visits); the other "
          f"{len(cohort_ids) - n_slope} still receive a pathology-expected rate")

    indicator_names: list[str] = []
    if args.missingness_indicators:
        if args.missing_fill is None:
            p.error(
                "--missing-fill is REQUIRED with --missingness-indicators. The value is "
                "arithmetically absorbed by the indicator, but a value that enters the design "
                "matrix is named by the caller rather than assumed. 0.0 is conventional."
            )
        df_cohort, indicator_names = missingness_indicators(
            df_cohort, axes, fill=args.missing_fill, return_names=True,
        )
        axes.extend(indicator_names)
        print(f"[trajectory] missingness indicators added for {len(indicator_names)} columns: "
              f"{indicator_names}")

    print(f"[trajectory] level and rate designs share {len(axes)} columns: {axes}")

    per_fold: list[dict] = []
    for fold in range(len(folds)):
        train_ids, val_ids = _fold_subjects(splits, fold)
        df_train = df_cohort[df_cohort["ROSMAP_IndividualID"].isin(train_ids)]

        fit_level = fit_pathology_residual(df_train, target=args.target, axes=axes)
        # fit_pathology_residual drops rows with a NaN outcome, so the rate design is fitted on the
        # training donors who HAVE a slope and is then applied to everyone, which is how the donors
        # with fewer than three visits get a pathology-expected rate at all.
        fit_rate = fit_pathology_residual(df_train, target=SLOPE_COLUMN, axes=axes)

        # apply_residual returns y - expected; expected is what we want on its own, so it is
        # recovered as y - (y - expected). This reuses the deployed application path rather than
        # re-implementing the dot product, so the two cannot drift apart.
        exp_level = (
            df_cohort[args.target].to_numpy(dtype=float)
            - apply_residual(df_cohort, target=args.target, fit=fit_level)
        )
        exp_rate = (
            df_cohort[SLOPE_COLUMN].to_numpy(dtype=float)
            - apply_residual(df_cohort, target=SLOPE_COLUMN, fit=fit_rate)
        )
        if not np.isfinite(exp_level).all():
            raise RuntimeError("pathology-expected LEVEL is not finite for every donor")
        # exp_rate is NaN exactly where the donor's own slope is NaN, because it was computed as a
        # difference against it. Recover those from the fit directly: the expectation depends only
        # on the pathology columns, which every donor has.
        need = ~np.isfinite(exp_rate)
        if need.any():
            X = df_cohort.loc[need, axes].to_numpy(dtype=float)
            beta = np.array([fit_rate["beta"][a] for a in axes], dtype=float)
            exp_rate[need] = fit_rate["alpha"] + X @ beta
        if not np.isfinite(exp_rate).all():
            raise RuntimeError(
                "pathology-expected RATE is not finite for every donor even after recovery; a "
                "design column is missing for some donor, which the missingness indicators exist "
                "to prevent."
            )

        e_level = dict(zip(df_cohort["ROSMAP_IndividualID"], exp_level))
        e_rate = dict(zip(df_cohort["ROSMAP_IndividualID"], exp_rate))

        rng = np.random.default_rng(args.permute_seed + fold)
        offsets = np.zeros(len(cohort_ids) + 1, dtype=np.int64)
        lag_parts: list[np.ndarray] = []
        tgt_parts: list[np.ndarray] = []
        comp_parts: list[np.ndarray] = []
        for i, sid in enumerate(cohort_ids):
            rec = visits[sid]
            lag = np.asarray(rec.lag, dtype=np.float64)
            comp = np.asarray(rec.composite, dtype=np.float64)
            target = comp - (e_level[sid] - e_rate[sid] * lag)
            if args.permute_lags_within_donor:
                # AFTER the subtraction, deliberately. See the module docstring.
                lag = lag[rng.permutation(len(lag))]
            offsets[i + 1] = offsets[i] + len(lag)
            lag_parts.append(lag)
            tgt_parts.append(target)
            comp_parts.append(comp)

        npz_path = args.out_dir / f"trajectory_target_fold{fold}.npz"
        np.savez(
            npz_path,
            fold=fold,
            subject_ids=np.array(cohort_ids, dtype=object),
            visit_offsets=offsets,
            visit_lag=np.concatenate(lag_parts).astype(np.float32),
            visit_target=np.concatenate(tgt_parts).astype(np.float32),
            visit_composite=np.concatenate(comp_parts).astype(np.float32),
            expected_level=exp_level.astype(np.float32),
            expected_rate=exp_rate.astype(np.float32),
            # The donor's OWN residual rate, which is the deployed decline arm's target, carried so
            # a run can score its rate output against that arm directly. NaN for the donors whose
            # slope does not exist; their visits still enter the loss through the target above.
            rate_target=(
                df_cohort[SLOPE_COLUMN].to_numpy(dtype=float) - exp_rate
            ).astype(np.float32),
            level_target=apply_residual(
                df_cohort, target=args.target, fit=fit_level,
            ).astype(np.float32),
            alpha_level=fit_level["alpha"],
            alpha_rate=fit_rate["alpha"],
            lags_permuted_within_donor=bool(args.permute_lags_within_donor),
            permute_seed=int(args.permute_seed),
            **{f"beta_level_{a}": fit_level["beta"][a] for a in axes},
            **{f"beta_rate_{a}": fit_rate["beta"][a] for a in axes},
        )
        if args.rate_cache_dir is not None:
            # The deployed scalar-cache schema, so build_tabpfn_cache_cogn_residual.py and
            # build_rf_cache_cogn_residual.py consume it with no change to either.
            args.rate_cache_dir.mkdir(parents=True, exist_ok=True)
            rate_target = df_cohort[SLOPE_COLUMN].to_numpy(dtype=float) - exp_rate
            np.savez(
                args.rate_cache_dir / f"residual_target_fold{fold}.npz",
                fold=fold,
                subject_ids=np.array(cohort_ids, dtype=object),
                target=rate_target.astype(np.float32),
                alpha=fit_rate["alpha"],
                **{f"beta_{a}": fit_rate["beta"][a] for a in axes},
            )

        per_fold.append({
            "fold": fold,
            "alpha_level": fit_level["alpha"],
            "alpha_rate": fit_rate["alpha"],
            "beta_level": fit_level["beta"],
            "beta_rate": fit_rate["beta"],
            "axes": fit_level["axes"],
            "n_train_level": fit_level["n_train"],
            "n_train_rate": fit_rate["n_train"],
            "n_val": len(val_ids),
            "n_visits": int(offsets[-1]),
        })
        print(f"  fold {fold}: level fit on {fit_level['n_train']} donors, rate fit on "
              f"{fit_rate['n_train']}, {int(offsets[-1])} visits written")

    aggregate: dict = {"axes": list(axes)}
    for which in ("level", "rate"):
        for axis in axes:
            vals = [pf[f"beta_{which}"][axis] for pf in per_fold]
            aggregate[f"beta_{which}_{axis}_mean"] = statistics.fmean(vals)
            aggregate[f"beta_{which}_{axis}_std"] = _stdev_or_zero(vals)
        alphas = [pf[f"alpha_{which}"] for pf in per_fold]
        aggregate[f"alpha_{which}_mean"] = statistics.fmean(alphas)
        aggregate[f"alpha_{which}_std"] = _stdev_or_zero(alphas)

    if args.rate_cache_dir is not None:
        (args.rate_cache_dir / "summary.json").write_text(json.dumps({
            "variant_name": f"{args.variant_name}_rate",
            "target": "the donor's own slope of the composite on forward time, residualised on "
                      "the same columns as the level, which is the deployed decline arm's target",
            "axes": list(axes),
            "min_visits_for_slope": MIN_VISITS_FOR_SLOPE,
            "n_subjects_cohort": len(cohort_ids),
            "n_donors_with_a_slope": n_slope,
            "note": "NaN marks a donor whose own slope does not exist. The base builders train on "
                    "the donors who have one and predict for every donor, because the prediction "
                    "needs only the pathology columns.",
        }, indent=2))
        print(f"wrote the rate residual cache to {args.rate_cache_dir}")

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "variant_name": args.variant_name,
        "target": args.target,
        "axes": list(axes),
        "estimand": (
            "the visit composite minus a pathology-expected LINE through death, not the deployed "
            "level target evaluated at another time and not a flat death-time subtraction"
        ),
        "min_visits_for_slope": MIN_VISITS_FOR_SLOPE,
        "lags_permuted_within_donor": bool(args.permute_lags_within_donor),
        "permute_seed": int(args.permute_seed),
        "per_fold": per_fold,
        "aggregate": aggregate,
        "n_subjects_cohort": len(cohort_ids),
        "n_visits": n_visits,
        "n_donors_with_a_slope": n_slope,
    }, indent=2))
    print(f"wrote {len(per_fold)} fold .npz files + summary.json to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
