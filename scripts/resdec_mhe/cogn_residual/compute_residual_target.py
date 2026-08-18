"""Compute per-fold residualized cognition target.

Per-fold OLS fit on training subjects only, applied to all 516 subjects.
Writes one .npz per fold + a summary.json with per-fold and aggregate
beta + alpha stats.

USAGE
-----
uv run python scripts/resdec_mhe/cogn_residual/compute_residual_target.py \\
    --variant-name gpath_only --axes gpath \\
    --out-dir outputs/canonical/cogn_residual/gpath_only/cache

uv run python scripts/resdec_mhe/cogn_residual/compute_residual_target.py \\
    --variant-name multi_axis --axes gpath tangsqrt amylsqrt \\
    --out-dir outputs/canonical/cogn_residual/multi_axis/cache
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow `uv run python scripts/...` invocation by ensuring repo root is on
# sys.path before importing src.data.* (mirrors sibling scripts/resdec_mhe/).
_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from src.data.residualization import (  # noqa: E402
    apply_residual,
    binarize_axes,
    fit_pathology_residual,
    missingness_indicators,
)


def _fold_subjects(splits: dict, fold_idx: int) -> tuple[list[str], list[str]]:
    """Return (train_subjects, val_subjects) for the given fold."""
    folds = splits.get("folds", splits.get("splits", []))
    f = folds[fold_idx]
    if isinstance(f, dict):
        return list(f.get("train", [])), list(f.get("val", []))
    raise ValueError(f"unknown splits format: {type(f)}")


def _stdev_or_zero(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) >= 2 else 0.0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compute per-fold residualized cognition target."
    )
    p.add_argument("--variant-name", required=True,
                   help="Tag used in output filenames (e.g. gpath_only).")
    p.add_argument("--axes", nargs="+", required=True,
                   help="Pathology variable names to residualize against.")
    # --- co-pathology target support (2026-08-12) -------------------------------------
    # Sparse pathology axes enter as PRESENT/ABSENT rather than continuous burden, and
    # "unmeasured" enters as its own level via an indicator rather than being coded zero.
    # Both are opt-in: with neither flag this script behaves exactly as before, so the
    # deployed gpath_only and multi_axis targets are unchanged.
    p.add_argument(
        "--binarize-axes", nargs="*", default=[],
        help=(
            "Axes to enter as present/absent (>0) instead of as continuous burden. "
            "Each contributes '<axis>_bin' to the residualisation, NOT the raw column. "
            "Use for sparse axes where a slope would be fit through almost no staged cases."
        ),
    )
    p.add_argument(
        "--missing-policy", choices=["nan", "absent"], default=None,
        help=(
            "REQUIRED when --binarize-axes is given. 'nan' keeps unrecorded values missing "
            "(pair with --missingness-indicators); 'absent' codes them as no pathology. "
            "Operator ruling 2026-08-12: unmeasured is NOT the same as absent, and coding "
            "unmeasured as absent is measurably non-neutral on this cohort."
        ),
    )
    p.add_argument(
        "--missingness-indicators", action="store_true",
        help=(
            "Model 'unmeasured' as its own level: add a '<column>_missing' indicator for every "
            "DESIGN column that has missing values, and fill that column with --missing-fill. "
            "Applies to the resolved design columns, so a binarized sparse axis is handled as "
            "'<axis>_bin'. An indicator is emitted only where values are actually missing; a "
            "fully observed column would add a constant-zero column collinear with the intercept."
        ),
    )
    p.add_argument(
        "--missing-fill", type=float, default=None,
        help=(
            "REQUIRED with --missingness-indicators. Value placed where a design column is "
            "unmeasured. The VALUE is arithmetically inert because the indicator absorbs it "
            "(see src/data/residualization.missingness_indicators), but it is named explicitly "
            "rather than assumed. 0.0 is the conventional choice."
        ),
    )
    p.add_argument("--target", default="cogn_global")
    p.add_argument("--metadata-path", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP")
    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.metadata_path / "metadata.csv")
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
        .reset_index(drop=True)
    )
    if df_cohort["ROSMAP_IndividualID"].duplicated().any():
        raise RuntimeError(
            "duplicate ROSMAP_IndividualID rows in metadata.csv; "
            "resolve upstream rather than dropping silently."
        )
    cohort_ids = df_cohort["ROSMAP_IndividualID"].tolist()
    if len(cohort_ids) != len(cohort):
        raise RuntimeError(
            f"metadata/cohort mismatch: {len(cohort_ids)} vs {len(cohort)}"
        )

    # --- derive the co-pathology columns ONCE, on the full cohort ---------------------
    # These are properties of the subject, not of the fold, so they are derived before the
    # per-fold loop. The per-fold OLS still fits on TRAIN ONLY, which is what keeps the
    # target honest; deriving a subject-level indicator on the full cohort leaks nothing
    # because it uses no outcome and no other subject.
    axes = list(args.axes)
    if args.binarize_axes:
        if args.missing_policy is None:
            p.error(
                "--missing-policy is REQUIRED with --binarize-axes. There is no default: "
                "unmeasured is not the same as absent, and the choice must be explicit."
            )
        df_cohort = binarize_axes(
            df_cohort, args.binarize_axes, missing=args.missing_policy,
        )
        for a in args.binarize_axes:
            if a in axes:
                raise ValueError(
                    f"axis {a!r} appears in BOTH --axes and --binarize-axes. It must enter "
                    "either as a continuous burden or as present/absent, not both: "
                    "including both is collinear and splits one effect across two columns."
                )
            axes.append(f"{a}_bin")

    # Runs AFTER the binarization above so that it sees the resolved DESIGN columns. Filling the
    # raw dlbdx while the design carries dlbdx_bin would leave the derived column NaN, and the
    # subjects the indicator exists to keep would still be dropped by the fit's dropna.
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
        print(f"[residual] missingness indicators added for {len(indicator_names)} columns: "
              f"{indicator_names}")

    print(f"[residual] residualising {args.target} on {len(axes)} columns: {axes}")

    per_fold = []
    for fold in range(len(folds)):
        train_ids, val_ids = _fold_subjects(splits, fold)
        df_train = df_cohort[df_cohort["ROSMAP_IndividualID"].isin(train_ids)]
        fit = fit_pathology_residual(
            df_train, target=args.target, axes=axes,
        )
        target_all = apply_residual(df_cohort, target=args.target, fit=fit)

        npz_path = args.out_dir / f"residual_target_fold{fold}.npz"
        np.savez(
            npz_path,
            fold=fold,
            subject_ids=np.array(cohort_ids, dtype=object),
            target=target_all.astype(np.float32),
            alpha=fit["alpha"],
            **{f"beta_{a}": fit["beta"][a] for a in axes},
        )
        per_fold.append({
            "fold": fold,
            "alpha": fit["alpha"],
            "beta": fit["beta"],
            "axes": fit["axes"],
            "n_train": fit["n_train"],
            "n_val": len(val_ids),
        })

    aggregate: dict = {"axes": list(axes)}
    for axis in axes:
        vals = [pf["beta"][axis] for pf in per_fold]
        aggregate[f"beta_{axis}_mean"] = statistics.fmean(vals)
        aggregate[f"beta_{axis}_std"] = _stdev_or_zero(vals)
    alpha_vals = [pf["alpha"] for pf in per_fold]
    aggregate["alpha_mean"] = statistics.fmean(alpha_vals)
    aggregate["alpha_std"] = _stdev_or_zero(alpha_vals)

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "variant_name": args.variant_name,
        "target": args.target,
        "axes": list(axes),
        "per_fold": per_fold,
        "aggregate": aggregate,
        "n_subjects_cohort": len(cohort_ids),
    }, indent=2))
    print(f"wrote {len(per_fold)} fold .npz files + summary.json to {args.out_dir}")
    print(json.dumps(aggregate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
