"""Build the decline-slope cohort input for the moderation methods.

WHY. The moderation package asks which cell types moderate the relation between
pathology and cognition, where cognition is `cogn_global`, one number recorded at
the last visit before death. The same donors also have a RATE: the annual change
in that composite across their own dated ante-mortem visits. Which cell types
moderate pathology against the rate has never been asked, and the only thing that
stood in the way was that the methods read their outcome column by literal. They
now read it by name, so this script writes the frame that name points at.

THE COHORT IS 468, NOT 516, AND THAT IS THE DATASET RATHER THAN A DEFECT. A slope
needs at least three dated visits; 48 donors do not have them, so their slope does
not exist and no amount of engineering creates it. Every number computed from this
parquet is a number about 468 donors and should be written that way. The frame
therefore carries 468 rows: the moderation helpers drop non-finite rows per fit, so
carrying 516 with 48 NaN would leave each method's realized n implicit, and one of
them (the hierarchical Bayesian fit) drops globally rather than per fit.

TWO SLOPE COLUMNS, AND THEY ARE DIFFERENT ESTIMANDS. Neither is named
`cogn_global`: a column that lied about what it held would mislabel the estimand in
every artifact downstream.

  slope_cogn_global
      The donor's RAW annual rate of change. This is the direct analog of the
      deployed moderation run, which reads raw `cogn_global` and enters `gpath` as
      the moderated variable. Reconstructed exactly from the residual cache by
      undoing its per-fold OLS: raw = residual + alpha + sum_k beta_k * axis_k, with
      alpha and every beta_k read from the cache's own .npz. The reconstruction is
      checked against itself across all five folds, which is what makes it an
      inversion rather than an estimate: the raw slope is a property of the donor,
      so five independently-parameterised inversions must land on one value.

  slope_cogn_global_resid_fold{0..4}
      The per-fold residualised slope exactly as the decline-resilience arm trained
      against it, residualised on the same 15-column co-pathology design as the
      level target. `gpath` is already partialled out of these columns, so a
      moderation fit that enters `gpath` against one of them tests only the
      INTERACTION, with the main effect removed by construction. That is a coherent
      question and a different one from the raw column above. The target is refit
      per fold, so there are five columns and not one; pick the fold explicitly.

RUN:
    .venv/bin/python scripts/resdec_mhe/resilience_ops/cache_metadata_decline.py

Then point the moderation driver at it:
    .venv/bin/python scripts/resdec_mhe/resilience_ops/run_cohort_inference.py \\
        --method gcm_independence \\
        --cohort-parquet cache/metadata_cohort_decline_slope.parquet \\
        --outcome-col slope_cogn_global \\
        --out-base outputs/canonical/cogn_residual/panel_slope_cogn_global/cohort_inference
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.residualization import (  # noqa: E402
    binarize_axes,
    missingness_indicators,
)

_DEFAULT_LEVEL_PARQUET = _ROOT / "cache/metadata_cohort_filtered.parquet"
_DEFAULT_RESIDUAL_CACHE = (
    _ROOT
    / "outputs/canonical/cogn_residual/panel_slope_cogn_global/cache"
)
_DEFAULT_OUT = _ROOT / "cache/metadata_cohort_decline_slope.parquet"

RAW_COL = "slope_cogn_global"
RESID_COL_FMT = "slope_cogn_global_resid_fold{fold}"

# The design the residual cache was built on, read back from its own summary.json
# rather than restated here. These two lists say how the derived columns are
# RECONSTRUCTED, which summary.json does not record.
_BINARIZED_AXES = ("dlbdx", "hspath_typ")
# The binarize policy has to be 'nan' for the cache's six missingness indicators to
# exist at all: under 'absent' an unmeasured axis is filled with 0 before the
# indicator step, so no indicator is emitted. The fill value is arithmetically
# absorbed by the indicator it accompanies, but it still enters the design matrix,
# so it is named rather than assumed. Both choices are CHECKED, not trusted: a
# wrong one makes the five per-fold inversions disagree, because their betas differ.
_MISSING_POLICY = "nan"
_MISSING_FILL = 0.0

# The five per-fold inversions of one donor's raw slope must agree. They are
# computed from float32 residuals with five different beta vectors, so the bar is a
# tolerance rather than equality; 1e-5 is ~1e-4 of the residual sd (about 0.15) and
# four orders above the float32 round-off the cache carries.
_FOLD_AGREEMENT_TOL = 1e-5


def _design_frame(df: pd.DataFrame, axes: list[str]) -> pd.DataFrame:
    """Rebuild the residualisation design columns on ``df``.

    Mirrors ``compute_residual_target.py``: binarize the sparse axes first, then
    add a missingness indicator for every DESIGN column that has missing values
    and fill that column. Order matters, and it is the order the cache was built
    in: filling the raw ``dlbdx`` while the design carries ``dlbdx_bin`` would
    leave the derived column NaN.
    """
    out = binarize_axes(df, list(_BINARIZED_AXES), missing=_MISSING_POLICY)
    base_axes = [a for a in axes if not a.endswith("_missing")]
    out, names = missingness_indicators(
        out, base_axes, fill=_MISSING_FILL, return_names=True,
    )
    expected = [a for a in axes if a.endswith("_missing")]
    if sorted(names) != sorted(expected):
        raise RuntimeError(
            f"reconstructed missingness indicators {sorted(names)} do not match "
            f"the cache's {sorted(expected)}; the residualisation design has "
            "changed and the inversion below would be wrong"
        )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--level-parquet", type=Path, default=_DEFAULT_LEVEL_PARQUET)
    p.add_argument("--residual-cache", type=Path, default=_DEFAULT_RESIDUAL_CACHE)
    p.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    args = p.parse_args()

    if not args.level_parquet.is_file():
        print(f"FAIL: level cohort parquet missing at {args.level_parquet}")
        return 1
    summary_path = args.residual_cache / "summary.json"
    if not summary_path.is_file():
        print(f"FAIL: residual cache summary missing at {summary_path}")
        return 1

    summary = json.loads(summary_path.read_text())
    if summary["target"] != RAW_COL:
        print(
            f"FAIL: residual cache at {args.residual_cache} residualised "
            f"{summary['target']!r}, not {RAW_COL!r}"
        )
        return 1
    axes = list(summary["axes"])
    n_folds = len(summary["per_fold"])
    print(f"[decline] residual cache: target={summary['target']} "
          f"axes={len(axes)} folds={n_folds} "
          f"n_subjects_cohort={summary['n_subjects_cohort']}")

    cohort = pd.read_parquet(args.level_parquet).reset_index(drop=True)
    cohort["ROSMAP_IndividualID"] = cohort["ROSMAP_IndividualID"].astype(str)
    if cohort["ROSMAP_IndividualID"].duplicated().any():
        print("FAIL: duplicate ROSMAP_IndividualID in the level cohort parquet")
        return 1
    print(f"[decline] level cohort: {len(cohort)} donors from {args.level_parquet}")

    design = _design_frame(cohort, axes)
    missing_axes = [a for a in axes if a not in design.columns]
    if missing_axes:
        print(f"FAIL: design columns absent after reconstruction: {missing_axes}")
        return 1
    X = design[axes].to_numpy(dtype=float)

    # Per-fold: attach the stored residual, then invert it back to the raw slope.
    resid_by_fold: dict[int, np.ndarray] = {}
    raw_by_fold: dict[int, np.ndarray] = {}
    for fold in range(n_folds):
        npz_path = args.residual_cache / f"residual_target_fold{fold}.npz"
        if not npz_path.is_file():
            print(f"FAIL: {npz_path} missing")
            return 1
        z = np.load(npz_path, allow_pickle=True)
        ids = [str(s) for s in z["subject_ids"]]
        target = np.asarray(z["target"], dtype=float)
        series = pd.Series(target, index=ids)
        absent = set(cohort["ROSMAP_IndividualID"]) - set(ids)
        if absent:
            print(
                f"FAIL: fold {fold} residual cache is missing "
                f"{len(absent)} cohort donor(s), e.g. {sorted(absent)[:5]}"
            )
            return 1
        resid = cohort["ROSMAP_IndividualID"].map(series).to_numpy(dtype=float)
        resid_by_fold[fold] = resid

        alpha = float(z["alpha"])
        beta = np.array([float(z[f"beta_{a}"]) for a in axes], dtype=float)
        raw_by_fold[fold] = resid + alpha + X @ beta
        n_finite = int(np.isfinite(resid).sum())
        print(f"[decline]   fold {fold}: residual finite for {n_finite} donors; "
              f"alpha={alpha:+.6f} beta_gpath={beta[0]:+.6f}")

    # The raw slope is a property of the donor, so five inversions parameterised by
    # five different fold fits must land on one number. A wrong reconstruction of
    # the design (wrong binarize policy, wrong fill, wrong column order) breaks this
    # because the folds' betas differ; that is what makes this a check and not a
    # restatement.
    stacked = np.vstack([raw_by_fold[f] for f in range(n_folds)])
    # The 48 donors without three dated visits are NaN in every fold, so the
    # column-wise nanmax/nanmin over them is an all-NaN slice. That is the cohort,
    # not a fault, so the warning is silenced rather than left to look like one.
    defined = np.isfinite(stacked).any(axis=0)
    spread = np.full(stacked.shape[1], np.nan, dtype=float)
    spread[defined] = (
        np.nanmax(stacked[:, defined], axis=0)
        - np.nanmin(stacked[:, defined], axis=0)
    )
    worst = float(np.nanmax(spread)) if defined.any() else np.nan
    print(f"[decline] cross-fold inversion agreement: max spread {worst:.3e} "
          f"over {int(np.isfinite(spread).sum())} donors "
          f"(tolerance {_FOLD_AGREEMENT_TOL:.0e})")
    if not np.isfinite(worst) or worst > _FOLD_AGREEMENT_TOL:
        print(
            "FAIL: the five per-fold inversions disagree, so the reconstructed "
            "design does not match the one the cache was built on. Do not write a "
            "raw-slope column from this."
        )
        return 1

    # Five agreeing inversions of one number; the mean is taken over the folds that
    # define it and left NaN where none do.
    raw = np.full(stacked.shape[1], np.nan, dtype=float)
    raw[defined] = np.nanmean(stacked[:, defined], axis=0)

    out = cohort.copy()
    out[RAW_COL] = raw
    for fold in range(n_folds):
        out[RESID_COL_FMT.format(fold=fold)] = resid_by_fold[fold]

    # Keep only donors whose slope exists. 3+ dated visits is the criterion the
    # residual cache already encodes as a finite target; a donor finite in one fold
    # is finite in all of them (the fit is applied to every row).
    keep = np.isfinite(out[RAW_COL].to_numpy(dtype=float))
    for fold in range(n_folds):
        col = out[RESID_COL_FMT.format(fold=fold)].to_numpy(dtype=float)
        if not np.array_equal(np.isfinite(col), keep):
            print(
                f"FAIL: fold {fold} residual is finite for a different donor set "
                "than the raw slope; the cohort is not well defined"
            )
            return 1
    out = out[keep].reset_index(drop=True)

    gpath = pd.to_numeric(out["gpath"], errors="coerce").to_numpy(dtype=float)
    n_both = int((np.isfinite(out[RAW_COL].to_numpy(float)) & np.isfinite(gpath)).sum())
    print(
        f"[decline] cohort with a defined slope: {len(out)} donors "
        f"(of {len(cohort)}); with gpath as well: {n_both}"
    )
    print(
        f"[decline] {RAW_COL}: mean {out[RAW_COL].mean():+.5f} "
        f"sd {out[RAW_COL].std(ddof=1):.5f} "
        f"[{out[RAW_COL].min():+.5f}, {out[RAW_COL].max():+.5f}]"
    )
    r_fold0 = float(
        np.corrcoef(
            out[RAW_COL].to_numpy(float),
            out[RESID_COL_FMT.format(fold=0)].to_numpy(float),
        )[0, 1]
    )
    print(
        f"[decline] Pearson(raw slope, fold-0 residualised slope) = {r_fold0:+.4f} "
        "over the same donors; the two columns are different estimands and the "
        "moderation run must name which one it used"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, engine="pyarrow", compression="snappy", index=False)
    print(f"[decline] wrote {len(out)} donors x {out.shape[1]} columns -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
