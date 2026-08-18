"""Per-fold OLS residualization of cognition against pathology.

The cognitive residual at subject i is:
    target_i  =  cogn_global_i  -  E[cogn_global | pathology_i]
              =  cogn_global_i  -  (alpha + sum_k beta_k * pathology_k_i)

where (alpha, beta_k) are fit by OLS on the training subset only (per fold)
and applied to ALL subjects to compute the residual target.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def binarize_axes(
    df: pd.DataFrame,
    axes: Sequence[str],
    *,
    missing: str,
) -> pd.DataFrame:
    """Add a ``<axis>_bin`` present/absent column for each axis.

    Sparse pathology axes enter the co-pathology target as present/absent rather than as a
    continuous burden. Fitting a slope through a variable that is zero for 92% of subjects
    (hippocampal sclerosis, 8% prevalence) estimates a stage effect from almost no staged
    cases; a present/absent indicator estimates only the contrast the data supports.

    ``missing`` is REQUIRED and has no default. The two policies bias in opposite directions
    and the choice belongs to the caller:

    * ``"nan"`` - an unrecorded axis stays NaN, so the subject is handled downstream by an
      explicit missingness indicator rather than by an assumption.
    * ``"absent"`` - an unrecorded axis is treated as no pathology. **Measured on this cohort
      that is NOT neutral**: subjects whose ``dlbdx`` was never measured have median cognition
      -1.656 against -0.474 for those genuinely staged zero (n = 19 against 402,
      Mann-Whitney p = 0.000). Use only where the source genuinely means absent.

    Comparison is ``> 0`` rather than a truthiness test, so a negative sentinel code reads as
    absent rather than present.
    """
    if missing not in {"nan", "absent"}:
        raise ValueError(
            f"missing must be 'nan' or 'absent', got {missing!r}. There is no default: "
            "unmeasured is not the same as absent, and the choice must be explicit."
        )
    absent_cols = [a for a in axes if a not in df.columns]
    if absent_cols:
        raise KeyError(f"axes not in df: {absent_cols}")

    out = df.copy()
    for a in axes:
        col = out[a]
        b = (col > 0).astype(float)
        b[col.isna()] = 0.0 if missing == "absent" else np.nan
        out[f"{a}_bin"] = b
    return out


def missingness_indicators(
    df: pd.DataFrame,
    axes: Sequence[str],
    *,
    fill: float,
    return_names: bool = False,
):
    """Apply the missing-indicator method to each axis that HAS missing values.

    For each such axis this adds a ``<axis>_missing`` column and then fills that axis's missing
    entries with ``fill``. Both halves are required and are one method: an indicator ALONE does
    not keep the subject, because ``fit_pathology_residual`` drops rows with NaN in any axis and
    ``apply_residual`` propagates NaN into the target. Measured on the real 516-subject cohort,
    indicator-without-fill delivered n = 468 while advertising 516, and the six indicators were
    then constant zero inside the fit sample, so the design also carried six columns collinear
    with the intercept.

    This is how "unmeasured" enters the residualization as its own level rather than being coded
    as no pathology. Adopted as the primary missingness policy for the co-pathology target after
    all three constructions were compared: it keeps every subject, stays closest to the
    assumption-free complete-case reference (Pearson 0.9973 against imputation's 0.9889), and
    needs no imputation model.

    ``fill`` is REQUIRED and has no default, but its VALUE is arithmetically inert. Moving it from
    c to c' shifts the axis column by ``(c' - c) * indicator``, and the indicator is itself a
    column of the design, so the change is an invertible reparameterization: fitted values, every
    residual, and the coefficient on the axis are unchanged, and only the indicator's coefficient
    moves. That inertness is what distinguishes filling from coding unmeasured as absent, and it
    is asserted directly in the unit tests rather than left as a claim.

    An indicator is emitted ONLY for axes that actually have missing values. A fully observed axis
    would contribute a constant-zero column, which is collinear with the intercept and makes the
    residualization design rank-deficient.

    Pass the columns that actually ENTER the design, so a binarized sparse axis is passed as
    ``dlbdx_bin`` and not ``dlbdx``: filling the raw column would leave the derived column NaN and
    reintroduce the exact defect above.

    Returns the frame, or ``(frame, indicator_names)`` when ``return_names`` is set so the
    caller can extend its axis list without re-deriving which indicators exist.
    """
    absent_cols = [a for a in axes if a not in df.columns]
    if absent_cols:
        raise KeyError(f"axes not in df: {absent_cols}")

    out = df.copy()
    names: list[str] = []
    for a in axes:
        na = out[a].isna()
        if not na.any():
            continue
        name = f"{a}_missing"
        out[name] = na.astype(float)
        out[a] = out[a].astype(float).fillna(float(fill))
        names.append(name)
    return (out, names) if return_names else out


def fit_pathology_residual(
    df: pd.DataFrame,
    *,
    target: str,
    axes: Sequence[str],
) -> dict:
    """OLS-fit cogn ~ alpha + sum_k beta_k * pathology_k on `df`.

    Returns
    -------
    dict with:
        - "alpha": float - OLS intercept
        - "beta":  dict[axis_name -> float] - OLS slopes per axis
        - "axes":  list[str] - copy of input axes (for reproducibility)
        - "n_train": int - training-set size used for the fit
    """
    missing = [a for a in axes if a not in df.columns]
    if missing:
        raise KeyError(f"axes not in df: {missing}")
    if target not in df.columns:
        raise KeyError(f"target '{target}' not in df")

    df_clean = df.dropna(subset=[target] + list(axes))
    X = df_clean[list(axes)].to_numpy(dtype=float)
    y = df_clean[target].to_numpy(dtype=float)

    reg = LinearRegression()
    reg.fit(X, y)

    return {
        "alpha": float(reg.intercept_),
        "beta": {a: float(reg.coef_[i]) for i, a in enumerate(axes)},
        "axes": list(axes),
        "n_train": int(len(df_clean)),
    }


def apply_residual(
    df: pd.DataFrame,
    *,
    target: str,
    fit: dict,
) -> np.ndarray:
    """Apply the OLS fit to compute residuals for every row in `df`.

    Returns
    -------
    np.ndarray of shape (len(df),) - the residualized target.
    Subjects with NaN in `target` or in any axis produce NaN.
    """
    axes = fit["axes"]
    alpha = fit["alpha"]
    beta = fit["beta"]

    expected = np.full(len(df), alpha, dtype=float)
    for a in axes:
        col = df[a].to_numpy(dtype=float)
        expected = expected + beta[a] * col

    y = df[target].to_numpy(dtype=float)
    return y - expected
