"""Rank-forward transport metrics (Analysis 2, Phase 2, Task 2.4).

Efficacy transport under domain shift is reported rank-forward, NEVER as a naked
single R^2. The reporting priority (design section 4) is:

  (i)   Spearman rho (PRIMARY): rank agreement survives an assay-scale offset.
  (ii)  CV-recalibrated R^2: refit intercept + slope OUT-OF-FOLD (no optimism);
        the estimator comparable to the home CV R^2. Its CI is reported because
        ~80 donors is itself noisy.
  (iii) zero-shot R^2: the uncalibrated transfer, which can be negative under a
        scale shift.
  (iv)  ceiling fraction: transport R^2 / home CV R^2, ONLY when R^2 > 0.

Every metric drops non-finite (pred, y) pairs before computing (a NaN outcome is
dropped, never propagated), and ``report_bracket`` reports the ``n`` actually
used. Stats come from scipy / scikit-learn; no bespoke estimators.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import numpy as np
import scipy.stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

# HOME (in-ROSMAP) held-out CV R^2 constants, the ceiling references (design
# section 5.1 / MEMORY): the base standalone TabPFN CV R^2 and the full deep-stack
# CV R^2. The base arm's ceiling fraction divides by HOME_R2_BASE; the full-stack
# arm (Phase 4) divides by HOME_R2_FULL.
HOME_R2_BASE = 0.4189
HOME_R2_FULL = 0.4550

# The ceiling is a SOFT reference: the home R^2 is a held-out CV estimate, but the
# transport applies the fold ensemble EXTERNALLY to a different cohort, a related
# but different estimator, so their ratio is a soft anchor not a hard bound.
_CEILING_SOFT_RATIONALE = (
    "soft reference: the home R^2 is held-out CV, but the transport applies the "
    "5-fold ensemble externally to a different cohort (a related but different "
    "estimator), so the ceiling fraction is a soft anchor, not a hard bound "
    "(design section 5.1)."
)


def _finite_pair(pred, y) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (pred, y) restricted to positions finite in BOTH, plus the count.

    A non-finite prediction or outcome (e.g. a NaN cognition label) is dropped
    pairwise so it never propagates into a metric.
    """
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(y)
    return pred[mask], y[mask], int(mask.sum())


def spearman(pred, y) -> float:
    """Spearman rank correlation between ``pred`` and ``y`` (non-finite dropped).

    PRIMARY transport statistic: rank agreement is invariant to the cross-cohort
    assay-scale offset. Returns NaN when fewer than 2 finite pairs remain.
    """
    pred, y, n = _finite_pair(pred, y)
    if n < 2:
        return float("nan")
    return float(scipy.stats.spearmanr(pred, y)[0])


def zero_shot_r2(pred, y) -> float:
    """Uncalibrated R^2 = ``r2_score(y, pred)`` (non-finite dropped).

    Can be negative when the transported predictions carry the right ranking but
    the wrong scale/offset. Returns NaN when fewer than 2 finite pairs remain.
    """
    pred, y, n = _finite_pair(pred, y)
    if n < 2:
        return float("nan")
    return float(r2_score(y, pred))


def cv_recalibrated_r2(pred, y, n_splits: int = 5, seed: int = 0) -> float:
    """Out-of-fold recalibrated R^2 (non-finite dropped).

    Per fold a univariate ``LinearRegression`` (intercept + slope) is fit on the
    TRAIN split's ``pred -> y`` and used to predict the HELD-OUT split, so the
    recalibration parameters are never fit on the data they score (no optimism).
    The single R^2 is computed on the pooled out-of-fold predictions (stabler than
    averaging per-fold R^2 at this N). Returns NaN when fewer than ``n_splits``
    finite pairs remain.
    """
    pred, y, n = _finite_pair(pred, y)
    if n < max(2, n_splits):
        return float("nan")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    features = pred.reshape(-1, 1)
    oof = np.full(n, np.nan)
    for train_idx, test_idx in kf.split(features):
        lr = LinearRegression().fit(features[train_idx], y[train_idx])
        oof[test_idx] = lr.predict(features[test_idx])
    return float(r2_score(y, oof))


def ceiling_fraction(r2: float, home_r2: float) -> float:
    """Fraction of the HOME R^2 retained by the transport = ``r2 / home_r2``.

    Returns NaN when ``r2 <= 0`` (a ceiling fraction is only meaningful when the
    transport explains positive variance). ``home_r2`` is supplied by the caller
    (the HOME_R2 module constants are added in Phase 3).
    """
    if not np.isfinite(r2) or r2 <= 0:
        return float("nan")
    return float(r2 / home_r2)


def ceiling(r2: float, home_r2: float) -> dict:
    """Soft ceiling reference: the ceiling fraction tagged with its soft provenance.

    Wraps :func:`ceiling_fraction` and attaches ``soft=True`` plus a one-line
    rationale. The fraction is NaN when ``r2 <= 0`` (delegated to
    ``ceiling_fraction``), but the soft flag + rationale are always attached so the
    reference carries its own caveat. The base arm passes ``HOME_R2_BASE``; the
    full-stack arm (Phase 4) passes ``HOME_R2_FULL``.

    Returns
    -------
    dict
        ``{"fraction": ceiling_fraction(r2, home_r2), "soft": True,
        "rationale": <str>}``.
    """
    return {
        "fraction": ceiling_fraction(r2, home_r2),
        "soft": True,
        "rationale": _CEILING_SOFT_RATIONALE,
    }


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    pred,
    y,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``metric_fn(pred, y)`` (non-finite dropped).

    Resamples the finite (pred, y) pairs with replacement ``n_boot`` times,
    recomputes ``metric_fn`` each draw, and returns the ``ci``% percentile
    interval. Non-finite bootstrap statistics (degenerate resamples) are skipped.
    Returns ``(nan, nan)`` when fewer than 2 finite pairs remain.

    Caveat for the CV-recalibrated R^2: when ``metric_fn`` is
    ``cv_recalibrated_r2``, resampling pairs with replacement and then running the
    inner KFold can place a row and its duplicate on opposite sides of the
    recalibration train/test split, which mildly OPTIMISTICALLY biases the
    per-draw R^2, so that CI is approximate. The point estimate reported by
    ``report_bracket`` is computed on the un-resampled data and is leakage-free;
    only the interval width is affected.
    """
    pred, y, n = _finite_pair(pred, y)
    if n < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = metric_fn(pred[idx], y[idx])
        if np.isfinite(val):
            stats.append(val)
    if not stats:
        return (float("nan"), float("nan"))
    tail = (100.0 - ci) / 2.0
    lo = float(np.percentile(stats, tail))
    hi = float(np.percentile(stats, 100.0 - tail))
    return (lo, hi)


def report_bracket(
    pred,
    y,
    home_r2: float,
    n_boot: int = 2000,
    seed: int = 0,
    n_splits: int = 5,
) -> "OrderedDict[str, object]":
    """Assemble the rank-forward metric block for one transport bracket.

    Returns an ordered dict encoding the design's reporting priority: ``n`` used,
    then Spearman (PRIMARY) + its bootstrap CI, then CV-recalibrated R^2 + its
    bootstrap CI, then zero-shot R^2, then the ceiling fraction. The ceiling
    fraction is computed on the ZERO-SHOT R^2, NOT the CV-recalibrated R^2: the
    home number (0.4189 / 0.4550) is itself a plain un-recalibrated
    ``r2_score(y_val, mean)`` (compute_outer.py), so the apples-to-apples
    numerator is the un-recalibrated SEA-AD held-out R^2 = zero-shot. It is NaN
    unless the zero-shot R^2 > 0.
    """
    pred, y, n = _finite_pair(pred, y)

    def _cv_recal(p, t):
        return cv_recalibrated_r2(p, t, n_splits=n_splits, seed=seed)

    rho = spearman(pred, y)
    rho_ci = bootstrap_ci(spearman, pred, y, n_boot=n_boot, seed=seed)
    cv_recal = _cv_recal(pred, y)
    cv_recal_ci = bootstrap_ci(_cv_recal, pred, y, n_boot=n_boot, seed=seed)
    zero_shot = zero_shot_r2(pred, y)
    ceiling = ceiling_fraction(zero_shot, home_r2)

    return OrderedDict(
        [
            ("n", n),
            ("spearman", rho),
            ("spearman_ci", rho_ci),
            ("cv_recal_r2", cv_recal),
            ("cv_recal_r2_ci", cv_recal_ci),
            ("zero_shot_r2", zero_shot),
            ("ceiling_fraction", ceiling),
        ]
    )


__all__ = [
    "HOME_R2_BASE",
    "HOME_R2_FULL",
    "spearman",
    "zero_shot_r2",
    "cv_recalibrated_r2",
    "ceiling_fraction",
    "ceiling",
    "bootstrap_ci",
    "report_bracket",
]
