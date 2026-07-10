"""Permutation (chance) null for efficacy transport (Analysis 2, Phase 3, Task 3.2).

The transported predictor is ZERO-SHOT: it is fit on ROSMAP context only and never
sees a SEA-AD label, so the correct chance null permutes the OBSERVED SEA-AD
cognition ``y`` against the FIXED transported ``pred`` (no re-inference needed,
which makes the null cheap). Each of ``n >= 1000`` permutations recomputes Spearman
+ zero-shot R^2 + CV-recalibrated R^2, and the observed statistic is read against
its null with a one-sided (upper: better-than-chance == larger) add-one empirical p

    p = (1 + #{null_stat >= obs_stat}) / (n_perm + 1)

matching the add-one form in
``src/analysis/cohort_inference/per_method_perm_null.py`` (which floors p at
``1 / (n_perm + 1)``). This says "the transport ranks SEA-AD cognition better than
chance despite the domain shift" (design section 5.2).
"""
from __future__ import annotations

import numpy as np

from src.analysis.replication.transport_metrics import (
    _finite_pair,
    cv_recalibrated_r2,
    spearman,
    zero_shot_r2,
)

# A stable add-one empirical p needs a reasonable number of draws; the design
# (section 5.2 / Task 3.2) requires at least 1000 permutations.
_MIN_PERM = 1000


def _add_one_upper_p(null: np.ndarray, obs: float, n_perm: int) -> float:
    """One-sided (upper) add-one empirical p = (1 + #{null >= obs}) / (n_perm + 1).

    A better-than-chance transport has a LARGER statistic, so the upper tail is the
    exceedance region.

    Non-finite handling:
      - A non-finite OBSERVED statistic (e.g. a constant-prediction ensemble makes
        Spearman undefined) has no meaningful p and returns NaN. Returning 1/(n+1)
        instead would be the MOST-significant value, a false positive.
      - Non-finite null draws are counted AS exceedances (the conservative choice: it
        inflates p and so reduces false positives). The count is ``~(null < obs)``,
        so only a finite null strictly below obs is a non-exceedance; a null that is
        ``>= obs`` OR NaN is counted. For all-finite nulls this equals the plain
        ``sum(null >= obs)``.
    """
    obs = float(obs)
    if not np.isfinite(obs):
        return float("nan")
    count_ge = int(np.sum(~(np.asarray(null) < obs)))
    return (1 + count_ge) / (n_perm + 1)


def permutation_null(
    pred, y, n: int = 2000, seed: int = 0, n_splits: int = 5
) -> dict:
    """Chance null for a zero-shot transport: permute observed ``y`` vs fixed ``pred``.

    Non-finite (pred, y) pairs are dropped ONCE up front (so every permutation
    reuses the same finite subset); the observed ``y`` is then permuted ``n`` times
    against the fixed ``pred``, recomputing all three transport statistics per draw.

    Parameters
    ----------
    pred, y : array-like
        The FIXED transported predictions and the OBSERVED SEA-AD cognition.
    n : int
        Number of label permutations (``>= 1000``; raises otherwise).
    seed : int
        Seed for the permutation RNG AND for each draw's CV-recalibration KFold (the
        recalibration fold structure is held fixed across permutations so only the
        label permutation varies).
    n_splits : int
        Folds for the per-draw CV-recalibrated R^2.

    Returns
    -------
    dict
        ``{n, n_perm, spearman_obs, spearman_null, spearman_p, zero_shot_r2_obs,
        zero_shot_r2_null, zero_shot_r2_p, cv_recal_r2_obs, cv_recal_r2_null,
        cv_recal_r2_p}``; each ``*_null`` is a length-``n`` array, each ``*_p`` an
        add-one upper empirical p.
    """
    if n < _MIN_PERM:
        raise ValueError(
            f"permutation_null requires n >= {_MIN_PERM} draws for a stable "
            f"add-one empirical p; got n={n}."
        )
    pred, y, m = _finite_pair(pred, y)

    obs_spearman = spearman(pred, y)
    obs_zero = zero_shot_r2(pred, y)
    obs_cv = cv_recalibrated_r2(pred, y, n_splits=n_splits, seed=seed)

    rng = np.random.default_rng(seed)
    null_spearman = np.empty(n, dtype=float)
    null_zero = np.empty(n, dtype=float)
    null_cv = np.empty(n, dtype=float)
    for i in range(n):
        # Permute the OBSERVED cognition; pred is fixed (the zero-shot predictor
        # does not depend on SEA-AD labels).
        y_perm = rng.permutation(y)
        null_spearman[i] = spearman(pred, y_perm)
        null_zero[i] = zero_shot_r2(pred, y_perm)
        null_cv[i] = cv_recalibrated_r2(pred, y_perm, n_splits=n_splits, seed=seed)

    return {
        "n": m,
        "n_perm": n,
        "spearman_obs": float(obs_spearman),
        "spearman_null": null_spearman,
        "spearman_p": _add_one_upper_p(null_spearman, obs_spearman, n),
        "zero_shot_r2_obs": float(obs_zero),
        "zero_shot_r2_null": null_zero,
        "zero_shot_r2_p": _add_one_upper_p(null_zero, obs_zero, n),
        "cv_recal_r2_obs": float(obs_cv),
        "cv_recal_r2_null": null_cv,
        "cv_recal_r2_p": _add_one_upper_p(null_cv, obs_cv, n),
    }


__all__ = ["permutation_null"]
