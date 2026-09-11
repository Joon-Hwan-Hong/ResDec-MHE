"""Aggregate per-fold bootstrap draws by resampling FOLDS as well as donors within them.

Both seam scorers resample donors inside a fold and then average the per-fold draw arrays
elementwise. That aggregate carries within-fold donor variance and no between-fold component, so an
interval built from it is narrower than the design supports whenever the folds disagree. A two-stage
cluster bootstrap draws the folds with replacement first and then a donor resample within each drawn
fold, which is the instrument a five-fold design calls for.

Contrasts are differenced inside a draw, so every arm in a paired comparison has to be read at the
SAME (fold, donor-resample) pattern. `cluster_pattern` returns that pattern once and
`apply_pattern` reads any arm through it.
"""

from __future__ import annotations

import numpy as np


def cluster_pattern(
    n_folds: int, draws_per_fold: list[int], rng: np.random.Generator, n_out: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(folds, within)`, each `[n_out, n_folds]`, for a two-stage resample.

    `folds[b, j]` names which fold the j-th slot of draw b took, and `within[b, j]` which of that
    fold's donor resamples it read.
    """
    folds = rng.integers(0, n_folds, size=(n_out, n_folds))
    sizes = np.asarray(draws_per_fold)[folds]
    return folds, (rng.random(size=folds.shape) * sizes).astype(np.int64)


def apply_pattern(
    per_fold: list[np.ndarray], folds: np.ndarray, within: np.ndarray
) -> np.ndarray:
    """Read one arm's per-fold draws through a pattern and average over the fold slots."""
    stacked = np.stack([np.asarray(d, float) for d in per_fold])
    return stacked[folds, within].mean(axis=1)


def _usable(per_fold: list[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(d, float) for d in per_fold if np.asarray(d).size]


def cluster_aggregate(
    per_fold: list[np.ndarray], rng: np.random.Generator, n_out: int | None = None
) -> np.ndarray:
    """Draws of the fold-averaged statistic, resampling folds AND donors.

    A fold contributing no scorable draw is dropped from the pool rather than counted as zero.
    """
    pool = _usable(per_fold)
    if not pool:
        return np.array([])
    n_out = int(n_out if n_out is not None else max(len(d) for d in pool))
    folds, within = cluster_pattern(len(pool), [len(d) for d in pool], rng, n_out)
    return np.array([
        np.mean([pool[f][w] for f, w in zip(fr, wr)]) for fr, wr in zip(folds, within)
    ])


def cluster_aggregate_paired(
    per_fold: list[dict[str, np.ndarray]], rng: np.random.Generator, n_out: int | None = None
) -> dict[str, np.ndarray]:
    """The same two-stage resample, read by every key through ONE shared pattern.

    Keys whose per-fold arrays differ in length are truncated to the shortest, so a draw index means
    the same resample for every key.
    """
    keys = list(per_fold[0]) if per_fold else []
    usable = [d for d in per_fold if d and all(np.asarray(d[k]).size for k in keys)]
    if not usable or not keys:
        return {k: np.array([]) for k in keys}
    width = min(int(np.asarray(d[k]).size) for d in usable for k in keys)
    n_out = int(n_out if n_out is not None else width)
    folds, within = cluster_pattern(len(usable), [width] * len(usable), rng, n_out)
    return {
        k: apply_pattern([np.asarray(d[k], float)[:width] for d in usable], folds, within)
        for k in keys
    }


def within_fold_aggregate(per_fold: list[np.ndarray]) -> np.ndarray:
    """The elementwise fold average both scorers used, kept so its interval stays reproducible."""
    pool = _usable(per_fold)
    if not pool:
        return np.array([])
    n = min(len(d) for d in pool)
    return np.mean(np.stack([d[:n] for d in pool]), axis=0)
