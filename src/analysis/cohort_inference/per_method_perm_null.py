"""Per-method permutation empirical null for attribution-based methods.

For each per-subject attribution NPZ, shuffle the (resilient, vulnerable)
labels N_perm times, recompute a per-(CT, gene) effect via a method-specific
``effect_statistic`` callable, and report empirical p =
(# shuffles with |effect_shuffled| >= |effect_observed|) / N_perm.

The ``effect_statistic`` callable is parameterized so each calling context
can supply the appropriate per-method effect summary (signed mean for signed
attributions, mean-abs for unsigned attentions/CCC, etc.). The default
``np.abs(...).mean(axis=0)`` is a sensible fallback but is wrong for
sign-meaningful methods (signed Captum IG, signed attention) — use a
signed effect_statistic in those cases via the dispatch table in the runner.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray


EffectStatistic = Callable[[NDArray], NDArray]


def _signed_mean(arr: NDArray) -> NDArray:
    """Default signed effect statistic: mean across the subject axis (axis 0)."""
    return arr.mean(axis=0)


def _abs_mean(arr: NDArray) -> NDArray:
    """Mean of absolute attribution across the subject axis."""
    return np.abs(arr).mean(axis=0)


def compute_per_method_perm_null(
    *,
    attribution: NDArray,
    subject_ids: list[str],
    resilient_ids: list[str],
    vulnerable_ids: list[str],
    effect_statistic: EffectStatistic = _abs_mean,
    n_perm: int = 100,
    seed: int = 42,
    n_jobs: int = 4,
) -> NDArray:
    """Returns empirical p-values per (CT, gene) (or per (CT,) for 2D inputs).

    Parameters
    ----------
    attribution
        Per-subject attribution array. Shape: (n_subj, n_ct[, n_gene]). The
        ``effect_statistic`` callable is applied to subsets of axis 0.
    subject_ids
        Length-n_subj subject id list aligned to attribution rows.
    resilient_ids, vulnerable_ids
        Pre-computed splitter outputs. Subjects not present in ``subject_ids``
        are dropped silently (caller's responsibility to log if needed).
    effect_statistic
        Callable mapping a sub-array (n_subj_subset, n_ct[, n_gene]) to a
        per-(CT[, gene]) statistic. Default ``np.abs(...).mean(axis=0)``;
        callers should pass a signed mean for signed-attribution methods.
    n_perm
        Number of label shuffles.
    seed
        RNG seed; per-bootstrap seed = seed + i for reproducibility.
    n_jobs
        joblib parallel workers. Default 4 to avoid contention with concurrent
        Tier-A tmux sessions.

    Returns
    -------
    Empirical p-value array, shape matches the per-cell axes of the input
    attribution (``attribution.shape[1:]``). Add-one floor: minimum p =
    1 / (n_perm + 1).
    """
    subj_to_idx = {str(s): i for i, s in enumerate(subject_ids)}
    res_idx = np.array(
        [subj_to_idx[s] for s in resilient_ids if s in subj_to_idx], dtype=int,
    )
    vul_idx = np.array(
        [subj_to_idx[s] for s in vulnerable_ids if s in subj_to_idx], dtype=int,
    )
    if res_idx.size < 2 or vul_idx.size < 2:
        # Not enough subjects to compute a meaningful permutation null.
        return np.full(attribution.shape[1:], 1.0)

    obs_diff = effect_statistic(attribution[res_idx]) - effect_statistic(attribution[vul_idx])
    obs_abs = np.abs(obs_diff)

    pool_idx = np.concatenate([res_idx, vul_idx])
    n_res = res_idx.size

    def _one_iter(rng_seed: int) -> NDArray:
        rng = np.random.default_rng(rng_seed)
        shuffled = pool_idx.copy()
        rng.shuffle(shuffled)
        s_res = shuffled[:n_res]
        s_vul = shuffled[n_res:]
        d = effect_statistic(attribution[s_res]) - effect_statistic(attribution[s_vul])
        return (np.abs(d) >= obs_abs).astype(np.int32)

    counts = Parallel(n_jobs=n_jobs)(
        delayed(_one_iter)(seed + i) for i in range(n_perm)
    )
    counts_arr = np.stack(counts)
    p_emp = (counts_arr.sum(axis=0) + 1) / (n_perm + 1)
    return p_emp
