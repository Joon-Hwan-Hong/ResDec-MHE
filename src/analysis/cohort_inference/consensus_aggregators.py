"""Six calibrated p-value aggregators for cross-method consensus.

This module implements vectorized batch versions of:

- :func:`cct_batch` -- Cauchy combination test (Liu & Xie 2020 *JASA*
  PMID:33012899; STAAR ACAT R impl).
- :func:`rra` -- Robust Rank Aggregation (Kolde 2012 *Bioinformatics*
  PMID:22247279; RobustRankAggreg R impl).
- :func:`ebm_per_cell` -- Empirical Brown's Method (Poole 2016
  *Bioinformatics* PMC5013915; IlyaLab Python source). Uses Brown 1975 /
  Kost-McDermott 2002 var-of-chi^2 formula with the **corrected
  coefficient 2** (NOT 4) on the upper-triangle sum, since
  ``np.triu(cov, k=1)`` already gives the upper triangle exactly once.
- :func:`minp_batch` -- Tippett MinP (classical).
- :func:`mcm_batch` -- CCT-MinP-CCT sandwich (Nikolitsa & Bagos 2025 *BMC
  Bioinformatics* PMID:40253343).
- :func:`hmp_batch` -- Harmonic Mean P-value (Wilson 2019 *PNAS*
  PMID:30610179). **SENSITIVITY-only per Goeman et al. 2019 PMID:31662466**:
  the FWER claim is weak, not strong, under arbitrary dependence.

All inputs/outputs are NumPy arrays operating over an
``(n_cells, n_methods)`` p-value matrix (or ``(n_cells, n_methods)``
z-statistic matrix in the case of EBM). Empty inputs raise ``ValueError``.

``metacp`` import status: NOT available in this environment. All six
aggregators use the manual fallback implementations documented in the
plan spec.

HMP cross-validation note (2026-05-08): the implementation matches R
``harmonicmeanp::p.hmp`` (R harmonicmeanp 3.0.1 + FMStable) to
floating-point precision under SciPy's S0 (Nolan-0) parameterization.
The plan code (line 888) had confusing variable naming ``L = M /
(1/p).sum()`` (so plan ``L`` is the harmonic mean), with ``mu = log(L)
+ ...``. The actual R harmonicmeanp source uses ``location = log(L) +
O.874`` where ``L = length(p)`` (number of tests, NOT the harmonic
mean) and the CDF input is ``1/HMP``. This implementation uses
``log(M)`` for the location and ``1/HMP`` for the CDF input, matching R
exactly.
"""
from __future__ import annotations

import numpy as np
import scipy.special
import scipy.stats
from numpy.typing import NDArray
from scipy.stats import beta as scipy_beta
from scipy.stats import levy_stable, rankdata

__all__ = [
    "cct_batch",
    "ebm_per_cell",
    "hmp_batch",
    "mcm_batch",
    "minp_batch",
    "rra",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pcauchy(t: NDArray) -> NDArray:
    """Standard Cauchy CDF: ``F(t) = 0.5 + arctan(t) / pi``.

    Used inside :func:`cct_batch` to convert the combined Cauchy statistic
    back to a p-value.
    """
    return 0.5 + np.arctan(t) / np.pi


# ---------------------------------------------------------------------------
# CCT (Cauchy combination test)
# ---------------------------------------------------------------------------


def cct_batch(
    p_matrix: NDArray, weights: NDArray | None = None
) -> NDArray:
    """Cauchy combination test, vectorized over (n_cells, n_methods).

    Reference: Liu & Xie 2020 *JASA* PMID:33012899 (CCT); STAAR ACAT R
    package as cross-reference.

    Implementation safeguards:

    - Subnormal lower clip at ``1e-300``: protects ``np.tan(pi*(0.5 - p))``
      from arbitrary-precision underflow. The Laurent-series safeguard
      below is the primary fix for tiny ``p``; the clip is a defence-in-
      depth for inputs that pass through the safeguard branch (e.g.,
      identically-zero p), which can occur with subnormal float64.
    - Small-p safeguard: when ``p_i < 1e-15``, ``tan(pi*(0.5 - p_i))``
      saturates / overflows. Substitute the Laurent-series limit
      ``tan(pi*(0.5 - p)) ~ 1/(pi*p)`` so the term becomes
      ``(w_i / p_i) / pi``.
    - Large-T overflow safeguard: when the combined statistic ``T > 1e15``,
      ``1 - F_Cauchy(T) ~ 1/(pi*T)`` so the combined p becomes
      ``(1/T) / pi``.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` matrix of method-wise p-values.
    weights
        Length-``n_methods`` non-negative weights. Defaults to uniform
        ``1/n_methods``. Internally normalized to sum to 1. Pass to
        emphasize a subset of methods or down-weight a known-noisy
        method; keep ``None`` for the unweighted Liu & Xie 2020 default.

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty (size 0).
    """
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    # Lower clip 1e-300 (subnormal-safe) + upper clip (1 - 1e-15);
    # asymmetric bounds match the symmetric tan() safeguard branch in the
    # next block. EBM uses a tighter 1e-15 clip on the chi-squared term;
    # the looser clip here exists because the small-p safeguard already
    # handles p << 1e-15 analytically, while EBM does not.
    p = np.clip(p_matrix, 1e-300, 1 - 1e-15)
    n_methods = p.shape[1]
    if weights is None:
        weights = np.ones(n_methods)
    w = weights / weights.sum()

    # Small-p safeguard (vectorized).
    is_small = p < 1e-15
    safe_term = np.where(
        is_small,
        (w / np.maximum(p, 1e-300)) / np.pi,
        np.tan((0.5 - p) * np.pi) * w,
    )
    T = safe_term.sum(axis=1)

    # Large-T overflow safeguard (vectorized).
    p_combined = np.where(
        T > 1e15,
        (1.0 / np.maximum(T, 1e-300)) / np.pi,
        1.0 - _pcauchy(T),
    )
    return p_combined


# ---------------------------------------------------------------------------
# RRA (Robust Rank Aggregation, Kolde 2012)
# ---------------------------------------------------------------------------


def rra(p_matrix: NDArray, n: int | None = None) -> NDArray:
    """Robust Rank Aggregation per Kolde 2012 *Bioinformatics* PMID:22247279.

    Reference R implementation: ``RobustRankAggreg::rhoScores``.

    Procedure (per cell, vectorized over cells):

    1. Compute 1-indexed ranks of each method's p-values via
       :func:`scipy.stats.rankdata`.
    2. Normalize by ``n`` (cell-axis length) -> normalized ranks in
       ``(0, 1]``.
    3. For each cell, sort the per-method normalized ranks ascendingly.
    4. For each ``k in [0, M)``, compute the Beta order-statistic tail
       probability ``Beta(k+1, M-k).cdf(rank_sorted[k])``.
    5. Take the per-cell minimum across ``k``, then Bonferroni-correct
       across the M order statistics: ``min(M * p_min, 1.0)``.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.
    n
        Optional override for the rank-normalization denominator. Defaults
        to ``p_matrix.shape[0]`` (the number of cells).

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty.
    """
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    n = n or p_matrix.shape[0]
    M = p_matrix.shape[1]
    # rankdata per method column -> (M, n_cells)
    norm_ranks = np.array(
        [rankdata(p_matrix[:, m]) / n for m in range(M)]
    )
    # Sort ascending per cell across the M method axis -> (M, n_cells)
    norm_ranks_sorted = np.sort(norm_ranks, axis=0)
    # Per k, Beta(k+1, M-k).cdf(rank_sorted[k]) -> (M, n_cells)
    p_per_k = np.array(
        [
            scipy_beta(k + 1, M - k).cdf(norm_ranks_sorted[k])
            for k in range(M)
        ]
    )
    p_min = p_per_k.min(axis=0)
    return np.minimum(M * p_min, 1.0)


# ---------------------------------------------------------------------------
# EBM (Empirical Brown's Method, Poole 2016)
# ---------------------------------------------------------------------------


def ebm_per_cell(z_matrix: NDArray, cov_matrix: NDArray) -> NDArray:
    """Empirical Brown's Method per cell (Poole 2016 PMC5013915).

    Reference Python implementation: IlyaLab ``EmpiricalBrownsMethod``.

    Per cell, combines per-method z-scores using the cross-method
    covariance estimated from the ECDF-transformed z-matrix
    (:func:`src.analysis.cohort_inference.cov_estimator.estimate_method_covariance`).

    The per-cell combined statistic uses Fisher-style ``chi^2_obs = -2 *
    sum(log(p_i))`` scaled by ``c = var(chi^2) / (4M)`` and compared to a
    chi-squared distribution with ``df = 8 * M^2 / var(chi^2)`` degrees of
    freedom. Brown 1975 / Kost-McDermott 2002 give::

        var(chi^2) = 4M + 2 * sum_{i<j} (3.25 + 0.75 * rho_ij) * rho_ij

    Critical fix from prior Tier-A/B audit: the coefficient on the upper-
    triangle sum is **2** (NOT 4) because ``np.triu(cov, k=1)`` already
    gives the strict upper triangle exactly once, so no double-counting is
    needed.

    Parameters
    ----------
    z_matrix
        ``(n_cells, n_methods)`` z-statistic matrix. Methods that emit
        only p-values must use :func:`signed_normal_quantile` to produce a
        signed z first.
    cov_matrix
        ``(n_methods, n_methods)`` covariance matrix from the ECDF-
        transformed z-matrix. NaN entries are sanitized to 0.0.

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values.

    Raises
    ------
    ValueError
        If ``z_matrix`` is empty, or if the computed ``var(chi^2)`` is
        non-positive (indicating a degenerate covariance matrix).
    """
    if z_matrix.size == 0:
        raise ValueError("empty z_matrix")
    cov_safe = np.nan_to_num(cov_matrix, nan=0.0)
    M = z_matrix.shape[1]
    # Strict upper triangle of cov (each i<j pair appears exactly once).
    cov_upper = np.triu(cov_safe, k=1)
    # Coefficient is 2, NOT 4 -- np.triu(cov, k=1) already yields the
    # strict upper triangle once; no double-counting correction needed.
    var_chi2 = 4 * M + 2 * (cov_upper * (3.25 + 0.75 * cov_upper)).sum()
    if var_chi2 <= 0:
        raise ValueError(
            f"EBM var(chi^2) <= 0 ({var_chi2}); covariance matrix invalid"
        )
    df = 8 * M ** 2 / var_chi2
    c = var_chi2 / (4 * M)
    # clip z to avoid 1-Phi(|z|) = 0 in subnormal range (>=38 sigma; p < 1e-300)
    z_clipped = np.clip(z_matrix, -38, 38)
    p_from_z = 2 * (1 - scipy.stats.norm.cdf(np.abs(z_clipped)))
    # Tighter symmetric clip 1e-15 here (vs CCT's 1e-300 lower bound):
    # log(1e-15) = -34.5 keeps chi2_obs finite, while CCT's analytical
    # safeguard for p < 1e-15 means it can tolerate the looser clip.
    p_clipped = np.clip(p_from_z, 1e-15, 1 - 1e-15)
    chi2_obs = -2 * np.log(p_clipped).sum(axis=1)
    return 1 - scipy.stats.chi2.cdf(chi2_obs / c, df)


# ---------------------------------------------------------------------------
# MinP (Tippett)
# ---------------------------------------------------------------------------


def minp_batch(p_matrix: NDArray) -> NDArray:
    """Tippett MinP combined p-value: ``1 - (1 - p_min)^M`` per cell.

    The classical Tippett rule under independence; conservative under
    positive dependence and anti-conservative under negative dependence.
    Reported alongside the calibrated aggregators (CCT/RRA/EBM/MCM/HMP)
    as a baseline reference per the plan spec.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty.
    """
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    M = p_matrix.shape[1]
    p_min = p_matrix.min(axis=1)
    return 1 - (1 - p_min) ** M


# ---------------------------------------------------------------------------
# MCM (CCT-MinP-CCT sandwich, Nikolitsa & Bagos 2025)
# ---------------------------------------------------------------------------


def mcm_batch(
    p_matrix: NDArray,
    *,
    n_repeats: int = 10,
    seed: int = 42,
) -> NDArray:
    """CCT-MinP-CCT sandwich aggregator per Nikolitsa & Bagos 2025
    *BMC Bioinformatics* PMID:40253343.

    Recipe (per the paper's "MCM" definition):

    1. For each of ``n_repeats`` random splittings of the M methods into
       two roughly-equal halves, compute :func:`cct_batch` on each half
       independently (yielding two combined p-values per cell).
    2. Take the cell-wise MinP across the two halves.
    3. Combine the resulting ``n_cells x n_repeats`` p-value matrix via a
       final :func:`cct_batch` across the repeats axis.

    The repeated random splitting averages out the arbitrary choice of
    which methods land in which half, which is the core motivation of
    Nikolitsa & Bagos 2025 over a single CCT-MinP-CCT pass.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.
    n_repeats
        Number of independent random method-set splittings. Default 10
        per Nikolitsa & Bagos 2025 (PMID:40253343); the paper reports
        results stabilise around 10 splittings. Larger values trade
        runtime for tighter cell-wise variance.
    seed
        RNG seed for split reproducibility. Default 42.

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty.
    """
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    n_cells, n_methods = p_matrix.shape
    rng = np.random.default_rng(seed)
    # Edge case: M=1 -> no split possible; return p as-is.
    if n_methods == 1:
        return p_matrix[:, 0].copy()
    # Pre-allocate the (n_cells, n_repeats) MinP matrix.
    minp_per_repeat = np.empty((n_cells, n_repeats))
    half = n_methods // 2
    for r in range(n_repeats):
        idx = rng.permutation(n_methods)
        left = idx[:half]
        right = idx[half:]
        cct_left = cct_batch(p_matrix[:, left])
        cct_right = cct_batch(p_matrix[:, right])
        # Per-cell MinP across the two halves.
        stacked = np.column_stack([cct_left, cct_right])
        minp_per_repeat[:, r] = minp_batch(stacked)
    # Final CCT across the n_repeats axis.
    return cct_batch(minp_per_repeat)


# ---------------------------------------------------------------------------
# HMP (Wilson 2019, harmonic mean p)
# ---------------------------------------------------------------------------


def hmp_batch(p_matrix: NDArray) -> NDArray:
    """Harmonic Mean P-value combined statistic (Wilson 2019 PMID:30610179).

    Asymptotic null per Wilson 2019: under the Edgeworth expansion of the
    log-1/HMP statistic,

        1 / HMP ~ Landau(location, scale)

    where ``Landau`` is the standard skewed alpha=1, beta=1 stable
    distribution, with::

        location = log(M) + 1 + digamma(1) - log(2/pi)
        scale    = pi / 2

    and ``M`` is the number of tests being combined.

    SENSITIVITY-only caveat: Goeman et al. 2019 PMID:31662466 show that
    the FWER claim is weak (not strong) under arbitrary dependence.

    Implementation note: SciPy's :func:`scipy.stats.levy_stable` is set to
    parameterization ``S0`` (Nolan-0), which matches R's ``FMStable``
    ``pm=0`` parameterization used by ``harmonicmeanp::p.hmp``. Cross-
    validation against R harmonicmeanp 3.0.1 + FMStable 0.1-4 reproduces R
    output to floating-point precision.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.

    Returns
    -------
    NDArray
        Length-``n_cells`` vector of combined p-values, clipped to ``[0,
        1]``.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty.
    """
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    p = np.clip(p_matrix, 1e-300, 1 - 1e-15)
    M = p.shape[1]
    HMP = M / (1.0 / p).sum(axis=1)  # harmonic mean of p per cell
    digamma_1 = scipy.special.psi(1)
    # Wilson 2019 Eq. (1) location: log(L) + O.874 where L = M.
    mu = np.log(M) + 1 + digamma_1 - np.log(2 / np.pi)
    sigma = np.pi / 2
    inv_HMP = 1.0 / HMP
    # Force S0 (Nolan-0) parameterization to match R FMStable pm=0.
    # The default in modern SciPy is "S1"; switching to "S0" is essential
    # for the cross-validation against harmonicmeanp::p.hmp.
    prev_param = levy_stable.parameterization
    try:
        levy_stable.parameterization = "S0"
        p_combined = 1.0 - levy_stable.cdf(
            inv_HMP, alpha=1, beta=1, loc=mu, scale=sigma
        )
    finally:
        levy_stable.parameterization = prev_param
    return np.clip(p_combined, 0.0, 1.0)
