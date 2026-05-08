"""Tests for src/analysis/cohort_inference/consensus_aggregators.py.

The 6 calibrated p-value aggregators (CCT/RRA/EBM/MinP/MCM/HMP) are the
core of the cross-method consensus pipeline. Each test pins a specific
mathematical property: empty-input contracts, recovery of small p under
agreement, formula correctness vs. closed-form alternatives, and HMP
cross-validation against R harmonicmeanp.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2 as scipy_chi2
from scipy.stats import norm as scipy_norm

from src.analysis.cohort_inference.consensus_aggregators import (
    cct_batch,
    ebm_per_cell,
    hmp_batch,
    mcm_batch,
    minp_batch,
    rra,
)


# ---------------------------------------------------------------------------
# CCT (Cauchy combination test)
# ---------------------------------------------------------------------------


def test_cct_empty_raises():
    """Empty p_matrix must raise ValueError, not silently return []."""
    with pytest.raises(ValueError):
        cct_batch(np.empty((0, 0)))


def test_cct_recovers_small_p_correlated():
    """When all methods agree on a small p, CCT combined p must be small.

    Input: 1 cell with all M=4 methods reporting p=0.001. The Cauchy
    combination should yield p_comb <= 0.005 (well below any of the inputs
    in raw scale; the CCT lower-bound under perfect agreement scales near
    the input p but never exceeds it for a single coherent cell).
    """
    p = np.array([[0.001, 0.001, 0.001, 0.001]])  # (1, 4)
    out = cct_batch(p)
    assert out.shape == (1,)
    assert 0.0 <= out[0] <= 0.005, f"expected small CCT p, got {out[0]}"


def test_cct_small_p_safeguard():
    """A row containing p=1e-20 must not saturate; result must be finite.

    Without the small-p safeguard, ``tan(pi*(0.5 - 1e-20))`` overflows or
    becomes ``inf``. The safeguard branch ``(w/p)/pi`` keeps the term
    finite (~3.18e19/M).
    """
    p = np.array([[1e-20, 0.5, 0.5]])  # (1, 3)
    out = cct_batch(p)
    assert np.isfinite(out[0]), f"expected finite CCT p with 1e-20 input, got {out[0]}"
    assert 0.0 <= out[0] <= 1.0


def test_cct_batch_with_uniform_weights_matches_unweighted():
    """``weights = ones`` must produce the same result as the default branch.

    The default branch builds a uniform weight vector internally; passing it
    explicitly must round-trip to the same combined p-values.
    """
    rng = np.random.default_rng(0)
    p_matrix = rng.uniform(0.001, 0.999, size=(20, 4))
    out_default = cct_batch(p_matrix)
    out_uniform = cct_batch(p_matrix, weights=np.ones(p_matrix.shape[1]))
    np.testing.assert_allclose(out_default, out_uniform, atol=1e-12)


def test_cct_batch_with_extreme_weight_dominates_p():
    """A method with overwhelmingly large weight should drive the combined p.

    Set up: 1 cell, 3 methods. Method 0 has p=0.001 with weight 1000;
    methods 1 and 2 have p=0.99 with weight 1. The combined p should be
    dominated by method 0 (very small) -- the unweighted CCT would be much
    larger because the two large-p methods would average in.
    """
    p = np.array([[0.001, 0.99, 0.99]])
    weights_extreme = np.array([1000.0, 1.0, 1.0])
    weights_uniform = np.ones(3)
    p_extreme = float(cct_batch(p, weights=weights_extreme)[0])
    p_uniform = float(cct_batch(p, weights=weights_uniform)[0])
    # Extreme-weight result is much smaller than uniform-weight result.
    assert p_extreme < p_uniform, (
        f"extreme weight on small-p method should produce smaller combined p; "
        f"got {p_extreme=} vs {p_uniform=}"
    )
    assert p_extreme < 0.05, (
        f"with weight 1000 on p=0.001 method, combined p should be small; "
        f"got {p_extreme}"
    )


# ---------------------------------------------------------------------------
# RRA (Robust Rank Aggregation, Kolde 2012)
# ---------------------------------------------------------------------------


def test_rra_recovers_concordant_ranking():
    """When one cell has uniformly small p across all methods, RRA must
    return a small combined p for that cell.

    DGP: 5 cells x 3 methods. Cell 0 has p=[0.01, 0.01, 0.01]; other cells
    have p=[0.5, 0.5, 0.5]. Cell 0 is rank-1 in every method, so its
    normalized rank = 1/5 = 0.2 in every method, yielding a tail probability
    of Beta(1, 3).cdf(0.2) = 1 - 0.8^3 = 0.488 for the smallest order statistic
    -> p_min ~ 0.488 -> Bonferroni 3 * 0.488 -> capped at 1.0; that's not small
    enough. Instead use 50 cells with cell 0 the only small-p cell -> rank 1/50
    = 0.02 -> Beta(1,3).cdf(0.02) = 1 - 0.98^3 ~ 0.0588 -> Bonferroni 3 * 0.0588
    ~ 0.176 -> still not below 0.05. Use 100 cells -> 1/100 = 0.01 ->
    Beta(1,3).cdf(0.01) ~ 0.0297 -> Bonferroni ~ 0.089. Still not below 0.05.

    Better test: assert RRA p for cell 0 is much smaller than for cells with
    null p. Use 100 cells, cell 0 small in all 3, others null.
    """
    n_cells = 100
    n_methods = 3
    p = np.full((n_cells, n_methods), 0.5)
    p[0] = [0.001, 0.001, 0.001]  # small p at all methods
    out = rra(p)
    assert out.shape == (n_cells,)
    # Cell 0 should have RRA p smaller than median of other cells (which are at 0.5)
    other_cells_median = np.median(out[1:])
    assert out[0] < other_cells_median, (
        f"cell 0 (concordantly small) should have smaller rra_p; "
        f"got {out[0]:.4f} vs others median {other_cells_median:.4f}"
    )
    # Hard threshold: small under reasonable Bonferroni
    assert out[0] < 0.1, f"expected small rra_p for concordantly small cell, got {out[0]}"


def test_rra_empty_raises():
    """Empty p_matrix must raise ValueError."""
    with pytest.raises(ValueError):
        rra(np.empty((0, 0)))


# ---------------------------------------------------------------------------
# EBM (Empirical Brown's Method, Poole 2016)
# ---------------------------------------------------------------------------


def test_ebm_independent_methods_behaves_like_fisher():
    """Diagonal cov_matrix (independence) must reduce to Fisher's combined p.

    Under independence, var(chi^2) = 4M (Brown 1975); df = 8M^2/(4M) = 2M;
    c = 4M/(4M) = 1; chi2 ~ chi^2_{2M}. This is exactly Fisher's method.

    Test: M=3 methods, all z = 1.96 (so p ~ 0.05 each). Fisher: chi2 = -2 *
    sum(log(0.05)) = -2 * 3 * log(0.05) ~ 17.97. p_Fisher = 1 - chi2.cdf(17.97, df=6)
    ~ 0.0063. EBM with diagonal cov should match.
    """
    M = 3
    z_matrix = np.array([[1.96, 1.96, 1.96]])  # (1, M)
    cov_matrix = np.eye(M)  # independence
    p_ebm = ebm_per_cell(z_matrix, cov_matrix)
    # Reference: Fisher combined p for the same z's
    p_each = 2 * (1 - scipy_norm.cdf(np.abs(1.96)))  # ~ 0.05
    chi2_obs = -2 * 3 * np.log(p_each)
    p_fisher = 1 - scipy_chi2.cdf(chi2_obs, df=2 * M)
    assert np.isclose(p_ebm[0], p_fisher, atol=1e-6), (
        f"expected EBM under independence == Fisher; got EBM={p_ebm[0]}, "
        f"Fisher={p_fisher}"
    )


def test_ebm_cov_nan_handled():
    """NaN entries in cov_matrix must be replaced with 0 (no crash, no NaN out)."""
    M = 3
    z_matrix = np.array([[1.0, 1.0, 1.0]])
    cov_matrix = np.eye(M).copy()
    cov_matrix[0, 1] = np.nan
    cov_matrix[1, 0] = np.nan  # symmetric NaN
    out = ebm_per_cell(z_matrix, cov_matrix)
    assert np.isfinite(out[0]), f"NaN cov should be sanitized; got {out[0]}"
    assert 0.0 <= out[0] <= 1.0


def test_ebm_var_chi2_coefficient_is_2():
    """Verify the corrected coefficient of 2 (NOT 4) in the var(chi^2) formula.

    The plan spec line 842-844 says: var_chi2 = 4*M + 2 * sum(triu(cov, k=1) *
    (3.25 + 0.75 * triu(cov, k=1))). The coefficient is 2 not 4 because
    np.triu(cov, k=1) gives the upper triangle exactly once (no double-counting).

    Test design: M=3, set cov[0,1]=cov[1,0]=0.5 (one off-diagonal pair, both
    above and below diag are 0.5 by symmetry; the rest of off-diagonals are 0).
    np.triu(cov, k=1) gives the upper triangle which has [0,1]=0.5, [0,2]=0,
    [1,2]=0 -> sum_term = 0.5 * (3.25 + 0.75 * 0.5) = 0.5 * 3.625 = 1.8125.
    Expected var_chi2 = 4*3 + 2 * 1.8125 = 12 + 3.625 = 15.625.

    To indirectly verify the coefficient, we reverse-compute: with z_matrix all
    zeros, p_ebm should equal 1 - chi2.cdf(0 / c, df) = 1 - 0 = 1.
    Better: pick z_matrix giving known chi2_obs, compute c and df by hand
    using coefficient 2, and check p_ebm matches.
    """
    M = 3
    cov_matrix = np.eye(M)
    cov_matrix[0, 1] = 0.5
    cov_matrix[1, 0] = 0.5
    # Compute by hand using coefficient 2:
    cov_upper = np.triu(cov_matrix, k=1)
    var_chi2_coeff_2 = 4 * M + 2 * (cov_upper * (3.25 + 0.75 * cov_upper)).sum()
    df_expected = 8 * M ** 2 / var_chi2_coeff_2
    c_expected = var_chi2_coeff_2 / (4 * M)
    # Pick z such that p=0.05 for each of M methods -> chi2_obs = -2 * 3 * log(0.05)
    z_matrix = np.array([[1.96, 1.96, 1.96]])
    p_each = 2 * (1 - scipy_norm.cdf(1.96))
    chi2_obs = -2 * M * np.log(p_each)
    expected_p = 1 - scipy_chi2.cdf(chi2_obs / c_expected, df=df_expected)
    out = ebm_per_cell(z_matrix, cov_matrix)
    assert np.isclose(out[0], expected_p, atol=1e-6), (
        f"EBM result {out[0]} does not match coefficient-2 hand calc {expected_p}"
    )
    # Sanity: with coefficient 4 (BUG), var_chi2 would be 4*3 + 4*1.8125 = 19.25
    # giving a different (smaller-c, smaller-df) p. Check those don't match.
    var_chi2_buggy = 4 * M + 4 * (cov_upper * (3.25 + 0.75 * cov_upper)).sum()
    df_buggy = 8 * M ** 2 / var_chi2_buggy
    c_buggy = var_chi2_buggy / (4 * M)
    p_buggy = 1 - scipy_chi2.cdf(chi2_obs / c_buggy, df=df_buggy)
    assert not np.isclose(out[0], p_buggy, atol=1e-6), (
        f"EBM result {out[0]} matches the BUGGY coefficient-4 result {p_buggy}; "
        f"the implementation has the wrong coefficient."
    )


# ---------------------------------------------------------------------------
# MinP (Tippett)
# ---------------------------------------------------------------------------


def test_minp_correctness():
    """MinP combined p = 1 - (1 - p_min)^M per cell."""
    p = np.array([[0.05, 0.5, 0.7], [0.001, 0.5, 0.99]])
    M = p.shape[1]
    p_min = p.min(axis=1)
    expected = 1 - (1 - p_min) ** M
    out = minp_batch(p)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_minp_empty_raises():
    """Empty p_matrix must raise ValueError."""
    with pytest.raises(ValueError):
        minp_batch(np.empty((0, 0)))


# ---------------------------------------------------------------------------
# MCM (CCT-MinP-CCT sandwich, Nikolitsa & Bagos 2025)
# ---------------------------------------------------------------------------


def test_mcm_in_unit_interval():
    """MCM result must be in [0, 1] for all cells."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=(20, 4))
    out = mcm_batch(p)
    assert out.shape == (20,)
    assert (out >= 0).all() and (out <= 1).all()


def test_mcm_recovers_small_p_under_concordance():
    """When all methods agree on small p, MCM should be small."""
    p = np.array([[0.001, 0.001, 0.001, 0.001, 0.001, 0.001]])  # 6 methods, all small
    out = mcm_batch(p)
    assert out[0] < 0.1, f"expected small MCM p under concordance, got {out[0]}"


def test_mcm_empty_raises():
    """Empty p_matrix must raise ValueError."""
    with pytest.raises(ValueError):
        mcm_batch(np.empty((0, 0)))


# ---------------------------------------------------------------------------
# HMP (Wilson 2019, harmonic mean p)
# ---------------------------------------------------------------------------


# Cross-validation against R harmonicmeanp::p.hmp computed via R 4.5.2 +
# harmonicmeanp 3.0.1 + FMStable. R values snapshotted 2026-05-08 as a one-off
# (rpy2 not installed; called R directly). The plan-listed expected values
# (0.0327, 0.5, 0.0117, 0.0625) appear to be guesses; the actual R values are
# below. SciPy's levy_stable matches R's pEstable to floating-point precision
# under the S0 (Nolan-0) parameterization.
HMP_FIXTURES = [
    # (input p-vector, expected hmp p-value from R, tolerance)
    (np.array([0.01, 0.05, 0.1]), 0.02587591, 1e-5),
    (np.array([0.5, 0.5, 0.5]), 0.6302631, 1e-5),
    (np.array([0.001, 0.5, 0.5, 0.5]), 0.004087894, 1e-5),
    (np.array([0.05, 0.05, 0.05, 0.05]), 0.06252948, 1e-5),
]


def test_hmp_matches_r_harmonicmeanp_fixtures():
    """Cross-validate HMP against R harmonicmeanp::p.hmp.

    Critical investigation finding (2026-05-08): the plan code (line 888) had
    confusing variable naming ``L = M / (1/p).sum()`` (so plan ``L`` is the
    harmonic mean), with ``mu = log(L) + 1 + digamma(1) - log(2/pi)``. The
    actual R harmonicmeanp source uses ``location = log(L) + O.874`` where
    ``L = length(p)`` (number of tests, NOT the harmonic mean) and the CDF
    input is ``1/HMP``. The implementation below uses log(M) for the
    location and 1/HMP for the CDF input, matching R exactly under the S0
    (Nolan-0) parameterization.
    """
    for p_in, expected, tol in HMP_FIXTURES:
        hmp_p = float(hmp_batch(p_in.reshape(1, -1))[0])
        assert abs(hmp_p - expected) < tol, (
            f"HMP({p_in}) = {hmp_p:.6f}, expected {expected:.6f} +/- {tol}"
        )


def test_hmp_empty_raises():
    """Empty p_matrix must raise ValueError."""
    with pytest.raises(ValueError):
        hmp_batch(np.empty((0, 0)))


def test_hmp_unit_interval():
    """HMP result must be in [0, 1] for all cells."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=(20, 4))
    out = hmp_batch(p)
    assert (out >= 0).all() and (out <= 1).all()
