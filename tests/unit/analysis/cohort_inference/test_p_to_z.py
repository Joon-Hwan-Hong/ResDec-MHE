"""Tests for src/analysis/cohort_inference/p_to_z.py.

Standard genomics convention: convert two-sided p-values to signed
z-statistics via ``z = sign * Phi^-1(p / 2)``. Used to build the
(n_methods, n_cells) z-matrix consumed by EBM.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm as scipy_norm

from src.analysis.cohort_inference.p_to_z import signed_normal_quantile


def test_signed_normal_quantile_matches_scipy():
    """For sign=+1, signed z must equal scipy.stats.norm.ppf(1 - p/2).

    Standard genomics meta-analysis convention: small p with sign=+1
    yields a large positive upper-tail quantile.
    """
    p = np.array([0.05, 0.01, 0.5, 0.99])
    sign = np.ones_like(p)
    z = signed_normal_quantile(p, sign)
    expected = scipy_norm.ppf(1 - p / 2)
    np.testing.assert_allclose(z, expected, atol=1e-12)


def test_signed_normal_quantile_small_p_positive_sign_yields_large_positive_z():
    """Small two-sided p with positive sign should yield large +z."""
    p = np.array([0.001])
    sign = np.array([1.0])
    z = signed_normal_quantile(p, sign)
    # Phi^{-1}(1 - 0.001/2) = Phi^{-1}(0.9995) ~ +3.29
    assert z[0] > 3.0, f"expected large positive z for small p; got {z[0]}"


def test_signed_normal_quantile_negative_sign():
    """sign=-1 must flip the sign of the result."""
    p = np.array([0.05, 0.01, 0.5])
    sign_pos = np.ones_like(p)
    sign_neg = -np.ones_like(p)
    z_pos = signed_normal_quantile(p, sign_pos)
    z_neg = signed_normal_quantile(p, sign_neg)
    np.testing.assert_allclose(z_neg, -z_pos, atol=1e-12)


def test_signed_normal_quantile_extreme_p_clipped():
    """p=0 or p=1 should be clipped to avoid -inf / inf."""
    p = np.array([0.0, 1.0])
    sign = np.array([1.0, 1.0])
    z = signed_normal_quantile(p, sign)
    assert np.all(np.isfinite(z)), f"z values must be finite after clipping; got {z}"
