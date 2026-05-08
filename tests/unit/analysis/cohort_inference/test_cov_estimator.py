"""Tests for src/analysis/cohort_inference/cov_estimator.py.

The ECDF-transform covariance estimator (Poole 2016 PMC5013915 IlyaLab
Python source) is the empirical extension of Brown 1975's theoretical
Gaussian assumption: standardize each method's z-statistic row, transform
via -2 * log(ECDF), then estimate the (n_methods, n_methods) covariance.
"""
from __future__ import annotations

import numpy as np

from src.analysis.cohort_inference.cov_estimator import estimate_method_covariance


def test_estimate_method_covariance_independent():
    """Independent z-rows -> off-diagonal entries near 0; diagonals nonzero."""
    rng = np.random.default_rng(0)
    n_cells = 1000
    n_methods = 4
    # Independent rows
    z_matrix = rng.standard_normal((n_methods, n_cells))
    cov = estimate_method_covariance(z_matrix)
    assert cov.shape == (n_methods, n_methods)
    # Diagonals: variance of -2*log(ECDF(s)) -> some positive value
    for m in range(n_methods):
        assert cov[m, m] > 0.0
    # Off-diagonals: should be near 0 (within sampling noise)
    off_diag_max = np.max(np.abs(cov - np.diag(np.diag(cov))))
    diag_mean = np.mean(np.diag(cov))
    assert off_diag_max < 0.3 * diag_mean, (
        f"off-diag max {off_diag_max:.4f} should be << diag mean {diag_mean:.4f} "
        f"under independence"
    )


def test_estimate_method_covariance_zero_std():
    """Row with zero variance -> corresponding row+col in cov is 0."""
    n_cells = 100
    z_matrix = np.zeros((3, n_cells))  # all rows constant
    z_matrix[0] = np.linspace(-1, 1, n_cells)  # row 0 has variance
    cov = estimate_method_covariance(z_matrix)
    assert cov.shape == (3, 3)
    # Rows 1 and 2 are zero-std -> their transformed rows are 0 -> cov rows/cols = 0
    assert cov[1, 1] == 0.0
    assert cov[2, 2] == 0.0
    assert cov[1, 0] == 0.0 and cov[0, 1] == 0.0
    assert cov[2, 0] == 0.0 and cov[0, 2] == 0.0
    assert cov[1, 2] == 0.0 and cov[2, 1] == 0.0
    # Row 0 has nonzero variance -> diagonal entry > 0
    assert cov[0, 0] > 0.0


def test_estimate_method_covariance_correlated():
    """Two perfectly-correlated rows -> their off-diagonal cov ~ their diagonals."""
    rng = np.random.default_rng(0)
    n_cells = 500
    base = rng.standard_normal(n_cells)
    z_matrix = np.stack([base, base, rng.standard_normal(n_cells)])  # rows 0,1 identical
    cov = estimate_method_covariance(z_matrix)
    # cov[0, 1] should be very close to cov[0, 0] (perfectly correlated rows)
    assert np.isclose(cov[0, 1], cov[0, 0], rtol=0.05), (
        f"perfectly-correlated rows should have cov[0,1] ~ cov[0,0]; "
        f"got {cov[0, 1]} vs {cov[0, 0]}"
    )
    # cov[0, 2] (independent row) should be much smaller than cov[0, 0]
    assert abs(cov[0, 2]) < 0.3 * cov[0, 0]
