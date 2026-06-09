"""Cross-method covariance estimator via the ECDF transform.

Reference: Poole 2016 *Bioinformatics* PMC5013915 (Empirical Brown's
Method) and the IlyaLab Python implementation (``EmpiricalBrownsMethod``).

The ECDF transform is the empirical extension of Brown 1975's theoretical
Gaussian assumption: for each method's per-cell z-statistic row,
standardize, transform via ``W(x) = -2 * log(ECDF(x))``, then estimate
the cross-method covariance by :func:`numpy.cov` of the transformed
matrix. No bootstrap and no covariance-of-p-values; the ECDF transform
itself is the empirical surrogate.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from statsmodels.distributions.empirical_distribution import ECDF

__all__ = ["estimate_method_covariance"]


def estimate_method_covariance(z_matrix: NDArray) -> NDArray:
    """ECDF-transform cross-method covariance per Poole 2016 PMC5013915.

    Procedure (matches IlyaLab Python ``EmpiricalBrownsMethod``):

    1. For each method-row ``z_m`` of length ``n_cells``, compute its
       sample standard deviation ``std_m``. If ``std_m == 0`` (constant
       row), the corresponding row + column of the covariance is set to
       zero.
    2. Otherwise, standardize ``s_m = (z_m - mean) / std_m``, then apply
       Brown's transform ``W_m = -2 * log(ECDF_m(s_m))`` where ``ECDF_m``
       is the empirical CDF of ``s_m`` evaluated at its own values. The
       ECDF output is clipped to ``[1e-15, 1.0]`` before the log to avoid
       ``-inf``.
    3. ``cov_matrix = np.cov(W)`` over the transformed
       ``(n_methods, n_cells)`` matrix.

    Parameters
    ----------
    z_matrix
        ``(n_methods, n_cells)`` z-statistic matrix. Each row is one
        method's per-cell z; columns index cells.

    Returns
    -------
    NDArray
        ``(n_methods, n_methods)`` covariance matrix of the ECDF-
        transformed rows. Rows/columns of constant z (zero std) are zeroed
        out.
    """
    n_methods = z_matrix.shape[0]
    transformed = np.empty_like(z_matrix, dtype=np.float64)
    zero_std_rows: list[int] = []
    for m in range(n_methods):
        row = z_matrix[m]
        std = float(row.std())
        if std == 0:
            transformed[m] = 0.0
            zero_std_rows.append(m)
            continue
        s = (row - row.mean()) / std
        ecdf = ECDF(s)
        transformed[m] = -2 * np.log(np.clip(ecdf(s), 1e-15, 1.0))
    cov = np.cov(transformed)
    # np.cov on a row whose values are 0 returns variance 0, but the
    # off-diagonals against a non-zero-std row may still be a tiny non-zero
    # numeric artifact (e.g. cov(0-row, x) is mathematically 0 but np.cov
    # returns -0.0 cleanly). Force-zero those rows/columns to make the
    # contract explicit for downstream ebm_per_cell.
    for m in zero_std_rows:
        cov[m, :] = 0.0
        cov[:, m] = 0.0
    return cov
