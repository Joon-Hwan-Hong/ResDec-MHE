"""Two-sided p-value to signed z-statistic converter.

Standard genomics convention for meta-analysis input matrices: convert a
two-sided p and a known effect-direction sign into a signed z via
``z = sign * Phi^-1(p / 2)``.

Used by Task 23 audit pipeline to build the (n_methods, n_cells) z-matrix
consumed by :func:`src.analysis.cohort_inference.consensus_aggregators.ebm_per_cell`
and :func:`src.analysis.cohort_inference.cov_estimator.estimate_method_covariance`.
Methods that emit only a magnitude (no direction) use ``sign = +1``
uniformly per the EBM contract.
"""
from __future__ import annotations

import numpy as np
import scipy.stats
from numpy.typing import NDArray

__all__ = ["signed_normal_quantile"]


def signed_normal_quantile(p_values: NDArray, sign: NDArray) -> NDArray:
    """Convert two-sided p-values to signed z-statistics.

    ``z_i = sign_i * Phi^-1(p_i / 2)``. ``p_values`` is clipped to
    ``[1e-300, 1 - 1e-15]`` before the inverse-Gaussian-CDF call to avoid
    ``-inf`` / ``+inf``.

    Parameters
    ----------
    p_values
        Two-sided p-value array. Any shape; output mirrors input shape.
    sign
        Effect-direction sign array, broadcast-compatible with
        ``p_values``. Methods that emit only ``|effect|`` (no direction)
        should pass ``sign = +1`` uniformly.

    Returns
    -------
    NDArray
        Signed z-statistics, same shape as ``p_values``.
    """
    p_clipped = np.clip(p_values, 1e-300, 1 - 1e-15)
    return sign * scipy.stats.norm.ppf(p_clipped / 2)
