"""Two-sided p-value to signed z-statistic converter for cross-method consensus.

Standard genomics convention for meta-analysis input matrices: convert a
two-sided p and a known effect-direction sign into a signed z via
``z = sign * Phi^-1(1 - p / 2)``. Under this convention a positive effect
(sign=+1) at small p maps to a large positive z (upper-tail quantile),
matching the meta-analysis literature (Stouffer's method, METAL et al.).

Used by the audit pipeline to build the (n_methods, n_cells) z-matrix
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

    ``z_i = sign_i * Phi^-1(1 - p_i / 2)``. The upper-tail quantile
    argument ``1 - p / 2`` is clipped into ``[1e-15, 1 - 1e-15]`` before
    the inverse-Gaussian-CDF call so that p exactly 0 (or subnormal)
    does not collapse the argument to 1.0 exactly (which yields +inf).
    Convention: small p with positive sign yields large positive z
    (upper-tail quantile), matching the standard meta-analysis genomics
    convention.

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
    upper_tail_arg = 1.0 - np.asarray(p_values, dtype=np.float64) / 2.0
    upper_tail_arg = np.clip(upper_tail_arg, 1e-15, 1.0 - 1e-15)
    return sign * scipy.stats.norm.ppf(upper_tail_arg)
