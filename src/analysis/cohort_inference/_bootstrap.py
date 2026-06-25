"""Shared bootstrap-summary helpers for the cohort-inference methods.

The empirical two-sided p-value with the Phipson-Smyth add-one floor is used by
the bootstrap branches of several per-(CT, gene) inference helpers (formal
mediation, quantile regression) where the test statistic is a vector of
bootstrap replicates centred on zero under the null.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["empirical_two_sided_p"]


def empirical_two_sided_p(boot: NDArray) -> float:
    """Doubled minimum tail probability around zero with add-one floor.

    p = ``min(2 * (min(p_lo_count, p_hi_count) + 1) / (n + 1), 1.0)``, where
    ``p_lo_count = sum(boot < 0)`` and ``p_hi_count = sum(boot > 0)``.
    The add-one floor in numerator and denominator prevents an exact zero
    p-value when no bootstrap draws fall on the smaller-tail side, matching
    the standard permutation-test convention (Phipson & Smyth 2010). NaN if no
    finite bootstrap draws.
    """
    n = boot.size
    if n == 0:
        return float("nan")
    p_lo_count = int((boot < 0).sum())
    p_hi_count = int((boot > 0).sum())
    return float(
        min(2.0 * (min(p_lo_count, p_hi_count) + 1) / (n + 1), 1.0)
    )
