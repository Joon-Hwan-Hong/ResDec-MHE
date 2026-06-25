"""Pinning tests for the shared cohort-inference bootstrap/sign helpers.

Covers the two functions consolidated from per-method copies:

- :func:`empirical_two_sided_p` (was the byte-identical ``_empirical_p_two_sided``
  in formal_mediation + quantile_regression). This is a paper-reported p, so the
  Phipson-Smyth add-one floor and the empty-vector NaN case are pinned.
- :func:`consensus_sign` (was ``_consensus_sign`` in quantile_regression,
  re-inlined in five siblings). The exact zero -> +1.0 contract is pinned.
"""
from __future__ import annotations

import math

import numpy as np

from src.analysis.cohort_inference._bootstrap import empirical_two_sided_p
from src.analysis.cohort_inference._helpers import consensus_sign


def test_empirical_two_sided_p_known_value():
    """Pin the doubled-min-tail formula on a known vector.

    boot = [-3, -1, 2, 4, 5, 6, 7, 8]: n=8, p_lo_count=2, p_hi_count=6, so
    p = min(2 * (min(2, 6) + 1) / (8 + 1), 1) = min(6 / 9, 1) = 2/3.
    """
    boot = np.array([-3.0, -1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    p = empirical_two_sided_p(boot)
    assert math.isclose(p, 2.0 / 3.0, rel_tol=0.0, abs_tol=1e-15)


def test_empirical_two_sided_p_add_one_floor_no_smaller_tail():
    """Add-one (Phipson-Smyth) floor: no draws on the smaller tail still gives p>0.

    boot = [1, 2, 3, 4]: n=4, p_lo_count=0, p_hi_count=4, so
    p = min(2 * (0 + 1) / (4 + 1), 1) = min(2/5, 1) = 0.4, NOT 0.
    """
    boot = np.array([1.0, 2.0, 3.0, 4.0])
    p = empirical_two_sided_p(boot)
    assert p > 0.0
    assert math.isclose(p, 0.4, rel_tol=0.0, abs_tol=1e-15)


def test_empirical_two_sided_p_clamped_to_one():
    """A perfectly balanced vector saturates the doubled-min tail at 1.0.

    boot = [-1, 1]: n=2, p_lo_count=1, p_hi_count=1, so
    p = min(2 * (1 + 1) / (2 + 1), 1) = min(4/3, 1) = 1.0.
    """
    boot = np.array([-1.0, 1.0])
    p = empirical_two_sided_p(boot)
    assert p == 1.0


def test_empirical_two_sided_p_empty_vector_is_nan():
    """The empty (no finite bootstrap draws) vector must return NaN."""
    boot = np.array([], dtype=np.float64)
    p = empirical_two_sided_p(boot)
    assert math.isnan(p)


def test_consensus_sign_nonzero_passthrough():
    """Sign of a nonzero effect is the ordinary numpy sign as a float."""
    assert consensus_sign(2.5) == 1.0
    assert consensus_sign(-0.001) == -1.0


def test_consensus_sign_exact_zero_coerced_to_plus_one():
    """Exact-0 effect must coerce to +1.0 for the consensus-aggregator contract."""
    assert consensus_sign(0.0) == 1.0
    assert consensus_sign(-0.0) == 1.0
