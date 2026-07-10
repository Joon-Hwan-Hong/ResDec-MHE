"""Tests for ``src/analysis/replication/transport_permutation_null.py`` (Task 3.2).

The transported predictor is zero-shot (fit on ROSMAP context, never sees a SEA-AD
label), so the chance null PERMUTES the observed SEA-AD cognition ``y`` against the
FIXED transported ``pred``. Each of n >= 1000 draws recomputes Spearman + zero-shot
R^2 + CV-recalibrated R^2; the observed is read against the null with a one-sided
(upper) add-one empirical p = (1 + #{null >= obs}) / (n + 1).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.replication.transport_metrics import (
    spearman,
    zero_shot_r2,
)
from src.analysis.replication.transport_permutation_null import (
    _add_one_upper_p,
    permutation_null,
)


@pytest.fixture
def planted():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=80)
    # y is monotone in pred (high Spearman) but scale/offset shifted.
    y = 3.0 + 2.0 * pred + rng.normal(scale=0.3, size=80)
    return pred, y


def test_returns_null_dists_and_pvalues_for_all_three_statistics(planted):
    pred, y = planted
    res = permutation_null(pred, y, n=1000, seed=0)

    assert res["n_perm"] == 1000
    assert res["spearman_null"].shape == (1000,)
    assert res["zero_shot_r2_null"].shape == (1000,)
    assert res["cv_recal_r2_null"].shape == (1000,)
    # observed statistics equal the plain metrics on the UN-permuted data
    assert res["spearman_obs"] == pytest.approx(spearman(pred, y))
    assert res["zero_shot_r2_obs"] == pytest.approx(zero_shot_r2(pred, y))
    for key in ("spearman_p", "zero_shot_r2_p", "cv_recal_r2_p"):
        assert 0.0 < res[key] <= 1.0


def test_permutes_y_not_pred(planted):
    # The null must vary y (the observed cognition), never pred. If pred were
    # permuted instead, the null would be identical in distribution but the
    # observed-vs-null relationship would be meaningless. We check the mechanism
    # indirectly: the observed statistics are exactly the un-permuted metrics
    # (pred fixed), and a null draw differs from the observed (y was shuffled).
    pred, y = planted
    res = permutation_null(pred, y, n=1000, seed=0)
    assert res["spearman_obs"] == pytest.approx(spearman(pred, y))
    # at least some null draws are strictly below the (near-perfect) observed rho
    assert np.any(res["spearman_null"] < res["spearman_obs"])


def test_planted_signal_is_significant(planted):
    pred, y = planted
    res = permutation_null(pred, y, n=1000, seed=0)
    assert res["spearman_p"] < 0.01
    assert res["zero_shot_r2_p"] < 0.01


def test_noise_predictor_is_not_significant():
    # pred independent of y -> observed sits inside the null bulk -> large p.
    rng = np.random.default_rng(11)
    y = rng.normal(size=80)
    pred = rng.normal(size=80)
    res = permutation_null(pred, y, n=1000, seed=0)
    assert res["spearman_p"] > 0.05


def test_add_one_upper_p_arithmetic_matches_returned_null(planted):
    pred, y = planted
    n = 1000
    res = permutation_null(pred, y, n=n, seed=0)

    exp_rho = (1 + int((res["spearman_null"] >= res["spearman_obs"]).sum())) / (n + 1)
    exp_r2 = (
        1 + int((res["zero_shot_r2_null"] >= res["zero_shot_r2_obs"]).sum())
    ) / (n + 1)
    assert res["spearman_p"] == pytest.approx(exp_rho)
    assert res["zero_shot_r2_p"] == pytest.approx(exp_r2)


def test_enforces_n_at_least_1000(planted):
    pred, y = planted
    with pytest.raises(ValueError, match="1000"):
        permutation_null(pred, y, n=999, seed=0)


def test_add_one_upper_p_returns_nan_when_observed_nonfinite():
    # A non-finite observed statistic (e.g. constant-pred ensemble -> undefined
    # Spearman) has no meaningful p; returning 1/(n+1) would be a false positive.
    null = np.array([0.1, 0.2, 0.3])
    assert np.isnan(_add_one_upper_p(null, float("nan"), n_perm=1000))
    assert np.isnan(_add_one_upper_p(null, np.inf, n_perm=1000))


def test_add_one_upper_p_counts_nonfinite_null_draw_as_exceedance():
    # obs = 0.5, nulls = [0.1, 0.9, NaN]. Finite exceedance: 0.9 (1). The NaN draw is
    # counted as an exceedance (conservative, inflates p), so count_ge = 2 and
    # p = (1 + 2) / (3 + 1) = 0.75.
    null = np.array([0.1, 0.9, np.nan])
    assert _add_one_upper_p(null, 0.5, n_perm=3) == pytest.approx(0.75)


def test_add_one_upper_p_matches_old_form_for_all_finite_nulls():
    rng = np.random.default_rng(0)
    null = rng.normal(size=500)
    obs = 0.3
    n = 500
    old = (1 + int(np.sum(null >= obs))) / (n + 1)
    assert _add_one_upper_p(null, obs, n_perm=n) == pytest.approx(old)


def test_constant_pred_yields_nan_spearman_p():
    # A constant predictor makes Spearman undefined (NaN); the p must be NaN, not the
    # most-significant 1/(n+1).
    y = np.arange(1.0, 81.0)
    pred = np.full(80, 3.0)
    res = permutation_null(pred, y, n=1000, seed=0)
    assert np.isnan(res["spearman_obs"])
    assert np.isnan(res["spearman_p"])


def test_tiny_hand_computed_add_one_case():
    # pred == y exactly -> observed Spearman == 1.0 (the maximum). Only a null
    # permutation whose ranking equals pred's can tie that maximum, so the add-one
    # upper p is (1 + #{ties at rho == 1}) / (n + 1), and is floored at 1/(n+1).
    y = np.arange(1.0, 9.0)  # 8 distinct points
    pred = y.copy()
    n = 1000
    res = permutation_null(pred, y, n=n, seed=1)

    assert res["spearman_obs"] == pytest.approx(1.0)
    count_ge = int((res["spearman_null"] >= res["spearman_obs"]).sum())
    assert res["spearman_p"] == pytest.approx((1 + count_ge) / (n + 1))
    assert res["spearman_p"] >= 1.0 / (n + 1)  # add-one floor
