"""Calibrating two different perturbations to the same predictive cost.

The base-vs-residual claim is a between-target contrast, and the deployed control
perturbs LABELS for one target and WEIGHTS for the other (D213/EXP-100), so it cannot
license that contrast. These tests pin the pieces that make a matched comparison well
posed, and are written against the ways each is plausibly wrong: a shuffle that ignores
its fraction, a grid search that assumes monotonicity, and an overlap that silently
returns a target neither arm can reach.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.matched_degradation import (
    calibrate_to_target_r2,
    common_degradation_targets,
    partial_label_shuffle,
    weight_noise_scales,
)


def test_frac_zero_is_the_identity_and_frac_one_is_a_full_permutation():
    y = np.arange(50.0)
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(partial_label_shuffle(y, 0.0, rng), y)
    full = partial_label_shuffle(y, 1.0, np.random.default_rng(1))
    assert sorted(full.tolist()) == sorted(y.tolist())
    assert not np.array_equal(full, y)


def test_the_number_of_disturbed_labels_RISES_with_frac():
    """THE property the knob exists for. A shuffle that permutes everything regardless
    of `frac`, or ignores `frac` entirely, passes the endpoint test above and fails here.
    """
    y = np.arange(400.0)
    means = []
    for frac in (0.1, 0.3, 0.6, 0.9):
        moved = [
            int((partial_label_shuffle(y, frac, np.random.default_rng(s)) != y).sum())
            for s in range(12)
        ]
        means.append(float(np.mean(moved)))
    assert means == sorted(means), f"disturbance must rise with frac, got {means}"
    assert means[0] < means[-1] / 2, "the low end must be clearly gentler than the high"


def test_shuffle_preserves_the_label_multiset_at_every_frac():
    y = np.arange(100.0)
    for frac in (0.0, 0.25, 0.5, 1.0):
        out = partial_label_shuffle(y, frac, np.random.default_rng(3))
        assert sorted(out.tolist()) == sorted(y.tolist())


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(y=np.zeros((2, 2)), frac=0.5), "1-D"),
        (dict(y=np.zeros(4), frac=1.5), r"frac must be in \[0, 1\]"),
        (dict(y=np.zeros(4), frac=-0.1), r"frac must be in \[0, 1\]"),
    ],
)
def test_shuffle_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        partial_label_shuffle(rng=np.random.default_rng(0), **kwargs)


def test_noise_scales_are_log_spaced_and_span_the_request():
    g = weight_noise_scales(1e-3, 1e0, 4)
    np.testing.assert_allclose(g, [1e-3, 1e-2, 1e-1, 1e0])


@pytest.mark.parametrize(
    "args, match",
    [((0.0, 1.0, 3), "lo must be positive"), ((1.0, 0.5, 3), "hi must exceed lo"),
     ((1e-3, 1.0, 1), "n must be at least 2")],
)
def test_noise_scale_validation(args, match):
    with pytest.raises(ValueError, match=match):
        weight_noise_scales(*args)


def test_calibration_finds_the_closest_setting_on_a_NON_MONOTONE_curve():
    """Grid, not bisection, and this is why.

    A curve that dips and recovers would let bisection converge on the wrong bracket and
    still report success. The grid search must return the genuine closest point.
    """
    # R2 falls, bumps back up, then falls again: locally non-monotone, as a fixed-seed
    # weight perturbation genuinely is.
    table = {0.1: 0.45, 0.2: 0.30, 0.3: 0.38, 0.4: 0.20, 0.5: 0.05}
    got = calibrate_to_target_r2(lambda s: table[round(s, 1)], np.array(list(table)), 0.31)
    assert got["setting"] == pytest.approx(0.2)
    assert got["achieved_r2"] == pytest.approx(0.30)
    assert got["abs_error"] == pytest.approx(0.01)
    assert len(got["curve"]) == len(table), "the whole curve must be reported, not just the pick"


def test_calibration_ignores_non_finite_evaluations_but_keeps_them_in_the_curve():
    grid = np.array([1.0, 2.0, 3.0])
    vals = {1.0: float("nan"), 2.0: 0.40, 3.0: 0.10}
    got = calibrate_to_target_r2(lambda s: vals[s], grid, 0.42)
    assert got["setting"] == pytest.approx(2.0)
    assert len(got["curve"]) == 3


def test_calibration_raises_when_everything_is_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_to_target_r2(lambda s: float("nan"), np.array([1.0, 2.0]), 0.3)


def test_common_targets_lie_inside_BOTH_arms_reachable_ranges():
    base = [(0.1, 0.45), (0.5, 0.20), (1.0, 0.02)]
    resid = [(1e-3, 0.30), (1e-1, 0.15), (1e0, -0.10)]
    got = common_degradation_targets(base, resid, n_targets=3)
    assert len(got) == 3
    for t in got:
        assert 0.02 <= t <= 0.30, f"{t} outside the overlap [0.02, 0.30]"


def test_common_targets_is_EMPTY_when_the_arms_cannot_reach_a_shared_level():
    """The case that must NOT silently produce a 'matched' comparison.

    Returning a nearest-reachable target here would present an unmatched contrast as
    matched, which is the exact error this module exists to prevent.
    """
    base = [(0.1, 0.90), (0.5, 0.80)]
    resid = [(1e-3, 0.10), (1e0, 0.01)]
    assert common_degradation_targets(base, resid) == []
