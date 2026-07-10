"""Tests for ``src/analysis/replication/transport_metrics.py`` (Analysis 2, Task 2.4).

Rank-forward transport metrics: Spearman (primary), CV-recalibrated R^2 (fit
out-of-fold), zero-shot R^2, ceiling fraction, plus the bootstrap CI and the
ordered ``report_bracket`` assembly. All metrics drop non-finite (pred, y) pairs
before computing.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest
import scipy.stats
from sklearn.metrics import r2_score

from src.analysis.replication.transport_metrics import (
    HOME_R2_BASE,
    HOME_R2_FULL,
    bootstrap_ci,
    ceiling,
    ceiling_fraction,
    cv_recalibrated_r2,
    report_bracket,
    spearman,
    zero_shot_r2,
)


@pytest.fixture
def planted():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=80)
    # y is a shifted + scaled version of pred: monotone (high Spearman), but the
    # scale/offset make the naive zero-shot R^2 poor while recalibration recovers.
    y = 5.0 + 2.0 * pred + rng.normal(scale=0.3, size=80)
    return pred, y


def test_spearman_matches_scipy(planted):
    pred, y = planted
    assert spearman(pred, y) == pytest.approx(scipy.stats.spearmanr(pred, y)[0])
    assert spearman(pred, y) > 0.9


def test_zero_shot_r2_matches_sklearn(planted):
    pred, y = planted
    assert zero_shot_r2(pred, y) == pytest.approx(r2_score(y, pred))
    # With the scale/offset, uncalibrated zero-shot R^2 is negative.
    assert zero_shot_r2(pred, y) < 0.0


def test_cv_recalibrated_beats_zero_shot_when_scale_differs(planted):
    pred, y = planted
    cvr2 = cv_recalibrated_r2(pred, y, n_splits=5, seed=0)
    assert cvr2 > zero_shot_r2(pred, y)
    assert cvr2 > 0.8  # recalibration recovers the monotone signal


def test_ceiling_fraction_ratio_and_nan_when_nonpositive():
    assert ceiling_fraction(0.20, 0.4189) == pytest.approx(0.20 / 0.4189)
    assert np.isnan(ceiling_fraction(0.0, 0.4189))
    assert np.isnan(ceiling_fraction(-0.1, 0.4189))


def test_bootstrap_ci_on_cv_recalibrated_returns_tuple(planted):
    pred, y = planted
    ci = bootstrap_ci(cv_recalibrated_r2, pred, y, n_boot=200, seed=0)
    assert isinstance(ci, tuple) and len(ci) == 2
    lo, hi = ci
    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo <= hi


def test_metrics_drop_nonfinite_pairs(planted):
    pred, y = planted
    y_nan = y.copy()
    y_nan[3] = np.nan
    mask = np.isfinite(pred) & np.isfinite(y_nan)

    # dropped, not propagated: matches scipy on the finite subset
    assert spearman(pred, y_nan) == pytest.approx(
        scipy.stats.spearmanr(pred[mask], y_nan[mask])[0]
    )
    assert np.isfinite(spearman(pred, y_nan))
    assert np.isfinite(zero_shot_r2(pred, y_nan))

    rep = report_bracket(pred, y_nan, home_r2=0.4189, n_boot=100, seed=0)
    assert rep["n"] == len(y) - 1  # the one NaN pair was dropped


def test_report_bracket_is_ordered_and_spearman_primary(planted):
    pred, y = planted
    rep = report_bracket(pred, y, home_r2=0.4189, n_boot=100, seed=0)

    assert isinstance(rep, OrderedDict)
    assert list(rep.keys()) == [
        "n",
        "spearman",
        "spearman_ci",
        "cv_recal_r2",
        "cv_recal_r2_ci",
        "zero_shot_r2",
        "ceiling_fraction",
    ]
    # Spearman is the primary reported statistic (first metric after n).
    assert list(rep.keys())[1] == "spearman"
    assert rep["n"] == 80
    assert isinstance(rep["spearman_ci"], tuple) and len(rep["spearman_ci"]) == 2
    assert isinstance(rep["cv_recal_r2_ci"], tuple)
    # ceiling fraction is on the ZERO-SHOT R^2 (the un-recalibrated quantity
    # comparable to the un-recalibrated home CV R^2). This fixture's zero-shot
    # R^2 is negative (scale/offset), so the ceiling must be NaN, NOT finite.
    assert rep["zero_shot_r2"] < 0.0
    assert np.isnan(rep["ceiling_fraction"])


# --- Task 3.1: home-R^2 constants + soft ceiling reference ------------------


def test_home_r2_constants_are_the_deployed_cv_r2():
    # base standalone TabPFN CV R^2 and full deep-stack CV R^2 (design section 5.1).
    assert HOME_R2_BASE == 0.4189
    assert HOME_R2_FULL == 0.4550


def test_ceiling_wraps_fraction_and_tags_soft_with_rationale():
    res = ceiling(0.20, HOME_R2_BASE)
    assert res["fraction"] == pytest.approx(ceiling_fraction(0.20, HOME_R2_BASE))
    assert res["fraction"] == pytest.approx(0.477, abs=1e-3)
    # The soft flag + a non-empty rationale (ensemble-applied-externally != CV) are
    # always attached, per design section 5.1.
    assert res["soft"] is True
    assert isinstance(res["rationale"], str) and res["rationale"].strip()


def test_ceiling_is_nan_when_r2_nonpositive_but_still_soft():
    # ceiling_fraction returns NaN when r2 <= 0; the soft flag/rationale persist.
    res_zero = ceiling(0.0, HOME_R2_BASE)
    res_neg = ceiling(-0.1, HOME_R2_BASE)
    assert np.isnan(res_zero["fraction"])
    assert np.isnan(res_neg["fraction"])
    assert res_zero["soft"] is True and res_neg["soft"] is True


def test_report_bracket_ceiling_on_zero_shot_when_positive():
    # pred ~ y (no scale/offset), so zero-shot R^2 > 0 and the ceiling is the
    # zero-shot R^2 / home (NOT the cv-recalibrated R^2).
    rng = np.random.default_rng(5)
    y = rng.normal(size=80)
    pred = y + rng.normal(scale=0.1, size=80)
    home = 0.4189
    rep = report_bracket(pred, y, home_r2=home, n_boot=100, seed=0)

    assert rep["zero_shot_r2"] > 0.0
    assert rep["ceiling_fraction"] == pytest.approx(rep["zero_shot_r2"] / home)
