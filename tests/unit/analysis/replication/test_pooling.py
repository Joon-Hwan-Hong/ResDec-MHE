"""Tests for ``src/analysis/replication/pooling.py`` (Phase 6.1).

Independent hand-checks of the DerSimonian-Laird random-effects estimator:
known-value cases (identical betas, wildly heterogeneous betas), a fully
hand-computed 2-study example verified to a tight tolerance, the single-study
passthrough, and the NaN / non-positive-se dropping. Real-data-free.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from src.analysis.replication.pooling import random_effects_meta

_KEYS = {
    "k",
    "beta_fixed",
    "beta_pool",
    "se_pool",
    "ci_lo",
    "ci_hi",
    "Q",
    "df",
    "tau2",
    "I2",
    "p_het",
}


def test_returns_all_keys():
    res = random_effects_meta([0.2, 0.4], [0.1, 0.1])
    assert set(res.keys()) == _KEYS


def test_two_identical_betas_no_heterogeneity():
    """Two identical betas -> Q == 0, tau2 == 0, I2 == 0, and beta_pool equals
    that shared beta regardless of the (unequal) SEs."""
    res = random_effects_meta([0.5, 0.5], [0.1, 0.2])
    assert res["k"] == 2
    assert res["df"] == 1
    assert np.isclose(res["Q"], 0.0, atol=1e-12)
    assert res["tau2"] == 0.0
    assert res["I2"] == 0.0
    assert np.isclose(res["beta_fixed"], 0.5)
    assert np.isclose(res["beta_pool"], 0.5)
    # No heterogeneity: Q == 0 -> chi-square survival at 0 is exactly 1.
    assert np.isclose(res["p_het"], 1.0)


def test_two_divergent_betas_high_heterogeneity():
    """Two far-apart betas with tiny SEs -> I2 near 100 and p_het tiny."""
    res = random_effects_meta([1.0, -1.0], [0.05, 0.05])
    assert res["k"] == 2
    # w1 = w2 = 400; beta_fixed = 0; Q = 400*1 + 400*1 = 800; df = 1.
    assert np.isclose(res["beta_fixed"], 0.0)
    assert np.isclose(res["Q"], 800.0)
    assert res["I2"] > 99.0
    assert res["p_het"] < 1e-6
    # Symmetric -> pooled effect is 0.
    assert np.isclose(res["beta_pool"], 0.0)


def test_hand_computed_two_study_example():
    """Fully hand-computed DL example, checked to tight tolerance.

    betas = [0.2, 0.8], ses = [0.1, 0.2]:
      w      = [100, 25], sum_w = 125
      beta_fixed = (100*0.2 + 25*0.8)/125 = 40/125 = 0.32
      Q      = 100*(0.2-0.32)^2 + 25*(0.8-0.32)^2 = 1.44 + 5.76 = 7.2
      df     = 1
      C      = sum_w - sum_w2/sum_w = 125 - 10625/125 = 125 - 85 = 40
      tau2   = (7.2 - 1)/40 = 6.2/40 = 0.155
      w*     = [1/0.165, 1/0.195]
      beta_pool = 0.475 (to ~1e-13)
      se_pool   = sqrt(1/sum_w*) = sqrt(0.089375) = 0.2989565...
      I2     = (7.2-1)/7.2 * 100 = 86.1111...
      p_het  = chi2.sf(7.2, 1) = 0.00729036
    """
    res = random_effects_meta([0.2, 0.8], [0.1, 0.2])
    assert res["k"] == 2
    assert res["df"] == 1
    assert np.isclose(res["beta_fixed"], 0.32, atol=1e-12)
    assert np.isclose(res["Q"], 7.2, atol=1e-12)
    assert np.isclose(res["tau2"], 0.155, atol=1e-12)
    assert np.isclose(res["beta_pool"], 0.475, atol=1e-6)
    assert np.isclose(res["se_pool"], np.sqrt(0.089375), atol=1e-9)
    assert np.isclose(res["I2"], 6.2 / 7.2 * 100.0, atol=1e-9)
    assert np.isclose(res["p_het"], chi2.sf(7.2, 1), atol=1e-12)
    # CI = beta_pool +/- 1.96 * se_pool.
    se = np.sqrt(0.089375)
    assert np.isclose(res["ci_lo"], 0.475 - 1.96 * se, atol=1e-9)
    assert np.isclose(res["ci_hi"], 0.475 + 1.96 * se, atol=1e-9)


def test_positive_tau2_shrinks_toward_fixed_but_widens_se():
    """When Q > df, tau2 > 0 and se_pool exceeds the fixed-effect se.

    betas=[0.2,0.8], ses=[0.1,0.1]: w=100 each, Q=18, df=1, C=100,
    tau2=(18-1)/100=0.17, se_pool = sqrt(1/(2/0.18)) = 0.3, vs fixed-effect
    se = sqrt(1/200) = 0.0707.
    """
    res = random_effects_meta([0.2, 0.8], [0.1, 0.1])
    assert np.isclose(res["Q"], 18.0)
    assert np.isclose(res["tau2"], 0.17, atol=1e-12)
    assert np.isclose(res["beta_pool"], 0.5)  # symmetric weights
    assert np.isclose(res["se_pool"], 0.3, atol=1e-9)
    assert res["se_pool"] > np.sqrt(1.0 / 200.0)
    assert np.isclose(res["I2"], (18.0 - 1.0) / 18.0 * 100.0)


def test_single_study_passthrough():
    """k == 1 -> pooled equals that study; heterogeneity undefined (NaN)."""
    res = random_effects_meta([0.3], [0.1])
    assert res["k"] == 1
    assert res["df"] == 0
    assert np.isclose(res["beta_fixed"], 0.3)
    assert np.isclose(res["beta_pool"], 0.3)
    assert np.isclose(res["se_pool"], 0.1)
    assert np.isclose(res["ci_lo"], 0.3 - 1.96 * 0.1)
    assert np.isclose(res["ci_hi"], 0.3 + 1.96 * 0.1)
    assert res["Q"] == 0.0
    assert res["tau2"] == 0.0
    assert np.isnan(res["I2"])
    assert np.isnan(res["p_het"])


def test_nan_study_is_dropped_to_single_study():
    """A NaN (beta,se) pair is dropped; a lone survivor becomes the passthrough."""
    res = random_effects_meta([0.3, np.nan], [0.1, 0.2])
    assert res["k"] == 1
    assert np.isclose(res["beta_pool"], 0.3)
    assert np.isnan(res["I2"])


def test_nan_study_dropped_leaves_two_matches_clean_example():
    """Dropping one NaN study from a triple recovers the hand-computed 2-study
    result exactly (NaN drop happens before any pooling math)."""
    res = random_effects_meta([0.2, np.nan, 0.8], [0.1, 0.05, 0.2])
    assert res["k"] == 2
    assert np.isclose(res["Q"], 7.2, atol=1e-12)
    assert np.isclose(res["beta_pool"], 0.475, atol=1e-6)


def test_nonpositive_se_is_dropped():
    """se <= 0 has no valid inverse-variance weight and is dropped like a NaN."""
    zero = random_effects_meta([0.2, 0.8, 0.5], [0.1, 0.2, 0.0])
    assert zero["k"] == 2
    assert np.isclose(zero["Q"], 7.2, atol=1e-12)
    neg = random_effects_meta([0.2, 0.8, 0.5], [0.1, 0.2, -0.3])
    assert neg["k"] == 2
    assert np.isclose(neg["beta_pool"], 0.475, atol=1e-6)


def test_all_nan_returns_k0_all_nan():
    """No finite study -> k == 0 and every statistic NaN."""
    res = random_effects_meta([np.nan, np.nan], [np.nan, np.nan])
    assert res["k"] == 0
    assert res["df"] == 0
    for key in ("beta_fixed", "beta_pool", "se_pool", "ci_lo", "ci_hi", "Q",
                "tau2", "I2", "p_het"):
        assert np.isnan(res[key]), key


def test_i2_clamped_to_zero_when_Q_below_df():
    """Q <= df -> I2 clamps to 0 (never negative)."""
    # betas=[0.30, 0.34], ses=[0.1,0.1]: Q = 50*0.0004*... small; Q < df=1.
    res = random_effects_meta([0.30, 0.34], [0.1, 0.1])
    assert res["Q"] < res["df"]
    assert res["I2"] == 0.0
    assert res["tau2"] == 0.0


def test_invalid_method_raises():
    with pytest.raises(ValueError, match="DL"):
        random_effects_meta([0.2, 0.4], [0.1, 0.1], method="REML")


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        random_effects_meta([0.2, 0.4], [0.1])
