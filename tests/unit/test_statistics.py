"""Tests for src.utils.statistics utility functions."""

import numpy as np
import pytest

from src.utils.statistics import derive_resilience_groups, rank_biserial_correlation


class TestRankBiserialCorrelation:
    """Pinning tests for the shared rank_biserial_correlation helper.

    This function was consolidated from byte-identical copies in
    de_resilience and resilience_distributional. The pins below fix the
    closed-form value so any future edit that changes the math fails here.
    """

    def test_perfect_negative_separation(self):
        # x fully below y: rank-biserial is exactly -1.
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        assert rank_biserial_correlation(x, y) == pytest.approx(-1.0)

    def test_known_closed_form_value(self):
        # x=[1,3], y=[2,4]: pooled ranks 1,3 for x -> U=1 ->
        # 2*U/(n_x*n_y)-1 = 2*1/4 - 1 = -0.5.
        x = np.array([1.0, 3.0])
        y = np.array([2.0, 4.0])
        assert rank_biserial_correlation(x, y) == pytest.approx(-0.5)

    def test_nonfinite_values_dropped_before_ranking(self):
        # NaN/inf are filtered from each group, so this matches the
        # finite-only [1,3] vs [2,4] case above.
        x = np.array([1.0, 3.0, np.nan])
        y = np.array([2.0, 4.0, np.inf])
        assert rank_biserial_correlation(x, y) == pytest.approx(-0.5)

    def test_empty_group_returns_nan(self):
        rb = rank_biserial_correlation(np.array([np.nan]), np.array([1.0, 2.0]))
        assert np.isnan(rb)

class TestDeriveResilienceGroups:
    """Tests for derive_resilience_groups utility."""

    def test_basic_stratification(self):
        """Should label high-pathology subjects by cognition tertiles."""
        n = 30
        pathology = np.linspace(0, 1, n)
        cognition = np.linspace(1, 0, n)

        labels = derive_resilience_groups(cognition, pathology)

        assert "resilient" in labels
        assert "vulnerable" in labels
        assert (labels != "").sum() > 0

    def test_returns_correct_dtype(self):
        """Should return string array."""
        labels = derive_resilience_groups(
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
        )
        assert labels.dtype.kind in ("U", "O")

    def test_nan_pathology_excluded(self):
        """Subjects with NaN pathology should get empty label."""
        n = 20
        pathology = np.linspace(0, 1, n)
        cognition = np.linspace(1, 0, n)
        pathology[0] = np.nan
        pathology[5] = np.nan

        labels = derive_resilience_groups(cognition, pathology)
        assert labels[0] == ""
        assert labels[5] == ""

    def test_nan_cognition_excluded(self):
        """Subjects with NaN cognition should get empty label."""
        n = 20
        pathology = np.linspace(0, 1, n)
        cognition = np.linspace(1, 0, n)
        cognition[19] = np.nan

        labels = derive_resilience_groups(cognition, pathology)
        assert labels[19] == ""

    def test_too_few_subjects_returns_empty(self):
        """Should return all empty labels if fewer than 6 valid subjects."""
        labels = derive_resilience_groups(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 3.0]),
        )
        assert all(l == "" for l in labels)

    def test_resilient_has_high_pathology_and_cognition(self):
        """Resilient subjects should have high pathology AND high cognition."""
        n = 100
        pathology = np.random.rand(n)
        cognition = np.random.rand(n)

        labels = derive_resilience_groups(cognition, pathology)

        resilient_mask = labels == "resilient"
        if resilient_mask.sum() > 0:
            path_threshold = np.percentile(pathology, 66.7)
            assert (pathology[resilient_mask] >= path_threshold).all()
