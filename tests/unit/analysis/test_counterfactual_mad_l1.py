import numpy as np
import pytest

from src.analysis.counterfactual_resilience import mad_weights


def test_mad_is_the_median_absolute_deviation_per_feature():
    # Feature 0 has deviations [2,1,0,1,2] about a median of 3 -> MAD 1.
    # Feature 1 is constant -> MAD 0.
    x = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0], [5.0, 7.0]])
    mad, perturbable = mad_weights(x)
    assert mad.shape == (2,)
    assert mad[0] == pytest.approx(1.0)
    assert mad[1] == pytest.approx(0.0)


def test_zero_mad_features_are_excluded_not_floored():
    x = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    mad, perturbable = mad_weights(x)
    assert mad[0] == 0.0
    assert perturbable.tolist() == [False, True]


def test_all_zero_feature_matrix_raises_rather_than_returning_an_empty_search():
    x = np.zeros((4, 3))
    with pytest.raises(ValueError, match="every feature has zero MAD"):
        mad_weights(x)


def test_requires_2d_reference():
    with pytest.raises(ValueError, match="2D"):
        mad_weights(np.zeros(5))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_reference_raises_instead_of_silently_shrinking_the_perturbable_set(bad):
    # THE DEFECT THIS PINS. A non-finite entry propagates to a non-finite MAD, and
    # `nan > 0.0` is False, so without this guard the feature is marked
    # non-perturbable and lands in the excluded count beside features that
    # genuinely have no dispersion. The count is what the artifact stamps to say
    # how many features had no admissible unit of distance, so the two must not be
    # merged: one is a modelling choice and the other is a data defect.
    x = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    x[0, 0] = bad
    with pytest.raises(ValueError, match="non-finite values in 1 of 2 features"):
        mad_weights(x)


def test_finite_reference_is_unaffected_by_the_guard():
    # The guard must not change any accepted input. Same fixture as the first test.
    x = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0], [5.0, 7.0]])
    mad, perturbable = mad_weights(x)
    assert mad[0] == pytest.approx(1.0)
    assert perturbable.tolist() == [True, False]


def test_skewed_features_are_priced_about_the_median_not_the_mean():
    # Both features are asymmetric, so the mean and the median of each differ
    # and the centring of the deviation is identifiable. Feature 0 is sparse:
    # [0,0,0,0,5] has median 0 and deviations [0,0,0,0,5], whose median is 0,
    # so it is not perturbable. Centred on its mean of 1 the deviations are
    # [1,1,1,1,4], whose median is 1, which would admit it and price it as
    # comparably dispersed to a gene with real spread. Feature 1 is heavy
    # tailed: [0,0,1,10,100] has median 1 and deviations [1,1,0,9,99], whose
    # median is 1, against 22.0 for the mean of those deviations, 22.2 for the
    # median of the deviations about the mean, and 31.12 for the mean of the
    # deviations about the mean.
    x = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 10.0], [5.0, 100.0]])
    mad, perturbable = mad_weights(x)
    assert mad[0] == 0.0
    assert mad[1] == pytest.approx(1.0)
    assert perturbable.tolist() == [False, True]
