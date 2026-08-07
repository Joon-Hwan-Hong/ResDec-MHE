import numpy as np
import pytest

from src.analysis.counterfactual_resilience import mad_weights, soft_threshold_toward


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


def test_delta_smaller_than_the_threshold_snaps_EXACTLY_to_x_init():
    # THE ANTI-SUBGRADIENT TEST. A subgradient step moves these toward x_init by a
    # fixed amount and leaves them nonzero; the prox operator sets them to exactly
    # x_init. Exact equality is the right instrument: this is a branch in the
    # operator, not a float computation with reassociation.
    x_init = np.zeros(3)
    x = np.array([0.05, -0.05, 0.5])
    out = soft_threshold_toward(x, x_init, np.array([0.1, 0.1, 0.1]))
    assert out[0] == 0.0
    assert out[1] == 0.0
    assert out[2] == pytest.approx(0.4)


def test_shrinkage_preserves_sign_and_never_overshoots_x_init():
    x_init = np.full(4, 2.0)
    x = np.array([2.3, 1.7, 2.05, 1.95])
    out = soft_threshold_toward(x, x_init, np.full(4, 0.1))
    assert out.tolist() == pytest.approx([2.2, 1.8, 2.0, 2.0])
    assert np.all(np.sign(out - x_init) * np.sign(x - x_init) >= 0)


def test_per_feature_thresholds_are_applied_per_feature():
    # A scalar-threshold implementation passes the earlier tests and fails this.
    x_init = np.zeros(2)
    x = np.array([0.5, 0.5])
    out = soft_threshold_toward(x, x_init, np.array([0.1, 0.4]))
    assert out.tolist() == pytest.approx([0.4, 0.1])


def test_a_zero_threshold_is_the_identity():
    x_init = np.zeros(3)
    x = np.array([0.5, -0.25, 0.0])
    out = soft_threshold_toward(x, x_init, np.zeros(3))
    assert out.tolist() == pytest.approx(x.tolist())


def test_a_per_row_threshold_prices_each_row_separately():
    # The shape the solver passes when the step size differs across the batch. Both
    # rows carry the SAME delta, so any implementation that collapses the threshold
    # to one row (indexing row 0, or averaging over the batch) returns two identical
    # rows and fails here. Row 1's last two entries also reach or cross their own
    # thresholds, one exactly at the boundary and one past it, so the snap-to-x_init
    # branch is exercised in the 2D path and not only the 1D one.
    x_init = np.zeros((2, 3))
    x = np.full((2, 3), 0.5)
    threshold = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    out = soft_threshold_toward(x, x_init, threshold)
    assert out.shape == (2, 3)
    assert out[0].tolist() == pytest.approx([0.4, 0.3, 0.2])
    assert out[1].tolist() == pytest.approx([0.1, 0.0, 0.0])
    assert out[1, 1] == 0.0
    assert out[1, 2] == 0.0


def test_a_one_dimensional_threshold_broadcasts_down_a_batch():
    # The other shape the solver passes: one price per feature, shared by every
    # subject. It pins that the [n_features] vector broadcasts DOWN the batch, so
    # feature j is priced at threshold[j] in every row while each row keeps its own
    # x_init. Row 0 sits at 0 and row 1 at 10 and they carry the same deltas up to
    # the sign of the third, so the two rows must agree in DELTA space. A shrink
    # toward zero rather than toward x_init leaves row 0 correct and moves row 1's
    # last two entries to 9.3 and 9.55, away from x_init instead of onto it.
    x_init = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    x = np.array([[0.5, -0.5, 0.15], [10.5, 9.5, 9.85]])
    out = soft_threshold_toward(x, x_init, np.array([0.1, 0.2, 0.3]))
    assert out.shape == (2, 3)
    assert out[0].tolist() == pytest.approx([0.4, -0.3, 0.0])
    assert out[1].tolist() == pytest.approx([10.4, 9.7, 10.0])


def test_result_defaults_leave_the_squared_l2_path_untouched():
    # INERTNESS. Every existing construction omits both fields, so both must
    # default to None and no existing caller may need editing.
    from src.analysis.counterfactual_resilience import CounterfactualResult

    r = CounterfactualResult(
        x_init=np.zeros(2), x_cf=np.zeros(2), y_init=0.0, y_cf=0.0,
        target_y=0.0, success=True, n_steps_used=0, l2_distance=0.0,
    )
    assert r.mad_l1_distance is None
    assert r.n_features_perturbable is None


def test_both_new_fields_are_emitted_even_when_they_do_not_apply():
    # A MISSING key and a NULL key must mean different things: missing says the
    # artifact predates the field, null says the run recorded that it does not
    # apply. An implementation that omits the keys when None collapses the two and
    # makes absence unreadable, which is the failure mode a partially-populated
    # status field already caused once in this project's registry.
    from src.analysis.counterfactual_resilience import CounterfactualResult

    r = CounterfactualResult(
        x_init=np.zeros(2), x_cf=np.zeros(2), y_init=0.0, y_cf=0.0,
        target_y=0.0, success=True, n_steps_used=0, l2_distance=0.0,
    )
    d = r.to_dict(compact=True)
    assert "mad_l1_distance" in d and d["mad_l1_distance"] is None
    assert "n_features_perturbable" in d and d["n_features_perturbable"] is None


def test_populated_fields_round_trip_through_to_dict():
    from src.analysis.counterfactual_resilience import CounterfactualResult

    r = CounterfactualResult(
        x_init=np.zeros(2), x_cf=np.array([0.5, 0.0]), y_init=0.0, y_cf=1.0,
        target_y=1.0, success=True, n_steps_used=3, l2_distance=0.5,
        mad_l1_distance=2.5, n_features_perturbable=1,
    )
    d = r.to_dict(compact=True)
    assert d["mad_l1_distance"] == pytest.approx(2.5)
    assert d["n_features_perturbable"] == 1
