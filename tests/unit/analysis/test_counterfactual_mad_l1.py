import numpy as np
import pytest

from src.analysis.counterfactual_resilience import (
    find_counterfactual_mode_a_adaptive_batch,
    mad_weights,
    soft_threshold_toward,
)

# Recorded by running the solver on the fixture below BEFORE the `distance` option
# existed, so the inertness guard cannot be a tautology.
EXPECTED_L2_XCF = [
    [0.7575747288225747, 0.37878736441128735, 0.18939368220564368],
    [-0.7575747288225747, -0.37878736441128735, -0.18939368220564368],
]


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


def _linear_closure(w, b=0.0):
    """f(x) = w . x + b, so the search has a known analytic answer."""
    def f_and_grad(X):
        X = np.asarray(X, dtype=np.float64)
        return X @ w + b, np.broadcast_to(w, X.shape).copy()
    return f_and_grad


def test_default_distance_is_unchanged_by_this_feature():
    # INERTNESS GUARD. Every deployed counterfactual number must still reproduce, so
    # the default path has to be bit-identical to the pre-option code on a pure-numpy
    # closure. No GPU, no RNG and no reassociation are involved, so `==` is the
    # correct instrument here and a tolerance would be too weak to detect a changed
    # objective. EXPECTED_L2_XCF was recorded from the solver before the option
    # existed; recording it afterwards would make this guard a tautology.
    w = np.array([1.0, 0.5, 0.25])
    x_init = np.zeros((2, 3))
    target = np.array([1.0, -1.0])
    res = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, target, max_steps=50,
    )
    assert [r.x_cf.tolist() for r in res] == EXPECTED_L2_XCF


def test_mad_l1_produces_a_SPARSE_perturbation_where_l2_produces_a_dense_one():
    # The substantive claim. With a linear f every coordinate has a nonzero gradient,
    # so squared L2 moves ALL of them; L1 moves only those whose gradient beats their
    # own price.
    w = np.array([1.0, 0.01, 0.001])
    mad = np.array([1.0, 1.0, 1.0])
    x_init = np.zeros((1, 3))
    target = np.array([0.5])
    l2 = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, target, max_steps=200,
    )
    l1 = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, target, max_steps=200,
        distance="mad_l1", mad=mad, perturbable=np.array([True, True, True]),
    )
    n_moved_l2 = int((l2[0].x_cf != 0.0).sum())
    n_moved_l1 = int((l1[0].x_cf != 0.0).sum())
    assert n_moved_l2 == 3
    assert n_moved_l1 < n_moved_l2


def test_excluded_features_never_move():
    w = np.array([1.0, 1.0, 1.0])
    mad = np.array([1.0, 0.0, 1.0])
    perturbable = np.array([True, False, True])
    x_init = np.zeros((1, 3))
    res = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, np.array([0.5]), max_steps=200,
        distance="mad_l1", mad=mad, perturbable=perturbable,
    )
    assert res[0].x_cf[1] == 0.0


def test_a_cheap_feature_moves_further_than_an_expensive_one_at_equal_gradient():
    # This is the whole mechanism: identical gradients, different MAD, so the low-MAD
    # (sparse-gene-like) coordinate is the one the search declines to use.
    w = np.array([1.0, 1.0])
    mad = np.array([10.0, 0.001])
    x_init = np.zeros((1, 2))
    res = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, np.array([0.5]), max_steps=200,
        distance="mad_l1", mad=mad, perturbable=np.array([True, True]),
    )
    assert abs(res[0].x_cf[0]) > abs(res[0].x_cf[1])


def test_mad_l1_requires_mad_and_perturbable():
    with pytest.raises(ValueError, match="distance='mad_l1' requires"):
        find_counterfactual_mode_a_adaptive_batch(
            _linear_closure(np.ones(2)), np.zeros((1, 2)), np.array([0.5]),
            distance="mad_l1",
        )


def test_unknown_distance_is_refused():
    with pytest.raises(ValueError, match="unknown distance"):
        find_counterfactual_mode_a_adaptive_batch(
            _linear_closure(np.ones(2)), np.zeros((1, 2)), np.array([0.5]),
            distance="cosine",
        )


def test_the_reported_distance_is_the_one_the_search_minimised_over_the_space_it_searched():
    # Three defects this names, none of which the behavioural tests above can see.
    #
    # (1) DIVIDE, NOT MULTIPLY. The MADs here are 2.0 and 0.5, so weighting by `mad`
    #     instead of by `1/mad` changes the reported number by a factor of four on
    #     the moving coordinate. The other tests use all-ones or zero MADs, where the
    #     two are indistinguishable.
    # (2) THE EXCLUDED FEATURE CONTRIBUTES ZERO AND NOT NaN. A literal `1.0 / mad`
    #     over all features gives `inf` at the zero-MAD entry, and `0.0 * inf` is
    #     `nan`, which would poison the whole sum while every behavioural assertion
    #     about the delta still passed.
    # (3) THE COUNT IS OF THE PERTURBABLE SET, NOT THE FEATURE AXIS. That count is
    #     what tells a reader the score was computed over a REDUCED space, so
    #     reporting 3 here instead of 2 would make a reduced run indistinguishable
    #     from a full one.
    w = np.array([1.0, 1.0, 1.0])
    mad = np.array([2.0, 0.0, 0.5])
    perturbable = np.array([True, False, True])
    x_init = np.zeros((1, 3))
    res = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, np.array([0.5]), max_steps=200,
        distance="mad_l1", mad=mad, perturbable=perturbable,
    )
    r = res[0]
    delta = r.x_cf - r.x_init
    expected = abs(delta[0]) / 2.0 + abs(delta[2]) / 0.5
    assert np.isfinite(r.mad_l1_distance)
    assert r.mad_l1_distance == pytest.approx(expected)
    assert abs(delta[0]) > 0.0  # otherwise (1) is not identifiable from this fixture
    assert r.n_features_perturbable == 2
    assert delta[1] == 0.0

    # The squared-L2 path must report NEITHER, since neither applies to it, and a
    # value there would say the run searched a reduced space when it searched all of
    # it.
    l2 = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, np.array([0.5]), max_steps=200,
    )
    assert l2[0].mad_l1_distance is None
    assert l2[0].n_features_perturbable is None


def test_the_threshold_tracks_the_clipped_step_and_not_the_bare_learning_rate():
    # The one place the implementation had a choice, and the choice is invisible in
    # every fixture where the gradient clipping never engages.
    #
    # The clipping rescales the descent direction to unit row-norm, so the step this
    # loop actually takes is `lr * scale_i`, not `lr`. Threshold at the bare `lr`
    # instead and the shrinkage is priced ABOVE the step that preceded it: with a
    # unit-MAD feature the whole per-step displacement is then at most the threshold,
    # so every coordinate snaps back to x_init on every step and the search returns
    # an identically zero perturbation while still reporting itself as having run.
    #
    # The fixture forces the clipped regime. `lambda_best` is asserted to sit far
    # above the 1/(2*|residual|*|w|) = 0.33 onset of clipping for this closure, so a
    # pass cannot come from a lambda where the two prices coincide.
    w = np.array([3.0, 0.001])
    mad = np.array([1.0, 1.0])
    x_init = np.zeros((1, 2))
    res = find_counterfactual_mode_a_adaptive_batch(
        _linear_closure(w), x_init, np.array([0.5]), max_steps=200,
        distance="mad_l1", mad=mad, perturbable=np.array([True, True]),
    )
    r = res[0]
    assert r.lambda_best > 1.0
    assert r.x_cf[0] != 0.0
    assert r.success


def _linear(w):
    def f_and_grad(X):
        X = np.asarray(X, dtype=np.float64)
        return X @ w, np.broadcast_to(w, X.shape).copy()
    return f_and_grad


@pytest.mark.parametrize("solver", ["numpy", "torch"])
def test_perturbable_true_at_a_zero_mad_feature_is_refused_by_BOTH_solvers(solver):
    # THE SILENT FAILURE THIS PINS. 1.0/0.0 is inf, so such a feature's prox threshold
    # is infinite: it never moves, yet it is still counted in n_features_perturbable
    # and still contributes gradient to the row norm used for clipping. The search
    # would then report a larger movable space than it actually had, which is the one
    # thing that field exists to record. Checked in BOTH solvers from one shared
    # helper, since a validation rule with two implementations does not stay one rule.
    from src.analysis.counterfactual_resilience import (
        find_counterfactual_mode_a_adaptive_batch,
        find_counterfactual_mode_a_adaptive_batch_torch,
    )

    w = np.array([1.0, 1.0])
    kwargs = dict(
        distance="mad_l1",
        mad=np.array([1.0, 0.0]),
        perturbable=np.array([True, True]),  # inconsistent: index 1 has no dispersion
    )
    with pytest.raises(ValueError, match="perturbable is True at 1 feature"):
        if solver == "numpy":
            find_counterfactual_mode_a_adaptive_batch(
                _linear(w), np.zeros((1, 2)), np.array([0.5]), max_steps=5, **kwargs
            )
        else:
            import torch

            def closure(xt):
                y = (xt * torch.as_tensor(w, dtype=torch.float32)).sum(dim=1)
                g = torch.as_tensor(w, dtype=torch.float32).expand_as(xt).clone()
                return y.detach(), g
            find_counterfactual_mode_a_adaptive_batch_torch(
                closure, np.zeros((1, 2)), np.array([0.5]),
                device="cpu", max_steps=5, **kwargs
            )


@pytest.mark.parametrize("solver", ["numpy", "torch"])
def test_a_NARROWED_perturbable_mask_is_allowed_by_both_solvers(solver):
    # The reverse inconsistency is legitimate: refusing to move a feature that HAS
    # dispersion is a deliberate narrowing of the search space, not a defect. A guard
    # written as `(mad > 0) != perturbable` would reject this and forbid a valid call.
    from src.analysis.counterfactual_resilience import (
        find_counterfactual_mode_a_adaptive_batch,
        find_counterfactual_mode_a_adaptive_batch_torch,
    )

    w = np.array([1.0, 1.0])
    kwargs = dict(
        distance="mad_l1",
        mad=np.array([1.0, 1.0]),
        perturbable=np.array([True, False]),  # narrowing, both have dispersion
    )
    if solver == "numpy":
        res = find_counterfactual_mode_a_adaptive_batch(
            _linear(w), np.zeros((1, 2)), np.array([0.5]), max_steps=20, **kwargs
        )
    else:
        import torch

        def closure(xt):
            y = (xt * torch.as_tensor(w, dtype=torch.float32)).sum(dim=1)
            g = torch.as_tensor(w, dtype=torch.float32).expand_as(xt).clone()
            return y.detach(), g
        res = find_counterfactual_mode_a_adaptive_batch_torch(
            closure, np.zeros((1, 2)), np.array([0.5]),
            device="cpu", max_steps=20, **kwargs
        )
    assert res[0].x_cf[1] == 0.0
    assert res[0].n_features_perturbable == 1
