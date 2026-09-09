"""The per-visit trajectory loss and its within-donor metric.

EVERY TEST HERE EXISTS TO FAIL ON A SPECIFIC WRONG IMPLEMENTATION, not to exercise a code path.
Four wrong implementations are cheap to write and would each pass a naive smoke test:

  1. reduce over the padded tensor without the mask, so a donor with 3 visits is scored as though
     they had V and the padding value enters as a real visit;
  2. pool over visits instead of balancing over donors, which hands the deepest tenth of donors
     21.4 percent of the gradient on this cohort;
  3. never multiply by the lag, so the rate output receives no gradient and the arm silently
     becomes the deployed level arm with a spare Linear attached;
  4. invert the sign of the lag, which flips every rate the arm reports.

Each has a test below that it fails.
"""
from __future__ import annotations

import pytest
import torch

from src.training.trajectory_loss import (
    trajectory_predictions,
    trajectory_visit_loss,
    within_donor_r2,
)


def _batch(lengths: list[int], v_max: int | None = None):
    """Padded (lag, target, mask) for donors with the given visit counts, deterministic."""
    v_max = v_max or max(lengths)
    B = len(lengths)
    g = torch.Generator().manual_seed(11)
    lag = torch.zeros(B, v_max)
    target = torch.zeros(B, v_max)
    mask = torch.zeros(B, v_max, dtype=torch.bool)
    for i, n in enumerate(lengths):
        lag[i, :n] = torch.linspace(0.5, 0.5 + n, n)
        target[i, :n] = torch.randn(n, generator=g)
        mask[i, :n] = True
    return lag, target, mask


# --------------------------------------------------------------------------------------------
# WRONG IMPLEMENTATION 1: reducing without the mask
# --------------------------------------------------------------------------------------------
def test_padding_width_cannot_change_the_loss():
    """Widening the padding must leave the loss and the metric where they are.

    A mask-blind reduction divides by V instead of by the donor's own visit count, so the same
    donors in a wider tensor give a grossly different number: at V 5 against V 9 the donor means
    are off by nearly a factor of two, which is why the tolerance below still fails that
    implementation by four orders of magnitude.

    THE TOLERANCE IS NOT SLACK AND IT IS NOT THE MASK TEST. Summing a different COUNT of exact
    zeros changes torch's pairwise reduction tree, so the residual difference here is float
    reassociation over a changed shape, which is a property of the change rather than a leak. The
    decisive mask test compares SAME-SHAPED tensors with garbage written under the mask and
    demands exact equality; it is the next test in this file.
    """
    lengths = [1, 3, 5]
    lag_a, tgt_a, mask_a = _batch(lengths, v_max=5)
    level = torch.tensor([0.3, -1.2, 0.7])
    rate = torch.tensor([-0.05, 0.11, -0.2])
    loss_a = trajectory_visit_loss(level, rate, lag_a, tgt_a, mask_a)

    pad = 4
    lag_b = torch.cat([lag_a, torch.zeros(3, pad)], dim=1)
    tgt_b = torch.cat([tgt_a, torch.zeros(3, pad)], dim=1)
    mask_b = torch.cat([mask_a, torch.zeros(3, pad, dtype=torch.bool)], dim=1)
    loss_b = trajectory_visit_loss(level, rate, lag_b, tgt_b, mask_b)

    assert loss_a.item() == pytest.approx(loss_b.item(), rel=1e-6)

    # And the metric, which has the same exposure.
    r2_a = within_donor_r2(level, rate, lag_a, tgt_a, mask_a)
    r2_b = within_donor_r2(level, rate, lag_b, tgt_b, mask_b)
    assert r2_a == pytest.approx(r2_b, rel=1e-6)


def test_a_nonzero_padding_value_cannot_change_the_loss():
    """Even garbage under the mask must not move the number.

    The collate pads with zero, but nothing in the loss may DEPEND on that. This writes a large
    value into the masked region: an implementation that multiplies by the mask is unaffected, one
    that slices or fills is unaffected, and one that reduces over the raw tensor explodes.
    """
    lag, tgt, mask = _batch([2, 4], v_max=6)
    level, rate = torch.tensor([0.1, -0.4]), torch.tensor([0.02, -0.3])
    clean = trajectory_visit_loss(level, rate, lag, tgt, mask)
    clean_r2 = within_donor_r2(level, rate, lag, tgt, mask)
    lag2, tgt2 = lag.clone(), tgt.clone()
    lag2[~mask] = 999.0
    tgt2[~mask] = -999.0
    assert trajectory_visit_loss(level, rate, lag2, tgt2, mask).item() == clean.item()
    assert within_donor_r2(level, rate, lag2, tgt2, mask) == clean_r2


# --------------------------------------------------------------------------------------------
# WRONG IMPLEMENTATION 2: pooling over visits instead of balancing over donors
# --------------------------------------------------------------------------------------------
def test_donor_balanced_is_not_the_pooled_mean_and_matches_the_hand_computation():
    """One shallow donor and one deep donor, with the two reductions arithmetically separated.

    Donor A has 1 visit with a squared error of 4. Donor B has 4 visits each with a squared error
    of 1. Donor-balanced is (4 + 1) / 2 = 2.5; pooled is (4 + 4 * 1) / 5 = 1.6. An implementation
    that flattens and means returns 1.6 and fails here.
    """
    lag = torch.tensor([[0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, False, False, False],
                         [True, True, True, True]])
    # level - rate * 0 == level, so the error is level - target for every unmasked entry.
    level = torch.tensor([0.0, 0.0])
    rate = torch.tensor([0.0, 0.0])
    target = torch.tensor([[2.0, 0.0, 0.0, 0.0],
                           [1.0, -1.0, 1.0, -1.0]])

    donor = trajectory_visit_loss(level, rate, lag, target, mask, reduction="donor")
    pooled = trajectory_visit_loss(level, rate, lag, target, mask, reduction="pooled")
    assert donor.item() == pytest.approx(2.5, abs=1e-6)
    assert pooled.item() == pytest.approx(1.6, abs=1e-6)
    assert donor.item() != pytest.approx(pooled.item(), abs=1e-3)


def test_reduction_must_be_named_and_an_unknown_one_raises():
    lag, tgt, mask = _batch([2, 3])
    level, rate = torch.zeros(2), torch.zeros(2)
    with pytest.raises(ValueError, match="reduction must be one of"):
        trajectory_visit_loss(level, rate, lag, tgt, mask, reduction="mean")


# --------------------------------------------------------------------------------------------
# WRONG IMPLEMENTATION 3: never multiplying by the lag
# --------------------------------------------------------------------------------------------
def test_the_rate_output_receives_gradient_and_it_scales_with_the_lag():
    """A rate that never enters the prediction has zero gradient and the arm is the level arm.

    The gradient of the loss with respect to a donor's rate is proportional to their lags, so this
    checks both that it is non-zero and that a donor whose visits sit further back gets a larger
    one. An implementation that predicts the level at every visit fails the first assertion.
    """
    lag = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
    mask = torch.ones(2, 2, dtype=torch.bool)
    target = torch.zeros(2, 2)
    level = torch.zeros(2, requires_grad=True)
    rate = torch.zeros(2, requires_grad=True)
    # A non-zero starting point, or the gradient at the exact optimum is legitimately zero.
    rate2 = rate + 0.1
    loss = trajectory_visit_loss(level, rate2, lag, target, mask)
    loss.backward()
    assert rate.grad is not None
    assert rate.grad.abs().min() > 0
    assert rate.grad[1].abs() > rate.grad[0].abs()


def test_a_donor_whose_only_visit_is_at_death_gives_the_rate_no_gradient():
    """The deployed case, recovered exactly rather than special-cased.

    A single visit at lag zero constrains the level and says nothing about the rate, so its rate
    gradient is exactly zero. This is what "the arm reduces to the deployed arm" means at the level
    of one donor, and it is also the assertion that the lag really multiplies the rate.
    """
    lag = torch.zeros(1, 1)
    mask = torch.ones(1, 1, dtype=torch.bool)
    target = torch.tensor([[0.4]])
    level = torch.zeros(1, requires_grad=True)
    rate = torch.zeros(1, requires_grad=True)
    trajectory_visit_loss(level, rate + 0.3, lag, target, mask).backward()
    assert rate.grad.abs().item() == 0.0
    assert level.grad.abs().item() > 0


def test_reduces_to_the_deployed_mse_when_every_donor_has_one_visit_at_death():
    """With one visit at lag zero per donor the loss IS the deployed L_main term."""
    B = 7
    g = torch.Generator().manual_seed(3)
    level = torch.randn(B, generator=g)
    rate = torch.randn(B, generator=g)
    target = torch.randn(B, 1, generator=g)
    lag = torch.zeros(B, 1)
    mask = torch.ones(B, 1, dtype=torch.bool)
    got = trajectory_visit_loss(level, rate, lag, target, mask)
    want = torch.nn.functional.mse_loss(level, target.squeeze(1))
    assert got.item() == pytest.approx(want.item(), abs=1e-7)


# --------------------------------------------------------------------------------------------
# WRONG IMPLEMENTATION 4: inverting the sign of the lag
# --------------------------------------------------------------------------------------------
def test_an_oracle_donor_makes_the_loss_exactly_zero_only_under_the_stated_sign():
    """`lag` counts BACKWARD from death, so the prediction is `level - rate * lag`.

    Two donors are built with exact trajectories under that convention. The loss at the generating
    parameters is exactly zero. Feeding the negated rate, which is what a sign-flipped
    implementation effectively does, is strictly positive. A flipped implementation returns zero
    for the negated rate and non-zero for the true one, so it fails both halves.
    """
    lag = torch.tensor([[0.0, 2.0, 5.0], [1.0, 4.0, 0.0]])
    mask = torch.tensor([[True, True, True], [True, True, False]])
    level = torch.tensor([1.5, -0.5])
    rate = torch.tensor([-0.2, 0.3])   # donor 0 declined, donor 1 improved
    target = level.unsqueeze(1) - rate.unsqueeze(1) * lag
    target = target * mask

    assert trajectory_visit_loss(level, rate, lag, target, mask).item() == pytest.approx(0.0, abs=1e-12)
    assert trajectory_visit_loss(level, -rate, lag, target, mask).item() > 1e-3


def test_a_declining_donor_is_predicted_higher_further_back():
    """The sign convention, stated as the biology it encodes.

    A donor who declined has a NEGATIVE rate, because the deployed rate target is a slope on
    FORWARD time. Their predicted composite must therefore be higher at larger lag, that is
    further before death.
    """
    pred = trajectory_predictions(
        level=torch.tensor([0.0]), rate=torch.tensor([-0.25]),
        visit_lag=torch.tensor([[0.0, 4.0]]),
    )
    assert pred[0, 1].item() > pred[0, 0].item()


# --------------------------------------------------------------------------------------------
# The within-donor metric: what it is a function of, and where its zero actually is
# --------------------------------------------------------------------------------------------
def test_the_within_donor_metric_does_not_move_when_the_level_changes():
    """The whole point of the metric: it is a function of the RATE output alone.

    If this fails the monitored metric is level-sensitive, the rate output is an auxiliary head
    under the main task's stopping rule, and the arm walks into the failure it was designed to
    avoid.
    """
    lag, tgt, mask = _batch([2, 4, 6])
    rate = torch.tensor([-0.1, 0.05, 0.2])
    a = within_donor_r2(torch.tensor([0.0, 0.0, 0.0]), rate, lag, tgt, mask)
    b = within_donor_r2(torch.tensor([5.0, -3.0, 100.0]), rate, lag, tgt, mask)
    assert a == pytest.approx(b, abs=1e-9)


def test_a_zero_rate_for_every_donor_scores_exactly_zero():
    """The metric's true no-information point: no time claim at all."""
    lag, tgt, mask = _batch([2, 3, 7])
    r2 = within_donor_r2(
        torch.randn(3), torch.zeros(3), lag, tgt, mask,
    )
    assert r2 == pytest.approx(0.0, abs=1e-12)


def test_a_cohort_constant_NONZERO_rate_does_not_score_zero():
    """MEASURED, AND IT IS WHY THE METRIC NEEDS A SECOND REFERENCE POINT.

    It is tempting to assert that a predictor using no donor-specific information scores zero. That
    is false here and the falsehood matters: a constant rate ``c`` gives a demeaned prediction of
    ``-c (t - tbar_i)``, which is a real claim about time, so its score is zero only at ``c = 0``.
    On the real cohort the BEST cohort-constant rate is +0.03695 composite units per forward year
    and scores a within-donor R2 of **0.0913** while using nothing about any individual donor.

    So 0.0913 is the level a value has to clear before it is evidence of donor-specific rate
    information, and this test exists so nobody "fixes" the metric to force a constant to zero.
    """
    lag = torch.tensor([[0.0, 1.0, 2.0], [0.0, 3.0, 6.0]])
    mask = torch.ones(2, 3, dtype=torch.bool)
    target = torch.tensor([[0.5, 0.0, -0.5], [1.0, 0.0, -1.0]])
    r2 = within_donor_r2(
        torch.zeros(2), torch.full((2,), 0.4), lag, target, mask,
    )
    assert abs(r2) > 1e-6


def test_single_visit_donors_drop_out_of_the_metric_but_not_out_of_the_loss():
    """They contribute exactly zero to both sums of the metric, and a real term to the loss."""
    lag = torch.tensor([[0.0, 0.0, 0.0], [0.0, 2.0, 4.0]])
    mask = torch.tensor([[True, False, False], [True, True, True]])
    target = torch.tensor([[9.0, 0.0, 0.0], [0.3, -0.2, 0.1]])
    level, rate = torch.tensor([0.0, 0.0]), torch.tensor([0.1, -0.1])

    with_single = within_donor_r2(level, rate, lag, target, mask)
    only_deep = within_donor_r2(level[1:], rate[1:], lag[1:], target[1:], mask[1:])
    assert with_single == pytest.approx(only_deep, abs=1e-9)

    # but the shallow donor's large error is fully present in the loss
    loss_both = trajectory_visit_loss(level, rate, lag, target, mask).item()
    loss_deep = trajectory_visit_loss(level[1:], rate[1:], lag[1:], target[1:], mask[1:]).item()
    assert loss_both > loss_deep


def test_a_donor_with_no_valid_visit_raises_rather_than_returning_nan():
    lag, tgt, mask = _batch([3, 3])
    mask[0] = False
    with pytest.raises(ValueError, match="zero valid visits"):
        trajectory_visit_loss(torch.zeros(2), torch.zeros(2), lag, tgt, mask)


# --------------------------------------------------------------------------------------------
# The anchor knob, and the property that makes the monitored metric safe under it
# --------------------------------------------------------------------------------------------
def test_the_anchor_moves_where_the_level_is_defined_and_nothing_else():
    """A cohort-fixed anchor shifts the level's meaning by `rate * anchor` and leaves the shape.

    At anchor `a` the prediction is `level - rate * (lag - a)`, so a donor's whole predicted curve
    is the same curve with its zero moved. The test pins that identity rather than the arithmetic:
    predicting at anchor `a` with level `L` equals predicting at anchor 0 with level `L + rate * a`.
    """
    lag = torch.tensor([[0.0, 2.0, 5.0]])
    level, rate = torch.tensor([1.0]), torch.tensor([-0.2])
    a = 4.0
    shifted = trajectory_predictions(level, rate, lag, anchor_lag_years=a)
    same = trajectory_predictions(level + rate * a, rate, lag)
    assert torch.allclose(shifted, same, atol=1e-6)


def test_the_within_donor_metric_is_invariant_to_the_anchor():
    """Which is why the monitored metric needs no anchor argument at all.

    Demeaning removes any constant shift along the lag axis, so the metric a checkpoint is selected
    on cannot move because someone changed where the level is defined.
    """
    lag, tgt, mask = _batch([2, 4, 6])
    level, rate = torch.tensor([0.3, -1.0, 0.5]), torch.tensor([-0.1, 0.05, 0.2])
    at_zero = within_donor_r2(level, rate, lag, tgt, mask)
    at_four = within_donor_r2(level + rate * 4.0, rate, lag, tgt, mask)
    assert at_zero == pytest.approx(at_four, abs=1e-9)
