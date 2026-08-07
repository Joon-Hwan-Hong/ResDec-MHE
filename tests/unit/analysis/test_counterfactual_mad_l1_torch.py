"""MAD-weighted L1 distance on the ON-DEVICE (torch) counterfactual search.

The torch solver is the one the production driver calls, so the reference's
dispersion-weighted L1 has to exist on that path and has to agree with the numpy
solver. This file covers the torch path only; the numpy solver's option is covered
in ``test_counterfactual_mad_l1.py``.

Everything runs on ``device="cpu"``: the arithmetic path is identical to the GPU
one and only the tensor device differs, so a CPU run keeps the file fast and
deterministic without weakening what it pins.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from src.analysis.counterfactual_resilience import (
    find_counterfactual_mode_a_adaptive_batch,
    find_counterfactual_mode_a_adaptive_batch_torch,
)

DEVICE = "cpu"

# Literals recorded from the squared-L2 solver, with the closure defined below and
# the arguments each test passes. They are pasted rather than recomputed on the
# fly: a guard that derives its own expectation from the code under test asserts
# only that the code equals itself.
EXPECTED_L2SQ_XCF_EXHAUSTED = [
    [0.7575756311416626, 0.3787878155708313, 0.18939390778541565],
    [-0.7575756311416626, -0.3787878155708313, -0.18939390778541565],
]
EXPECTED_L2SQ_XCF_CONVERGED = [
    [0.7615612745285034, 0.3807806372642517, 0.19039031863212585],
    [-0.7615612745285034, -0.3807806372642517, -0.19039031863212585],
]
EXPECTED_L2SQ_XCF_BUDGET = [
    [0.5118615031242371, 0.38093075156211853, 0.3154653310775757],
]

# Whether the numpy solver carries the same option yet. The two solvers' options
# live in separate commits, and the production-against-production parity test can
# only run once both are present.
_NUMPY_SOLVER_HAS_DISTANCE = (
    "distance"
    in inspect.signature(find_counterfactual_mode_a_adaptive_batch).parameters
)


def _linear_torch_closure(w, device: str = DEVICE):
    """On-device ``f_and_grad_batch_torch`` for ``f(x) = w . x``.

    Runs one batched forward and backward through autograd, matching the
    orchestrator contract, so the tests exercise the same grad-extraction seam the
    real model closure uses.
    """
    wt = torch.as_tensor(np.asarray(w, dtype=np.float64), dtype=torch.float32,
                         device=device)

    def f_and_grad_batch_torch(x):
        if x.grad is not None:
            x.grad = None
        y = (wt.unsqueeze(0) * x).sum(dim=1)
        y.sum().backward()
        return y.detach(), x.grad.detach()

    return f_and_grad_batch_torch


def _linear_numpy_closure(w):
    """Numpy ``f_and_grad_batch`` for the same linear model, in float64."""
    w_np = np.asarray(w, dtype=np.float64)

    def f_and_grad_batch(X):
        X = np.asarray(X, dtype=np.float64)
        return X @ w_np, np.broadcast_to(w_np, X.shape).copy()

    return f_and_grad_batch


# --------------------------------------------------------------------------
# 1. Inertness: the default distance is untouched.
# --------------------------------------------------------------------------

def test_default_distance_reproduces_the_recorded_squared_l2_solution():
    """INERTNESS GUARD for the deployed path.

    Every deployed counterfactual number is measured under squared L2, so adding
    an option must leave that path's output identical. The change is a branch
    around an unchanged arithmetic expression on a fixed device with no RNG, so it
    is INERT and exact equality is the correct instrument; a tolerance would pass
    on a reassociated expression that ought to fail here.

    Three configurations, so the pin covers the lambda-exhausted branch, the
    freeze-on-tolerance branch, and the two feasible-set projections.
    """
    w = [1.0, 0.5, 0.25]

    exhausted = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), np.zeros((2, 3)), np.array([1.0, -1.0]),
        device=DEVICE, max_steps=50,
    )
    assert [r.x_cf.tolist() for r in exhausted] == EXPECTED_L2SQ_XCF_EXHAUSTED
    assert [r.success for r in exhausted] == [False, False]

    converged = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), np.zeros((2, 3)), np.array([1.0, -1.0]),
        device=DEVICE, max_steps=400, lr=0.01,
    )
    assert [r.x_cf.tolist() for r in converged] == EXPECTED_L2SQ_XCF_CONVERGED
    assert [r.success for r in converged] == [True, True]
    assert [r.n_steps_used for r in converged] == [90, 90]

    budget = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), np.full((1, 3), 0.25), np.array([2.0]),
        device=DEVICE, max_steps=120, l2_budget=0.3, nonnegative=True,
    )
    assert [r.x_cf.tolist() for r in budget] == EXPECTED_L2SQ_XCF_BUDGET


def test_squared_l2_leaves_the_mad_fields_unset():
    """``None`` on the squared-L2 path distinguishes "does not apply" from a value.

    Populating them with 0.0 and the full feature count would read downstream as a
    real MAD-L1 distance of zero over a full perturbable set, which is a different
    claim from "this run did not use that distance".
    """
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure([1.0, 0.5]), np.zeros((1, 2)), np.array([0.5]),
        device=DEVICE, max_steps=50,
    )
    assert res[0].mad_l1_distance is None
    assert res[0].n_features_perturbable is None


# --------------------------------------------------------------------------
# 2. The substantive behaviour of the new distance.
# --------------------------------------------------------------------------

def test_mad_l1_produces_a_sparser_perturbation_than_squared_l2():
    """With a linear ``f`` every coordinate has a nonzero gradient, so squared L2
    moves all of them. MAD-L1 moves only those whose gradient beats their own
    price, which is the sparsity the reference's distance is chosen for.
    """
    w = [1.0, 0.01, 0.001]
    x_init = np.zeros((1, 3))
    target = np.array([0.5])

    l2 = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), x_init, target, device=DEVICE, max_steps=200,
    )
    l1 = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), x_init, target, device=DEVICE, max_steps=200,
        distance="mad_l1", mad=np.array([1.0, 1.0, 1.0]),
        perturbable=np.array([True, True, True]),
    )
    n_moved_l2 = int((l2[0].x_cf != 0.0).sum())
    n_moved_l1 = int((l1[0].x_cf != 0.0).sum())
    assert n_moved_l2 == 3
    assert n_moved_l1 < n_moved_l2


def test_excluded_features_never_move():
    """A zero-MAD feature is frozen EXACTLY, not merely shrunk.

    The freeze is load-bearing rather than cosmetic: an excluded feature gets
    ``inv_mad = 0``, so its prox threshold is zero and the prox step is the
    identity on it. Nothing but the gradient mask holds it at ``x_init``.
    """
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure([1.0, 1.0, 1.0]), np.zeros((1, 3)), np.array([0.5]),
        device=DEVICE, max_steps=200, distance="mad_l1",
        mad=np.array([1.0, 0.0, 1.0]),
        perturbable=np.array([True, False, True]),
    )
    assert res[0].x_cf[1] == 0.0


def test_a_cheap_feature_moves_further_than_an_expensive_one_at_equal_gradient():
    """The whole mechanism, isolated: identical gradients, different MAD.

    The low-MAD coordinate is the sparse-gene analogue, and the search declines to
    spend on it even though it would move the prediction exactly as much per unit.
    """
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure([1.0, 1.0]), np.zeros((1, 2)), np.array([0.5]),
        device=DEVICE, max_steps=200, distance="mad_l1",
        mad=np.array([10.0, 0.001]), perturbable=np.array([True, True]),
    )
    assert abs(res[0].x_cf[0]) > abs(res[0].x_cf[1])


# --------------------------------------------------------------------------
# 3. Validation.
# --------------------------------------------------------------------------

def test_unknown_distance_is_refused():
    with pytest.raises(ValueError, match="unknown distance"):
        find_counterfactual_mode_a_adaptive_batch_torch(
            _linear_torch_closure([1.0, 1.0]), np.zeros((1, 2)), np.array([0.5]),
            device=DEVICE, distance="cosine",
        )


def test_mad_l1_requires_mad_and_perturbable():
    with pytest.raises(ValueError, match="distance='mad_l1' requires"):
        find_counterfactual_mode_a_adaptive_batch_torch(
            _linear_torch_closure([1.0, 1.0]), np.zeros((1, 2)), np.array([0.5]),
            device=DEVICE, distance="mad_l1",
        )
    with pytest.raises(ValueError, match="distance='mad_l1' requires"):
        find_counterfactual_mode_a_adaptive_batch_torch(
            _linear_torch_closure([1.0, 1.0]), np.zeros((1, 2)), np.array([0.5]),
            device=DEVICE, distance="mad_l1", mad=np.array([1.0, 1.0]),
        )


def test_mad_and_perturbable_must_match_the_feature_axis():
    """A short ``mad`` would otherwise broadcast against the feature axis and price
    the wrong features, silently.
    """
    with pytest.raises(ValueError, match="to match x_init's feature axis"):
        find_counterfactual_mode_a_adaptive_batch_torch(
            _linear_torch_closure([1.0, 1.0, 1.0]), np.zeros((1, 3)),
            np.array([0.5]), device=DEVICE, distance="mad_l1",
            mad=np.array([1.0, 1.0]), perturbable=np.array([True, True]),
        )


# --------------------------------------------------------------------------
# 4. Parity against the numpy reference.
# --------------------------------------------------------------------------

def _numpy_ista_reference(w, X_init, target, *, mad, perturbable, lr, lam,
                          max_steps):
    """Float64 transcription of the proximal-gradient inner loop.

    A single fixed lambda and a fixed step count, which is what the solver does
    when ``lambda_start == lambda_max`` and the tolerance is never met, so the two
    run the same number of iterations of the same recurrence and any difference
    between them is precision rather than schedule.
    """
    X_init = np.asarray(X_init, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    perturbable = np.asarray(perturbable, dtype=bool)
    inv_mad = np.zeros(w.shape[0], dtype=np.float64)
    inv_mad[perturbable] = 1.0 / np.asarray(mad, dtype=np.float64)[perturbable]

    x = X_init.copy()
    for _ in range(max_steps):
        residual = x @ w - target
        grad_L = 2.0 * lam * residual[:, None] * np.broadcast_to(w, x.shape)
        grad_L = grad_L * perturbable[None, :]
        row_norms = np.linalg.norm(grad_L, axis=1)
        safe = np.where(row_norms > 0.0, row_norms, 1.0)
        scale = np.where(row_norms > 1.0, 1.0 / safe, 1.0)
        grad_L = grad_L * scale[:, None]
        x = x - lr * grad_L
        thresh = (lr * scale)[:, None] * inv_mad[None, :]
        d = x - X_init
        x = X_init + np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0)
    return x


def _parity_problem():
    """A fixed problem with three kinds of coordinate, well clear of the boundary.

    A coordinate moves under ISTA exactly when ``|2*lam*residual*w_j| * MAD_j > 1``.
    The values below put every coordinate one to two orders of magnitude away from
    that gate over the whole residual range the run covers, so which coordinates
    freeze is not a knife-edge decision that float32 and float64 could take
    differently. ``|w_j| * MAD_j`` is about 0.5 for the seven movers, about 0.002
    for the three frozen by price, and features 2 and 8 are excluded outright.
    """
    w = np.array([1.0, -0.8, 0.6, 1.4, -1.1, 0.9, 0.7, -1.3, 1.2, -0.5, 0.4, -0.9])
    mad = np.array([0.5, 0.6, 0.0, 0.4, 0.002, 0.55, 0.003, 0.45, 0.0, 0.0035, 0.9, 0.5])
    perturbable = mad > 0.0
    rng = np.random.default_rng(20260807)
    X_init = rng.uniform(0.5, 1.5, size=(3, 12))
    target = X_init @ w + np.array([0.7, 0.45, 0.9])
    return w, mad, perturbable, X_init, target


# One lambda and a tolerance the run cannot reach, so both solvers execute exactly
# `max_steps` iterations of the same recurrence and any difference between them is
# precision rather than schedule.
#
# The step size is small deliberately. At a FIXED lambda the MAD-L1 objective's
# minimiser sits at a residual bounded away from zero, because the L1 term prices
# the last part of the move above what it buys; with a step large enough to
# overshoot that minimiser the iteration enters a sawtooth limit cycle, in which
# the accumulated perturbation is annihilated by the prox and rebuilt. Sampling a
# limit cycle at a fixed step index measures the PHASE, not the algorithm, and
# float32 and float64 land at different phases. These settings keep the run inside
# the monotone approach, which the test asserts rather than assumes.
_PARITY_KW = dict(lr=0.005, lam=40.0, max_steps=30)


def _deltas(results):
    """Per-solver perturbation, each against ITS OWN ``x_init``.

    The torch solver's ``x_init`` is the float32 round-trip of the caller's array,
    and ``x_cf - x_init`` is the quantity the artifact ships. Differencing against
    the caller's float64 array instead would fold that quantization (order 1e-9)
    into the delta and report every frozen coordinate as moved.
    """
    return np.concatenate([r.x_cf - r.x_init for r in results])


def _assert_monotone_approach(results):
    """The run approached the target without crossing it.

    Guards the regime the parity comparison is only valid in, so a later change to
    the step size or the step count cannot silently move the test into the limit
    cycle and leave the tolerances to absorb it.
    """
    for r in results:
        start = r.y_init - r.target_y
        end = r.y_cf - r.target_y
        assert np.sign(end) == np.sign(start)
        assert abs(end) < abs(start)


def test_torch_matches_an_independent_numpy_reference_on_the_l1_path():
    """STATISTICAL, not bit-identity.

    The torch path is float32 and the reference float64, so this is a
    REASSOCIATION and equality is the wrong bar; rank agreement plus a magnitude
    tolerance is the right one.

    The sparsity pattern is asserted EXACTLY, and deliberately with a different
    instrument, because which coordinates are frozen is a BRANCH OUTCOME rather
    than a float value. A pattern disagreement means one implementation decided
    differently about what to freeze, which no tolerance on magnitudes should be
    allowed to absorb.
    """
    w, mad, perturbable, X_init, target = _parity_problem()

    ref_x = _numpy_ista_reference(
        w, X_init, target, mad=mad, perturbable=perturbable, **_PARITY_KW,
    )
    got = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), X_init, target, device=DEVICE,
        lr=_PARITY_KW["lr"], max_steps=_PARITY_KW["max_steps"],
        lambda_start=_PARITY_KW["lam"], lambda_max=_PARITY_KW["lam"],
        tol=1e-12, distance="mad_l1", mad=mad, perturbable=perturbable,
    )
    _assert_monotone_approach(got)

    ref_delta = (ref_x - X_init).ravel()
    torch_delta = _deltas(got)

    # The problem must not be degenerate in either direction, or both instruments
    # below pass vacuously.
    assert 0 < int((ref_delta != 0.0).sum()) < ref_delta.size

    rho = spearmanr(ref_delta, torch_delta).statistic
    assert not np.isnan(rho)
    assert rho > 0.99
    assert np.abs(ref_delta - torch_delta).max() < 1e-4
    assert ((ref_delta != 0.0) == (torch_delta != 0.0)).all()


@pytest.mark.skipif(
    not _NUMPY_SOLVER_HAS_DISTANCE,
    reason=(
        "find_counterfactual_mode_a_adaptive_batch has no `distance` parameter in "
        "this tree, so the production-against-production comparison has nothing to "
        "compare against. It runs as soon as the numpy solver carries the option."
    ),
)
def test_torch_and_numpy_solvers_agree_on_the_l1_path():
    """The same instrument as above, between the two PRODUCTION solvers.

    The independent reference pins the torch arithmetic; this pins the two shipped
    code paths against each other, which is what the driver's result depends on.
    """
    w, mad, perturbable, X_init, target = _parity_problem()
    common = dict(
        lr=_PARITY_KW["lr"], max_steps=_PARITY_KW["max_steps"],
        lambda_start=_PARITY_KW["lam"], lambda_max=_PARITY_KW["lam"],
        tol=1e-12, distance="mad_l1", mad=mad, perturbable=perturbable,
    )
    np_res = find_counterfactual_mode_a_adaptive_batch(
        _linear_numpy_closure(w), X_init, target, **common,
    )
    torch_res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), X_init, target, device=DEVICE, **common,
    )
    _assert_monotone_approach(np_res)
    _assert_monotone_approach(torch_res)
    np_delta = _deltas(np_res)
    torch_delta = _deltas(torch_res)

    assert 0 < int((np_delta != 0.0).sum()) < np_delta.size
    rho = spearmanr(np_delta, torch_delta).statistic
    assert not np.isnan(rho)
    assert rho > 0.99
    assert np.abs(np_delta - torch_delta).max() < 1e-4
    assert ((np_delta != 0.0) == (torch_delta != 0.0)).all()


# --------------------------------------------------------------------------
# 5. What the result records about the run.
# --------------------------------------------------------------------------

def test_mad_l1_distance_is_the_dispersion_weighted_l1_not_the_raw_one():
    """Catches the two ways the recorded distance goes wrong without looking wrong:
    omitting the weight, and multiplying by MAD instead of dividing by it. The MAD
    values here are deliberately far from 1.0, which is the only setting in which
    those three quantities differ.
    """
    w = [1.0, 1.0, 1.0]
    mad = np.array([4.0, 0.25, 2.0])
    perturbable = np.array([True, True, True])
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), np.zeros((1, 3)), np.array([0.6]),
        device=DEVICE, max_steps=200, distance="mad_l1", mad=mad,
        perturbable=perturbable,
    )
    delta = res[0].x_cf - res[0].x_init
    expected = float(np.sum(np.abs(delta) / mad))
    assert res[0].mad_l1_distance == pytest.approx(expected, rel=1e-6, abs=1e-9)
    # The three candidate formulas must actually be distinguishable here.
    assert expected != pytest.approx(float(np.sum(np.abs(delta))))
    assert expected != pytest.approx(float(np.sum(np.abs(delta) * mad)))


def test_n_features_perturbable_counts_the_mask_not_the_feature_axis():
    """Catches populating the field with ``n_features``.

    The count is what tells a reader the search ran in a REDUCED feature space, so
    a value equal to the full axis silently claims it did not.
    """
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure([1.0, 1.0, 1.0, 1.0]), np.zeros((1, 4)),
        np.array([0.5]), device=DEVICE, max_steps=100, distance="mad_l1",
        mad=np.array([1.0, 0.0, 2.0, 0.0]),
        perturbable=np.array([True, False, True, False]),
    )
    assert res[0].n_features_perturbable == 2


def test_mad_l1_path_still_respects_the_feasible_set_projections():
    """The non-negativity clamp and the L2 budget must still bind on the new path.

    The realistic regression is a branch that wraps the update and returns early,
    leaving the projections applied to the pre-prox iterate or not at all. Both
    show up here as a returned point outside the set the caller asked for.
    """
    w = [1.0, -1.0, 0.5]
    x_init = np.full((1, 3), 0.05)
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), x_init, np.array([3.0]), device=DEVICE,
        max_steps=200, l2_budget=0.2, nonnegative=True, distance="mad_l1",
        mad=np.array([2.0, 2.0, 2.0]), perturbable=np.array([True, True, True]),
    )
    x_cf = res[0].x_cf
    assert float(x_cf.min()) >= 0.0
    assert float(np.linalg.norm(x_cf - res[0].x_init)) <= 0.2 + 1e-5


def test_a_subject_already_at_target_keeps_the_mad_fields_populated():
    """The freeze-at-entry path returns without ever entering the inner loop.

    A subject that starts at target must still carry the distance and the
    perturbable count, because those describe the RUN, not the trajectory. Leaving
    them ``None`` for such a subject would make one row of an artifact look like it
    came from a squared-L2 run.
    """
    w = [1.0, 1.0]
    x_init = np.zeros((2, 2))
    res = find_counterfactual_mode_a_adaptive_batch_torch(
        _linear_torch_closure(w), x_init, np.array([0.0, 0.5]), device=DEVICE,
        max_steps=200, distance="mad_l1", mad=np.array([1.0, 2.0]),
        perturbable=np.array([True, True]),
    )
    assert res[0].success is True
    assert res[0].n_steps_used == 0
    assert res[0].mad_l1_distance == 0.0
    assert res[0].n_features_perturbable == 2
    assert res[1].n_features_perturbable == 2
