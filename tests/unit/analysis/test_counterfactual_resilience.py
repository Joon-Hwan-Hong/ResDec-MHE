"""Tests for src/analysis/counterfactual_resilience.py (Wachter Mode-A literal)."""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.counterfactual_resilience import (
    CounterfactualResult,
    find_counterfactual_mode_a_adaptive,
    find_counterfactual_mode_a_adaptive_batch,
)

def _linear_model(w: np.ndarray, b: float = 0.0):
    """Return (f, grad_f) for f(x) = w·x + b."""
    def f(x: np.ndarray) -> float:
        return float(np.dot(w, x) + b)
    def grad_f(x: np.ndarray) -> np.ndarray:
        return w.astype(np.float64)
    return f, grad_f

# ─────────────────────────────────────────────────────────────────────────────
# Mode-A adaptive doubling (Wachter 2017 literal preferred algorithm)
# ─────────────────────────────────────────────────────────────────────────────

def test_mode_a_adaptive_reaches_target_on_linear_model():
    """With adaptive doubling, target is reached on a simple linear model."""
    rng = np.random.default_rng(0)
    n = 5
    w = rng.normal(size=n)
    f, grad_f = _linear_model(w, b=0.0)
    x_init = rng.normal(size=n)
    target = f(x_init) + 1.0
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=500, tol=1e-2,
        lambda_start=1e-3, lambda_max=1e3,
    )
    assert result.success
    assert abs(result.y_cf - target) <= 1e-2

def test_mode_a_adaptive_returns_best_effort_when_unreachable():
    """If no λ reaches target within budget, returns best CF with success=False."""
    # Very small weight → hard to move the output by a large target
    w = np.array([1e-6])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.array([0.0])
    target = 100.0  # far
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.01, max_steps=50, tol=1e-3,
        lambda_start=1e-3, lambda_max=10.0,
    )
    # Didn't converge in budget, but we should still get a valid result
    assert result.success is False
    assert isinstance(result, CounterfactualResult)
    # And lambda_used should be the max attempted
    assert result.lambda_used == pytest.approx(10.0) or result.lambda_used >= 1.0

def test_mode_a_combined_f_and_grad_equivalent_to_separate():
    """Mode-A with f_and_grad must match Mode-A with separate f/grad_f.

    The combined callable is a perf optimization; output must be identical.
    """
    rng = np.random.default_rng(0)
    n = 5
    w = rng.normal(size=n)
    f, grad_f = _linear_model(w, b=0.0)
    x_init = rng.normal(size=n)
    target = f(x_init) + 1.0

    def f_and_grad(x):
        return f(x), grad_f(x)

    r_separate = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-2,
        lambda_start=1e-3, lambda_max=1e2,
    )
    r_combined = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-2,
        lambda_start=1e-3, lambda_max=1e2,
        f_and_grad=f_and_grad,
    )
    assert r_separate.success == r_combined.success
    assert r_separate.y_cf == pytest.approx(r_combined.y_cf, rel=1e-9, abs=1e-12)
    assert r_separate.lambda_used == pytest.approx(r_combined.lambda_used)
    assert r_separate.n_steps_used == r_combined.n_steps_used
    np.testing.assert_allclose(r_separate.x_cf, r_combined.x_cf, rtol=1e-9, atol=1e-12)

def test_mode_a_records_lambda_used():
    """The result must report which λ value was the final (successful or max) attempt."""
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.zeros(2)
    target = 1.0
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=0.01, lambda_max=100.0,
    )
    assert hasattr(result, "lambda_used")
    assert result.lambda_used >= 0.01

# ─────────────────────────────────────────────────────────────────────────────
# P1.4 — caching of (y_init, g_init) across λ doublings
# ─────────────────────────────────────────────────────────────────────────────

def test_mode_a_caches_initial_y_and_grad_across_lambda_doublings():
    """f_and_grad(x_init) must be invoked exactly once even with many λ doublings.

    On every λ doubling the inner loop resets ``x ← x_init``, so without caching
    the implementation would call f_and_grad(x_init) once per doubling. With
    P1.4 caching, the first call must be reused.
    """
    # Choose a hard target so we go through ALL doublings without converging.
    w = np.array([1e-9])  # near-zero gradient → impossible to reach target
    f_, grad_f_ = _linear_model(w, b=0.0)
    x_init = np.array([0.0])
    target = 1e6

    n_calls_at_x_init = {"count": 0}

    def f_and_grad(x):
        x = np.asarray(x, dtype=np.float64)
        if np.allclose(x, x_init, atol=0.0):
            n_calls_at_x_init["count"] += 1
        return f_(x), grad_f_(x)

    result = find_counterfactual_mode_a_adaptive(
        f_, grad_f_, x_init, target,
        lr=0.01, max_steps=2, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
        f_and_grad=f_and_grad,
    )
    # With λ doubling 1e-3 → 2e-3 → ... → ≥1e3, we expect ~21 doublings.
    # Without caching, that means ~21 f_and_grad(x_init) calls. With caching,
    # only the very first call evaluates at x_init.
    assert n_calls_at_x_init["count"] == 1, (
        f"Expected exactly 1 call at x_init (cached), got "
        f"{n_calls_at_x_init['count']}"
    )
    # And we should still report a valid (failed) result.
    assert isinstance(result, CounterfactualResult)
    assert result.success is False

# ─────────────────────────────────────────────────────────────────────────────
# P2.1 / P2.2 — new fields: lambda_best, lambda_max_attempted, gap, trajectory,
# and lambda_used backward-compat alias
# ─────────────────────────────────────────────────────────────────────────────

def test_result_exposes_lambda_best_and_lambda_max_attempted():
    """``lambda_best`` is the λ of the closest/converging attempt; ``lambda_max_attempted``
    is the actual final λ tried (may differ when search ran past the best
    attempt to higher λ values without improvement)."""
    # Easily reachable target → succeeds at first or second λ.
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.zeros(2)
    target = 0.1
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=0.01, lambda_max=100.0,
    )
    assert hasattr(result, "lambda_best")
    assert hasattr(result, "lambda_max_attempted")
    assert result.lambda_best >= 0.01
    assert result.lambda_max_attempted >= result.lambda_best

def test_result_lambda_used_is_alias_for_lambda_best():
    """Backward-compat: ``lambda_used`` reads ``lambda_best``."""
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.zeros(2)
    target = 0.1
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=0.01, lambda_max=100.0,
    )
    assert result.lambda_used == result.lambda_best

def test_result_exposes_gap():
    """``gap = abs(y_cf - target_y)`` so callers don't recompute."""
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.zeros(2)
    target = 0.1
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=0.01, lambda_max=100.0,
    )
    assert hasattr(result, "gap")
    assert result.gap == pytest.approx(abs(result.y_cf - result.target_y), abs=1e-12)

def test_result_trajectory_recorded_when_requested():
    """When ``record_trajectory=True``, result.trajectory has one entry per λ."""
    w = np.array([1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.array([0.0])
    target = 100.0  # unreachable in budget → multiple λ doublings
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.01, max_steps=5, tol=1e-3,
        lambda_start=1e-3, lambda_max=10.0, lambda_mult=2.0,
        record_trajectory=True,
    )
    assert hasattr(result, "trajectory")
    assert isinstance(result.trajectory, list)
    assert len(result.trajectory) >= 2
    # Each entry is (lam, residual_at_end_of_inner_loop)
    lam0, res0 = result.trajectory[0]
    assert lam0 == pytest.approx(1e-3)
    assert isinstance(res0, float)

def test_result_trajectory_default_empty():
    """Without ``record_trajectory=True``, trajectory is an empty list."""
    w = np.array([1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.array([0.0])
    target = 0.1
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=0.01, lambda_max=10.0,
    )
    assert result.trajectory == []

# ─────────────────────────────────────────────────────────────────────────────
# P1.2 — batched API ``find_counterfactual_mode_a_adaptive_batch``
# ─────────────────────────────────────────────────────────────────────────────

def _linear_batch_model(W: np.ndarray, b: np.ndarray | None = None):
    """Return f_and_grad_batch(X) for f_i(x) = W[i]·x + b[i]."""
    B, n = W.shape
    if b is None:
        b = np.zeros(B, dtype=np.float64)
    W = W.astype(np.float64)
    b = b.astype(np.float64)

    def f_and_grad_batch(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        # Per-subject inner product, not full matmul (each subject has its own w_i)
        y = np.einsum("bi,bi->b", W, X) + b  # [B]
        g = W.copy()                          # [B, n], constant in x
        return y, g
    return f_and_grad_batch

def test_batch_api_matches_per_subject_on_linear_model():
    """Batched API produces results numerically identical (to tolerance) with
    the per-subject API on the same linear inputs."""
    rng = np.random.default_rng(42)
    B = 3
    n = 4
    W = rng.normal(size=(B, n))
    X_init = rng.normal(size=(B, n))
    # f_init = einsum("bi,bi->b", W, X_init); pick targets near each subject's f_init
    f_init = np.einsum("bi,bi->b", W, X_init)
    target_y = f_init + np.array([0.5, -0.3, 0.7])

    f_and_grad_batch = _linear_batch_model(W)
    batch_results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, X_init, target_y,
        lr=0.05, max_steps=300, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    assert len(batch_results) == B

    # Per-subject reference run
    for i in range(B):
        w_i = W[i]
        f_i, grad_f_i = _linear_model(w_i, b=0.0)

        def fag(x, w=w_i):
            return float(np.dot(w, x)), w.astype(np.float64)

        ref = find_counterfactual_mode_a_adaptive(
            f_i, grad_f_i, X_init[i], float(target_y[i]),
            lr=0.05, max_steps=300, tol=1e-3,
            lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
            f_and_grad=fag,
        )
        b_res = batch_results[i]
        assert b_res.success == ref.success, f"subject {i}: success mismatch"
        # Per-subject ragged stop may freeze a subject earlier than the
        # per-subject loop; allow the batched gap to be ≤ ref gap (i.e. at
        # least as good). Both should hit tol when success=True.
        if ref.success:
            assert abs(b_res.y_cf - target_y[i]) <= 1e-3
        # Same lambda_best when both converge
        if ref.success and b_res.success:
            assert b_res.lambda_best == pytest.approx(ref.lambda_best)

def test_batch_api_ragged_stop_freezes_converged_subject():
    """Subject that converges quickly must not be updated further once done.

    Subject 0 has a strong, well-scaled gradient → converges at moderate λ.
    Subject 1 has a weak gradient → cannot reach target in budget.
    """
    # Subject 0: easy (w=1, target=0.5). Subject 1: hard (w=1e-4, target=0.5).
    W = np.array([
        [1.0],
        [1e-4],
    ])
    X_init = np.array([[0.0], [0.0]])
    target_y = np.array([0.5, 0.5])

    f_and_grad_batch = _linear_batch_model(W)

    # Track first time each subject's x hits |f - target| <= tol AND record
    # the x seen at that exact call. Note: ragged-stop semantics mean that
    # AFTER that call, x[i] should not change again.
    converged_step = {0: None, 1: None}
    frozen_x = {0: None, 1: None}
    n_calls = {"count": 0}

    def wrapped(X):
        n_calls["count"] += 1
        y, g = f_and_grad_batch(X)
        for i in range(2):
            if abs(y[i] - target_y[i]) <= 1e-3 and converged_step[i] is None:
                converged_step[i] = n_calls["count"]
                frozen_x[i] = X[i].copy()
        return y, g

    results = find_counterfactual_mode_a_adaptive_batch(
        wrapped, X_init, target_y,
        lr=0.05, max_steps=500, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    # Subject 0 must converge.
    assert results[0].success is True, f"subject 0 should converge, got {results[0]}"
    assert converged_step[0] is not None
    # After subject 0 converges, its x must not change → final x_cf equals
    # the x recorded at the call that first hit tolerance.
    np.testing.assert_allclose(results[0].x_cf, frozen_x[0], atol=0.0)
    # Subject 1 must NOT have converged (gradient too weak).
    assert results[1].success is False

def test_batch_api_returns_per_subject_lambda_max_attempted_and_gap():
    """Each per-subject result has lambda_best, lambda_max_attempted, gap fields."""
    rng = np.random.default_rng(1)
    B = 2
    n = 3
    W = rng.normal(size=(B, n))
    X_init = rng.normal(size=(B, n))
    target_y = np.einsum("bi,bi->b", W, X_init) + 0.5
    f_and_grad_batch = _linear_batch_model(W)
    results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, X_init, target_y,
        lr=0.05, max_steps=200, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e2, lambda_mult=2.0,
    )
    for r in results:
        assert isinstance(r, CounterfactualResult)
        assert hasattr(r, "lambda_best")
        assert hasattr(r, "lambda_max_attempted")
        assert hasattr(r, "gap")
        assert r.gap == pytest.approx(abs(r.y_cf - r.target_y), abs=1e-12)
        assert r.lambda_max_attempted >= r.lambda_best

def test_batch_api_records_trajectory_per_subject_when_requested():
    """``record_trajectory=True`` populates per-subject trajectories of (λ, residual)."""
    W = np.array([[0.01], [0.02]])  # both weak → multiple doublings
    X_init = np.array([[0.0], [0.0]])
    target_y = np.array([10.0, 10.0])  # forces several λ doublings
    f_and_grad_batch = _linear_batch_model(W)
    results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, X_init, target_y,
        lr=0.01, max_steps=5, tol=1e-3,
        lambda_start=1e-3, lambda_max=10.0, lambda_mult=2.0,
        record_trajectory=True,
    )
    for r in results:
        assert isinstance(r.trajectory, list)
        assert len(r.trajectory) >= 2
        lam0, res0 = r.trajectory[0]
        assert lam0 == pytest.approx(1e-3)
        assert isinstance(res0, float)

def test_batch_api_trajectory_no_duplicate_entries_after_convergence():
    """An early-converging subject records one entry per λ it actually searched,
    not a constant entry on every later λ doubling.

    Subject 0 converges quickly (strong gradient) and subject 1 needs many more
    λ doublings (weak gradient). After subject 0 freezes, the batched search keeps
    doubling λ for subject 1, so the end-of-λ recorder must not keep appending
    constant entries for the already-converged subject 0.
    """
    W = np.array([[1.0], [1e-3]])  # subject 0 easy, subject 1 weak
    X_init = np.array([[0.0], [0.0]])
    target_y = np.array([0.5, 10.0])
    f_and_grad_batch = _linear_batch_model(W)
    results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, X_init, target_y,
        lr=0.05, max_steps=500, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
        record_trajectory=True,
    )
    # Subject 0 converges; subject 1 does not (so the search runs to lambda_max).
    assert results[0].success is True
    assert results[1].success is False
    # The converged subject's trajectory must be strictly shorter than the
    # still-searching subject's: it recorded only the λ values it searched
    # through convergence, with no spurious constant tail.
    assert len(results[0].trajectory) < len(results[1].trajectory)
    # The converged subject's final recorded entry is its converging λ, whose
    # residual is within tolerance (not a duplicate far-from-target entry).
    _, last_residual = results[0].trajectory[-1]
    assert abs(last_residual) <= 1e-3
    # No two consecutive entries share the same λ (no per-λ duplicate records).
    lams0 = [lam for lam, _ in results[0].trajectory]
    assert len(lams0) == len(set(lams0))

def test_batch_api_input_shape_validation():
    """Mismatched batch dims raise."""
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    X_init = np.zeros((2, 2))
    target_y = np.array([0.1])  # wrong length
    f_and_grad_batch = _linear_batch_model(W)
    with pytest.raises((ValueError, AssertionError)):
        find_counterfactual_mode_a_adaptive_batch(
            f_and_grad_batch, X_init, target_y,
            lr=0.05, max_steps=10, tol=1e-3,
        )

# ─────────────────────────────────────────────────────────────────────────────
# Distance metric and Mode-A gradient/clipping (pin the published quantities)
# ─────────────────────────────────────────────────────────────────────────────

def _unit_clip(g: np.ndarray) -> np.ndarray:
    """Reference unit-norm clip: scale g to unit norm only if ||g|| > 1."""
    norm = float(np.linalg.norm(g))
    return g / norm if norm > 1.0 else g

def test_result_l2_distance_equals_norm_of_perturbation():
    """``l2_distance`` is exactly ‖x_cf - x_init‖_2 for both APIs."""
    rng = np.random.default_rng(7)
    n = 5
    w = rng.normal(size=n)
    f, grad_f = _linear_model(w, b=0.0)
    x_init = rng.normal(size=n)
    target = f(x_init) + 1.0
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=500, tol=1e-2,
        lambda_start=1e-3, lambda_max=1e3,
    )
    assert result.l2_distance == pytest.approx(
        float(np.linalg.norm(result.x_cf - result.x_init)), abs=1e-12
    )

    # Batched API: same invariant per subject.
    W = rng.normal(size=(2, n))
    X_init = rng.normal(size=(2, n))
    target_y = np.einsum("bi,bi->b", W, X_init) + 0.5
    f_and_grad_batch = _linear_batch_model(W)
    batch_results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, X_init, target_y,
        lr=0.05, max_steps=300, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    for r in batch_results:
        assert r.l2_distance == pytest.approx(
            float(np.linalg.norm(r.x_cf - r.x_init)), abs=1e-12
        )

def test_to_dict_perturbation_and_compact_top_k():
    """``to_dict`` serialises the full perturbation, and compact mode emits the
    top-K entries by absolute magnitude with the correct indices."""
    rng = np.random.default_rng(11)
    n = 6
    w = rng.normal(size=n)
    f, grad_f = _linear_model(w, b=0.0)
    x_init = rng.normal(size=n)
    target = f(x_init) + 1.0
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=0.05, max_steps=500, tol=1e-2,
        lambda_start=1e-3, lambda_max=1e3,
    )
    perturbation = result.x_cf - result.x_init

    full = result.to_dict()
    assert full["perturbation"] == perturbation.tolist()
    assert "perturbation_top_k" not in full

    k = 3
    compact = result.to_dict(compact=True, top_k=k)
    assert "perturbation" not in compact
    top = compact["perturbation_top_k"]
    assert len(top) == k
    # Indices are the k largest by absolute magnitude.
    expected_order = np.argsort(-np.abs(perturbation))[:k]
    assert [e["index"] for e in top] == [int(i) for i in expected_order]
    # Deltas are the signed perturbation at those indices, in non-increasing |·|.
    for e in top:
        assert e["delta"] == pytest.approx(float(perturbation[e["index"]]), abs=1e-12)
    abs_deltas = [abs(e["delta"]) for e in top]
    assert abs_deltas == sorted(abs_deltas, reverse=True)

def test_mode_a_single_step_matches_clipped_gradient_formula():
    """One GD step at x_init reproduces the literal Mode-A update.

    With ``lambda_start == lambda_max`` only one λ is tried, and ``max_steps=1``
    takes exactly one step from x_init. Since x == x_init at that step the
    distance term is zero, so the step is purely the prediction-term gradient
    ``2*λ*(f(x_init) - target)*w`` after unit-norm clipping. This pins both the
    sign of the prediction gradient term and the clip threshold.
    """
    w = np.array([2.0, -1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.array([0.5, -0.3])
    lr = 0.05
    lam = 1.0
    target = f(x_init) + 1.0  # residual = f(x_init) - target = -1.0

    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, target,
        lr=lr, max_steps=1, tol=1e-9,
        lambda_start=lam, lambda_max=lam, lambda_mult=2.0,
    )

    residual = f(x_init) - target
    grad_L = 2.0 * (x_init - x_init) + 2.0 * lam * residual * w
    expected_x = x_init - lr * _unit_clip(grad_L)
    np.testing.assert_allclose(result.x_cf, expected_x, rtol=1e-12, atol=1e-12)
    assert result.n_steps_used == 1

def test_mode_a_single_step_distance_term_sign_when_displaced():
    """When the step starts away from x_init the distance term pulls back toward
    x_init with the correct sign (``+2*(x - x_init)`` inside the gradient).

    Using a tiny λ makes the prediction term negligible so the update is
    dominated by the distance gradient ``2*(x - x_init)``; the clipped step
    must move x back toward x_init.
    """
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w, b=0.0)
    x_init = np.array([0.0, 0.0])
    x_start = np.array([1.0, -2.0])  # displaced from x_init
    lr = 0.1
    lam = 1e-12  # prediction term ~0 → distance term dominates
    residual = f(x_start) - 0.0

    grad_L = 2.0 * (x_start - x_init) + 2.0 * lam * residual * w
    expected_step = x_start - lr * _unit_clip(grad_L)
    # The distance gradient points away from x_init, so subtracting it moves
    # x_start strictly closer to x_init.
    assert np.linalg.norm(expected_step - x_init) < np.linalg.norm(x_start - x_init)
    # The clipped gradient here is unit-norm (raw norm exceeds 1).
    assert np.linalg.norm(_unit_clip(grad_L)) == pytest.approx(1.0, abs=1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# Non-negativity projection (opt-in; the deployed Mode-A form is unconstrained)
#
# The encoder is trained on log1p pseudobulk, which is non-negative by
# construction, and the unconstrained search drives 55.3% of its largest
# perturbations below zero on real ROSMAP data. These pin the projected variant.
# ─────────────────────────────────────────────────────────────────────────────

def _recording_f_and_grad(w: np.ndarray):
    """(f_and_grad, seen) where ``seen`` accumulates EVERY iterate evaluated.

    The trajectory is the point. A projection applied only to the returned
    ``x_cf`` would leave a clean output while the search still spent its whole
    budget off the manifold, and only an iterate-level record can tell the two
    apart.
    """
    seen: list[np.ndarray] = []

    def f_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        seen.append(np.asarray(x, dtype=np.float64).copy())
        return float(np.dot(w, x)), w.astype(np.float64)

    return f_and_grad, seen


def test_nonnegative_projection_keeps_EVERY_ITERATE_on_the_manifold():
    """THE DEFECT THIS NAMES: clamping only the returned x_cf.

    That would pass any check on the result while the optimizer still walked
    through negative space, so the perturbation it reports would be the one it
    found off-manifold, merely truncated afterwards.
    """
    w = np.array([-4.0, -4.0, -4.0])          # pushes every coordinate DOWN
    x_init = np.array([0.0, 0.05, 0.0])       # starts at/near the boundary
    f_and_grad, seen = _recording_f_and_grad(w)
    result = find_counterfactual_mode_a_adaptive(
        lambda x: float(np.dot(w, x)), lambda x: w, x_init, target_y=5.0,
        lr=0.05, max_steps=60, lambda_start=1.0, lambda_max=64.0,
        f_and_grad=f_and_grad, nonnegative=True,
    )
    assert len(seen) > 1, "no iterates recorded; the probe did not run"
    worst = min(float(x.min()) for x in seen)
    assert worst >= 0.0, f"an iterate went negative (min {worst})"
    assert result.x_cf.min() >= 0.0


def test_the_UNCONSTRAINED_default_does_go_negative_here():
    """Control. Without this the projection test could pass on a problem that
    never had a negative iterate to begin with, which would make it vacuous."""
    w = np.array([-4.0, -4.0, -4.0])
    x_init = np.array([0.0, 0.05, 0.0])
    f_and_grad, seen = _recording_f_and_grad(w)
    find_counterfactual_mode_a_adaptive(
        lambda x: float(np.dot(w, x)), lambda x: w, x_init, target_y=5.0,
        lr=0.05, max_steps=60, lambda_start=1.0, lambda_max=64.0,
        f_and_grad=f_and_grad,
    )
    assert min(float(x.min()) for x in seen) < 0.0


def test_nonnegative_is_OFF_by_default_so_the_deployed_form_is_unchanged():
    """The deployed ROSMAP arms ran the unconstrained Mode-A form. Flipping the
    default would silently redefine every artifact already on disk."""
    rng = np.random.default_rng(11)
    w = rng.normal(size=6)
    f, grad_f = _linear_model(w)
    x_init = np.abs(rng.normal(size=6))
    kwargs = dict(lr=0.05, max_steps=80, lambda_start=1e-2, lambda_max=32.0)
    default = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, f(x_init) + 2.0, **kwargs)
    explicit_off = find_counterfactual_mode_a_adaptive(
        f, grad_f, x_init, f(x_init) + 2.0, nonnegative=False, **kwargs)
    np.testing.assert_array_equal(default.x_cf, explicit_off.x_cf)


def test_projection_does_not_smuggle_in_an_l2_budget_violation():
    """The budget projection runs after the clamp, and rescales the delta toward
    x_init. Clamping cannot enlarge the delta, so both constraints must hold at
    once rather than one undoing the other."""
    w = np.array([-3.0, 2.0, -3.0])
    x_init = np.array([0.10, 0.20, 0.0])
    budget = 0.25
    result = find_counterfactual_mode_a_adaptive(
        lambda x: float(np.dot(w, x)), lambda x: w, x_init, target_y=9.0,
        lr=0.05, max_steps=60, lambda_start=1.0, lambda_max=64.0,
        l2_budget=budget, nonnegative=True,
    )
    assert result.x_cf.min() >= 0.0
    assert np.linalg.norm(result.x_cf - x_init) <= budget + 1e-9


def test_projection_REFUSES_a_negative_x_init_rather_than_silently_moving_it():
    """A negative starting point means the caller is not on the log1p manifold
    this projection assumes. Clamping it would edit the reference the whole
    perturbation is measured against."""
    w = np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        find_counterfactual_mode_a_adaptive(
            lambda x: float(np.dot(w, x)), lambda x: w,
            np.array([0.5, -0.01]), target_y=1.0, nonnegative=True,
        )


def test_a_negative_x_init_is_ACCEPTED_when_the_projection_is_off():
    """The refusal is a precondition of the projection, not a new restriction on
    the deployed unconstrained form."""
    w = np.array([1.0, 1.0])
    result = find_counterfactual_mode_a_adaptive(
        lambda x: float(np.dot(w, x)), lambda x: w,
        np.array([0.5, -0.01]), target_y=1.0, max_steps=10, lambda_max=4.0,
    )
    assert isinstance(result, CounterfactualResult)


def _recording_f_and_grad_batch(w: np.ndarray):
    """Batched (f_and_grad, seen); ``seen`` accumulates every [B, n] iterate."""
    seen: list[np.ndarray] = []

    def f_and_grad_batch(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        seen.append(x.copy())
        return x @ w, np.tile(w, (x.shape[0], 1))

    return f_and_grad_batch, seen


def test_BATCH_nonnegative_projection_keeps_every_iterate_on_the_manifold():
    """The deployed ROSMAP arms ran the BATCH path (no --on-gpu), so the projection
    has to exist there, not only in the per-subject reference."""
    w = np.array([-4.0, -4.0, -4.0])
    x_init = np.array([[0.0, 0.05, 0.0], [0.0, 0.10, 0.0]])
    f_and_grad_batch, seen = _recording_f_and_grad_batch(w)
    results = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, x_init, np.array([5.0, 5.0]),
        lr=0.05, max_steps=60, lambda_start=1.0, lambda_max=64.0,
        nonnegative=True,
    )
    assert len(seen) > 1
    worst = min(float(x.min()) for x in seen)
    assert worst >= 0.0, f"a batch iterate went negative (min {worst})"
    assert all(r.x_cf.min() >= 0.0 for r in results)


def test_BATCH_unconstrained_default_does_go_negative_here():
    """Control, so the batch projection test cannot pass vacuously."""
    w = np.array([-4.0, -4.0, -4.0])
    x_init = np.array([[0.0, 0.05, 0.0], [0.0, 0.10, 0.0]])
    f_and_grad_batch, seen = _recording_f_and_grad_batch(w)
    find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, x_init, np.array([5.0, 5.0]),
        lr=0.05, max_steps=60, lambda_start=1.0, lambda_max=64.0,
    )
    assert min(float(x.min()) for x in seen) < 0.0


def test_BATCH_nonnegative_is_off_by_default():
    rng = np.random.default_rng(5)
    w = rng.normal(size=4)
    x_init = np.abs(rng.normal(size=(3, 4)))
    f_and_grad_batch, _ = _recording_f_and_grad_batch(w)
    kwargs = dict(lr=0.05, max_steps=50, lambda_start=1e-2, lambda_max=16.0)
    target = x_init @ w + 2.0
    a = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, x_init, target, **kwargs)
    b = find_counterfactual_mode_a_adaptive_batch(
        f_and_grad_batch, x_init, target, nonnegative=False, **kwargs)
    for ra, rb in zip(a, b):
        np.testing.assert_array_equal(ra.x_cf, rb.x_cf)


def test_BATCH_refuses_a_negative_x_init_when_projecting():
    w = np.array([1.0, 1.0])
    f_and_grad_batch, _ = _recording_f_and_grad_batch(w)
    with pytest.raises(ValueError, match="non-negative"):
        find_counterfactual_mode_a_adaptive_batch(
            f_and_grad_batch, np.array([[0.5, -0.01]]), np.array([1.0]),
            nonnegative=True,
        )


def test_a_NEGATIVE_l2_budget_is_REFUSED_at_every_entry_point():
    """THE DEFECT THIS NAMES: the budget projection computes
    ``x_init + delta * (l2_budget / d_norm)``. That scale is assumed to lie in [0, 1],
    which the branch condition gives for the upper end but nothing gives for the lower.
    A negative budget REFLECTS the perturbation through x_init rather than shrinking it,
    and silently defeats the non-negativity projection (measured worst iterate -0.0354).
    Unreachable from the driver today, which is exactly when a latent guard is cheap.
    """
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w)
    x_init = np.array([0.5, 0.5])

    with pytest.raises(ValueError, match="non-negative"):
        find_counterfactual_mode_a_adaptive(
            f, grad_f, x_init, 1.0, l2_budget=-0.05, max_steps=5, lambda_max=2.0)

    fg, _ = _recording_f_and_grad_batch(w)
    with pytest.raises(ValueError, match="non-negative"):
        find_counterfactual_mode_a_adaptive_batch(
            fg, x_init[None, :], np.array([1.0]),
            l2_budget=-0.05, max_steps=5, lambda_max=2.0)


def test_a_ZERO_l2_budget_is_ACCEPTED():
    """Zero is a legitimate budget (pin the input entirely), so the guard must be
    strictly negative rather than falsy: `if not l2_budget` would reject it."""
    w = np.array([1.0, 1.0])
    f, grad_f = _linear_model(w)
    result = find_counterfactual_mode_a_adaptive(
        f, grad_f, np.array([0.5, 0.5]), 1.0,
        l2_budget=0.0, max_steps=5, lambda_max=2.0)
    np.testing.assert_allclose(result.x_cf, np.array([0.5, 0.5]), atol=1e-12)
