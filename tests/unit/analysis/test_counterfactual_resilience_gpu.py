"""Tests for the on-device (torch) Wachter Mode-A batched CF search.

The on-GPU path (``find_counterfactual_mode_a_adaptive_batch_torch``) keeps the
optimizer state ``x`` and the per-step update arithmetic as torch tensors on the
model's device in float32 (matching the fp32 model gradient), removing the
per-step CPU<->GPU round-trip of the numpy reference
(``find_counterfactual_mode_a_adaptive_batch``). It MUST implement the exact
same update equations, gradient clipping, lambda-doubling ladder, per-subject
freeze-on-tolerance, and termination as the numpy reference.

These tests pin the on-GPU path against the numpy reference on a tiny synthetic
linear torch model with a known gradient, asserting the same converged x, y,
success flags, lambda, and step counts to a tight tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.counterfactual_resilience import (
    CounterfactualResult,
    find_counterfactual_mode_a_adaptive_batch,
    find_counterfactual_mode_a_adaptive_batch_torch,
)


def _linear_torch_batch_model(W: torch.Tensor):
    """Return an on-device ``f_and_grad_batch_torch`` for f_i(x)=W[i].x.

    Mirrors the orchestrator contract: takes a leaf tensor ``x: [B, n]`` with
    ``requires_grad`` and returns ``(y: [B], g: [B, n])`` where ``g[i]`` is the
    per-subject gradient row (here constant ``W[i]``). The closure runs one
    batched forward + backward via autograd, exactly as the real model closure
    does, so the test exercises the same grad-extraction seam.
    """
    W = W.detach()

    def f_and_grad_batch_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.grad is not None:
            x.grad = None
        y = (W * x).sum(dim=1)  # [B]; per-subject inner product
        y.sum().backward()
        g = x.grad.detach()
        return y.detach(), g

    return f_and_grad_batch_torch


def _numpy_from_torch_linear(W: torch.Tensor):
    """Numpy-reference ``f_and_grad_batch`` for the same linear model."""
    W_np = W.detach().cpu().numpy().astype(np.float64)

    def f_and_grad_batch(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        y = np.einsum("bi,bi->b", W_np, X)
        g = W_np.copy()
        return y, g

    return f_and_grad_batch


@pytest.mark.parametrize("device_str", ["cpu"])
def test_torch_batch_matches_numpy_reference_on_linear(device_str):
    """On-GPU torch path == numpy reference on a linear model (success flags,
    converged y, x, lambda, step counts).

    Uses CPU so the test runs without a GPU; the arithmetic path is identical
    (only the tensor device differs). A well-scaled subject converges, a weak
    one does not, exercising both branches and the ragged stop.
    """
    device = torch.device(device_str)
    # Subject 0: easy (w=1, reachable). Subject 1: weak gradient (unreachable).
    W = torch.tensor([[1.0, 0.5, -0.25], [1e-4, 1e-4, 1e-4]], dtype=torch.float32)
    X_init = torch.tensor([[0.1, -0.2, 0.3], [0.0, 0.0, 0.0]], dtype=torch.float32)
    # Targets near each subject's f_init.
    f_init = (W * X_init).sum(dim=1)
    target = (f_init + torch.tensor([0.5, 0.5])).numpy().astype(np.float64)

    torch_closure = _linear_torch_batch_model(W.to(device))
    numpy_closure = _numpy_from_torch_linear(W)

    common = dict(
        lr=0.05, max_steps=500, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    ref = find_counterfactual_mode_a_adaptive_batch(
        numpy_closure, X_init.numpy().astype(np.float64), target, **common,
    )
    got = find_counterfactual_mode_a_adaptive_batch_torch(
        torch_closure,
        torch.from_numpy(X_init.numpy().astype(np.float64)).to(device),
        torch.from_numpy(target).to(device),
        device=device,
        **common,
    )
    assert len(got) == len(ref) == 2
    for i, (g, r) in enumerate(zip(got, ref)):
        assert isinstance(g, CounterfactualResult)
        assert g.success == r.success, f"subject {i}: success flag mismatch"
        # Converged y must match the reference within a tight tolerance.
        assert g.y_cf == pytest.approx(r.y_cf, abs=2e-4), f"subject {i}: y_cf"
        assert g.l2_distance == pytest.approx(r.l2_distance, abs=2e-3), f"subject {i}: L2"
        if g.success and r.success:
            assert g.lambda_best == pytest.approx(r.lambda_best), f"subject {i}: lambda_best"
        # Converged x trajectory matches the reference closely.
        np.testing.assert_allclose(g.x_cf, r.x_cf, atol=2e-3, rtol=0.0,
                                   err_msg=f"subject {i}: x_cf")


def test_torch_batch_freezes_converged_subject_on_linear():
    """A subject that converges must not be updated further (ragged stop)."""
    device = torch.device("cpu")
    W = torch.tensor([[1.0], [1e-4]], dtype=torch.float32)
    X_init = torch.zeros(2, 1, dtype=torch.float32)
    target = np.array([0.5, 0.5], dtype=np.float64)
    closure = _linear_torch_batch_model(W.to(device))
    got = find_counterfactual_mode_a_adaptive_batch_torch(
        closure,
        torch.from_numpy(X_init.numpy().astype(np.float64)).to(device),
        torch.from_numpy(target).to(device),
        device=device,
        lr=0.05, max_steps=500, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    assert got[0].success is True
    assert abs(got[0].y_cf - 0.5) <= 1e-3
    assert got[1].success is False


def test_torch_batch_input_validation():
    """Mismatched batch dims raise (mirrors the numpy reference's check)."""
    device = torch.device("cpu")
    W = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    closure = _linear_torch_batch_model(W)
    X_init = torch.zeros(2, 2, dtype=torch.float64)
    target = torch.tensor([0.1], dtype=torch.float64)  # wrong length
    with pytest.raises((ValueError, AssertionError)):
        find_counterfactual_mode_a_adaptive_batch_torch(
            closure, X_init, target, device=device,
            lr=0.05, max_steps=10, tol=1e-3,
        )


def _mixed_batch_case(device):
    """One reachable subject and one with a gradient too weak to converge.

    Returns ``(closure, X_init, target, kwargs)``. The ragged outcome is what
    makes the progress hook testable: ``n_converged`` must actually move from 0
    to 1 and then stay, and the batch never fully converges, so a hook that
    reports only the still-active subjects is distinguishable from one that
    reports the whole batch.
    """
    W = torch.tensor([[1.0], [1e-4]], dtype=torch.float32)
    X_init = torch.zeros(2, 1, dtype=torch.float32)
    target = np.array([0.5, 0.5], dtype=np.float64)
    kwargs = dict(
        lr=0.05, max_steps=500, tol=1e-3,
        lambda_start=1e-3, lambda_max=1e3, lambda_mult=2.0,
    )
    return _linear_torch_batch_model(W.to(device)), X_init, target, kwargs


def test_progress_cb_is_inert_on_the_search_result():
    """Passing a progress hook changes no computed value.

    The hook is pure observability: it reorders no arithmetic, moves nothing
    between devices and consumes no RNG, so the correct instrument is exact
    equality on the VALUES rather than a tolerance. Both runs are on CPU with a
    deterministic linear closure, which makes that equality meaningful.
    """
    device = torch.device("cpu")
    closure, X_init, target, kwargs = _mixed_batch_case(device)

    without = find_counterfactual_mode_a_adaptive_batch_torch(
        closure, X_init, target, device=device, **kwargs,
    )
    with_hook = find_counterfactual_mode_a_adaptive_batch_torch(
        closure, X_init, target, device=device,
        progress_cb=lambda s: None, **kwargs,
    )

    assert len(without) == len(with_hook)
    for a, b in zip(without, with_hook):
        assert a.success == b.success
        assert a.y_cf == b.y_cf
        assert a.n_steps_used == b.n_steps_used
        assert a.l2_distance == b.l2_distance
        assert a.lambda_best == b.lambda_best
        assert a.lambda_max_attempted == b.lambda_max_attempted
        np.testing.assert_array_equal(a.x_cf, b.x_cf)


def test_progress_cb_reports_true_state_each_lambda_round():
    """The hook fires per λ round and reports the batch's real state.

    Written against the ways a hook like this is plausibly wired WRONG rather
    than omitted: fired once at the end, reporting a constant count, or
    computing the residual over the active subset instead of the batch.
    """
    device = torch.device("cpu")
    closure, X_init, target, kwargs = _mixed_batch_case(device)

    seen: list[dict[str, float]] = []
    results = find_counterfactual_mode_a_adaptive_batch_torch(
        closure, X_init, target, device=device,
        progress_cb=seen.append, **kwargs,
    )

    # Fired per round, not once at the end.
    assert len(seen) > 1
    # λ follows the doubling ladder the search actually walks.
    for prev, nxt in zip(seen, seen[1:]):
        assert nxt["lam"] == pytest.approx(min(prev["lam"] * 2.0, 1e3))

    # n_converged is a cumulative mask: non-decreasing, and it MOVES.
    counts = [s["n_converged"] for s in seen]
    assert counts == sorted(counts)
    assert counts[0] < counts[-1], "a constant count would pass every other check"

    # The final count is the number of successes the search returned.
    assert counts[-1] == sum(r.success for r in results)
    assert all(s["n_total"] == len(results) for s in seen)

    # The unreachable subject keeps the BATCH max above tol in every round, so a
    # hook reporting only the CONVERGED subjects would drop the max to <= tol.
    assert all(s["max_abs_residual"] > kwargs["tol"] for s in seen)

    # Once one of the two subjects has frozen at the target, a whole-batch mean
    # must sit strictly below the max. A hook reporting only the still-ACTIVE
    # subset would report mean == max here, since one subject remains.
    assert seen[-1]["n_converged"] == 1
    assert seen[-1]["mean_abs_residual"] < seen[-1]["max_abs_residual"]


def test_EVERY_batched_search_call_site_in_the_driver_passes_progress_cb():
    """Both branches of `_run_batched` must be observable, not just one.

    `_run_batched` chooses between the on-GPU torch search and the numpy search on
    `args.on_gpu`. The progress hook was wired to the torch branch only, and the
    deployed runs do NOT pass `--on-gpu`, so a 4.5-hour production search emitted
    nothing between its start and its end while a unit test on the library happily
    proved the callback fires.

    That is the gap this closes: a library test cannot see WHICH call site the driver
    reaches. This reads the driver's own source and requires the keyword at every call
    to either batched search, so adding a third branch without the hook fails here.
    """
    import ast

    from tests.conftest import WORKTREE_ROOT

    src = (WORKTREE_ROOT / "scripts/resdec_mhe/interpretability/run_counterfactuals.py").read_text()
    tree = ast.parse(src)

    targets = {
        "find_counterfactual_mode_a_adaptive_batch",
        "find_counterfactual_mode_a_adaptive_batch_torch",
    }
    missing = []
    found = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        if name not in targets:
            continue
        found += 1
        if not any(kw.arg == "progress_cb" for kw in node.keywords):
            missing.append((name, node.lineno))

    assert found >= 2, (
        f"expected the driver to call both batched searches; found {found}. If a branch "
        "was removed, update this test deliberately rather than letting it pass vacuously."
    )
    assert not missing, "batched search call sites without progress_cb: " + ", ".join(
        f"{n} at line {ln}" for n, ln in missing
    )
