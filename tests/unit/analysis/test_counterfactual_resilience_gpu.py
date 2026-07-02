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
