"""Region-weight invariants for RegionHandler (canonical live behavior).

These guard the small set of properties that downstream interpretability
relies on: ``full_model`` calls ``region_handler.get_region_importance_dict()``
to report per-region attention, and the masked-softmax pooling must stay
finite (including the all-masked edge case) so training never produces NaN
gradients on the ``region_weights`` parameter.

Scope is intentionally narrow — normalization, partial/all masking, and the
two public accessors. It is not a full re-test of the module surface.
"""
from __future__ import annotations

import torch

from src.data.constants import N_REGIONS
from src.models.components.region_handler import RegionHandler


def test_region_weights_initialize_uniform_and_sum_to_one():
    """Zero-init logits -> softmax is exactly uniform and sums to 1."""
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    weights = handler.get_region_weights()

    assert weights.shape == (N_REGIONS,)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)
    # Uniform: every region equal at init (region_weights is zeros).
    assert torch.allclose(weights, torch.full((N_REGIONS,), 1.0 / N_REGIONS), atol=1e-6)


def test_partial_mask_zeros_masked_regions_and_valid_sum_to_one():
    """Per-subject weights: masked regions get 0, valid regions sum to 1."""
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    B, C, D = 2, 31, 16
    x = torch.randn(B, N_REGIONS, C, D)
    region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool)
    region_mask[:, 0] = True
    region_mask[:, 2] = True

    _, _, normalized_weights = handler(x, region_mask)

    masked_cols = [i for i in range(N_REGIONS) if i not in (0, 2)]
    for col in masked_cols:
        assert torch.allclose(normalized_weights[:, col], torch.zeros(B), atol=1e-6)
    assert torch.allclose(normalized_weights.sum(dim=1), torch.ones(B), atol=1e-6)


def test_all_masked_forward_output_is_finite():
    """All-masked input -> finite pooled + region_context (no NaN).

    Load-bearing guard for the ``-1e9`` mask-fill + post-softmax zero-out:
    without the clamp, softmax of an all-``-inf`` row is NaN and propagates into
    ``pooled``, so this assertion fails if the NaN-safety is removed.
    """
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    handler.eval()
    x = torch.randn(2, N_REGIONS, 31, 16)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)

    with torch.no_grad():
        pooled, region_context, _ = handler(x, mask)

    assert torch.isfinite(pooled).all()
    assert torch.isfinite(region_context).all()


def test_all_masked_region_weights_grad_is_finite():
    """All-masked backward -> region_weights.grad is finite (no NaN).

    Complements the forward-finiteness guard above: confirms the all-masked path
    also leaves the shared ``region_weights`` gradient NaN-free. (The forward
    test is what actually fails if the ``-1e9`` clamp is removed; backward grad
    contracts to zero regardless, so this is a weaker, complementary check.)
    """
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    x = torch.randn(2, N_REGIONS, 31, 16, requires_grad=True)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)

    pooled, region_context, _ = handler(x, mask)
    (pooled.sum() + region_context.sum()).backward()

    assert handler.region_weights.grad is not None
    assert torch.isfinite(handler.region_weights.grad).all()


def test_get_region_weights_normalized():
    """get_region_weights returns a length-n_regions vector summing to 1."""
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    with torch.no_grad():
        handler.region_weights.copy_(torch.randn(N_REGIONS))

    weights = handler.get_region_weights()
    assert weights.shape == (N_REGIONS,)
    assert (weights > 0).all()
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)


def test_get_region_importance_dict_sums_to_one_and_detached():
    """Importance dict keys == region names; float values sum to 1, no grad.

    Returned values are plain Python floats (``.detach().cpu().tolist()``),
    so the interpretability export carries no autograd graph.
    """
    handler = RegionHandler(d_model=16, n_regions=N_REGIONS)
    importance = handler.get_region_importance_dict()

    assert set(importance.keys()) == set(RegionHandler.REGIONS)
    assert all(isinstance(v, float) for v in importance.values())
    assert abs(sum(importance.values()) - 1.0) < 1e-6
