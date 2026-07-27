"""Tests for ``_ResDecCompositeWrapper``'s cached cell branch.

The wrapper attributes ``pseudobulk`` only. The cell branch reads ``cell_data`` /
``cell_offsets`` and never the attributed tensor, so it is a constant of the attributed
function: computing it inside the autograd graph retains CellTransformer activations that
the backward never traverses. The wrapper therefore takes the encoder's cached-cell-branch
boundary, computing the embedding under ``no_grad`` once per bound batch.

What can go wrong, and what each test below pins:

  * an embedding served from a cache the fixed inputs no longer match attributes one
    batch's pseudobulk through ANOTHER batch's cells, and returns a complete, plausible,
    wrong number rather than failing;
  * ``_BatchTilingWrapper`` (the GradientSHAP / SmoothGrad producer) substitutes
    batch-replicated cell tensors straight into ``_fixed_kwargs``, bypassing
    ``set_fixed_inputs``, so a cache served against those would embed the wrong donor
    count entirely;
  * an embedding built WITH grad is still numerically correct, so nothing but an explicit
    check sees that the saving has been lost.
"""
from __future__ import annotations

from typing import Any

import pytest
import torch

from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    _ResDecCompositeWrapper,
)
from scripts.resdec_mhe.interpretability.gradient_shap_smoothgrad_attribution import (
    _BatchTilingWrapper,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS

_G = 4          # gene dim
_F = 3          # per-cell feature dim
_D_CELL = _F    # the stub's cell embedding is a per-donor feature sum
_CELLS_PER_DONOR = 2


class _CellSensitiveEncoder(torch.nn.Module):
    """Stub encoder whose ``attended`` depends on BOTH the pseudobulk and the cells.

    Both entry points a wrapper could take are implemented over the same ``_attend``, so
    any difference between them comes from the cell embedding the caller supplies, which
    is what these tests are about. ``cell_scale`` is a Parameter, so an embedding built
    inside the autograd graph carries a ``grad_fn`` and one built under ``no_grad`` does
    not.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cell_scale = torch.nn.Parameter(torch.linspace(0.5, 1.5, _D_CELL))
        self.slot_weight = torch.arange(1, N_REGIONS + 1, dtype=torch.float32)
        self.cell_emb_calls: list[int] = []
        self.cached_cell_embs: list[torch.Tensor] = []
        self.encoder_only_calls: list[int] = []

    def cell_emb_from(self, cell_data: torch.Tensor,
                      cell_offsets: torch.Tensor) -> torch.Tensor:
        rows = [
            cell_data[int(cell_offsets[i, 0]) : int(cell_offsets[i, -1])].sum(dim=0)
            for i in range(int(cell_offsets.shape[0]))
        ]
        return torch.stack(rows) * self.cell_scale  # [B, _D_CELL]

    def compute_cell_emb_only(self, batch: dict) -> torch.Tensor:
        self.cell_emb_calls.append(int(batch["cell_offsets"].shape[0]))
        return self.cell_emb_from(batch["cell_data"], batch["cell_offsets"])

    def _attend(self, region_pseudobulk: torch.Tensor, cell_emb: torch.Tensor) -> dict:
        n = int(region_pseudobulk.shape[0])
        routed = (
            region_pseudobulk * self.slot_weight.view(1, N_REGIONS, 1, 1)
        ).sum(dim=1)
        # The cell branch GATES the pseudobulk path, as fusion does in the real encoder.
        # Entering additively instead would leave the gradient with respect to the
        # attributed tensor unchanged by a wrong embedding, and the attribution
        # equivalence test below would then be blind to exactly what it is guarding.
        gain = 1.0 + cell_emb.sum(dim=1, keepdim=True)
        return {
            "attended": torch.cat([routed.reshape(n, -1) * gain, cell_emb], dim=1),
            "attention_weights": None,
        }

    def forward_encoder_only(self, **kwargs) -> dict:
        self.encoder_only_calls.append(int(kwargs["region_pseudobulk"].shape[0]))
        return self._attend(
            kwargs["region_pseudobulk"],
            self.cell_emb_from(kwargs["cell_data"], kwargs["cell_offsets"]),
        )

    def forward_with_cached_cell_emb(
        self, batch: dict, cell_emb: torch.Tensor,
        return_attention_weights: bool | None = None,
    ) -> dict:
        # The flag is accepted and ignored: this stand-in has no attention weights
        # to skip, and the wrapper under test passes it on every forward.
        self.cached_cell_embs.append(cell_emb)
        return self._attend(batch["region_pseudobulk"], cell_emb)


class _SumHead(torch.nn.Module):
    def forward(self, z: torch.Tensor, metadata: torch.Tensor) -> dict:
        return {"prediction": z.sum(dim=1)}


class _StubLitModule(torch.nn.Module):
    """The three attributes the wrapper reads off a ``ResDecLightningModule``."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _CellSensitiveEncoder()
        self.head = _SumHead()
        self._d_metadata = 5


def _batch(n: int, *, seed: int) -> dict:
    """A ROSMAP-shaped batch: no ``region_mask``, so every row routes to the PFC slot."""
    generator = torch.Generator().manual_seed(seed)
    total_cells = n * _CELLS_PER_DONOR
    cell_offsets = torch.zeros(n, N_CELL_TYPES + 1, dtype=torch.long)
    for i in range(n):
        start = i * _CELLS_PER_DONOR
        # Every cell of donor i sits in its first cell type; the intermediate
        # boundaries are what the stub's [first, last) donor slice ignores.
        cell_offsets[i, 0] = start
        cell_offsets[i, 1:] = start + _CELLS_PER_DONOR
    return {
        "pseudobulk": torch.randn(n, N_CELL_TYPES, _G, generator=generator),
        "cell_data": torch.randn(total_cells, _F, generator=generator),
        "cell_offsets": cell_offsets,
        "pathology": torch.randn(n, 3, generator=generator),
        "cell_type_mask": torch.ones(n, N_CELL_TYPES, dtype=torch.bool),
    }


def _bound_wrapper(batch: dict) -> _ResDecCompositeWrapper:
    wrapper = _ResDecCompositeWrapper(_StubLitModule())
    wrapper.set_fixed_inputs(batch)
    return wrapper


def test_the_wrapper_takes_the_cached_cell_branch_boundary_under_no_grad():
    """The saving IS the missing graph: an embedding with a ``grad_fn`` has lost it."""
    batch = _batch(3, seed=0)
    wrapper = _bound_wrapper(batch)

    wrapper(batch["pseudobulk"].requires_grad_(True))

    encoder = wrapper.lit_module.encoder
    assert encoder.cell_emb_calls == [3]
    assert len(encoder.cached_cell_embs) == 1
    assert encoder.cached_cell_embs[0].grad_fn is None
    assert not encoder.cached_cell_embs[0].requires_grad
    assert encoder.encoder_only_calls == []


def test_the_cell_branch_is_computed_once_for_many_forwards_of_one_batch():
    """Captum forwards the same fixed inputs once per interpolation micro-batch."""
    batch = _batch(3, seed=1)
    wrapper = _bound_wrapper(batch)

    for _ in range(4):
        wrapper(batch["pseudobulk"])

    assert wrapper.lit_module.encoder.cell_emb_calls == [3]


def test_binding_a_new_batch_drops_the_previous_batch_cells():
    """The named defect: one batch's pseudobulk attributed through another's cells."""
    first, second = _batch(3, seed=2), _batch(3, seed=3)
    wrapper = _bound_wrapper(first)
    wrapper(first["pseudobulk"])

    wrapper.set_fixed_inputs(second)
    wrapper(second["pseudobulk"])

    encoder = wrapper.lit_module.encoder
    expected = encoder.cell_emb_from(second["cell_data"], second["cell_offsets"])
    torch.testing.assert_close(encoder.cached_cell_embs[-1], expected)
    assert not torch.allclose(
        encoder.cached_cell_embs[-1], encoder.cached_cell_embs[0],
    )


def test_substituted_cell_tensors_are_never_served_from_the_cache():
    """``_BatchTilingWrapper`` writes replicated cell tensors into ``_fixed_kwargs``.

    It bypasses ``set_fixed_inputs`` entirely, so a cache keyed on the bind alone would
    hand a 3-donor embedding to a 6-row forward.
    """
    batch = _batch(3, seed=4)
    base = _ResDecCompositeWrapper(_StubLitModule())
    tiling = _BatchTilingWrapper(base)
    tiling.set_fixed_inputs(batch)
    tiling(batch["pseudobulk"])  # untiled: the bound cell tensors, cached

    tiling(batch["pseudobulk"].repeat(2, 1, 1))  # tiled: substituted cell tensors

    encoder = base.lit_module.encoder
    tiled_fixed = tiling._tile_fixed(2)
    expected = encoder.cell_emb_from(
        tiled_fixed["cell_data"], tiled_fixed["cell_offsets"],
    )
    assert encoder.cached_cell_embs[-1].shape[0] == 6
    torch.testing.assert_close(encoder.cached_cell_embs[-1], expected)


def test_a_substituted_forward_does_not_replace_the_bound_batch_cache():
    """A tiled forward is a one-off; the bind's own embedding must survive it."""
    batch = _batch(3, seed=5)
    base = _ResDecCompositeWrapper(_StubLitModule())
    tiling = _BatchTilingWrapper(base)
    tiling.set_fixed_inputs(batch)

    tiling(batch["pseudobulk"].repeat(2, 1, 1))
    tiling(batch["pseudobulk"])
    tiling(batch["pseudobulk"])

    encoder = base.lit_module.encoder
    expected = encoder.cell_emb_from(batch["cell_data"], batch["cell_offsets"])
    torch.testing.assert_close(encoder.cached_cell_embs[-1], expected)
    # One tiled recompute plus ONE bound compute shared by the two untiled forwards.
    assert encoder.cell_emb_calls == [6, 3]


class _RecomputesEveryForward(_ResDecCompositeWrapper):
    """Reference: the cell branch rebuilt in the graph on every forward, never reused."""

    def _cell_branch_embedding(self, kwargs: dict) -> torch.Tensor:
        return self.lit_module.encoder.compute_cell_emb_only(kwargs)


@pytest.mark.parametrize("n_steps", [7, 20])
def test_caching_does_not_change_the_attribution(n_steps):
    """Integrated Gradients through the cached wrapper and through a recomputing one."""
    from captum.attr import IntegratedGradients

    batch = _batch(3, seed=6)
    pseudobulk = batch["pseudobulk"]

    cached: Any = _bound_wrapper(batch)
    reference: Any = _RecomputesEveryForward(cached.lit_module)
    reference.set_fixed_inputs(batch)

    kwargs = {
        "baselines": torch.zeros_like(pseudobulk),
        "n_steps": n_steps,
        "internal_batch_size": 3,
    }
    got = IntegratedGradients(cached).attribute(pseudobulk, **kwargs)
    want = IntegratedGradients(reference).attribute(pseudobulk, **kwargs)

    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    assert float(want.abs().max()) > 1e-3
