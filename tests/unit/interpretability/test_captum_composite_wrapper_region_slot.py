"""Tests for ``_ResDecCompositeWrapper``'s region-slot routing (D28 follow-up).

The wrapper reconstructs ``region_pseudobulk``/``region_mask`` from the ``pseudobulk``
tensor Captum IG differentiates. Before D28 it hardcoded ``PFC_REGION_IDX`` for every
donor row, discarding a SEA-AD region's real anatomical slot (and, on a mixed ROSMAP
batch, correctly staying PFC-only regardless). These tests pin, with NO GPU / no real
model (a stub lit_module), that:

  * with no ``region_mask`` (or a multi-active-slot row, the deployed ROSMAP regime),
    EVERY row still lands in ``PFC_REGION_IDX`` -- byte-identical to the pre-D28
    behavior, preserving the G1 fidelity anchor.
  * with a single-slot ``region_mask`` shared across all rows (a SEA-AD region batch),
    every row lands in THAT slot, not PFC.
  * with a single-slot ``region_mask`` that DIFFERS per donor row, each row lands in
    its OWN slot (the per-row generalization, not a batch-wide scalar).
"""
from __future__ import annotations

import torch

from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    _ResDecCompositeWrapper,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX

_G = 6  # small gene dim, tests check placement/shape only


class _FakeEncoder:
    """Records the encoder kwargs the wrapper built.

    These batches carry no cell tensors, so the cell branch is a zero-width stand-in:
    what is under test is where the pseudobulk rows land, and the cached-cell-branch
    boundary the wrapper takes is pinned in ``test_captum_wrapper_cell_branch_cache``.
    """

    def __init__(self):
        self.last_kwargs: dict | None = None

    def compute_cell_emb_only(self, batch):
        return torch.zeros(batch["region_pseudobulk"].shape[0], 0)

    def forward_with_cached_cell_emb(self, batch, cell_emb,
                                     return_attention_weights=None):
        # The flag is accepted and ignored: this stand-in has no attention weights
        # to skip, and the wrapper under test passes it on every forward.
        self.last_kwargs = batch
        B = batch["region_pseudobulk"].shape[0]
        return {"attended": torch.zeros(B, 4)}


class _FakeHead:
    def __call__(self, z, metadata):
        return {"prediction": z.sum(dim=1)}


class _FakeLitModule:
    def __init__(self):
        self.encoder = _FakeEncoder()
        self.head = _FakeHead()
        self._d_metadata = 8


def _pb(n) -> torch.Tensor:
    return torch.arange(n * N_CELL_TYPES * _G, dtype=torch.float32).reshape(
        n, N_CELL_TYPES, _G
    )


def test_no_region_mask_defaults_every_row_to_pfc():
    wrapper = _ResDecCompositeWrapper(_FakeLitModule())
    pb = _pb(3)
    wrapper.set_fixed_inputs({})  # no region_mask key at all
    wrapper(pb)
    kwargs = wrapper.lit_module.encoder.last_kwargs
    torch.testing.assert_close(kwargs["region_pseudobulk"][:, PFC_REGION_IDX], pb)
    assert torch.all(kwargs["region_mask"][:, PFC_REGION_IDX])
    assert kwargs["region_mask"].sum().item() == 3  # exactly PFC, once per row


def test_multi_active_slot_row_falls_back_to_pfc_for_every_row():
    """The deployed ROSMAP regime (>=1 row with >1 active slot) must NOT switch
    routing -- every row still lands in PFC, matching the pre-D28 behavior exactly."""
    wrapper = _ResDecCompositeWrapper(_FakeLitModule())
    pb = _pb(2)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[0, 2] = True  # donor 0 has 2 active slots (deployed multi-region ROSMAP)
    mask[1, PFC_REGION_IDX] = True
    wrapper.set_fixed_inputs({"region_mask": mask})
    wrapper(pb)
    kwargs = wrapper.lit_module.encoder.last_kwargs
    torch.testing.assert_close(kwargs["region_pseudobulk"][:, PFC_REGION_IDX], pb)
    assert kwargs["region_mask"].sum().item() == 2  # exactly PFC, once per row
    for s in range(N_REGIONS):
        if s != PFC_REGION_IDX:
            assert torch.count_nonzero(kwargs["region_pseudobulk"][:, s]) == 0


def test_single_shared_slot_routes_every_row_to_that_slot():
    """A SEA-AD region batch (e.g. LEC->EC=3): every row shares the same native slot,
    not PFC."""
    ec_slot = 3
    wrapper = _ResDecCompositeWrapper(_FakeLitModule())
    pb = _pb(4)
    mask = torch.zeros(4, N_REGIONS, dtype=torch.bool)
    mask[:, ec_slot] = True
    wrapper.set_fixed_inputs({"region_mask": mask})
    wrapper(pb)
    kwargs = wrapper.lit_module.encoder.last_kwargs
    torch.testing.assert_close(kwargs["region_pseudobulk"][:, ec_slot], pb)
    assert torch.all(kwargs["region_mask"][:, ec_slot])
    assert torch.count_nonzero(kwargs["region_pseudobulk"][:, PFC_REGION_IDX]) == 0
    assert kwargs["region_mask"].sum().item() == 4


def test_per_row_slots_differ_and_each_row_lands_in_its_own_slot():
    """Not a batch-wide scalar: donor 0's slot (PFC) and donor 1's slot (HC=4) are
    independent, and each row's pseudobulk lands only in ITS row's slot."""
    hc_slot = 4
    wrapper = _ResDecCompositeWrapper(_FakeLitModule())
    pb = _pb(2)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[1, hc_slot] = True
    wrapper.set_fixed_inputs({"region_mask": mask})
    wrapper(pb)
    kwargs = wrapper.lit_module.encoder.last_kwargs
    rpb = kwargs["region_pseudobulk"]
    torch.testing.assert_close(rpb[0, PFC_REGION_IDX], pb[0])
    torch.testing.assert_close(rpb[1, hc_slot], pb[1])
    assert torch.count_nonzero(rpb[0, hc_slot]) == 0
    assert torch.count_nonzero(rpb[1, PFC_REGION_IDX]) == 0
    assert bool(kwargs["region_mask"][0, PFC_REGION_IDX])
    assert bool(kwargs["region_mask"][1, hc_slot])
    assert kwargs["region_mask"].sum().item() == 2
