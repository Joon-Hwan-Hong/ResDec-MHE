"""Tests for ``_route_region_pseudobulk_per_row`` (run_attention_attribution.py, D28
follow-up).

Before D28 this loop's inline reconstruction hardcoded every donor row into
``PFC_REGION_IDX``, discarding a SEA-AD region's real anatomical slot. These tests
pin the extracted helper's per-row routing, mirroring the same invariants proven for
``_ResDecCompositeWrapper`` (captum_composite_attribution.py) and
``structural_floor.region_path_matches_pseudobulk``:

  * no ``batch_mask`` -> every row lands in PFC (unchanged, G1-preserving).
  * any row with >1 active slot (deployed ROSMAP) -> every row falls back to PFC.
  * a single slot shared across all rows (a SEA-AD region batch) -> every row lands
    in THAT slot, not PFC.
  * per-row slots that DIFFER -> each row lands in its own slot (not a batch scalar).
"""
from __future__ import annotations

import torch

from scripts.resdec_mhe.interpretability.run_attention_attribution import (
    _route_region_pseudobulk_per_row,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX

_G = 6


def _pb(n: int) -> torch.Tensor:
    return torch.arange(n * N_CELL_TYPES * _G, dtype=torch.float32).reshape(
        n, N_CELL_TYPES, _G
    )


def test_no_mask_defaults_every_row_to_pfc():
    pb = _pb(3)
    rpb, rmask = _route_region_pseudobulk_per_row(pb, None)
    torch.testing.assert_close(rpb[:, PFC_REGION_IDX], pb)
    assert torch.all(rmask[:, PFC_REGION_IDX])
    assert rmask.sum().item() == 3


def test_multi_active_slot_row_falls_back_to_pfc_for_every_row():
    pb = _pb(2)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[0, 2] = True  # donor 0: 2 active slots (deployed multi-region ROSMAP)
    mask[1, PFC_REGION_IDX] = True
    rpb, rmask = _route_region_pseudobulk_per_row(pb, mask)
    torch.testing.assert_close(rpb[:, PFC_REGION_IDX], pb)
    assert rmask.sum().item() == 2
    for s in range(N_REGIONS):
        if s != PFC_REGION_IDX:
            assert torch.count_nonzero(rpb[:, s]) == 0


def test_single_shared_slot_routes_every_row_to_that_slot():
    ec_slot = 3
    pb = _pb(4)
    mask = torch.zeros(4, N_REGIONS, dtype=torch.bool)
    mask[:, ec_slot] = True
    rpb, rmask = _route_region_pseudobulk_per_row(pb, mask)
    torch.testing.assert_close(rpb[:, ec_slot], pb)
    assert torch.all(rmask[:, ec_slot])
    assert torch.count_nonzero(rpb[:, PFC_REGION_IDX]) == 0
    assert rmask.sum().item() == 4


def test_per_row_slots_differ_and_each_row_lands_in_its_own_slot():
    hc_slot = 4
    pb = _pb(2)
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[1, hc_slot] = True
    rpb, rmask = _route_region_pseudobulk_per_row(pb, mask)
    torch.testing.assert_close(rpb[0, PFC_REGION_IDX], pb[0])
    torch.testing.assert_close(rpb[1, hc_slot], pb[1])
    assert torch.count_nonzero(rpb[0, hc_slot]) == 0
    assert torch.count_nonzero(rpb[1, PFC_REGION_IDX]) == 0
    assert bool(rmask[0, PFC_REGION_IDX])
    assert bool(rmask[1, hc_slot])
    assert rmask.sum().item() == 2
