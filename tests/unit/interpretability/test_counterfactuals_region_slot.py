"""Tests for run_counterfactuals.py's region-slot routing (D28 follow-up).

Before D28 the perturbation closures hardcoded ``PFC_REGION_IDX`` at every
buffer-construction / gradient-injection site. On ROSMAP this is the deliberate,
unchanged design (perturb the PFC slice, hold other regions fixed, regardless of a
subject's own real multi-region data). For SEA-AD it was a latent bug: after D28's
batch_provider fix a non-PFC-native region's real data lives in a DIFFERENT slot
(e.g. EC for MEC/LEC), so hardcoded-PFC perturbation would silently start from an
all-zero baseline. ``_resolve_region_slot`` + a ``region_slot`` parameter threaded
through the three closure builders fix this while leaving the ROSMAP default (PFC)
untouched.
"""
from __future__ import annotations

import torch

from scripts.resdec_mhe.interpretability.run_counterfactuals import (
    _build_batched_pfc_only_closure,
    _build_pfc_only_closures,
    _resolve_region_slot,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX

_G = 5


def _rpb(n: int, active_slot) -> torch.Tensor:
    """[n, N_REGIONS, N_CELL_TYPES, G] with donor i's real data at active_slot[i]."""
    rpb = torch.zeros(n, N_REGIONS, N_CELL_TYPES, _G)
    for i in range(n):
        rpb[i, active_slot[i]] = torch.arange(
            N_CELL_TYPES * _G, dtype=torch.float32
        ).reshape(N_CELL_TYPES, _G) + i
    return rpb


class _FakeEncoder:
    def compute_cell_emb_only(self, batch):
        return torch.zeros(1)

    def forward_with_cached_cell_emb(
        self, batch, cell_emb, *, return_attention_weights: bool | None = None,
    ):
        # Sum the active region_pseudobulk so callers can verify placement via
        # the returned prediction / gradient structure without a real encoder.
        #
        # ``return_attention_weights`` mirrors the real signature and is accepted rather
        # than ignored-by-**kwargs: the driver passes it explicitly, and a stand-in that
        # silently swallowed unknown keywords would keep passing if the driver started
        # sending one the real encoder does not have. This fake computes no attention, so
        # the flag has nothing to switch off here; it appears in the returned dict for the
        # same reason the real one does, so a caller reading the slot sees the same shape.
        rp = batch["region_pseudobulk"]
        out = {"attended": rp.sum(dim=(2, 3))}  # [B, n_regions] -> head sums cols
        if return_attention_weights is False:
            out["attention_weights"] = None
        return out


class _FakeHead:
    def __call__(self, z, metadata):
        return {"prediction": z.sum(dim=1)}  # [B]

    def _get_metadata(self, batch, batch_size):
        return torch.zeros(batch_size, 1)


class _FakeLitModule:
    def __init__(self):
        self.encoder = _FakeEncoder()
        self.head = _FakeHead()
        self._d_metadata = 1

    def _get_metadata(self, batch, batch_size):
        return torch.zeros(batch_size, 1)


# --------------------------------------------------------------------------- #
# _resolve_region_slot
# --------------------------------------------------------------------------- #
def test_resolve_region_slot_defaults_to_pfc_with_no_mask():
    assert _resolve_region_slot({}) == PFC_REGION_IDX


def test_resolve_region_slot_defaults_to_pfc_on_multi_active_slot():
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[0, 2] = True  # donor 0: 2 active slots (deployed multi-region ROSMAP)
    mask[1, PFC_REGION_IDX] = True
    assert _resolve_region_slot({"region_mask": mask}) == PFC_REGION_IDX


def test_resolve_region_slot_returns_the_shared_non_pfc_slot():
    ec_slot = 3
    mask = torch.zeros(4, N_REGIONS, dtype=torch.bool)
    mask[:, ec_slot] = True
    assert _resolve_region_slot({"region_mask": mask}) == ec_slot


def test_resolve_region_slot_defaults_to_pfc_when_rows_disagree():
    """Defensive: if single-slot rows somehow point to DIFFERENT slots (should not
    happen given --region is fixed per run), fall back to PFC rather than guess."""
    mask = torch.zeros(2, N_REGIONS, dtype=torch.bool)
    mask[0, PFC_REGION_IDX] = True
    mask[1, 4] = True
    assert _resolve_region_slot({"region_mask": mask}) == PFC_REGION_IDX


# --------------------------------------------------------------------------- #
# Closure builders honor region_slot
# --------------------------------------------------------------------------- #
def test_single_subject_closure_perturbs_the_given_slot_not_pfc():
    ec_slot = 3
    template_batch = {
        "region_pseudobulk": _rpb(1, [ec_slot]),
        "region_mask": torch.zeros(1, N_REGIONS, dtype=torch.bool),
    }
    template_batch["region_mask"][:, ec_slot] = True
    f, grad_f, f_and_grad, n_features, pfc_shape = _build_pfc_only_closures(
        _FakeLitModule(), template_batch, torch.device("cpu"), region_slot=ec_slot,
    )
    x = torch.zeros(n_features, dtype=torch.float64).numpy() + 2.0
    y = f(x)
    # The fake encoder sums region_pseudobulk over (ct, gene); with only ec_slot
    # populated at value 2.0 everywhere, y == 2.0 * n_features (PFC slot is zero).
    assert abs(y - 2.0 * n_features) < 1e-4


def test_batched_closure_perturbs_the_shared_slot_for_every_subject():
    ec_slot = 3
    merged = {
        "region_pseudobulk": _rpb(3, [ec_slot, ec_slot, ec_slot]),
        "region_mask": torch.zeros(3, N_REGIONS, dtype=torch.bool),
    }
    merged["region_mask"][:, ec_slot] = True
    f_and_grad_batch, n_features, pfc_shape = _build_batched_pfc_only_closure(
        _FakeLitModule(), merged, torch.device("cpu"), region_slot=ec_slot,
    )
    import numpy as np
    X = np.full((3, n_features), 1.0, dtype=np.float64)
    y, g = f_and_grad_batch(X)
    assert np.allclose(y, 1.0 * n_features)
