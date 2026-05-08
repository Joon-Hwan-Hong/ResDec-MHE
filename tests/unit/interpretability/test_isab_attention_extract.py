"""Unit tests for ``isab_attention_extract.py``.

Exercises the pure-Python helpers (no real ckpt / datamodule):

  * ``Mab1AttentionCapture`` — instance-level swap that captures attention
    weights from a real ``ISAB`` block during a forward pass.
  * ``reduce_attention_per_subject`` — per-(head, induced-point) Shannon
    entropy, mean over heads, normalized by ``log(n_valid_cells)`` to
    yield a uniformity score in ``[0, 1]`` (Vig & Belinkov 2019
    ACL W19-4808; HIES 2025 arXiv:2510.13832), then scattered into the
    full ``(B*n_types, n_inducing)`` grid and reshaped to
    ``(B, n_types, n_inducing)``.
  * ``collapse_layers_mean`` — Tier-B adapter that collapses
    ``(n_subj, n_ct, n_layers, n_inducing)`` to ``(n_subj, n_ct, n_inducing)``.
  * ``save_npz_outputs`` — writes the 3-key NPZ.
  * Scope-swap restoration on ``ISAB.mab1`` after the ``finally`` block.

The script-level CLI driver is exercised by an integration-style smoke run
on the real fold-0 ckpt, separate from this unit suite.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.components.set_transformer import ISAB

from scripts.resdec_mhe.interpretability.isab_attention_extract import (
    Mab1AttentionCapture,
    collapse_layers_mean,
    reduce_attention_per_subject,
    save_npz_outputs,
)


# --------------------------------------------------------------------------- #
# Mab1AttentionCapture: instance-level swap captures real ISAB attention.     #
# --------------------------------------------------------------------------- #
class TestMab1AttentionCapture:

    def test_capture_attention_shape_from_real_isab(self):
        """Wrap a real ``ISAB``'s ``mab1`` and assert captured attention shape.

        Captured attention from MultiheadAttentionBlock has shape
        ``(batch, n_heads, n_query=n_inducing, n_kv=n_cells)``.
        """
        torch.manual_seed(0)
        d_model, n_heads, n_inducing = 8, 2, 4
        batch, n_cells = 3, 6
        isab = ISAB(d_model=d_model, n_heads=n_heads, n_inducing=n_inducing)
        x = torch.randn(batch, n_cells, d_model)
        # All-valid mask so we exercise the standard path.
        mask = torch.ones(batch, n_cells, dtype=torch.bool)

        captured: dict[int, torch.Tensor] = {}
        original = isab.mab1
        isab.mab1 = Mab1AttentionCapture(original, layer_idx=0, capture=captured)
        try:
            with torch.no_grad():
                _ = isab(x, mask=mask)
        finally:
            isab.mab1 = original

        assert 0 in captured, "capture dict should contain key for layer_idx=0"
        attn = captured[0]
        assert attn.shape == (batch, n_heads, n_inducing, n_cells), (
            f"Expected (batch, n_heads, n_inducing, n_cells)="
            f"{(batch, n_heads, n_inducing, n_cells)}, got {tuple(attn.shape)}."
        )

    def test_capture_returns_none_when_caller_does_not_request(self):
        """Default forward returns ``(out, None)`` even though we captured."""
        torch.manual_seed(0)
        d_model, n_heads, n_inducing = 8, 2, 4
        batch, n_cells = 2, 5
        isab = ISAB(d_model=d_model, n_heads=n_heads, n_inducing=n_inducing)
        captured: dict[int, torch.Tensor] = {}
        wrapper = Mab1AttentionCapture(isab.mab1, layer_idx=1, capture=captured)
        x = torch.randn(batch, n_cells, d_model)
        # ISAB calls mab1 without return_attention=True; wrapper still captures.
        with torch.no_grad():
            out, attn = wrapper(
                isab.inducing_points.unsqueeze(0).expand(batch, -1, -1),
                x, key_padding_mask=None, return_attention=False,
            )
        assert attn is None
        assert out.shape == (batch, n_inducing, d_model)
        # Yet the dict was populated.
        assert 1 in captured
        assert captured[1].shape == (batch, n_heads, n_inducing, n_cells)

    def test_scope_swap_restoration(self):
        """After the ``finally`` block, ``isab.mab1 is`` the original instance."""
        torch.manual_seed(0)
        isab = ISAB(d_model=8, n_heads=2, n_inducing=4)
        original = isab.mab1
        captured: dict[int, torch.Tensor] = {}
        try:
            isab.mab1 = Mab1AttentionCapture(original, 0, captured)
            with torch.no_grad():
                _ = isab(torch.randn(1, 5, 8),
                         mask=torch.ones(1, 5, dtype=torch.bool))
        finally:
            isab.mab1 = original
        assert isab.mab1 is original, "Original mab1 must be restored after swap."


# --------------------------------------------------------------------------- #
# reduce_attention_per_subject: per-head Shannon entropy, head-mean,          #
# normalized by log(n_valid_cells).                                            #
# --------------------------------------------------------------------------- #
class TestReduceAttentionPerSubject:

    def test_reduce_one_hot_yields_zero(self):
        """One-hot attention rows have entropy 0 → norm_H = 0."""
        n_valid, n_heads, n_inducing, n_cells_max = 2, 2, 3, 4
        B, n_types = 2, 1
        # Build one-hot rows: each (sample, head, induced_point) puts all
        # mass on cell 0.
        attn = torch.zeros(n_valid, n_heads, n_inducing, n_cells_max)
        attn[..., 0] = 1.0
        # All cells valid.
        mask = torch.ones(B * n_types, n_cells_max, dtype=torch.bool)
        valid_indices = torch.arange(B * n_types)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        # Peaked → entropy 0 → norm_H 0 (all rows).
        np.testing.assert_allclose(
            out, np.zeros((B, n_types, n_inducing), dtype=np.float32),
            atol=1e-6,
        )

    def test_reduce_uniform_over_valid_cells_yields_one(self):
        """Uniform-over-valid attention rows have norm_H = 1.

        Heterogeneous valid counts across rows — assert the log normalization
        produces ~1 in BOTH rows.
        """
        n_valid, n_heads, n_inducing, n_cells_max = 2, 2, 3, 4
        B, n_types = 2, 1
        # Mask row 0: 2 valid (cells 0, 1); mask row 1: 4 valid (all cells).
        mask = torch.tensor(
            [
                [True, True, False, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
        )
        valid_indices = torch.arange(B * n_types)

        # Build attention so that for each row, valid cells share mass
        # uniformly and invalid cells are exactly zero. This mimics what
        # nn.MultiheadAttention's key_padding_mask would produce.
        attn = torch.zeros(n_valid, n_heads, n_inducing, n_cells_max)
        for r in range(n_valid):
            n_v = int(mask[r].sum().item())
            for c in range(n_cells_max):
                if mask[r, c]:
                    attn[r, :, :, c] = 1.0 / n_v

        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        # Both rows: norm_H = log(n_v)/log(n_v) = 1.
        np.testing.assert_allclose(
            out, np.ones((B, n_types, n_inducing), dtype=np.float32),
            atol=1e-5,
        )

    def test_reduce_empty_rows_are_zero_after_scatter(self):
        """Rows in the full grid not covered by ``valid_indices`` stay 0."""
        rng = np.random.default_rng(11)
        B, n_types, n_heads, n_inducing, n_cells_max = 2, 3, 2, 4, 5
        # Build mask where (subj 0, type 1) and (subj 1, type 2) are empty.
        mask = torch.ones(B * n_types, n_cells_max, dtype=torch.bool)
        empty_groups = [0 * n_types + 1, 1 * n_types + 2]
        for g in empty_groups:
            mask[g] = False
        valid_indices = torch.tensor(
            [g for g in range(B * n_types) if g not in empty_groups],
            dtype=torch.long,
        )
        n_valid = valid_indices.shape[0]
        # Random softmax rows over valid kv positions.
        logits = torch.from_numpy(
            rng.normal(size=(n_valid, n_heads, n_inducing, n_cells_max))
        ).float()
        # Zero invalid kv positions before softmax → row sums to 1 over
        # valid kv (mirrors the production attention path).
        valid_mask_rows = mask[valid_indices]            # (n_valid, n_cells_max)
        logits = logits.masked_fill(
            ~valid_mask_rows.unsqueeze(1).unsqueeze(1), float("-inf"),
        )
        attn = torch.softmax(logits, dim=-1)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        )
        assert out.shape == (B, n_types, n_inducing)
        # Empty rows in the scattered grid are all zero.
        np.testing.assert_array_equal(out[0, 1], np.zeros(n_inducing))
        np.testing.assert_array_equal(out[1, 2], np.zeros(n_inducing))
        # All finite (no NaN / inf leakage).
        assert torch.isfinite(out).all()

    def test_reduce_singleton_row_is_zero(self):
        """Row with exactly one valid cell → norm_H = 0 (log(1) = 0)."""
        n_valid, n_heads, n_inducing, n_cells_max = 1, 1, 2, 1
        B, n_types = 1, 1
        # Single cell, all attention to it.
        attn = torch.ones(n_valid, n_heads, n_inducing, n_cells_max)
        mask = torch.tensor([[True]], dtype=torch.bool)
        valid_indices = torch.tensor([0], dtype=torch.long)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        np.testing.assert_array_equal(
            out, np.zeros((B, n_types, n_inducing), dtype=np.float32)
        )

    def test_reduce_unit_interval(self):
        """All output values lie in ``[0, 1]`` (FP slop ≤ 1e-5)."""
        torch.manual_seed(7)
        n_valid, n_heads, n_inducing, n_cells_max = 3, 2, 4, 5
        B, n_types = 3, 1
        # Random softmax rows over varying-validity masks.
        mask = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, True, True],
                [True, False, False, False, True],
            ],
            dtype=torch.bool,
        )
        valid_indices = torch.arange(B * n_types)
        logits = torch.randn(n_valid, n_heads, n_inducing, n_cells_max)
        # Zero invalid kv positions → softmax is concentrated on valid cells.
        logits = logits.masked_fill(
            ~mask.unsqueeze(1).unsqueeze(1), float("-inf"),
        )
        attn = torch.softmax(logits, dim=-1)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        assert (out >= -1e-5).all(), f"Output contains negatives; min={out.min()}"
        assert (out <= 1.0 + 1e-5).all(), f"Output exceeds 1; max={out.max()}"

    def test_reduce_matches_manual_vig_belinkov(self):
        """Helper output matches a hand-computed per-head H / log(n) reduction."""
        # n_valid=1, n_heads=2, n_inducing=1, n_cells_max=3 (all valid).
        n_valid, n_heads, n_inducing, n_cells_max = 1, 2, 1, 3
        B, n_types = 1, 1
        # Hand-pick per-head, per-iq attention rows (already softmaxed).
        # Head 0: [0.7, 0.2, 0.1]; Head 1: [0.5, 0.4, 0.1].
        attn = torch.tensor([[
            [[0.7, 0.2, 0.1]],
            [[0.5, 0.4, 0.1]],
        ]], dtype=torch.float32)
        assert attn.shape == (n_valid, n_heads, n_inducing, n_cells_max)
        mask = torch.ones(B * n_types, n_cells_max, dtype=torch.bool)
        valid_indices = torch.tensor([0], dtype=torch.long)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        # Manual computation.
        import math
        rows = [
            [0.7, 0.2, 0.1],
            [0.5, 0.4, 0.1],
        ]
        Hs = [
            -sum(p * math.log(p) for p in r if p > 0)
            for r in rows
        ]
        H_meanh = (Hs[0] + Hs[1]) / 2.0
        norm_H = H_meanh / math.log(3.0)
        np.testing.assert_allclose(
            out, np.array([[[norm_H]]], dtype=np.float32), atol=1e-6,
        )

    def test_all_empty_returns_zeros(self):
        """When ``valid_indices`` is empty (all-empty branch in encoder)."""
        B, n_types, n_inducing, n_cells_max = 2, 3, 4, 5
        # Captured tensor not used when valid_indices is empty; pass an empty
        # tensor of the expected rank so the helper's reshape contract holds.
        attn = torch.zeros(0, 2, n_inducing, n_cells_max)
        mask = torch.zeros(B * n_types, n_cells_max, dtype=torch.bool)
        valid_indices = torch.tensor([], dtype=torch.long)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        )
        np.testing.assert_array_equal(
            out.cpu().numpy(), np.zeros((B, n_types, n_inducing), dtype=np.float32)
        )


# --------------------------------------------------------------------------- #
# collapse_layers_mean: Tier-B recontrast adapter.                             #
# --------------------------------------------------------------------------- #
class TestCollapseLayersMean:

    def test_shape_collapses_layers_axis(self):
        """Output shape: ``(n_subj, n_ct, n_inducing)``."""
        rng = np.random.default_rng(0)
        arr = rng.normal(size=(4, 3, 2, 4)).astype(np.float32)
        out = collapse_layers_mean(arr)
        assert out.shape == (4, 3, 4)

    def test_values_match_axis2_mean(self):
        rng = np.random.default_rng(1)
        arr = rng.normal(size=(5, 7, 2, 6)).astype(np.float32)
        out = collapse_layers_mean(arr)
        np.testing.assert_allclose(out, arr.mean(axis=2), rtol=1e-5)

    def test_rejects_wrong_ndim(self):
        with pytest.raises(ValueError):
            collapse_layers_mean(np.zeros((4, 3, 4), dtype=np.float32))


# --------------------------------------------------------------------------- #
# save_npz_outputs: 3-key NPZ.                                                 #
# --------------------------------------------------------------------------- #
class TestSaveNpz:

    def _toy_arrays(self):
        rng = np.random.default_rng(3)
        n_subj, n_ct, n_layers, n_inducing = 4, 3, 2, 4
        isab_attention = rng.uniform(0, 1, size=(n_subj, n_ct, n_layers, n_inducing)
                                      ).astype(np.float32)
        sids = np.array([f"sub-{i}" for i in range(n_subj)], dtype=object)
        folds = np.array([0, 0, 1, 1], dtype=np.int32)
        return isab_attention, sids, folds

    def test_npz_has_three_required_keys(self, tmp_path):
        isab_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "isab_attention_per_subject.npz"
        save_npz_outputs(out_npz, isab_attention=isab_attention,
                         subject_ids=sids, fold=folds)
        loaded = np.load(out_npz, allow_pickle=True)
        assert set(loaded.files) == {"isab_attention", "subject_ids", "fold"}

    def test_npz_round_trip_values(self, tmp_path):
        isab_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "isab_attention_per_subject.npz"
        save_npz_outputs(out_npz, isab_attention=isab_attention,
                         subject_ids=sids, fold=folds)
        loaded = np.load(out_npz, allow_pickle=True)
        np.testing.assert_array_almost_equal(loaded["isab_attention"], isab_attention)
        assert list(loaded["subject_ids"]) == list(sids)
        np.testing.assert_array_equal(loaded["fold"], folds)

    def test_npz_creates_parent_dirs(self, tmp_path):
        isab_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "nested/dir/isab_attention_per_subject.npz"
        save_npz_outputs(out_npz, isab_attention=isab_attention,
                         subject_ids=sids, fold=folds)
        assert out_npz.is_file()
