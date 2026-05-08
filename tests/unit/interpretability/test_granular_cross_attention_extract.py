"""Unit tests for ``granular_cross_attention_extract.py``.

Exercises the pure-Python helpers (no real ckpt / datamodule):

  * ``reduce_cross_attention`` — collapses the head axis (mean) on each of the
    two attention directions returned by ``CrossAttentionFusionLayer.forward(
    return_attention=True)`` (``hgt_from_ct`` and ``ct_from_hgt``), then
    averages the two head-meaned distributions to a single ``(B, n_q, n_k)``
    tensor whose rows still sum to ~1 over ``n_k`` (mean of two probability
    distributions is still a probability distribution).
  * ``save_npz_outputs`` — writes the 3-key NPZ.
  * ``verify_cross_attention_fusion_layer`` — typecheck guard that aborts
    with a clear message when ``model.fusion_layer`` is not a
    :class:`CrossAttentionFusionLayer` (e.g. concat fusion in non-canonical
    runs).

The script-level CLI driver is exercised by an integration-style smoke run
on the real fold-0 ckpt, separate from this unit suite.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.fusion.cross_attention_fusion import CrossAttentionFusionLayer

from scripts.resdec_mhe.interpretability.granular_cross_attention_extract import (
    reduce_cross_attention,
    save_npz_outputs,
    verify_cross_attention_fusion_layer,
)


# --------------------------------------------------------------------------- #
# reduce_cross_attention: head-mean per direction, then mean of two           #
# directions.                                                                  #
# --------------------------------------------------------------------------- #
class TestReduceCrossAttention:

    def test_head_mean_then_direction_mean_shape(self):
        """Synthetic (B=3, n_heads=4, n_q=5, n_k=5) → output (3, 5, 5)."""
        torch.manual_seed(0)
        B, n_heads, n_q, n_k = 3, 4, 5, 5
        attn_info = {
            "hgt_from_ct": torch.softmax(
                torch.randn(B, n_heads, n_q, n_k), dim=-1,
            ),
            "ct_from_hgt": torch.softmax(
                torch.randn(B, n_heads, n_q, n_k), dim=-1,
            ),
        }
        out = reduce_cross_attention(attn_info)
        assert out.shape == (B, n_q, n_k)

    def test_preserves_softmax_row_sum(self):
        """Each (B, q) row of mean(2) of head-mean(2) softmax dists sums to ~1."""
        torch.manual_seed(1)
        B, n_heads, n_q, n_k = 4, 4, 7, 11
        attn_info = {
            "hgt_from_ct": torch.softmax(
                torch.randn(B, n_heads, n_q, n_k), dim=-1,
            ),
            "ct_from_hgt": torch.softmax(
                torch.randn(B, n_heads, n_q, n_k), dim=-1,
            ),
        }
        out = reduce_cross_attention(attn_info)
        row_sums = out.sum(dim=-1)
        # mean of two softmax distributions is still a probability distribution.
        np.testing.assert_allclose(
            row_sums.cpu().numpy(),
            np.ones((B, n_q), dtype=np.float32),
            atol=1e-5,
        )

    def test_matches_manual_small(self):
        """Hand-pick small (B=1, n_heads=2, n_q=2, n_k=3); result matches manual."""
        # Build attention by hand. Each row already sums to 1.
        hgt_from_ct = torch.tensor(
            [[
                [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]],   # head 0
                [[0.5, 0.4, 0.1], [0.3, 0.4, 0.3]],   # head 1
            ]],
            dtype=torch.float32,
        )
        ct_from_hgt = torch.tensor(
            [[
                [[0.2, 0.5, 0.3], [0.0, 0.5, 0.5]],   # head 0
                [[0.1, 0.6, 0.3], [0.4, 0.4, 0.2]],   # head 1
            ]],
            dtype=torch.float32,
        )
        attn_info = {"hgt_from_ct": hgt_from_ct, "ct_from_hgt": ct_from_hgt}
        out = reduce_cross_attention(attn_info)

        # Manual: head-mean per direction, then mean of two directions.
        hgt_mean = hgt_from_ct.mean(dim=1)             # (1, 2, 3)
        ct_mean = ct_from_hgt.mean(dim=1)              # (1, 2, 3)
        expected = 0.5 * (hgt_mean + ct_mean)          # (1, 2, 3)
        np.testing.assert_allclose(
            out.cpu().numpy(), expected.cpu().numpy(), atol=1e-7,
        )

    def test_returns_torch_float32_tensor(self):
        """Output is a float32 torch.Tensor (callers downstream cast/copy)."""
        attn_info = {
            "hgt_from_ct": torch.zeros(1, 1, 2, 2),
            "ct_from_hgt": torch.zeros(1, 1, 2, 2),
        }
        out = reduce_cross_attention(attn_info)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_rejects_missing_direction(self):
        """Missing 'ct_from_hgt' key raises KeyError or ValueError."""
        with pytest.raises((KeyError, ValueError)):
            reduce_cross_attention({"hgt_from_ct": torch.zeros(1, 1, 2, 2)})

    def test_rejects_shape_mismatch(self):
        """Two directions with different (B, n_q, n_k) raise ValueError."""
        attn_info = {
            "hgt_from_ct": torch.zeros(2, 4, 5, 5),
            "ct_from_hgt": torch.zeros(2, 4, 5, 7),  # n_k differs
        }
        with pytest.raises(ValueError):
            reduce_cross_attention(attn_info)


# --------------------------------------------------------------------------- #
# verify_cross_attention_fusion_layer: typecheck guard.                       #
# --------------------------------------------------------------------------- #
class TestVerifyFusionLayerType:

    def test_accepts_real_cross_attention_fusion_layer(self):
        """No exception when the supplied module is the real layer."""
        layer = CrossAttentionFusionLayer(
            d_embed=8, d_fused=8, n_cell_types=3, n_heads=2,
        )
        # Does not raise
        verify_cross_attention_fusion_layer(layer)

    def test_rejects_non_fusion_layer_with_clear_message(self):
        """nn.Linear (or any non-CAFL) raises with the type name in the message."""
        bad = nn.Linear(8, 8)
        with pytest.raises((TypeError, RuntimeError)) as excinfo:
            verify_cross_attention_fusion_layer(bad)
        msg = str(excinfo.value)
        assert "CrossAttentionFusionLayer" in msg, (
            "Error message should name the expected type "
            f"`CrossAttentionFusionLayer`; got: {msg!r}"
        )


# --------------------------------------------------------------------------- #
# save_npz_outputs: 3-key NPZ.                                                #
# --------------------------------------------------------------------------- #
class TestSaveNpz:

    def _toy_arrays(self):
        rng = np.random.default_rng(3)
        n_subj, n_q, n_k = 4, 31, 31
        # Per (subj, q) row sums to 1 (mimics the production helper output).
        raw = rng.uniform(0, 1, size=(n_subj, n_q, n_k)).astype(np.float32)
        q_to_k_attention = raw / raw.sum(axis=-1, keepdims=True)
        sids = np.array([f"sub-{i}" for i in range(n_subj)], dtype=object)
        folds = np.array([0, 0, 1, 1], dtype=np.int32)
        return q_to_k_attention, sids, folds

    def test_npz_has_three_required_keys(self, tmp_path):
        q_to_k, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "granular_cross_attention_per_subject.npz"
        save_npz_outputs(
            out_npz, q_to_k_attention=q_to_k,
            subject_ids=sids, fold=folds,
        )
        loaded = np.load(out_npz, allow_pickle=True)
        assert set(loaded.files) == {"q_to_k_attention", "subject_ids", "fold"}

    def test_npz_round_trip_values_and_dtype(self, tmp_path):
        q_to_k, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "granular_cross_attention_per_subject.npz"
        save_npz_outputs(
            out_npz, q_to_k_attention=q_to_k,
            subject_ids=sids, fold=folds,
        )
        loaded = np.load(out_npz, allow_pickle=True)
        np.testing.assert_array_almost_equal(loaded["q_to_k_attention"], q_to_k)
        assert loaded["q_to_k_attention"].dtype == np.float32
        assert list(loaded["subject_ids"]) == list(sids)
        np.testing.assert_array_equal(loaded["fold"], folds)

    def test_npz_creates_parent_dirs(self, tmp_path):
        """save_npz_outputs creates missing parent directories."""
        q_to_k, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "nested/deeper/dir/granular_cross_attention_per_subject.npz"
        save_npz_outputs(
            out_npz, q_to_k_attention=q_to_k,
            subject_ids=sids, fold=folds,
        )
        assert out_npz.is_file()
