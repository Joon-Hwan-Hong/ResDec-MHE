"""Unit tests for ``pma_attention_extract.py``.

Exercises the pure-Python helpers (no real ckpt / datamodule):

  * ``pma_entropy_per_subject_ct_head`` — per-(sample, head) Shannon entropy
    of the post-softmax PMA attention distribution over the cell-type's
    valid cells, normalized by ``log(n_valid_cells)`` to lie in ``[0, 1]``
    (Vig & Belinkov 2019 ACL W19-4808; HIES 2025 arXiv:2510.13832), then
    scattered into the full ``(B*n_types, n_heads)`` grid.
  * ``save_npz_outputs`` — writes the 3-key NPZ.

The script-level CLI driver is exercised by an integration-style smoke run
on the real fold-0 ckpt, separate from this unit suite.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.interpretability.pma_attention_extract import (
    pma_entropy_per_subject_ct_head,
    save_npz_outputs,
)


# --------------------------------------------------------------------------- #
# pma_entropy_per_subject_ct_head: per-head Shannon entropy normalized by    #
# log(n_valid_cells), scatter to full grid.                                   #
# --------------------------------------------------------------------------- #
class TestPMAEntropyPerSubjectCTHead:

    def test_entropy_one_hot_yields_zero(self):
        """One-hot attention rows have entropy 0 → norm_H = 0."""
        n_valid, n_heads, n_seeds, n_cells_max = 2, 2, 1, 4
        full_n = 2
        # Build one-hot rows: each (sample, head, seed) puts all mass on cell 0.
        attn = torch.zeros(n_valid, n_heads, n_seeds, n_cells_max)
        attn[..., 0] = 1.0
        # All cells valid.
        valid_mask = torch.ones(n_valid, n_cells_max, dtype=torch.bool)
        valid_indices = torch.arange(full_n, dtype=torch.long)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        ).cpu().numpy()
        # Peaked → entropy 0 → norm_H 0 (all rows).
        np.testing.assert_allclose(
            out, np.zeros((full_n, n_heads), dtype=np.float32),
            atol=1e-6,
        )

    def test_entropy_uniform_yields_one(self):
        """Uniform-over-valid attention rows have norm_H = 1.

        Heterogeneous valid counts across rows — assert the log normalization
        produces ~1 in BOTH rows.
        """
        n_valid, n_heads, n_seeds, n_cells_max = 2, 2, 1, 4
        full_n = 2
        # Mask row 0: 2 valid (cells 0, 1); mask row 1: 4 valid (all cells).
        valid_mask = torch.tensor(
            [
                [True, True, False, False],
                [True, True, True, True],
            ],
            dtype=torch.bool,
        )
        valid_indices = torch.arange(full_n, dtype=torch.long)
        # Build attention so that for each row, valid cells share mass
        # uniformly and invalid cells are exactly zero. This mimics what
        # nn.MultiheadAttention's key_padding_mask would produce.
        attn = torch.zeros(n_valid, n_heads, n_seeds, n_cells_max)
        for r in range(n_valid):
            n_v = int(valid_mask[r].sum().item())
            for c in range(n_cells_max):
                if valid_mask[r, c]:
                    attn[r, :, :, c] = 1.0 / n_v
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        ).cpu().numpy()
        # Both rows: norm_H = log(n_v)/log(n_v) = 1.
        np.testing.assert_allclose(
            out, np.ones((full_n, n_heads), dtype=np.float32),
            atol=1e-5,
        )

    def test_empty_rows_are_zero_after_scatter(self):
        """Rows in the full grid not covered by ``valid_indices`` stay 0."""
        rng = np.random.default_rng(11)
        full_n, n_heads, n_seeds, n_cells_max = 6, 2, 1, 5
        # Build mask where rows 1 and 4 are empty (not in valid_indices).
        empty_groups = {1, 4}
        valid_idx_list = [g for g in range(full_n) if g not in empty_groups]
        valid_indices = torch.tensor(valid_idx_list, dtype=torch.long)
        n_valid = valid_indices.shape[0]
        # Build per-row valid_mask aligned to the captured attention rows
        # (i.e., only the n_valid rows present in attn).
        valid_mask = torch.ones(n_valid, n_cells_max, dtype=torch.bool)
        # Random softmax rows over valid kv positions.
        logits = torch.from_numpy(
            rng.normal(size=(n_valid, n_heads, n_seeds, n_cells_max))
        ).float()
        logits = logits.masked_fill(
            ~valid_mask.unsqueeze(1).unsqueeze(1), float("-inf"),
        )
        attn = torch.softmax(logits, dim=-1)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        )
        assert out.shape == (full_n, n_heads)
        # Empty rows in the scattered grid are all zero.
        np.testing.assert_array_equal(out[1].cpu().numpy(), np.zeros(n_heads))
        np.testing.assert_array_equal(out[4].cpu().numpy(), np.zeros(n_heads))
        # All finite (no NaN / inf leakage).
        assert torch.isfinite(out).all()

    def test_singleton_row_is_zero(self):
        """Row with exactly one valid cell → norm_H = 0 (log(1) = 0)."""
        n_valid, n_heads, n_seeds, n_cells_max = 1, 1, 1, 1
        full_n = 1
        # Single cell, all attention to it.
        attn = torch.ones(n_valid, n_heads, n_seeds, n_cells_max)
        valid_mask = torch.tensor([[True]], dtype=torch.bool)
        valid_indices = torch.tensor([0], dtype=torch.long)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        ).cpu().numpy()
        np.testing.assert_array_equal(
            out, np.zeros((full_n, n_heads), dtype=np.float32)
        )

    def test_unit_interval(self):
        """All output values lie in ``[0, 1]`` (FP slop ≤ 1e-5)."""
        torch.manual_seed(7)
        n_valid, n_heads, n_seeds, n_cells_max = 3, 4, 1, 5
        full_n = 3
        # Random softmax rows over varying-validity masks.
        valid_mask = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, True, True],
                [True, False, False, False, True],
            ],
            dtype=torch.bool,
        )
        valid_indices = torch.arange(full_n, dtype=torch.long)
        logits = torch.randn(n_valid, n_heads, n_seeds, n_cells_max)
        # Zero invalid kv positions → softmax is concentrated on valid cells.
        logits = logits.masked_fill(
            ~valid_mask.unsqueeze(1).unsqueeze(1), float("-inf"),
        )
        attn = torch.softmax(logits, dim=-1)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        ).cpu().numpy()
        assert (out >= -1e-5).all(), f"Output contains negatives; min={out.min()}"
        assert (out <= 1.0 + 1e-5).all(), f"Output exceeds 1; max={out.max()}"

    def test_matches_manual_vig_belinkov(self):
        """Helper output matches a hand-computed per-head H / log(n) reduction."""
        # n_valid=1, n_heads=2, n_seeds=1, n_cells_max=3 (all valid).
        n_valid, n_heads, n_seeds, n_cells_max = 1, 2, 1, 3
        full_n = 1
        # Hand-pick per-head, per-seed attention rows (already softmaxed).
        # Head 0: [0.7, 0.2, 0.1]; Head 1: [0.5, 0.4, 0.1].
        attn = torch.tensor([[
            [[0.7, 0.2, 0.1]],
            [[0.5, 0.4, 0.1]],
        ]], dtype=torch.float32)
        assert attn.shape == (n_valid, n_heads, n_seeds, n_cells_max)
        valid_mask = torch.ones(n_valid, n_cells_max, dtype=torch.bool)
        valid_indices = torch.tensor([0], dtype=torch.long)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        ).cpu().numpy()
        # Manual computation: H / log(3) per head, no head-mean (per-head output).
        import math
        rows = [
            [0.7, 0.2, 0.1],
            [0.5, 0.4, 0.1],
        ]
        Hs = [
            -sum(p * math.log(p) for p in r if p > 0)
            for r in rows
        ]
        norm_Hs = [H / math.log(3.0) for H in Hs]
        np.testing.assert_allclose(
            out[0], np.array(norm_Hs, dtype=np.float32), atol=1e-6,
        )

    def test_all_empty_returns_zeros(self):
        """When ``valid_indices`` is empty (all-empty branch in encoder)."""
        full_n, n_heads, n_seeds, n_cells_max = 6, 4, 1, 5
        # Captured tensor not used when valid_indices is empty; pass an empty
        # tensor of the expected rank so the helper's reshape contract holds.
        attn = torch.zeros(0, n_heads, n_seeds, n_cells_max)
        valid_mask = torch.zeros(0, n_cells_max, dtype=torch.bool)
        valid_indices = torch.tensor([], dtype=torch.long)
        out = pma_entropy_per_subject_ct_head(
            attn=attn, valid_mask=valid_mask, valid_indices=valid_indices,
            full_n=full_n, n_heads=n_heads,
        )
        np.testing.assert_array_equal(
            out.cpu().numpy(),
            np.zeros((full_n, n_heads), dtype=np.float32),
        )


# --------------------------------------------------------------------------- #
# save_npz_outputs: 3-key NPZ.                                                 #
# --------------------------------------------------------------------------- #
class TestSaveNpz:

    def _toy_arrays(self):
        rng = np.random.default_rng(3)
        n_subj, n_ct, n_heads = 4, 31, 4
        pma_attention = rng.uniform(0, 1, size=(n_subj, n_ct, n_heads)
                                    ).astype(np.float32)
        sids = np.array([f"sub-{i}" for i in range(n_subj)], dtype=object)
        folds = np.array([0, 0, 1, 1], dtype=np.int32)
        return pma_attention, sids, folds

    def test_npz_has_three_required_keys(self, tmp_path):
        pma_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "pma_attention_per_subject.npz"
        save_npz_outputs(out_npz, pma_attention=pma_attention,
                         subject_ids=sids, fold=folds)
        loaded = np.load(out_npz, allow_pickle=True)
        assert set(loaded.files) == {"pma_attention", "subject_ids", "fold"}

    def test_npz_round_trip_values(self, tmp_path):
        pma_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "pma_attention_per_subject.npz"
        save_npz_outputs(out_npz, pma_attention=pma_attention,
                         subject_ids=sids, fold=folds)
        loaded = np.load(out_npz, allow_pickle=True)
        np.testing.assert_array_almost_equal(loaded["pma_attention"], pma_attention)
        assert loaded["pma_attention"].dtype == np.float32
        assert list(loaded["subject_ids"]) == list(sids)
        np.testing.assert_array_equal(loaded["fold"], folds)
        assert loaded["fold"].dtype == np.int32

    def test_npz_creates_parent_dirs(self, tmp_path):
        pma_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "nested/dir/pma_attention_per_subject.npz"
        save_npz_outputs(out_npz, pma_attention=pma_attention,
                         subject_ids=sids, fold=folds)
        assert out_npz.is_file()
