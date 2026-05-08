"""Unit tests for ``region_attention_extract.py``.

Exercises the pure-Python helpers (no real ckpt / datamodule):

  * ``capture_region_attention`` — runs ``RegionHandler.forward`` on
    synthetic inputs and returns the per-subject ``[B, R]`` softmax weights
    (the third return value of ``RegionHandler.forward``).
  * ``save_npz_outputs`` — writes the 3-key NPZ
    (``region_attention``, ``subject_ids``, ``fold``).

Plan-spec key list: ``{"region_attention", "subject_ids", "fold"}`` — no
extra keys; the third dimension axis is regions (R=6), not cell types.

The script-level CLI driver is exercised by an integration-style smoke run
on the real fold-0 ckpt, separate from this unit suite.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.components.region_handler import RegionHandler

from scripts.resdec_mhe.interpretability.region_attention_extract import (
    capture_region_attention,
    save_npz_outputs,
)


# --------------------------------------------------------------------------- #
# capture_region_attention: thin wrapper around RegionHandler.forward         #
# that returns the per-subject [B, R] softmax weights (third return).         #
# --------------------------------------------------------------------------- #
class TestCaptureRegionAttention:

    def test_capture_returns_softmax_weights_shape(self):
        """Synthetic (B=3, R=6, C=4, D=8): output has shape (3, 6) and rows ~1."""
        torch.manual_seed(0)
        B, R, C, D = 3, 6, 4, 8
        handler = RegionHandler(d_model=D, n_regions=R).eval()
        x = torch.randn(B, R, C, D)
        region_mask = torch.ones(B, R, dtype=torch.bool)
        with torch.no_grad():
            weights = capture_region_attention(handler, x, region_mask)
        assert weights.shape == (B, R)
        # Each row should sum to ~1 (softmax over R)
        row_sums = weights.sum(dim=1)
        np.testing.assert_allclose(
            row_sums.cpu().numpy(),
            np.ones(B, dtype=np.float32),
            atol=1e-5,
        )

    def test_capture_handles_masked_region(self):
        """If region_mask has False at one column, that column's weight is exactly 0."""
        torch.manual_seed(1)
        B, R, C, D = 2, 6, 4, 8
        handler = RegionHandler(d_model=D, n_regions=R).eval()
        x = torch.randn(B, R, C, D)
        region_mask = torch.ones(B, R, dtype=torch.bool)
        # Mask out region 2 for both subjects.
        region_mask[:, 2] = False
        with torch.no_grad():
            weights = capture_region_attention(handler, x, region_mask)
        # Masked-region weights should be exactly 0.
        assert torch.all(weights[:, 2] == 0.0)
        # Remaining (unmasked) columns should sum to ~1.
        row_sums = weights.sum(dim=1)
        np.testing.assert_allclose(
            row_sums.cpu().numpy(),
            np.ones(B, dtype=np.float32),
            atol=1e-5,
        )

    def test_attention_rows_sum_to_one(self):
        """Per-row sum of capture output is ~1 within fp tol (1e-5)."""
        torch.manual_seed(2)
        B, R, C, D = 5, 6, 4, 8
        handler = RegionHandler(d_model=D, n_regions=R).eval()
        x = torch.randn(B, R, C, D)
        # Random partial masks so not every row is fully visible.
        region_mask = torch.rand(B, R) > 0.3
        # Guarantee at least one valid region per row to avoid all-masked edge case.
        region_mask[:, 0] = True
        with torch.no_grad():
            weights = capture_region_attention(handler, x, region_mask)
        row_sums = weights.sum(dim=1)
        np.testing.assert_allclose(
            row_sums.cpu().numpy(),
            np.ones(B, dtype=np.float32),
            atol=1e-5,
        )


# --------------------------------------------------------------------------- #
# save_npz_outputs: 3-key NPZ.                                                #
# --------------------------------------------------------------------------- #
class TestSaveNpz:

    def _toy_arrays(self):
        rng = np.random.default_rng(3)
        n_subj, R = 4, 6
        # Per-row sums to 1.
        raw = rng.uniform(0, 1, size=(n_subj, R)).astype(np.float32)
        region_attention = raw / raw.sum(axis=-1, keepdims=True)
        sids = np.array([f"sub-{i}" for i in range(n_subj)], dtype=object)
        folds = np.array([0, 0, 1, 1], dtype=np.int32)
        return region_attention, sids, folds

    def test_save_npz_three_keys(self, tmp_path):
        """NPZ has exactly the three required keys; round-trip preserves values + dtype."""
        region_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "region_attention_per_subject.npz"
        save_npz_outputs(
            out_npz,
            region_attention=region_attention,
            subject_ids=sids,
            fold=folds,
        )
        loaded = np.load(out_npz, allow_pickle=True)
        assert set(loaded.files) == {"region_attention", "subject_ids", "fold"}
        # Round-trip values + dtype.
        np.testing.assert_array_almost_equal(loaded["region_attention"], region_attention)
        assert loaded["region_attention"].dtype == np.float32
        assert list(loaded["subject_ids"]) == list(sids)
        np.testing.assert_array_equal(loaded["fold"], folds)

    def test_save_npz_creates_parent_dir(self, tmp_path):
        """save_npz_outputs creates missing parent directories."""
        region_attention, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "nested/deeper/dir/region_attention_per_subject.npz"
        # Parent dir does not exist yet.
        assert not out_npz.parent.exists()
        save_npz_outputs(
            out_npz,
            region_attention=region_attention,
            subject_ids=sids,
            fold=folds,
        )
        assert out_npz.is_file()
        assert out_npz.parent.exists()
