"""Unit tests for ``isab_attention_extract.py``.

Exercises the pure-Python helpers (no real ckpt / datamodule):

  * ``Mab1AttentionCapture`` — instance-level swap that captures attention
    weights from a real ``ISAB`` block during a forward pass.
  * ``reduce_attention_per_subject`` — averages over heads + masked-mean over
    cells, scatters into the full ``(B*n_types, n_inducing)`` grid, then
    reshapes to ``(B, n_types, n_inducing)``.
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
# reduce_attention_per_subject: head-mean + masked-cell-mean + scatter.       #
# --------------------------------------------------------------------------- #
class TestReduceAttentionPerSubject:

    def test_shape_for_all_valid_input(self):
        """Output is ``(B, n_types, n_inducing)`` for all-valid scatter."""
        rng = np.random.default_rng(0)
        B, n_types, n_heads, n_inducing, n_cells_max = 2, 3, 2, 4, 5
        # Captured tensor for one ISAB layer.
        attn = torch.from_numpy(
            rng.uniform(0, 1, size=(B * n_types, n_heads, n_inducing, n_cells_max))
        ).float()
        # All cells valid → mask is all True.
        mask = torch.ones(B * n_types, n_cells_max, dtype=torch.bool)
        # valid_indices == every row.
        valid_indices = torch.arange(B * n_types)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        )
        assert out.shape == (B, n_types, n_inducing)

    def test_empty_rows_yield_zeros(self):
        """CTs with all-zero mask produce all-zero output rows."""
        rng = np.random.default_rng(1)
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
        # Captured tensor is only over the valid sub-batch.
        n_valid = valid_indices.shape[0]
        attn = torch.from_numpy(
            rng.uniform(0, 1, size=(n_valid, n_heads, n_inducing, n_cells_max))
        ).float()
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        )
        assert out.shape == (B, n_types, n_inducing)
        # Empty rows: (0, 1) and (1, 2)
        np.testing.assert_array_equal(out[0, 1], np.zeros(n_inducing))
        np.testing.assert_array_equal(out[1, 2], np.zeros(n_inducing))

    def test_non_empty_rows_match_manual_mean(self):
        """Per-(subj, CT) output matches manual head-mean + masked-cell-mean."""
        torch.manual_seed(2)
        B, n_types, n_heads, n_inducing, n_cells_max = 2, 2, 3, 4, 4
        attn = torch.rand(B * n_types, n_heads, n_inducing, n_cells_max)
        mask = torch.tensor(
            [
                [True, True, False, False],   # subj0,t0: 2 valid
                [True, True, True, True],     # subj0,t1: 4 valid
                [True, False, False, False],  # subj1,t0: 1 valid
                [True, True, True, False],    # subj1,t1: 3 valid
            ],
            dtype=torch.bool,
        )
        valid_indices = torch.arange(B * n_types)
        out = reduce_attention_per_subject(
            attn=attn, mask_grouped=mask, valid_indices=valid_indices,
            B=B, n_types=n_types, n_inducing=n_inducing,
        ).cpu().numpy()
        # Compute expected manually.
        expected = np.zeros((B, n_types, n_inducing), dtype=np.float32)
        for subj in range(B):
            for t in range(n_types):
                g = subj * n_types + t
                m = mask[g].numpy()
                if not m.any():
                    continue
                a = attn[g].numpy()                # (n_heads, n_inducing, n_cells)
                head_mean = a.mean(axis=0)          # (n_inducing, n_cells)
                # Masked-mean over cells.
                masked = head_mean[:, m]
                expected[subj, t] = masked.mean(axis=1)
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)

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
