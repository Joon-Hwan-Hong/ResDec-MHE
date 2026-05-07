"""Unit tests for ``gene_attention_gate_extract.py``.

Mocks the LightningModule so the real ckpt + datamodule are bypassed:
the helpers are exercised against a synthetic 2-CT, 5-gene model whose
gates and pseudobulks are explicit numpy arrays.

The script-level CLI is covered by an integration-style smoke run on the
real fold-0 ckpt; that path is excluded from the unit suite to keep
runtime under a second.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.interpretability.gene_attention_gate_extract import (
    apply_gate_to_pseudobulk,
    extract_gate_weights,
    save_npz_outputs,
)


class _MockGate(torch.nn.Module):
    """Tiny stand-in for GeneAttentionGate exposing ``gate_logits`` + sigmoid."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.gate_logits = torch.nn.Parameter(logits.clone())

    def get_gate_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logits.float())


class _MockEncoder(torch.nn.Module):
    """Encoder substitute with the two real gate paths attached."""

    def __init__(self, hgt_logits: torch.Tensor, ct_logits: torch.Tensor):
        super().__init__()
        self.hgt_gene_gate = _MockGate(hgt_logits)
        # cell_transformer has its own gene_gate inside.
        self.cell_transformer = torch.nn.Module()
        self.cell_transformer.gene_gate = _MockGate(ct_logits)


class _MockLightningModule(torch.nn.Module):
    """Lightning-module substitute exposing ``encoder`` (matches ResDecLightningModule)."""

    def __init__(self, hgt_logits: torch.Tensor, ct_logits: torch.Tensor):
        super().__init__()
        self.encoder = _MockEncoder(hgt_logits, ct_logits)


# --------------------------------------------------------------------------- #
# extract_gate_weights                                                         #
# --------------------------------------------------------------------------- #
class TestExtractGateWeights:

    def test_returns_expected_shapes(self):
        """2-CT, 5-gene mock: returned arrays match (n_ct, n_genes)."""
        hgt_logits = torch.zeros(2, 5)  # sigmoid(0) = 0.5
        ct_logits = torch.zeros(2, 5)
        module = _MockLightningModule(hgt_logits, ct_logits)
        gate_hgt, gate_ct = extract_gate_weights(module)
        assert gate_hgt.shape == (2, 5)
        assert gate_ct.shape == (2, 5)

    def test_zero_logits_give_one_half(self):
        """sigmoid(0) == 0.5 — initialization point of GeneAttentionGate."""
        module = _MockLightningModule(torch.zeros(2, 5), torch.zeros(2, 5))
        gate_hgt, gate_ct = extract_gate_weights(module)
        np.testing.assert_array_almost_equal(gate_hgt, np.full((2, 5), 0.5))
        np.testing.assert_array_almost_equal(gate_ct, np.full((2, 5), 0.5))

    def test_gates_are_sigmoid_of_logits(self):
        """gate_hgt[i,j] == sigmoid(hgt_logits[i,j]); same for gate_ct."""
        rng = np.random.default_rng(0)
        h_logits = torch.from_numpy(rng.normal(size=(3, 7))).float()
        c_logits = torch.from_numpy(rng.normal(size=(3, 7))).float()
        module = _MockLightningModule(h_logits, c_logits)
        gate_hgt, gate_ct = extract_gate_weights(module)
        np.testing.assert_array_almost_equal(
            gate_hgt, torch.sigmoid(h_logits).numpy()
        )
        np.testing.assert_array_almost_equal(
            gate_ct, torch.sigmoid(c_logits).numpy()
        )

    def test_returns_numpy_arrays(self):
        module = _MockLightningModule(torch.zeros(2, 5), torch.zeros(2, 5))
        gate_hgt, gate_ct = extract_gate_weights(module)
        assert isinstance(gate_hgt, np.ndarray)
        assert isinstance(gate_ct, np.ndarray)


# --------------------------------------------------------------------------- #
# apply_gate_to_pseudobulk                                                     #
# --------------------------------------------------------------------------- #
class TestApplyGate:

    def test_applied_equals_gate_times_expression(self):
        """applied[i, j, k] == gate[j, k] * pseudobulk[i, j, k]."""
        rng = np.random.default_rng(1)
        pb = rng.normal(size=(4, 2, 5)).astype(np.float32)
        gate = rng.uniform(0, 1, size=(2, 5)).astype(np.float32)
        applied = apply_gate_to_pseudobulk(gate, pb)
        for i in range(4):
            for j in range(2):
                for k in range(5):
                    assert applied[i, j, k] == pytest.approx(
                        gate[j, k] * pb[i, j, k], rel=1e-5
                    )

    def test_shape_propagation(self):
        """Output shape == input pseudobulk shape (broadcast over batch)."""
        gate = np.full((2, 5), 0.5, dtype=np.float32)
        pb = np.ones((10, 2, 5), dtype=np.float32)
        applied = apply_gate_to_pseudobulk(gate, pb)
        assert applied.shape == (10, 2, 5)

    def test_zero_gate_zeroes_output(self):
        gate = np.zeros((2, 5), dtype=np.float32)
        pb = np.full((3, 2, 5), 7.0, dtype=np.float32)
        applied = apply_gate_to_pseudobulk(gate, pb)
        np.testing.assert_array_almost_equal(applied, np.zeros((3, 2, 5)))

    def test_unit_gate_passes_input(self):
        gate = np.ones((2, 5), dtype=np.float32)
        pb = np.full((3, 2, 5), 7.0, dtype=np.float32)
        applied = apply_gate_to_pseudobulk(gate, pb)
        np.testing.assert_array_almost_equal(applied, pb)

    def test_dtype_preserved_as_float32(self):
        """Float32 pseudobulk → float32 output (no silent upcast to float64)."""
        gate = np.full((2, 5), 0.5, dtype=np.float32)
        pb = np.ones((3, 2, 5), dtype=np.float32)
        applied = apply_gate_to_pseudobulk(gate, pb)
        assert applied.dtype == np.float32

    def test_rejects_shape_mismatch(self):
        gate = np.ones((2, 5), dtype=np.float32)
        pb_bad = np.ones((3, 4, 5), dtype=np.float32)  # wrong n_ct
        with pytest.raises(ValueError):
            apply_gate_to_pseudobulk(gate, pb_bad)


# --------------------------------------------------------------------------- #
# save_npz_outputs                                                             #
# --------------------------------------------------------------------------- #
class TestSaveNpz:

    def _toy_arrays(self):
        rng = np.random.default_rng(7)
        n_subj, n_ct, n_genes = 6, 2, 5
        gate_hgt = rng.uniform(0, 1, size=(n_ct, n_genes)).astype(np.float32)
        gate_ct = rng.uniform(0, 1, size=(n_ct, n_genes)).astype(np.float32)
        pb = rng.normal(size=(n_subj, n_ct, n_genes)).astype(np.float32)
        applied_hgt = apply_gate_to_pseudobulk(gate_hgt, pb)
        applied_ct = apply_gate_to_pseudobulk(gate_ct, pb)
        sids = np.array([f"s{i}" for i in range(n_subj)], dtype=object)
        folds = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        return gate_hgt, gate_ct, applied_hgt, applied_ct, sids, folds

    def test_npz_has_all_six_required_keys(self, tmp_path):
        gate_hgt, gate_ct, applied_hgt, applied_ct, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "gene_gate_per_subject.npz"
        save_npz_outputs(
            out_npz,
            gate_hgt=gate_hgt,
            gate_ct=gate_ct,
            applied_hgt=applied_hgt,
            applied_ct=applied_ct,
            subject_ids=sids,
            fold=folds,
        )
        loaded = np.load(out_npz, allow_pickle=True)
        for key in ("gate_hgt", "gate_ct", "applied_hgt",
                    "applied_ct", "subject_ids", "fold"):
            assert key in loaded.files, f"missing key {key!r}"

    def test_npz_round_trip_values(self, tmp_path):
        gate_hgt, gate_ct, applied_hgt, applied_ct, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "gene_gate_per_subject.npz"
        save_npz_outputs(
            out_npz,
            gate_hgt=gate_hgt,
            gate_ct=gate_ct,
            applied_hgt=applied_hgt,
            applied_ct=applied_ct,
            subject_ids=sids,
            fold=folds,
        )
        loaded = np.load(out_npz, allow_pickle=True)
        np.testing.assert_array_almost_equal(loaded["gate_hgt"], gate_hgt)
        np.testing.assert_array_almost_equal(loaded["gate_ct"], gate_ct)
        np.testing.assert_array_almost_equal(loaded["applied_hgt"], applied_hgt)
        np.testing.assert_array_almost_equal(loaded["applied_ct"], applied_ct)
        # subject_ids round-trip as object dtype
        assert list(loaded["subject_ids"]) == list(sids)
        np.testing.assert_array_equal(loaded["fold"], folds)

    def test_npz_creates_parent_dirs(self, tmp_path):
        """save_npz_outputs creates missing parent directories."""
        gate_hgt, gate_ct, applied_hgt, applied_ct, sids, folds = self._toy_arrays()
        out_npz = tmp_path / "nested/dir/gene_gate_per_subject.npz"
        save_npz_outputs(
            out_npz,
            gate_hgt=gate_hgt,
            gate_ct=gate_ct,
            applied_hgt=applied_hgt,
            applied_ct=applied_ct,
            subject_ids=sids,
            fold=folds,
        )
        assert out_npz.is_file()
