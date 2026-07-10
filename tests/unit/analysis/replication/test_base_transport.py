"""Tests for ``src/analysis/replication/base_transport.py`` (Analysis 2, Phase 2).

Covers the BASE in-context transport arm's building blocks: the SEA-AD flat
feature builder aligned to ROSMAP feature-set "A", the top-k column select, the
per-cohort standardization bracket, and the single-fold transport core. The
TabPFN calls are injected/monkeypatched so no GPU or real TabPFN is used.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.replication.base_transport import (
    flatten_to_feature_set_A,
    select_top_k,
)

_N_CT = 31
_N_GENES = 4785
_N_FLAT = _N_CT * _N_GENES  # 148335


# --- Task 2.1 ---------------------------------------------------------------


def _reference_flatten(array):
    """The deployed ``flatten_pseudobulk`` recipe applied per donor.

    ``torch.as_tensor(pb).float().flatten()`` is exactly what
    ``src.data.tabpfn_input.flatten_pseudobulk`` does for ROSMAP, so a byte-for
    byte match proves the SEA-AD query lands on the same feature-set-"A" axis.
    """
    return np.stack(
        [torch.as_tensor(array[d]).float().flatten().numpy() for d in range(len(array))]
    )


def test_flatten_to_feature_set_A_matches_reference():
    n = 4
    rng = np.random.default_rng(0)
    array = rng.random((n, _N_CT, _N_GENES))

    flat = flatten_to_feature_set_A(array)

    assert flat.shape == (n, _N_FLAT)
    # Exact C-order == (cell_type, gene) flatten.
    assert np.array_equal(flat, array.reshape(n, -1))
    # Byte-identical to the deployed flatten_pseudobulk recipe (in float32).
    assert np.array_equal(flat.astype(np.float32), _reference_flatten(array))


def test_flatten_to_feature_set_A_wrong_n_ct_raises():
    array = np.random.rand(3, 30, _N_GENES)  # 30 cell types, not 31
    with pytest.raises(ValueError, match="31"):
        flatten_to_feature_set_A(array)


def test_flatten_to_feature_set_A_wrong_n_gene_raises():
    array = np.random.rand(3, _N_CT, 4000)  # 4000 genes, not 4785
    with pytest.raises(ValueError, match="4785"):
        flatten_to_feature_set_A(array)


def test_flatten_to_feature_set_A_wrong_ndim_raises():
    array = np.random.rand(3, _N_FLAT)  # already flat, wrong ndim
    with pytest.raises(ValueError):
        flatten_to_feature_set_A(array)


def test_select_top_k_picks_columns_in_order():
    flat = np.arange(2 * _N_FLAT, dtype=float).reshape(2, _N_FLAT)
    indices = [5, 0, _N_FLAT - 1, 100]

    picked = select_top_k(flat, indices)

    assert picked.shape == (2, 4)
    assert np.array_equal(picked, flat[:, indices])
    # order is preserved exactly
    assert np.array_equal(picked[:, 0], flat[:, 5])
    assert np.array_equal(picked[:, 2], flat[:, _N_FLAT - 1])


def test_select_top_k_wrong_width_raises():
    flat = np.zeros((3, 100))  # not the 148335 feature-set-A width
    with pytest.raises(ValueError, match="148335"):
        select_top_k(flat, [0, 1, 2])
