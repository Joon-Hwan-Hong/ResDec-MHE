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
    standardize_bracket,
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


# --- Task 2.2 ---------------------------------------------------------------


def test_standardize_bracket_raw_passthrough():
    rng = np.random.default_rng(1)
    X_ctx = rng.random((8, 5))
    X_query = rng.random((4, 5))

    out_ctx, out_query = standardize_bracket(X_ctx, X_query, mode="raw")

    # raw returns the inputs unchanged (same objects)
    assert out_ctx is X_ctx
    assert out_query is X_query


def test_standardize_bracket_light_per_cohort_standardized():
    rng = np.random.default_rng(2)
    # Context and query on deliberately different scales/offsets.
    X_ctx = rng.normal(loc=3.0, scale=2.0, size=(50, 6))
    X_query = rng.normal(loc=-10.0, scale=0.5, size=(40, 6))

    out_ctx, out_query = standardize_bracket(X_ctx, X_query, mode="light")

    # Each cohort is standardized to ITS OWN per-column mean 0 / std 1.
    assert np.allclose(out_ctx.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(out_ctx.std(axis=0), 1.0, atol=1e-6)
    assert np.allclose(out_query.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(out_query.std(axis=0), 1.0, atol=1e-6)


def test_standardize_bracket_light_does_not_apply_ctx_stats_to_query():
    # A query carrying a large per-column offset must be centered by its OWN
    # stats. If ctx stats were (wrongly) applied, the query would stay far from 0.
    rng = np.random.default_rng(3)
    base = rng.random((30, 4))
    X_ctx = base.copy()
    offsets = np.array([100.0, 200.0, 300.0, 400.0])
    X_query = base + offsets  # same structure, huge assay-scale offset

    out_ctx, out_query = standardize_bracket(X_ctx, X_query, mode="light")

    # Query centered by its own stats (offset removed), not by ctx stats.
    assert np.allclose(out_query.mean(axis=0), 0.0, atol=1e-8)
    assert np.max(np.abs(out_query)) < 10.0
    # Sanity: applying the ctx scaler to the query would leave a large offset.
    from sklearn.preprocessing import StandardScaler

    ctx_scaler = StandardScaler().fit(X_ctx)
    shared = ctx_scaler.transform(X_query)
    assert np.max(np.abs(shared.mean(axis=0))) > 50.0


def test_standardize_bracket_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        standardize_bracket(np.zeros((3, 2)), np.zeros((2, 2)), mode="combat")
