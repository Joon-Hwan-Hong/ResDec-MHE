"""Tests for src/analysis/shape_adapters.py.

Three adapters cover the three NPZs whose shape doesn't match the canonical
(n_subj, n_ct[, n_gene]) used by recontrast_one_npz:
  - pathology_attention: (n_subj, n_heads, n_ct) -> 5 sub-outputs (mean + per-head)
  - CCC attention:       (n_subj, n_src, n_tgt, n_edge) -> 6 sub-outputs (sum_all + per-edge)
  - SAE activations:     (n_fold_subj_rows, n_ct, n_feat) -> 2 sub-outputs (sum + per-feature)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.analysis.shape_adapters import (
    ccc_attention_adapter,
    collapse_k_axis_diagonal,
    collapse_k_axis_max,
    collapse_layers_mean_4d,
    pathology_attention_adapter,
    sae_adapter,
)


# collapse_k_axis_diagonal / collapse_k_axis_max / collapse_layers_mean_4d
# (Tier-C 3D / 4D readouts)

def test_collapse_k_axis_diagonal_returns_self_attention_per_ct():
    arr = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    out = collapse_k_axis_diagonal(arr)
    assert out.shape == (2, 3)
    # diagonal: arr[s, i, i] for each s, i
    np.testing.assert_array_equal(out[0], np.array([0, 4, 8], dtype=np.float32))
    np.testing.assert_array_equal(out[1], np.array([9, 13, 17], dtype=np.float32))


def test_collapse_k_axis_diagonal_rejects_non_square():
    arr = np.zeros((2, 3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="square"):
        collapse_k_axis_diagonal(arr)


def test_collapse_k_axis_max_returns_max_over_k():
    arr = np.array([
        [[1, 5, 2], [3, 1, 7]],
        [[4, 9, 6], [2, 8, 0]],
    ], dtype=np.float32)
    out = collapse_k_axis_max(arr)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, arr.max(axis=-1))


def test_collapse_layers_mean_4d_collapses_axis_2():
    arr = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    out = collapse_layers_mean_4d(arr)
    assert out.shape == (2, 3, 5)
    np.testing.assert_allclose(out, arr.mean(axis=2))


def test_collapse_layers_mean_4d_rejects_3d():
    arr = np.zeros((2, 3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="4D"):
        collapse_layers_mean_4d(arr)


# pathology_attention_adapter

def test_pathology_mean_returns_2d():
    arr = np.random.RandomState(0).rand(10, 4, 31).astype(np.float32)
    out = pathology_attention_adapter(arr, mode="mean")
    assert out.shape == (10, 31)
    np.testing.assert_allclose(out, arr.mean(axis=1))


def test_pathology_per_head_returns_4_keys():
    arr = np.random.RandomState(0).rand(10, 4, 31).astype(np.float32)
    out = pathology_attention_adapter(arr, mode="per_head")
    assert sorted(out.keys()) == ["head_0", "head_1", "head_2", "head_3"]
    np.testing.assert_array_equal(out["head_2"], arr[:, 2, :])


def test_pathology_full_returns_5_outputs():
    """Full mode = mean + 4 per-head."""
    arr = np.random.RandomState(0).rand(10, 4, 31).astype(np.float32)
    out = pathology_attention_adapter(arr, mode="full")
    assert sorted(out.keys()) == ["head_0", "head_1", "head_2", "head_3", "mean"]


def test_pathology_invalid_mode_raises():
    arr = np.zeros((10, 4, 31), dtype=np.float32)
    with pytest.raises(ValueError, match="mode"):
        pathology_attention_adapter(arr, mode="bogus")


def test_pathology_wrong_ndim_raises():
    arr = np.zeros((10, 31), dtype=np.float32)
    with pytest.raises(ValueError, match="3D"):
        pathology_attention_adapter(arr, mode="mean")


# ccc_attention_adapter

def test_ccc_sum_all_returns_2d():
    arr = np.random.RandomState(0).rand(10, 31, 31, 5).astype(np.float32)
    out = ccc_attention_adapter(arr, mode="sum_all")
    assert out.shape == (10, 31)
    np.testing.assert_allclose(out, arr.sum(axis=(2, 3)))


def test_ccc_sum_over_edges_keeps_tgt():
    arr = np.random.RandomState(0).rand(10, 31, 31, 5).astype(np.float32)
    out = ccc_attention_adapter(arr, mode="sum_over_edges_keep_tgt")
    assert out.shape == (10, 31, 31)
    np.testing.assert_allclose(out, arr.sum(axis=3))


def test_ccc_per_edge_returns_5_keys():
    arr = np.random.RandomState(0).rand(10, 31, 31, 5).astype(np.float32)
    edges = ["synapse", "growth_factor", "signaling", "adhesion", "ecm"]
    out = ccc_attention_adapter(arr, mode="per_edge", edge_names=edges)
    assert sorted(out.keys()) == sorted(edges)
    np.testing.assert_array_equal(out["signaling"], arr[..., 2])


def test_ccc_full_returns_6_outputs():
    """Full mode = sum_all + 5 per-edge."""
    arr = np.random.RandomState(0).rand(10, 31, 31, 5).astype(np.float32)
    edges = ["e0", "e1", "e2", "e3", "e4"]
    out = ccc_attention_adapter(arr, mode="full", edge_names=edges)
    assert sorted(out.keys()) == sorted(["sum_all"] + edges)


def test_ccc_per_edge_raises_on_edge_name_count_mismatch():
    arr = np.zeros((10, 31, 31, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="length 5"):
        ccc_attention_adapter(arr, mode="per_edge", edge_names=["e0", "e1"])


def test_ccc_wrong_ndim_raises():
    arr = np.zeros((10, 31, 31), dtype=np.float32)
    with pytest.raises(ValueError, match="4D"):
        ccc_attention_adapter(arr, mode="sum_all")


# sae_adapter

def test_sae_filter_to_val_picks_correct_rows():
    n_rows = 10
    arr = np.arange(n_rows * 31 * 64, dtype=np.float32).reshape(n_rows, 31, 64)
    subject_ids = np.array([f"s{i // 2}" for i in range(n_rows)])
    is_val = np.array([False, True, True, False, False, True, True, False, False, True])
    canonical = ["s0", "s1", "s2", "s3", "s4"]
    out = sae_adapter(arr, subject_ids, is_val, canonical, mode="per_feature")
    assert out.shape == (5, 31, 64)
    np.testing.assert_array_equal(out[0], arr[1])  # s0 val row at index 1


def test_sae_sum_collapses_features_to_2d():
    arr = np.arange(2 * 31 * 64, dtype=np.float32).reshape(2, 31, 64)
    subject_ids = np.array(["s0", "s1"])
    is_val = np.array([True, True])
    out = sae_adapter(arr, subject_ids, is_val, ["s0", "s1"], mode="sum")
    assert out.shape == (2, 31)
    np.testing.assert_allclose(out, arr.sum(axis=2))


def test_sae_full_returns_2_outputs():
    arr = np.zeros((4, 31, 64), dtype=np.float32)
    subject_ids = np.array([f"s{i // 2}" for i in range(4)])
    is_val = np.array([True, False, True, False])
    out = sae_adapter(arr, subject_ids, is_val, ["s0", "s1"], mode="full")
    assert sorted(out.keys()) == ["per_feature", "sum"]
    assert out["sum"].shape == (2, 31)
    assert out["per_feature"].shape == (2, 31, 64)


def test_sae_raises_on_missing_subject():
    arr = np.zeros((2, 31, 64), dtype=np.float32)
    subject_ids = np.array(["s0", "s1"])
    is_val = np.array([True, True])
    with pytest.raises(KeyError, match="absent from val rows"):
        sae_adapter(arr, subject_ids, is_val, ["s0", "absent"], mode="sum")


@pytest.mark.parametrize("mode", ["per_feature", "sum", "full"])
def test_sae_raises_on_zero_val_rows_under_every_mode(mode):
    """All-False is_val raises KeyError regardless of mode (the raise happens
    in the val-row alignment loop before mode-specific dispatch)."""
    arr = np.zeros((4, 31, 64), dtype=np.float32)
    subject_ids = np.array(["s0", "s1", "s2", "s3"])
    is_val = np.zeros(4, dtype=bool)
    with pytest.raises(KeyError, match="absent from val rows"):
        sae_adapter(arr, subject_ids, is_val, ["s0"], mode=mode)


def test_sae_full_mode_sum_matches_per_feature_sum():
    """In full mode, out['sum'][i, j] must equal out['per_feature'][i, j, :].sum()
    — defends against any future refactor that might inadvertently swap the
    val-row alignment between sum and per_feature outputs."""
    rng = np.random.RandomState(0)
    arr = rng.randn(6, 5, 8).astype(np.float32)
    subject_ids = np.array([f"s{i // 2}" for i in range(6)])
    is_val = np.array([True, False, True, False, True, False])
    out = sae_adapter(arr, subject_ids, is_val, ["s0", "s1", "s2"], mode="full")
    np.testing.assert_allclose(out["sum"], out["per_feature"].sum(axis=2), rtol=1e-6)


def test_pathology_real_npz_integration():
    """Real-NPZ integration test on the canonical pathology attention NPZ."""
    npz_path = Path("outputs/canonical/interpretability/pathology_attention_per_subject.npz")
    if not npz_path.is_file():
        pytest.skip(f"canonical pathology_attention NPZ not present at {npz_path}")
    n = np.load(npz_path, allow_pickle=True)
    arr = np.asarray(n["attention"])
    assert arr.shape == (516, 4, 31)
    out = pathology_attention_adapter(arr, mode="full")
    assert out["mean"].shape == (516, 31)
    for h in range(4):
        assert out[f"head_{h}"].shape == (516, 31)
