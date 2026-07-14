"""Unit tests for ``seaad_cell_tensors.build_cell_data`` (Analysis 2, Phase 4.1).

Synthetic + real-data-free: no SEA-AD h5ad and no GPU. These exercise the pure
``cell_data`` + ``cell_offsets`` sampling core against the deployed ROSMAP
``CellSampler`` rule reproduced by the builder (n < 50 -> drop, n <= 1000 ->
take all, n > 1000 -> a fresh-per-donor ``rng.choice`` of exactly 1000 rows
without replacement) and the 4785-gene checkpoint-panel width gate. The
h5ad-streaming driver (``scripts/.../build_seaad_cell_tensors.py``) is
``__main__``-guarded and validated on the operator's real-data run, not here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.analysis.replication.seaad_cell_tensors import (
    assert_checkpoint_panel,
    build_cell_data,
)
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES

_PANEL_NPY = (
    Path(__file__).resolve().parents[4] / "data" / "precomputed" / "gene_names.npy"
)


def _mat(n: int, n_genes: int, seed: int) -> np.ndarray:
    """A distinct-rows synthetic cell matrix (rows are unique w.p. 1)."""
    rng = np.random.default_rng(seed)
    return rng.random((n, n_genes)).astype(np.float32)


# ── (i) sampling rule + offsets ───────────────────────────────────────────────


def test_sampling_rule_all_branches():
    n_genes = 8
    cells_by_ct = {
        CELL_TYPE_ORDER[0]: _mat(49, n_genes, 1),    # < 50 -> dropped
        CELL_TYPE_ORDER[1]: _mat(50, n_genes, 2),    # == 50 -> take all 50
        CELL_TYPE_ORDER[2]: _mat(1000, n_genes, 3),  # == 1000 -> take all
        CELL_TYPE_ORDER[3]: _mat(1500, n_genes, 4),  # > 1000 -> sample 1000
    }
    cell_data, offsets = build_cell_data(
        cells_by_ct,
        min_cells_threshold=50,
        max_cells_per_type=1000,
        seed=0,
        n_genes=n_genes,
    )

    diffs = np.diff(offsets)
    assert diffs[0] == 0     # 49 < 50 -> dropped
    assert diffs[1] == 50    # boundary keep
    assert diffs[2] == 1000  # take all
    assert diffs[3] == 1000  # 1500 down-sampled to exactly 1000
    assert diffs[4:].sum() == 0  # all other cell types absent

    total = 50 + 1000 + 1000
    assert offsets[0] == 0
    assert offsets[-1] == total
    assert cell_data.shape == (total, n_genes)
    assert cell_data.dtype == np.float32
    assert np.all(diffs >= 0)  # cumulative / non-decreasing


def test_dropped_ct_offsets_equal_across_it():
    # A cell type with < 50 cells contributes zero rows; the offset does not
    # advance across it (empty cell type encoded as offsets[i+1] == offsets[i]).
    cells_by_ct = {CELL_TYPE_ORDER[5]: _mat(10, 8, 7)}
    cell_data, offsets = build_cell_data(cells_by_ct, n_genes=8)
    assert cell_data.shape == (0, 8)
    assert np.all(offsets == 0)
    assert np.all(np.diff(offsets) == 0)


def test_take_all_at_or_below_max_preserves_rows():
    mat = _mat(300, 4, 11)  # 50 <= 300 <= 1000 -> take all, no sampling
    cell_data, offsets = build_cell_data({CELL_TYPE_ORDER[6]: mat}, n_genes=4)
    assert cell_data.shape == (300, 4)
    np.testing.assert_array_equal(cell_data, mat)  # exact rows, in order


def test_over_max_samples_exactly_1000_distinct_subset():
    mat = _mat(2500, 4, 13)
    cell_data, offsets = build_cell_data(
        {CELL_TYPE_ORDER[7]: mat}, seed=42, n_genes=4
    )
    assert cell_data.shape == (1000, 4)
    # Every sampled row is one of the input rows (a subset, nothing fabricated).
    input_rows = {tuple(r) for r in mat}
    assert all(tuple(r) in input_rows for r in cell_data)
    # Sampled without replacement -> 1000 distinct rows.
    assert len({tuple(r) for r in cell_data}) == 1000


def test_deterministic_under_fixed_seed():
    cells_by_ct = {
        CELL_TYPE_ORDER[2]: _mat(1500, 4, 21),
        CELL_TYPE_ORDER[8]: _mat(3000, 4, 22),
    }
    a_data, a_off = build_cell_data(cells_by_ct, seed=123, n_genes=4)
    b_data, b_off = build_cell_data(cells_by_ct, seed=123, n_genes=4)
    np.testing.assert_array_equal(a_data, b_data)
    np.testing.assert_array_equal(a_off, b_off)
    # A different seed draws a different subset (w.h.p.).
    c_data, _ = build_cell_data(cells_by_ct, seed=999, n_genes=4)
    assert not np.array_equal(a_data, c_data)


def test_concatenation_follows_cell_type_order_not_dict_order():
    n_genes = 3
    mat_late = np.full((60, n_genes), 2.0, dtype=np.float32)   # CELL_TYPE_ORDER[10]
    mat_early = np.full((60, n_genes), 1.0, dtype=np.float32)  # CELL_TYPE_ORDER[1]
    # Insertion order deliberately reversed vs CELL_TYPE_ORDER.
    cells_by_ct = {CELL_TYPE_ORDER[10]: mat_late, CELL_TYPE_ORDER[1]: mat_early}
    cell_data, offsets = build_cell_data(cells_by_ct, n_genes=n_genes)

    assert offsets[2] == 60                # CT index 1 occupies rows [0:60]
    assert offsets[11] - offsets[10] == 60  # CT index 10 occupies the next block
    np.testing.assert_array_equal(cell_data[:60], mat_early)
    np.testing.assert_array_equal(cell_data[60:120], mat_late)


# ── (iii) 32-length offsets (31 cell types + 1) ───────────────────────────────


def test_offsets_length_is_31_plus_1():
    assert N_CELL_TYPES == 31
    cell_data, offsets = build_cell_data({})
    assert offsets.shape == (32,)
    assert offsets.dtype == np.int64
    assert cell_data.shape == (0, 4785)  # empty donor still on the panel width


# ── (ii) 4785-gene panel gate ─────────────────────────────────────────────────


def test_default_gene_axis_is_4785():
    cell_data, _ = build_cell_data({})
    assert cell_data.shape[1] == 4785


def test_wrong_gene_width_raises():
    bad = np.zeros((60, 100), dtype=np.float32)  # width 100 != 4785 default
    with pytest.raises(ValueError, match="expected"):
        build_cell_data({CELL_TYPE_ORDER[0]: bad})


def test_unknown_cell_type_key_raises():
    with pytest.raises(ValueError, match="CELL_TYPE_ORDER"):
        build_cell_data({"NotARealCellType": _mat(60, 8, 3)}, n_genes=8)


def test_assert_checkpoint_panel_gate():
    # The module re-exports the 4785-panel name-order gate: it passes on the real
    # checkpoint panel and rejects a truncated one.
    panel = list(np.load(_PANEL_NPY, allow_pickle=True))
    assert len(panel) == 4785
    assert_checkpoint_panel(panel)  # exact match -> no raise
    with pytest.raises(ValueError):
        assert_checkpoint_panel(panel[:-1])
