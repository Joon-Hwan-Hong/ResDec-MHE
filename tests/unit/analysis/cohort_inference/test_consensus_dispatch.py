"""Tests for src/analysis/cohort_inference/consensus_dispatch.py.

The dispatch helper applies all 6 aggregators per cell and returns a
DataFrame with the 6 consensus p-value columns (cct_p, rra_p, ebm_p,
minp_p, mcm_p, hmp_p).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.cohort_inference.consensus_dispatch import aggregate_consensus_batch


def test_aggregate_consensus_batch_columns():
    """Output DataFrame must have exactly the 6 expected aggregator columns."""
    rng = np.random.default_rng(0)
    n_cells = 50
    n_methods = 4
    p_matrix = rng.uniform(size=(n_cells, n_methods))
    z_matrix = rng.standard_normal((n_methods, n_cells))
    method_names = [f"M{i}" for i in range(n_methods)]
    df = aggregate_consensus_batch(p_matrix, z_matrix, method_names)
    assert isinstance(df, pd.DataFrame)
    expected_cols = {"cct_p", "rra_p", "ebm_p", "minp_p", "mcm_p", "hmp_p"}
    assert set(df.columns) == expected_cols, (
        f"expected columns {expected_cols}, got {set(df.columns)}"
    )
    assert len(df) == n_cells


def test_aggregate_consensus_batch_shape_mismatch_raises():
    """z_matrix.T shape != p_matrix.shape -> ValueError."""
    p_matrix = np.zeros((10, 4))
    z_matrix = np.zeros((3, 10))  # n_methods mismatch (3 vs 4)
    with pytest.raises(ValueError):
        aggregate_consensus_batch(p_matrix, z_matrix, ["M0", "M1", "M2"])


def test_aggregate_consensus_batch_empty_p_raises():
    """Empty p_matrix -> ValueError."""
    p_matrix = np.empty((0, 0))
    z_matrix = np.empty((0, 0))
    with pytest.raises(ValueError):
        aggregate_consensus_batch(p_matrix, z_matrix, [])


def test_aggregate_consensus_batch_concordant_small_p_first_cell_small():
    """When a single cell has uniformly small p across methods (others null),
    every aggregator should return a small combined p for that cell.

    Test design: 100 cells, 4 methods. Cell 0 has p=0.001 across all methods;
    all other cells have p drawn from Uniform(0.5, 1.0). For cell 0 every
    aggregator should produce a small combined p (well under 0.1). RRA in
    particular requires ranking among cells -- a uniformly-small input
    across ALL cells produces only ties, so RRA cannot distinguish; this
    test correctly puts the small-p cell against a non-trivial null
    distribution.
    """
    rng = np.random.default_rng(0)
    n_cells = 100
    n_methods = 4
    p_matrix = rng.uniform(0.5, 1.0, size=(n_cells, n_methods))
    p_matrix[0] = 0.001
    # Build z_matrix matching the p_matrix (sign always positive for sanity)
    from scipy.stats import norm as scipy_norm
    z_matrix = scipy_norm.ppf(1 - p_matrix.T / 2)  # (n_methods, n_cells)
    df = aggregate_consensus_batch(
        p_matrix, z_matrix, [f"M{i}" for i in range(n_methods)]
    )
    for col in ["cct_p", "rra_p", "ebm_p", "minp_p", "mcm_p", "hmp_p"]:
        assert df[col].iloc[0] < 0.1, (
            f"{col}: expected cell 0 (uniformly-small p) to have combined "
            f"p < 0.1; got {df[col].iloc[0]}"
        )
