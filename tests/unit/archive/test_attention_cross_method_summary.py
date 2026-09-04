"""Guards for the cross-method attention summarisation.

These four functions lived inside
``scripts/resdec_mhe/interpretability/make_attention_attribution_figures.py`` until
2026-08-10, where NO test covered them: the pairwise-agreement matrix in particular was
built inside the function that draws it, so obtaining the numbers required rendering a
panel. They were moved to ``src/analysis/attention_attribution.py`` under the standing
rule that computation must not live in figure code, and this file is the coverage that
absence implies.

Each test asserts a property of the ESTIMAND rather than a pinned value, because the
per-cell-type vectors are data and will change; what must not change is the meaning.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.attention_attribution import (
    ATTENTION_METHODS,
    pairwise_method_spearman,
    rank_per_method,
    top5_consensus_count,
    z_score_per_method,
)

N_CT = 12


def _fixture(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {m: rng.normal(size=N_CT) for m in ATTENTION_METHODS}


def test_roster_is_the_five_attention_variants() -> None:
    """The estimand is five named variants; a silent change here rekeys every result."""
    assert ATTENTION_METHODS == ["attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf"]


def test_z_score_is_per_method_not_per_cell_type() -> None:
    """Columns (methods) standardise, NOT rows.

    This is the axis that matters: z-scoring across cell types within a method makes
    methods comparable, which is what the heatmap shows. Standardising the other way
    would compare a cell type against itself and destroy the panel's meaning.
    """
    z = z_score_per_method(_fixture())
    assert z.shape == (N_CT, len(ATTENTION_METHODS))
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-12)
    # ddof=1 is the implementation's choice, so the column sd is not exactly 1.
    assert np.allclose(z.std(axis=0, ddof=1), 1.0, atol=1e-12)


def test_z_score_survives_a_constant_method() -> None:
    """A zero-variance method must not divide by zero and produce NaN or inf."""
    d = _fixture()
    d[ATTENTION_METHODS[0]] = np.full(N_CT, 3.0)
    z = z_score_per_method(d)
    assert np.isfinite(z).all()
    assert np.allclose(z[:, 0], 0.0)


def test_rank_is_one_based_and_one_is_the_highest_importance() -> None:
    """Rank 1 must be the LARGEST value; an inverted sort would silently rank backwards."""
    d = _fixture()
    r = rank_per_method(d)
    assert r.shape == (N_CT, len(ATTENTION_METHODS))
    for j, m in enumerate(ATTENTION_METHODS):
        assert sorted(r[:, j].tolist()) == list(range(1, N_CT + 1))
        assert r[int(np.argmax(d[m])), j] == 1
        assert r[int(np.argmin(d[m])), j] == N_CT


def test_top5_count_is_over_methods_and_bounded_by_the_roster() -> None:
    counts = top5_consensus_count(rank_per_method(_fixture()))
    assert counts.shape == (N_CT,)
    assert counts.sum() == 5 * len(ATTENTION_METHODS)
    assert counts.max() <= len(ATTENTION_METHODS)
    assert counts.min() >= 0


def test_pairwise_spearman_is_symmetric_with_a_unit_diagonal() -> None:
    rho = pairwise_method_spearman(_fixture())
    m = len(ATTENTION_METHODS)
    assert rho.shape == (m, m)
    assert np.allclose(np.diag(rho), 1.0)
    assert np.allclose(rho, rho.T)
    assert ((rho >= -1.0) & (rho <= 1.0)).all()


def test_pairwise_spearman_recovers_a_known_relationship() -> None:
    """A method that is a monotone transform of another must correlate at +1, and its
    negation at -1. This is what fails if the pair indices are ever transposed."""
    base = np.linspace(0.0, 1.0, N_CT)
    d = {m: base.copy() for m in ATTENTION_METHODS}
    d[ATTENTION_METHODS[1]] = np.exp(base)      # monotone increasing
    d[ATTENTION_METHODS[2]] = -base             # monotone decreasing
    rho = pairwise_method_spearman(d)
    assert rho[0, 1] == pytest.approx(1.0)
    assert rho[0, 2] == pytest.approx(-1.0)
