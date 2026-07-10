"""Tests for ``src/analysis/replication/sign_concordance.py`` (Task 5.1).

Synthetic + real-data-free. Pin that:
- ``fit_frozen_pairs`` REUSES the deployed per-pair estimand ``_fit_one_pair``
  faithfully (same effect_sign/beta as a direct call) and slices the correct
  ``(ct_idx, g_idx)`` column out of the pseudobulk.
- ``sign_concordance`` counts evaluable/concordant correctly over both the all
  and the frozen ``sign_interpretable`` subsets, and reports the SEA-AD NaN
  count, with no p-value.
- An absent frozen pair yields a NaN-sign row (no crash) that flows into
  ``n_seaad_nan``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.interaction_term_de import _fit_one_pair
from src.analysis.replication.sign_concordance import (
    fit_frozen_pairs,
    sign_concordance,
)


def test_fit_frozen_pairs_matches_direct_fit():
    """A frozen pair fit via ``fit_frozen_pairs`` equals a direct ``_fit_one_pair``
    on that pair's sliced ``gene_vec`` (proves slice + reuse is faithful)."""
    rng = np.random.default_rng(0)
    n_subj = 40
    cell_types = ["CTa", "CTb"]
    genes = ["Ga", "Gb", "Gc"]
    pb = rng.standard_normal((n_subj, len(cell_types), len(genes)))
    path = rng.standard_normal(n_subj)
    # Real interaction planted on (CTb, Gc) = pb[:, 1, 2].
    cogn = (
        0.3 * path
        + 0.5 * path * pb[:, 1, 2]
        + rng.standard_normal(n_subj) * 0.5
    )
    frozen_pairs = pd.DataFrame({"cell_type": ["CTb"], "gene": ["Gc"]})

    out = fit_frozen_pairs(pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=1)
    direct = _fit_one_pair(
        ct_name="CTb", gene_name="Gc", cogn=cogn, path=path, gene_vec=pb[:, 1, 2]
    )

    assert list(out.columns) == [
        "cell_type",
        "gene",
        "effect_sign",
        "beta_interaction",
        "beta_interaction_ci_lo_95",
        "beta_interaction_ci_hi_95",
        "n_used",
    ]
    row = out.iloc[0]
    assert row["cell_type"] == "CTb"
    assert row["gene"] == "Gc"
    assert row["effect_sign"] == direct["effect_sign"]
    assert np.isclose(row["beta_interaction"], direct["beta_interaction"])
    assert np.isclose(
        row["beta_interaction_ci_lo_95"], direct["beta_interaction_ci_lo_95"]
    )
    assert np.isclose(
        row["beta_interaction_ci_hi_95"], direct["beta_interaction_ci_hi_95"]
    )
    assert row["n_used"] == direct["n_used"] == n_subj


def test_fit_frozen_pairs_slices_correct_column():
    """A strong NEGATIVE interaction planted on (CTa, Ga) and a strong POSITIVE
    one on (CTb, Gc) must attach to the RIGHT pair. A slicing bug (swapped
    ct/gene indices) would flip which sign lands on which pair."""
    rng = np.random.default_rng(1)
    n_subj = 60
    cell_types = ["CTa", "CTb"]
    genes = ["Ga", "Gb", "Gc"]
    pb = rng.standard_normal((n_subj, len(cell_types), len(genes)))
    path = rng.standard_normal(n_subj)
    cogn = (
        0.3 * path
        - 2.0 * path * pb[:, 0, 0]  # (CTa, Ga): sensitizing (negative)
        + 2.0 * path * pb[:, 1, 2]  # (CTb, Gc): protective (positive)
        + rng.standard_normal(n_subj) * 0.5
    )
    frozen_pairs = pd.DataFrame(
        {"cell_type": ["CTa", "CTb"], "gene": ["Ga", "Gc"]}
    )
    out = fit_frozen_pairs(
        pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=1
    ).set_index(["cell_type", "gene"])

    assert out.loc[("CTa", "Ga"), "effect_sign"] == -1.0
    assert out.loc[("CTa", "Ga"), "beta_interaction"] < 0
    assert out.loc[("CTb", "Gc"), "effect_sign"] == 1.0
    assert out.loc[("CTb", "Gc"), "beta_interaction"] > 0


def test_fit_frozen_pairs_absent_pair_between_present_preserves_order():
    """An ABSENT pair wedged BETWEEN two PRESENT pairs with divergent planted
    signs must not perturb the order-preserving reassembly: the present pairs are
    dispatched as a compact batch and scattered back by position, so a reassembly
    bug would land the +1 fit on the first row or the -1 fit on the third."""
    rng = np.random.default_rng(3)
    n_subj = 60
    cell_types = ["CTa", "CTb"]
    genes = ["Ga", "Gc"]
    pb = rng.standard_normal((n_subj, len(cell_types), len(genes)))
    path = rng.standard_normal(n_subj)
    cogn = (
        0.3 * path
        - 2.0 * path * pb[:, 0, 0]  # (CTa, Ga): sensitizing (negative)
        + 2.0 * path * pb[:, 1, 1]  # (CTb, Gc): protective (positive)
        + rng.standard_normal(n_subj) * 0.5
    )
    # Absent (CTz, GHOST) sits BETWEEN the two present, divergently-signed pairs.
    frozen_pairs = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTz", "CTb"],
            "gene": ["Ga", "GHOST", "Gc"],
        }
    )
    out = fit_frozen_pairs(pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=1)

    assert len(out) == 3
    # Order preserved across the absent middle row.
    assert list(zip(out["cell_type"], out["gene"])) == [
        ("CTa", "Ga"), ("CTz", "GHOST"), ("CTb", "Gc")
    ]
    # First present pair: planted-negative interaction.
    assert out.iloc[0]["effect_sign"] == -1.0
    assert out.iloc[0]["beta_interaction"] < 0
    assert out.iloc[0]["n_used"] == n_subj
    # Middle (absent) row: NaN sign, no fit attempted.
    assert np.isnan(out.iloc[1]["effect_sign"])
    assert out.iloc[1]["n_used"] == 0
    # Third present pair: planted-positive interaction.
    assert out.iloc[2]["effect_sign"] == 1.0
    assert out.iloc[2]["beta_interaction"] > 0
    assert out.iloc[2]["n_used"] == n_subj


def test_fit_frozen_pairs_parallel_matches_serial():
    """The loky parallel branch (n_jobs=2, >1 present pair) yields byte-identical
    row order + values to the serial (n_jobs=1) path (pins the Parallel dispatch
    + position-scatter reassembly against the serial baseline)."""
    rng = np.random.default_rng(7)
    n_subj = 50
    cell_types = ["CTa", "CTb", "CTc"]
    genes = ["Ga", "Gb", "Gc"]
    pb = rng.standard_normal((n_subj, len(cell_types), len(genes)))
    path = rng.standard_normal(n_subj)
    cogn = (
        0.3 * path
        - 1.5 * path * pb[:, 0, 0]  # (CTa, Ga): negative
        + 1.5 * path * pb[:, 2, 2]  # (CTc, Gc): positive
        + rng.standard_normal(n_subj) * 0.5
    )
    frozen_pairs = pd.DataFrame(
        {"cell_type": ["CTa", "CTb", "CTc"], "gene": ["Ga", "Gb", "Gc"]}
    )
    serial = fit_frozen_pairs(pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=1)
    parallel = fit_frozen_pairs(
        pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=2
    )
    pd.testing.assert_frame_equal(serial, parallel)


def test_sign_concordance_counts():
    """Hand-checked counts for a tiny frozen_df + seaad_df with matching /
    mismatching / NaN / zero signs, over both the all and interp subsets."""
    frozen_df = pd.DataFrame(
        {
            "cell_type": ["C"] * 8,
            "gene": ["g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"],
            "effect_sign": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 0.0, np.nan],
            "sign_interpretable": [
                True, True, True, False, True, True, True, True,
            ],
        }
    )
    seaad_df = pd.DataFrame(
        {
            "cell_type": ["C"] * 8,
            "gene": ["g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"],
            # g1 concordant; g2 concordant; g3 discordant; g4 concordant (not interp);
            # g5 seaad NaN; g6 seaad 0; g7 frozen 0; g8 frozen NaN.
            "effect_sign": [1.0, -1.0, -1.0, 1.0, np.nan, 0.0, 1.0, 1.0],
        }
    )
    res = sign_concordance(seaad_df, frozen_df)

    assert res["n_pairs_total"] == 8
    # Evaluable (both finite, non-zero): g1, g2, g3, g4.
    assert res["n_evaluable_all"] == 4
    # Concordant among those: g1, g2, g4.
    assert res["n_concordant_all"] == 3
    assert np.isclose(res["concordance_all"], 3 / 4)
    # Interp subset drops g4 (sign_interpretable False): evaluable g1, g2, g3.
    assert res["n_evaluable_interp"] == 3
    assert res["n_concordant_interp"] == 2
    assert np.isclose(res["concordance_interp"], 2 / 3)
    # Only g5 has a NaN SEA-AD sign (g6 is 0, not NaN).
    assert res["n_seaad_nan"] == 1


def test_sign_concordance_empty_denominator_is_nan():
    """No evaluable pair -> the concordance fraction is NaN, not a divide error."""
    frozen_df = pd.DataFrame(
        {
            "cell_type": ["C"],
            "gene": ["g1"],
            "effect_sign": [1.0],
            "sign_interpretable": [True],
        }
    )
    seaad_df = pd.DataFrame(
        {"cell_type": ["C"], "gene": ["g1"], "effect_sign": [np.nan]}
    )
    res = sign_concordance(seaad_df, frozen_df)
    assert res["n_evaluable_all"] == 0
    assert np.isnan(res["concordance_all"])
    assert np.isnan(res["concordance_interp"])
    assert res["n_seaad_nan"] == 1


def test_absent_pair_is_nan_sign(caplog):
    """A frozen pair whose CT or gene is absent from the SEA-AD axes yields a
    NaN-sign row (no crash) + a warning, and flows into n_seaad_nan."""
    rng = np.random.default_rng(2)
    n_subj = 30
    cell_types = ["CTa"]
    genes = ["Ga", "Gb"]
    pb = rng.standard_normal((n_subj, len(cell_types), len(genes)))
    cogn = rng.standard_normal(n_subj)
    path = rng.standard_normal(n_subj)
    frozen_pairs = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTa", "CTz"],  # CTz absent
            "gene": ["Ga", "GHOST", "Gb"],        # GHOST absent
        }
    )
    with caplog.at_level(logging.WARNING):
        out = fit_frozen_pairs(
            pb, cell_types, genes, cogn, path, frozen_pairs, n_jobs=1
        )
    assert len(out) == 3
    # Order preserved.
    assert list(zip(out["cell_type"], out["gene"])) == [
        ("CTa", "Ga"), ("CTa", "GHOST"), ("CTz", "Gb")
    ]
    ghost = out[(out["cell_type"] == "CTa") & (out["gene"] == "GHOST")].iloc[0]
    assert np.isnan(ghost["effect_sign"])
    assert ghost["n_used"] == 0
    ctz = out[out["cell_type"] == "CTz"].iloc[0]
    assert np.isnan(ctz["effect_sign"])
    # Present pair Ga got a real fit (all subjects finite -> n_used == n_subj).
    ga = out[(out["cell_type"] == "CTa") & (out["gene"] == "Ga")].iloc[0]
    assert ga["n_used"] == n_subj
    # Two warnings, one per absent pair.
    assert sum("absent from SEA-AD axes" in r.message for r in caplog.records) == 2

    frozen_df = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTa", "CTz"],
            "gene": ["Ga", "GHOST", "Gb"],
            "effect_sign": [1.0, 1.0, -1.0],
            "sign_interpretable": [True, True, True],
        }
    )
    res = sign_concordance(out, frozen_df)
    # GHOST + CTz both NaN in the SEA-AD fit.
    assert res["n_seaad_nan"] == 2
    assert res["n_pairs_total"] == 3
