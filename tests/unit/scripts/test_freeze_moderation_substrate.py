"""Unit tests for ``freeze_moderation_substrate.py`` (Task 4.1).

Synthetic and real-data-free: no real consensus or interaction CSV is touched.
The tests exercise the pure ``freeze_substrate`` core (filter -> left-join ->
sign_interpretable CI gate -> direction partition -> deterministic sort) and the
``hash_frozen_table`` pre-registration hash (sort-stable across input orderings;
sensitive to a flipped effect_sign so the SIGN is provably inside the hash).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[3]
SCRIPT = WT / "scripts" / "resdec_mhe" / "resilience_ops" / "freeze_moderation_substrate.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("freeze_moderation_substrate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["freeze_moderation_substrate"] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()
freeze_substrate = _MOD.freeze_substrate
hash_frozen_table = _MOD.hash_frozen_table


def _consensus(rows, extra_col=False):
    """rows: (cell_type, gene, rra_q_storey, cct_q_storey)."""
    df = pd.DataFrame(
        rows, columns=["cell_type", "gene", "rra_q_storey", "cct_q_storey"]
    )
    if extra_col:
        # The real consensus CSV carries many extra columns (n_methods_used, ...).
        # The pure function must select only the four it needs and ignore the rest.
        df["n_methods_used"] = 4
        df["rra_p"] = 0.001
    return df


def _interaction(rows, extra_col=False):
    """rows: (cell_type, gene, effect_sign, beta, se, ci_lo, ci_hi)."""
    df = pd.DataFrame(
        rows,
        columns=[
            "cell_type",
            "gene",
            "effect_sign",
            "beta_interaction",
            "se_interaction",
            "beta_interaction_ci_lo_95",
            "beta_interaction_ci_hi_95",
        ],
    )
    if extra_col:
        # The real interaction CSV also carries extra columns (effect_size, t_stat,
        # p, q_storey, n_used, ...) that must be ignored by the join.
        df["effect_size"] = df["beta_interaction"]
        df["q_storey"] = 0.5
    return df


def test_filter_and_join():
    """Only rra_q_storey < 0.10 pairs are frozen; interaction fields join per pair."""
    consensus = _consensus(
        [
            ("Astrocyte", "GENEA", 0.05, 0.20),  # < 0.10 -> frozen
            ("Astrocyte", "GENEB", 0.10, 0.30),  # == 0.10 -> excluded (strict <)
            ("Microglia", "GENEC", 0.09, 0.40),  # < 0.10 -> frozen
            ("Microglia", "GENED", 0.50, 0.60),  # >= 0.10 -> excluded
        ],
        extra_col=True,
    )
    interaction = _interaction(
        [
            ("Astrocyte", "GENEA", 1.0, 0.11, 0.05, 0.01, 0.21),
            ("Astrocyte", "GENEB", -1.0, -0.22, 0.06, -0.32, -0.12),
            ("Microglia", "GENEC", 1.0, 0.33, 0.07, 0.13, 0.53),
            ("Microglia", "GENED", -1.0, -0.44, 0.08, -0.64, -0.24),
        ],
        extra_col=True,
    )
    frozen, stats = freeze_substrate(consensus, interaction)

    assert set(zip(frozen["cell_type"], frozen["gene"])) == {
        ("Astrocyte", "GENEA"),
        ("Microglia", "GENEC"),
    }
    assert stats["n_frozen"] == 2

    row_a = frozen[frozen["gene"] == "GENEA"].iloc[0]
    assert row_a["beta_interaction"] == 0.11
    assert row_a["se_interaction"] == 0.05
    assert row_a["effect_sign"] == 1.0
    assert row_a["beta_interaction_ci_lo_95"] == 0.01
    assert row_a["beta_interaction_ci_hi_95"] == 0.21
    assert row_a["rra_q_storey"] == 0.05
    assert row_a["cct_q_storey"] == 0.20

    row_c = frozen[frozen["gene"] == "GENEC"].iloc[0]
    assert row_c["beta_interaction"] == 0.33  # not mis-joined to another pair
    assert row_c["cct_q_storey"] == 0.40

    # Output schema is exactly the frozen columns, in the documented order.
    assert list(frozen.columns) == [
        "cell_type",
        "gene",
        "rra_q_storey",
        "cct_q_storey",
        "beta_interaction",
        "se_interaction",
        "effect_sign",
        "beta_interaction_ci_lo_95",
        "beta_interaction_ci_hi_95",
        "sign_interpretable",
        "direction",
    ]


def test_sign_interpretable_ci_gate():
    """CI excluding 0 (both bounds same sign) -> True; spanning/touching 0 or NaN -> False."""
    consensus = _consensus(
        [
            ("Astrocyte", "POS", 0.01, 0.1),  # CI both positive
            ("Astrocyte", "NEG", 0.01, 0.1),  # CI both negative
            ("Astrocyte", "SPAN", 0.01, 0.1),  # CI spans 0
            ("Astrocyte", "TOUCH", 0.01, 0.1),  # CI lower bound exactly 0
            ("Astrocyte", "NANCI", 0.01, 0.1),  # CI is NaN
        ]
    )
    interaction = _interaction(
        [
            ("Astrocyte", "POS", 1.0, 1.0, 0.2, 0.5, 1.5),
            ("Astrocyte", "NEG", -1.0, -1.0, 0.2, -1.5, -0.5),
            ("Astrocyte", "SPAN", 1.0, 0.2, 0.5, -0.5, 1.0),
            ("Astrocyte", "TOUCH", 1.0, 0.5, 0.3, 0.0, 1.0),
            ("Astrocyte", "NANCI", 1.0, 0.5, 0.3, np.nan, np.nan),
        ]
    )
    frozen, _ = freeze_substrate(consensus, interaction)
    got = dict(zip(frozen["gene"], frozen["sign_interpretable"]))

    assert bool(got["POS"]) is True
    assert bool(got["NEG"]) is True
    assert bool(got["SPAN"]) is False
    assert bool(got["TOUCH"]) is False  # 0 included -> CI does not exclude 0
    assert bool(got["NANCI"]) is False
    # It is a real boolean column (serializes as True/False deterministically).
    assert frozen["sign_interpretable"].dtype == bool


def test_direction_partition():
    """effect_sign +1 -> protective, -1 -> sensitizing, 0/NaN -> undetermined."""
    consensus = _consensus(
        [
            ("Astrocyte", "PROT", 0.01, 0.1),
            ("Astrocyte", "SENS", 0.01, 0.1),
            ("Astrocyte", "ZERO", 0.01, 0.1),
            ("Astrocyte", "NANS", 0.01, 0.1),
        ]
    )
    interaction = _interaction(
        [
            ("Astrocyte", "PROT", 1.0, 0.3, 0.1, 0.1, 0.5),
            ("Astrocyte", "SENS", -1.0, -0.3, 0.1, -0.5, -0.1),
            ("Astrocyte", "ZERO", 0.0, 0.0, 0.1, -0.2, 0.2),
            ("Astrocyte", "NANS", np.nan, np.nan, np.nan, np.nan, np.nan),
        ]
    )
    frozen, stats = freeze_substrate(consensus, interaction)
    got = dict(zip(frozen["gene"], frozen["direction"]))

    assert got["PROT"] == "protective"
    assert got["SENS"] == "sensitizing"
    assert got["ZERO"] == "undetermined"
    assert got["NANS"] == "undetermined"

    assert stats["n_protective"] == 1
    assert stats["n_sensitizing"] == 1
    assert stats["n_undetermined"] == 2


def test_missing_from_interaction_kept_nan():
    """A substrate pair absent from the interaction table is kept with NaN fields, counted."""
    consensus = _consensus(
        [
            ("Astrocyte", "PRESENT", 0.02, 0.1),
            ("Oligodendrocyte", "GHOST", 0.01, 0.2),  # not in interaction
        ]
    )
    interaction = _interaction(
        [
            ("Astrocyte", "PRESENT", 1.0, 0.4, 0.1, 0.2, 0.6),
        ]
    )
    frozen, stats = freeze_substrate(consensus, interaction)

    assert stats["n_frozen"] == 2
    assert stats["n_missing_from_interaction"] == 1

    ghost = frozen[frozen["gene"] == "GHOST"].iloc[0]
    assert np.isnan(ghost["beta_interaction"])
    assert np.isnan(ghost["se_interaction"])
    assert np.isnan(ghost["effect_sign"])
    assert np.isnan(ghost["beta_interaction_ci_lo_95"])
    assert np.isnan(ghost["beta_interaction_ci_hi_95"])
    assert bool(ghost["sign_interpretable"]) is False
    assert ghost["direction"] == "undetermined"


def test_deterministic_hash():
    """Frozen table + sha256 are sort-stable across input orderings; flipping a sign changes the hash."""
    rows_consensus = [
        ("Microglia", "GENEC", 0.09, 0.4),
        ("Astrocyte", "GENEA", 0.05, 0.2),
        ("Astrocyte", "GENEB", 0.03, 0.3),
    ]
    rows_interaction = [
        ("Astrocyte", "GENEA", 1.0, 0.11, 0.05, 0.01, 0.21),
        ("Astrocyte", "GENEB", -1.0, -0.22, 0.06, -0.32, -0.12),
        ("Microglia", "GENEC", 1.0, 0.33, 0.07, 0.13, 0.53),
    ]

    # Two DataFrames with DIFFERENT row orderings but identical content.
    consensus_a = _consensus(rows_consensus)
    consensus_b = _consensus(list(reversed(rows_consensus)))
    interaction_a = _interaction(rows_interaction)
    interaction_b = _interaction(list(reversed(rows_interaction)))

    frozen_a, _ = freeze_substrate(consensus_a, interaction_a)
    frozen_b, _ = freeze_substrate(consensus_b, interaction_b)

    # Deterministic sort -> identical table + identical hash regardless of input order.
    pd.testing.assert_frame_equal(frozen_a, frozen_b)
    assert frozen_a["gene"].tolist() == sorted(frozen_a["gene"].tolist())
    assert hash_frozen_table(frozen_a) == hash_frozen_table(frozen_b)

    # Re-running on the SAME objects is stable (also proves inputs are not mutated).
    frozen_a2, _ = freeze_substrate(consensus_a, interaction_a)
    assert hash_frozen_table(frozen_a2) == hash_frozen_table(frozen_a)

    # Flipping ONE effect_sign changes the hash -> the sign is inside the pre-registration hash.
    interaction_flipped = _interaction(rows_interaction)
    mask = (interaction_flipped["cell_type"] == "Astrocyte") & (
        interaction_flipped["gene"] == "GENEA"
    )
    interaction_flipped.loc[mask, "effect_sign"] = -1.0
    frozen_flipped, _ = freeze_substrate(consensus_a, interaction_flipped)
    assert hash_frozen_table(frozen_flipped) != hash_frozen_table(frozen_a)
