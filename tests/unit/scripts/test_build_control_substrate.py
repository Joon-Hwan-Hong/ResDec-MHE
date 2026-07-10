"""Unit tests for ``build_control_substrate.py`` (Task 5.2 remainder).

Synthetic and real-data-free: no real interaction or frozen CSV is touched. The
tests exercise the pure ``build_control_substrates`` core -- the control-CT set
(``CELL_TYPE_ORDER`` minus the frozen substrate's cell types), the housekeeping
gene-panel intersection, the shared ``sign_interpretable`` CI gate, the seeded
control-CT down-sample, and the output schema. The control-CT universe is
injected (``cell_type_order``) for hermetic cases and left at the real default in
one case so the default wiring is covered too.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "build_control_substrate.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("build_control_substrate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_control_substrate"] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()
build_control_substrates = _MOD.build_control_substrates
control_cell_types = _MOD.control_cell_types
partition_housekeeping = _MOD.partition_housekeeping
_OUTPUT_COLUMNS = _MOD._OUTPUT_COLUMNS

_INTERACTION_COLS = [
    "cell_type",
    "gene",
    "effect_sign",
    "beta_interaction",
    "se_interaction",
    "beta_interaction_ci_lo_95",
    "beta_interaction_ci_hi_95",
]


def _interaction(rows):
    """rows: (cell_type, gene, effect_sign, beta, se, ci_lo, ci_hi).

    Adds the extra columns the real interaction table carries (effect_size,
    t_stat, p, q_storey, n_used, ...) so the builder must ignore them.
    """
    df = pd.DataFrame(rows, columns=_INTERACTION_COLS)
    df["effect_size"] = df["beta_interaction"]
    df["t_stat"] = 1.0
    df["p"] = 0.5
    df["q_storey"] = 0.5
    df["n_used"] = 100
    return df


def _interp(ct, gene, sign):
    """A CI-excludes-0 (sign-interpretable) interaction row with the given sign."""
    if sign > 0:
        return (ct, gene, 1.0, 0.4, 0.1, 0.2, 0.6)  # CI (0.2, 0.6) -> +
    return (ct, gene, -1.0, -0.4, 0.1, -0.6, -0.2)  # CI (-0.6, -0.2) -> -


def _frozen(pairs):
    """pairs: list of (cell_type, gene). Only the cell_type set + row count are used."""
    df = pd.DataFrame(pairs, columns=["cell_type", "gene"])
    df["effect_sign"] = 1.0
    df["sign_interpretable"] = True
    return df


def _sha(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def test_control_ct_excludes_substrate_cts():
    """control_ct contains only non-substrate CTs and no substrate (CT, gene) pair.

    Uses the REAL default ``CELL_TYPE_ORDER`` universe so the default wiring is
    covered. Frozen occupies {Astrocyte, Microglia}; the control-CT table must be
    drawn only from the other cell types present in the interaction table.
    """
    substrate_cts = ["Astrocyte", "Microglia"]
    control_cts = ["Oligodendrocyte", "Vascular", "Ependymal"]
    rows = []
    # Substrate CTs also carry interpretable interaction rows; they must NOT leak.
    for ct in substrate_cts:
        for g in ("GENE1", "GENE2"):
            rows.append(_interp(ct, g, +1))
    for ct in control_cts:
        for g in ("GENE1", "GENE2", "GENE3"):
            rows.append(_interp(ct, g, +1))
    interaction = _interaction(rows)
    frozen = _frozen([(ct, g) for ct in substrate_cts for g in ("GENE1", "GENE2")])

    out = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=["GENE1"],
        n_control_ct_target=999,  # keep all eligible control rows (no down-sample)
    )
    ct_df = out["control_ct"]

    assert len(ct_df) > 0
    assert set(ct_df["cell_type"]) <= set(control_cts)
    assert set(ct_df["cell_type"]).isdisjoint(substrate_cts)
    ct_pairs = set(zip(ct_df["cell_type"], ct_df["gene"]))
    frozen_pairs = set(zip(frozen["cell_type"], frozen["gene"]))
    assert ct_pairs.isdisjoint(frozen_pairs)
    # Default universe wiring: control CTs = CELL_TYPE_ORDER minus the frozen CTs.
    assert control_cell_types(frozen) == [
        ct for ct in _MOD.CELL_TYPE_ORDER if ct not in set(substrate_cts)
    ]


def test_housekeeping_uses_only_hk_genes():
    """HK table genes are in-panel HK genes across CTs, and DISJOINT from frozen pairs.

    The housekeeping control spans ALL cell types, so a (CT, HK_gene) pair that
    is also a frozen substrate pair must be dropped (else it would leak true
    substrate signal into the negative control). Here ``(S1, HK1)`` is a frozen
    pair and is excluded, while ``(S1, HK2)`` on the same (substrate) CT is a
    non-frozen HK pair and is KEPT, so the guard drops only the coinciding pair.
    """
    universe = ["S1", "C1", "C2"]
    hk_genes = ["HK1", "HK2", "ABSENT_HK"]  # ABSENT_HK is not in the panel
    rows = [
        _interp("S1", "HK1", +1),  # frozen (S1, HK1) -> must be DROPPED by the guard
        _interp("S1", "HK2", +1),  # non-frozen HK pair on the same CT -> KEPT
        _interp("C1", "HK1", -1),
        _interp("C1", "HK2", +1),
        _interp("C2", "HK2", -1),
        _interp("C1", "OTHER", +1),  # non-HK gene -> must be excluded
        _interp("C2", "OTHER2", +1),
    ]
    interaction = _interaction(rows)
    frozen = _frozen([("S1", "HK1")])

    out = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=hk_genes,
        cell_type_order=universe,
    )
    hk_df = out["housekeeping"]

    assert len(hk_df) > 0
    assert set(hk_df["gene"]) <= {"HK1", "HK2"}  # in-panel HK genes only
    assert "OTHER" not in set(hk_df["gene"])
    assert "ABSENT_HK" not in set(hk_df["gene"])
    # Spans multiple cell types (HK genes are expressed everywhere).
    assert set(hk_df["cell_type"]) == {"S1", "C1", "C2"}
    # The housekeeping control is DISJOINT from the frozen substrate pairs.
    hk_pairs = set(zip(hk_df["cell_type"], hk_df["gene"]))
    frozen_pairs = set(zip(frozen["cell_type"], frozen["gene"]))
    assert hk_pairs.isdisjoint(frozen_pairs)
    # The guard drops ONLY the coinciding pair: (S1, HK1) gone, (S1, HK2) kept.
    assert ("S1", "HK1") not in hk_pairs
    assert ("S1", "HK2") in hk_pairs
    assert out["n_housekeeping_excluded_as_substrate"] == 1

    present, missing = partition_housekeeping(interaction, hk_genes)
    assert present == ["HK1", "HK2"]
    assert missing == ["ABSENT_HK"]


def test_sign_interpretable_gate():
    """Only CI-excludes-0 pairs survive; a CI-spans-0 pair is dropped from both sets."""
    universe = ["S1", "C1"]
    rows = [
        _interp("C1", "KEEP", +1),  # CI (0.2, 0.6) -> interpretable, kept
        ("C1", "DROP", 1.0, 0.2, 0.5, -0.3, 0.7),  # CI spans 0 -> dropped
        _interp("C1", "HK_KEEP", +1),
        ("C1", "HK_DROP", 1.0, 0.1, 0.4, -0.2, 0.5),  # CI spans 0 -> dropped
        ("C1", "NANCI", 1.0, 0.3, 0.2, np.nan, np.nan),  # NaN CI -> dropped
    ]
    interaction = _interaction(rows)
    frozen = _frozen([("S1", "X")])

    out = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=["HK_KEEP", "HK_DROP"],
        cell_type_order=universe,
        n_control_ct_target=999,
    )
    ct_genes = set(out["control_ct"]["gene"])
    hk_genes = set(out["housekeeping"]["gene"])

    assert "KEEP" in ct_genes
    assert "DROP" not in ct_genes
    assert "NANCI" not in ct_genes
    assert "HK_KEEP" in hk_genes
    assert "HK_DROP" not in hk_genes
    # Every surviving row is flagged interpretable in the output schema.
    assert bool(out["control_ct"]["sign_interpretable"].all())
    assert bool(out["housekeeping"]["sign_interpretable"].all())


def test_schema_and_determinism():
    """Both tables carry the required columns; same seed -> identical control_ct table."""
    universe = ["S1", "C1", "C2"]
    # 10 eligible control rows, target 4 -> the seeded down-sample actually fires.
    rows = [_interp("C1", f"G{i}", +1 if i % 2 else -1) for i in range(5)]
    rows += [_interp("C2", f"H{i}", +1 if i % 2 else -1) for i in range(5)]
    interaction = _interaction(rows)
    frozen = _frozen([("S1", "Z")])

    kwargs = dict(
        housekeeping_genes=["G0"],
        cell_type_order=universe,
        n_control_ct_target=4,
        seed=42,
    )
    out_a = build_control_substrates(interaction, frozen, **kwargs)
    out_b = build_control_substrates(interaction, frozen.copy(), **kwargs)

    assert list(out_a["control_ct"].columns) == _OUTPUT_COLUMNS
    assert list(out_a["housekeeping"].columns) == _OUTPUT_COLUMNS
    assert len(out_a["control_ct"]) == 4  # down-sampled to target
    # Same seed -> byte-identical sampled table (sha256 stable).
    pd.testing.assert_frame_equal(out_a["control_ct"], out_b["control_ct"])
    assert _sha(out_a["control_ct"]) == _sha(out_b["control_ct"])
    # Output is sorted by (cell_type, gene) for a reproducible on-disk hash.
    sorted_pairs = sorted(
        zip(out_a["control_ct"]["cell_type"], out_a["control_ct"]["gene"])
    )
    assert list(zip(out_a["control_ct"]["cell_type"], out_a["control_ct"]["gene"])) == sorted_pairs


def test_size_target():
    """control_ct sample size == min(target, available) in both regimes."""
    universe = ["S1", "C1"]
    rows = [_interp("C1", f"G{i}", +1) for i in range(6)]  # 6 eligible control rows
    interaction = _interaction(rows)
    frozen = _frozen([("S1", "Z")])

    # target < available -> down-sample to the target.
    capped = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=["G0"],
        cell_type_order=universe,
        n_control_ct_target=2,
    )
    assert len(capped["control_ct"]) == 2

    # target > available -> keep all available (no up-sampling).
    uncapped = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=["G0"],
        cell_type_order=universe,
        n_control_ct_target=999,
    )
    assert len(uncapped["control_ct"]) == 6


def test_no_control_cts_available():
    """Edge case: frozen covers every cell type -> empty control_ct, correct schema."""
    universe = ["S1", "S2"]
    rows = [_interp("S1", "G1", +1), _interp("S2", "G2", -1)]
    interaction = _interaction(rows)
    frozen = _frozen([("S1", "G1"), ("S2", "G2")])

    out = build_control_substrates(
        interaction,
        frozen,
        housekeeping_genes=["ABSENT"],  # also absent from panel -> empty housekeeping
        cell_type_order=universe,
    )
    assert len(out["control_ct"]) == 0
    assert list(out["control_ct"].columns) == _OUTPUT_COLUMNS
    assert len(out["housekeeping"]) == 0
    assert list(out["housekeeping"].columns) == _OUTPUT_COLUMNS
