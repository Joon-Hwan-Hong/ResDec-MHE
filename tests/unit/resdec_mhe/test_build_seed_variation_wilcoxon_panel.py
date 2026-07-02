"""Unit + schema tests for build_seed_variation_wilcoxon_panel.py.

The producer rebuilds the EXP-003 seed-variation Wilcoxon/Stouffer baseline
panel from current (v8) on-disk predictions. Tests pin the exact statistics
(Stouffer combination, per-seed paired Wilcoxon, across-seed sign test) to
machine precision against hand-computed references, and assert the output
schema (exactly 22 baselines, the exact ordered key set, the per-baseline
sub-keys, the fixed ``description`` + ``seeds``).

These cover the statistic helpers in isolation plus a full end-to-end build
on the real inputs (smoke + schema), which doubles as the regression that the
22 input sources are all present and parseable.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest, norm, wilcoxon

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    build_seed_variation_wilcoxon_panel as mod,
)

# Expected fixed metadata (copied from the spec; the producer must emit these
# verbatim so the downstream FDR consumer + figure scripts keep working).
_EXPECTED_DESCRIPTION = (
    "Per-seed paired Wilcoxon signed-rank tests (n=5 folds, one-sided greater) "
    "of ResDec-MHE vs each baseline, plus per-baseline Stouffer-combined p "
    "across 5 seeds."
)
_EXPECTED_SEEDS = [42, 67, 21, 2000, 426]
_EXPECTED_BASELINES = [
    "TabPFN-2.6",
    "ElasticNet [A]",
    "ElasticNet [A+C+E]",
    "ElasticNet [C]",
    "PLS [A]",
    "PLS [A+C+E]",
    "PLS [C]",
    "RandomForest [A]",
    "RandomForest [A+C+E]",
    "RandomForest [C]",
    "Ridge [A]",
    "Ridge [A+C+E]",
    "Ridge [C]",
    "XGBoost [A]",
    "XGBoost [A+C+E]",
    "XGBoost [C]",
    "MixMIL",
    "scPhase",
    "CloudPred",
    "CloudPred (per-type)",
    "GPIO",
    "Perceiver-IO",
]


# ----------------------------------------------------------------------
# Stouffer combination — equal-weight, one-sided
# ----------------------------------------------------------------------


def test_stouffer_combine_matches_manual_known_pvalues() -> None:
    """z = sum(Phi^{-1}(1 - p_i)) / sqrt(k); p = sf(z) — exact on known p."""
    p_in = [0.03125, 0.03125, 0.03125, 0.0625, 0.03125]  # synthetic 4/5-in-one-seed pattern
    z, p = mod.stouffer_combine(p_in)
    expected_z = sum(norm.ppf(1.0 - pi) for pi in p_in) / np.sqrt(len(p_in))
    assert z == pytest.approx(expected_z, abs=0.0, rel=1e-15)
    assert p == pytest.approx(float(norm.sf(expected_z)), abs=0.0, rel=1e-15)
    # Pin to the historic artifact value for this exact pattern.
    assert z == pytest.approx(4.018235628098206, rel=1e-12)
    assert p == pytest.approx(2.9317773735486526e-05, rel=1e-12)


def test_stouffer_combine_all_equal_pvalues() -> None:
    """Five identical p=0.03125 reproduce the historic z=4.16519... value."""
    z, p = mod.stouffer_combine([0.03125] * 5)
    assert z == pytest.approx(4.165195079409938, rel=1e-12)
    assert p == pytest.approx(1.5554322373523618e-05, rel=1e-12)


def test_stouffer_combine_is_equal_weight() -> None:
    """Equal weights: permuting the inputs leaves z unchanged."""
    p_in = [0.05, 0.2, 0.01, 0.3, 0.15]
    z1, _ = mod.stouffer_combine(p_in)
    z2, _ = mod.stouffer_combine(list(reversed(p_in)))
    assert z1 == pytest.approx(z2, abs=0.0, rel=1e-15)


# ----------------------------------------------------------------------
# Per-seed paired Wilcoxon (over the 5 folds, one-sided greater)
# ----------------------------------------------------------------------


def test_per_seed_wilcoxon_all_wins() -> None:
    """All 5 folds ours>baseline -> W=15, exact p=0.03125, n_wins=5."""
    ours = np.array([0.50, 0.60, 0.55, 0.40, 0.50])
    base = np.array([0.40, 0.50, 0.45, 0.30, 0.40])
    res = mod.per_seed_wilcoxon(ours, base)
    assert res["n_wins_of_5"] == 5
    assert res["wilcoxon_W"] == pytest.approx(15.0)
    assert res["wilcoxon_p_one_sided_greater"] == pytest.approx(0.03125)
    assert res["mean_diff"] == pytest.approx(float(np.mean(ours - base)))
    # Cross-check directly against scipy with the documented call.
    ref = wilcoxon(ours, base, alternative="greater")
    assert res["wilcoxon_W"] == pytest.approx(float(ref.statistic))
    assert res["wilcoxon_p_one_sided_greater"] == pytest.approx(float(ref.pvalue))


def test_per_seed_wilcoxon_four_wins_loser_smallest_diff() -> None:
    """4 wins with the loser carrying the smallest |diff| -> W=14, p=0.0625."""
    ours = np.array([0.50, 0.60, 0.55, 0.405, 0.50])
    base = np.array([0.40, 0.50, 0.45, 0.410, 0.40])  # fold3 ours-base=-0.005
    res = mod.per_seed_wilcoxon(ours, base)
    assert res["n_wins_of_5"] == 4
    assert res["wilcoxon_W"] == pytest.approx(14.0)
    assert res["wilcoxon_p_one_sided_greater"] == pytest.approx(0.0625)


def test_per_seed_wilcoxon_all_identical_does_not_raise() -> None:
    """All-tie folds: scipy.stats.wilcoxon would raise; the short-circuit
    must return p=1.0 (the one-sided 'greater' p for an all-zero diff)."""
    folds = np.array([0.40, 0.50, 0.45, 0.30, 0.40])
    res = mod.per_seed_wilcoxon(folds, folds.copy())
    assert res["n_wins_of_5"] == 0
    assert res["wilcoxon_W"] == pytest.approx(0.0)
    assert res["wilcoxon_p_one_sided_greater"] == pytest.approx(1.0)
    assert res["mean_diff"] == pytest.approx(0.0)


# ----------------------------------------------------------------------
# Across-seed sign test (one-sided binomial on n_wins of 5)
# ----------------------------------------------------------------------


def test_across_seed_sign_test_matches_binomtest() -> None:
    """One-sided sign p = binomtest(n_wins, 5, 0.5, 'greater').pvalue."""
    for n_wins in range(6):
        got = mod.across_seed_sign_p(n_wins, n=5)
        expected = binomtest(n_wins, 5, 0.5, alternative="greater").pvalue
        assert got == pytest.approx(expected, abs=0.0, rel=1e-15)
    # Pin the headline 5/5 value to the historic artifact.
    assert mod.across_seed_sign_p(5, n=5) == pytest.approx(0.03125, rel=1e-12)


# ----------------------------------------------------------------------
# Full build — schema + key set + fixed metadata on the real v8 inputs
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def built_panel() -> dict:
    """Build the panel from the real on-disk v8 inputs (module-scoped)."""
    return mod.build_panel(root=_WORKTREE_ROOT)


def test_schema_exactly_22_baselines_in_exact_order(built_panel: dict) -> None:
    """Exactly 22 baselines in the exact historic order + key identity."""
    assert list(built_panel["per_baseline"].keys()) == _EXPECTED_BASELINES
    assert len(built_panel["per_baseline"]) == 22


def test_fixed_metadata_verbatim(built_panel: dict) -> None:
    """description + seeds must match the spec verbatim."""
    assert built_panel["description"] == _EXPECTED_DESCRIPTION
    assert built_panel["seeds"] == _EXPECTED_SEEDS


def test_per_baseline_block_schema(built_panel: dict) -> None:
    """Each baseline block has the full required key set + types."""
    seed_strs = [str(s) for s in _EXPECTED_SEEDS]
    for name, blk in built_panel["per_baseline"].items():
        assert set(blk.keys()) == {
            "baseline_per_fold_r2",
            "baseline_mean_r2",
            "per_seed",
            "stouffer_z",
            "stouffer_p_one_sided",
            "across_seed_n_wins_of_5",
            "across_seed_sign_p_one_sided",
        }, name
        assert len(blk["baseline_per_fold_r2"]) == 5, name
        assert blk["baseline_mean_r2"] == pytest.approx(
            float(np.mean(blk["baseline_per_fold_r2"]))
        ), name
        assert list(blk["per_seed"].keys()) == seed_strs, name
        for s in seed_strs:
            cell = blk["per_seed"][s]
            assert set(cell.keys()) == {
                "mean_diff",
                "n_wins_of_5",
                "wilcoxon_W",
                "wilcoxon_p_one_sided_greater",
            }, (name, s)
        # across_seed_n_wins counts seeds with mean_diff > 0.
        n_pos = int(
            sum(blk["per_seed"][s]["mean_diff"] > 0 for s in seed_strs)
        )
        assert blk["across_seed_n_wins_of_5"] == n_pos, name
        assert blk["across_seed_sign_p_one_sided"] == pytest.approx(
            mod.across_seed_sign_p(n_pos, n=5)
        ), name


def test_tabpfn_recomputed_from_npz_not_csv(built_panel: dict) -> None:
    """TabPFN per-fold R^2 must be the npz recompute (v8), not the stale CSV.

    Direct anchor: r2_score(y_true, y_tabpfn) over the 5 outer folds.
    """
    from sklearn.metrics import r2_score

    expected = []
    for f in range(5):
        d = np.load(
            _WORKTREE_ROOT / f"data/canonical/tabpfn_outer_fold{f}.npz",
            allow_pickle=True,
        )
        expected.append(float(r2_score(d["y_true"], d["y_tabpfn"])))
    got = built_panel["per_baseline"]["TabPFN-2.6"]["baseline_per_fold_r2"]
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0.0)


# ----------------------------------------------------------------------
# v8-rebase real-data regression — pins the CURRENT (v8) output values
# ----------------------------------------------------------------------
# These are the v8-rebase reference values, NOT the stale 2026-04-23 historic
# artifact. The v8 re-base legitimately differs from the historic JSON (e.g.
# TabPFN Stouffer z 4.1652 vs historic 4.0182; seed-2000 cell W=15/p=0.03125
# vs historic W=14/p=0.0625) because the tabpfn npz were regenerated to v8.
# The purpose is to catch accidental loader/stat drift, not to lock to history.
# Update these ONLY on an intentional base change.
_V8_TABPFN_STOUFFER_Z = 4.165195079409938
_V8_TABPFN_SEED2000_W = 15.0
_V8_TABPFN_SEED2000_P = 0.03125
_V8_TABPFN_PER_FOLD_R2 = [0.4753, 0.3956, 0.5274, 0.3187, 0.3773]


def test_v8_rebase_reference_values() -> None:
    """Pin the current v8 output to catch accidental loader/stat drift.

    Skips gracefully if the real on-disk inputs are unavailable in the env.
    """
    try:
        panel = mod.build_panel(root=_WORKTREE_ROOT)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"v8 real inputs unavailable: {exc}")

    pb = panel["per_baseline"]
    assert len(pb) == 22
    assert all(b["stouffer_p_one_sided"] < 0.05 for b in pb.values())

    tab = pb["TabPFN-2.6"]
    assert tab["stouffer_z"] == pytest.approx(_V8_TABPFN_STOUFFER_Z, rel=1e-6)
    cell = tab["per_seed"]["2000"]
    assert cell["wilcoxon_W"] == pytest.approx(_V8_TABPFN_SEED2000_W, rel=1e-6)
    assert cell["wilcoxon_p_one_sided_greater"] == pytest.approx(
        _V8_TABPFN_SEED2000_P, rel=1e-6
    )
    np.testing.assert_allclose(
        tab["baseline_per_fold_r2"], _V8_TABPFN_PER_FOLD_R2, rtol=1e-3, atol=0.0
    )
