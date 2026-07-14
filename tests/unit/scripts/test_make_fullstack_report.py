"""Tests for the full-stack transport report + base-vs-full contrast (Tasks 4.4, 5.1).

Pure-aggregation tests: tiny synthetic ``ensemble.npz`` fixtures with PLANTED signal
in ``tmp_path`` (no GPU, no real model). They assert the report has a block per config
that exists on disk (absent -> recorded null, never a crash), the soft ceiling is NaN
when the zero-shot R^2 is non-positive, the sensitivity gaps are computed vs the
primary, and the base-vs-full contrast delta + the data-driven categorical read are
correct on planted "full beats base" (transfers) vs "full below null" (degrades) data.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops.make_fullstack_report import (
    CONFIG_ENSEMBLE_RELPATH,
    build_fullstack_report,
    config_ensemble_path,
    contrast_base_full,
)
from src.analysis.replication.transport_metrics import HOME_R2_BASE, HOME_R2_FULL

# Small permutation/bootstrap budgets keep the CPU-only tests fast; permutation_null
# still enforces its >= 1000 floor, so 1000 is the minimum a test may pass.
_N_PERM = 1000
_N_BOOT = 25


def _write_ensemble(path, y_true, y_pred, donor_ids=None) -> None:
    """Write a synthetic full-stack ``ensemble.npz`` (``compute_outer`` + fold_composites)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(y_true)
    if donor_ids is None:
        donor_ids = [f"D{i:03d}" for i in range(n)]
    y_pred = np.asarray(y_pred, dtype=np.float32)
    np.savez(
        path,
        val_subject_ids=np.array(donor_ids, dtype=object),
        y_true=np.asarray(y_true, dtype=np.float32),
        y_tabpfn=y_pred,
        sigma_tabpfn=np.ones(n, dtype=np.float32),
        fold_composites=np.tile(y_pred, (5, 1)),
    )


# --------------------------------------------------------------------------- #
# config -> path convention (pinned to the fullstack driver)
# --------------------------------------------------------------------------- #
def test_config_relpaths_match_fullstack_driver():
    """The local config->relpath table equals the driver's SENSITIVITY_CONFIGS layout."""
    from scripts.resdec_mhe.resilience_ops.run_fullstack_transport import (
        SENSITIVITY_CONFIGS,
    )

    assert set(CONFIG_ENSEMBLE_RELPATH) == set(SENSITIVITY_CONFIGS)
    for name, (bracket, pmode, mmode) in SENSITIVITY_CONFIGS.items():
        out_bracket = f"{bracket}_multiregion" if name == "multiregion" else bracket
        expected = f"{out_bracket}/{pmode}_{mmode}/ensemble.npz"
        assert CONFIG_ENSEMBLE_RELPATH[name] == expected


def test_config_ensemble_path_builds_expected_paths(tmp_path):
    full_dir = tmp_path / "full"
    assert config_ensemble_path(full_dir, "primary") == (
        full_dir / "raw" / "composite_faithful" / "ensemble.npz"
    )
    assert config_ensemble_path(full_dir, "multiregion") == (
        full_dir / "raw_multiregion" / "composite_faithful" / "ensemble.npz"
    )
    with pytest.raises(KeyError):
        config_ensemble_path(full_dir, "nonsense")


# --------------------------------------------------------------------------- #
# build_fullstack_report
# --------------------------------------------------------------------------- #
def test_build_fullstack_report_blocks_sensitivities_references(tmp_path):
    full_dir = tmp_path / "full"
    rng = np.random.default_rng(0)
    n = 40
    y = rng.standard_normal(n)
    primary_pred = y + 0.2 * rng.standard_normal(n)     # strong, zero-shot R2 > 0
    pathology_pred = y + 1.2 * rng.standard_normal(n)   # weaker -> Spearman below primary
    bracket_pred = y * 6.0 + 25.0 + 0.1 * rng.standard_normal(n)  # right rank, wrong scale

    _write_ensemble(full_dir / CONFIG_ENSEMBLE_RELPATH["primary"], y, primary_pred)
    _write_ensemble(full_dir / CONFIG_ENSEMBLE_RELPATH["pathology"], y, pathology_pred)
    _write_ensemble(full_dir / CONFIG_ENSEMBLE_RELPATH["bracket"], y, bracket_pred)
    # metadata + multiregion intentionally absent on disk.

    report = build_fullstack_report(full_dir, n_perm=_N_PERM, n_boot=_N_BOOT)

    # (a) a block per config, in the design order; absent -> recorded null (no crash).
    assert list(report["configs"]) == [
        "primary", "pathology", "metadata", "bracket", "multiregion",
    ]
    assert report["configs"]["metadata"] is None
    assert report["configs"]["multiregion"] is None
    for name in ("primary", "pathology", "bracket"):
        blk = report["configs"][name]
        assert blk is not None
        assert {"metrics", "ceiling", "permutation_null"}.issubset(blk)
        assert "spearman" in blk["metrics"]
        assert "spearman_p" in blk["permutation_null"]
        assert "cv_recal_r2_p" in blk["permutation_null"]
        assert "zero_shot_r2_p" in blk["permutation_null"]

    # each block self-documents its (bracket, pathology, metadata) axes correctly.
    assert (
        report["configs"]["primary"]["bracket"],
        report["configs"]["primary"]["pathology_mode"],
        report["configs"]["primary"]["metadata_mode"],
        report["configs"]["primary"]["multiregion"],
    ) == ("raw", "composite", "faithful", False)
    assert report["configs"]["pathology"]["pathology_mode"] == "zeros"
    assert report["configs"]["bracket"]["bracket"] == "scale-align"

    # (b) primary metric is Spearman; home_r2 is the FULL-stack home CV R2.
    assert report["primary_metric"] == "spearman"
    assert report["home_r2"] == HOME_R2_FULL

    # (c) soft ceiling is NaN when zero-shot R2 <= 0, finite (== r2/home_full) otherwise.
    prim = report["configs"]["primary"]
    assert prim["metrics"]["zero_shot_r2"] > 0
    assert not math.isnan(prim["ceiling"]["fraction"])
    assert prim["ceiling"]["fraction"] == pytest.approx(
        prim["metrics"]["zero_shot_r2"] / HOME_R2_FULL
    )
    brk = report["configs"]["bracket"]
    assert brk["metrics"]["zero_shot_r2"] <= 0
    assert math.isnan(brk["ceiling"]["fraction"])

    # (d) sensitivities: gap = perturbation - primary (internal-consistent + planted sign),
    #     and a missing config records a null gap (never crashes).
    sens = report["sensitivities"]
    assert set(sens) == {"pathology", "metadata", "bracket", "multiregion"}
    prim_s = prim["metrics"]["spearman"]
    prim_cv = prim["metrics"]["cv_recal_r2"]
    path_m = report["configs"]["pathology"]["metrics"]
    assert sens["pathology"]["spearman_gap"] == pytest.approx(path_m["spearman"] - prim_s)
    assert sens["pathology"]["cv_recal_r2_gap"] == pytest.approx(
        path_m["cv_recal_r2"] - prim_cv
    )
    assert sens["pathology"]["spearman_gap"] < 0  # pathology arm is weaker by construction
    brk_m = brk["metrics"]
    assert sens["bracket"]["spearman_gap"] == pytest.approx(brk_m["spearman"] - prim_s)
    # metadata + multiregion ensembles are absent -> null gaps, not a crash.
    assert sens["metadata"]["spearman_gap"] is None
    assert sens["metadata"]["cv_recal_r2_gap"] is None
    assert sens["multiregion"]["spearman_gap"] is None

    # (e) arm-shared references apply; base-only references recorded (not silently omitted).
    refs = report["references"]
    assert refs["ceiling_fraction"]["applies"] is True
    assert refs["permutation_null"]["applies"] is True
    assert refs["negative_control"]["applies"] is False
    assert refs["within_seaad_ceiling"]["applies"] is False
    assert "base-only" in refs["negative_control"]["note"]
    assert "base-only" in refs["within_seaad_ceiling"]["note"]

    # (f) straight reporting: no pass/fail verdict field anywhere at the top level.
    assert "pass" not in report
    assert "verdict" not in report

    # (g) report.json written and round-trips.
    out = full_dir / "report.json"
    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["configs"]["metadata"] is None
    assert loaded["configs"]["primary"]["metrics"]["spearman"] == pytest.approx(prim_s)


def test_build_fullstack_report_all_missing_is_all_null(tmp_path):
    """No ensembles on disk -> every config null, every sensitivity null, no crash."""
    full_dir = tmp_path / "full"
    report = build_fullstack_report(full_dir, n_perm=_N_PERM, n_boot=_N_BOOT)
    assert all(v is None for v in report["configs"].values())
    assert all(s["spearman_gap"] is None for s in report["sensitivities"].values())
    assert (full_dir / "report.json").exists()


# --------------------------------------------------------------------------- #
# contrast_base_full
# --------------------------------------------------------------------------- #
def test_contrast_transfers_when_full_beats_base(tmp_path):
    full_dir = tmp_path / "full"
    base_dir = tmp_path / "base"
    rng = np.random.default_rng(1)
    n = 45
    y = rng.standard_normal(n)
    base_pred = y + 0.9 * rng.standard_normal(n)    # moderate signal (above null)
    full_pred = y + 0.15 * rng.standard_normal(n)   # stronger signal, full > base

    base_npz = base_dir / "raw" / "ensemble.npz"
    full_npz = full_dir / CONFIG_ENSEMBLE_RELPATH["primary"]
    _write_ensemble(base_npz, y, base_pred)
    _write_ensemble(full_npz, y, full_pred)

    out = full_dir / "contrast.json"
    res = contrast_base_full(
        base_npz, full_npz, n_perm=_N_PERM, n_boot=_N_BOOT, out_path=out
    )

    # per-metric base/full/delta on all four metrics; delta = full - base.
    assert set(res["metrics"]) == {
        "spearman", "cv_recal_r2", "zero_shot_r2", "ceiling_fraction",
    }
    for m in res["metrics"].values():
        assert m["delta"] == pytest.approx(m["full"] - m["base"])
    sp = res["metrics"]["spearman"]
    assert sp["delta"] > 0  # full stronger by construction

    # both above their permutation null -> "both_transport".
    cat = res["categorical_read"]
    assert cat["category"] == "both_transport"
    assert cat["base_transports"] is True
    assert cat["full_transports"] is True

    # home-edge context: +0.036 R2 home advantage; positive transport delta matches it.
    he = res["home_edge"]
    assert he["home_r2_full_minus_base"] == pytest.approx(HOME_R2_FULL - HOME_R2_BASE)
    assert he["directional_match_spearman"] is True

    assert out.exists()
    assert json.loads(out.read_text())["categorical_read"]["category"] == "both_transport"


def test_contrast_degrades_when_full_below_null(tmp_path):
    full_dir = tmp_path / "full"
    base_dir = tmp_path / "base"
    rng = np.random.default_rng(2)
    n = 45
    y = rng.standard_normal(n)
    base_pred = y + 0.15 * rng.standard_normal(n)   # strong signal (above null)
    full_pred = rng.standard_normal(n)              # independent noise (below null), full < base

    base_npz = base_dir / "raw" / "ensemble.npz"
    full_npz = full_dir / CONFIG_ENSEMBLE_RELPATH["primary"]
    _write_ensemble(base_npz, y, base_pred)
    _write_ensemble(full_npz, y, full_pred)

    res = contrast_base_full(
        base_npz, full_npz, n_perm=_N_PERM, n_boot=_N_BOOT,
        out_path=full_dir / "contrast.json",
    )

    sp = res["metrics"]["spearman"]
    assert sp["delta"] == pytest.approx(sp["full"] - sp["base"])
    assert sp["delta"] < 0  # full weaker

    cat = res["categorical_read"]
    assert cat["category"] == "base_transports_full_degrades"
    assert cat["base_transports"] is True
    assert cat["full_transports"] is False

    # negative transport delta does NOT match the positive +0.036 home edge.
    assert res["home_edge"]["directional_match_spearman"] is False


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_main_writes_report_and_contrast(tmp_path):
    from scripts.resdec_mhe.resilience_ops.make_fullstack_report import main

    full_dir = tmp_path / "full"
    base_dir = tmp_path / "base"
    rng = np.random.default_rng(3)
    n = 40
    y = rng.standard_normal(n)
    _write_ensemble(base_dir / "raw" / "ensemble.npz", y, y + 0.5 * rng.standard_normal(n))
    _write_ensemble(
        full_dir / CONFIG_ENSEMBLE_RELPATH["primary"], y, y + 0.2 * rng.standard_normal(n)
    )

    result = main(
        [
            "--full-dir", str(full_dir),
            "--base-dir", str(base_dir),
            "--n-perm", str(_N_PERM),
            "--n-boot", str(_N_BOOT),
        ]
    )

    assert (full_dir / "report.json").exists()
    assert (full_dir / "contrast.json").exists()
    assert result["report"]["configs"]["primary"] is not None
    assert result["report"]["configs"]["pathology"] is None  # only primary planted
    assert result["contrast"] is not None
    assert "category" in result["contrast"]["categorical_read"]
