"""Tests for the SEA-AD per-donor fold collapse in the two gradient-trio scripts.

ROSMAP's 5 CV folds PARTITION the ROSMAP cohort, so concatenating the per-fold
attribution outputs yields exactly one out-of-fold row per subject. On an
external cohort the folds carry no holdout meaning: every ROSMAP-trained fold
model attributes the FULL SEA-AD roster, so the same concatenation yields one
row per (fold, donor) and every downstream per-cell-type statistic counts a
donor once per fold.

These tests pin the fix on both scripts:

  * ``--cohort seaad`` collapses to ONE row per donor, equal to the per-donor
    mean over folds, with rows ordered by SORTED donor id.
  * ``predictions_residual`` (one scalar per donor per fold) survives the
    collapse as a 1-D array of the right length.
  * the collapsed outputs carry the ``fold = -1`` sentinel and the
    ``n_folds_ensembled`` count, in the npz and in the summary JSON.
  * the fold count actually intended by the run is enforced, so a truncated run
    cannot pass as whole (including the gradient-shap script's ``--smoke``
    single-fold mode, whose intended count is 1, not 5).
  * ``--cohort rosmap`` still CONCATENATES: one row per subject, original fold
    ordering, and none of the collapse-only keys.

They are GPU-free and run no real attribution: ``attribute_one_fold`` is
monkeypatched to a fixture that returns per-fold arrays differing by fold, so
any failure to average is visible in the written values.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as ig_mod,
)
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as gs_mod,
)

# Deliberately UNSORTED so a collapse that preserves arrival order rather than
# sorting by donor id is caught.
_SEAAD_ROSTER = ["dB", "dA", "dC"]
_N_CT, _N_GENES = 2, 3
_GENE_NAMES = [f"g{i}" for i in range(_N_GENES)]


def _rosmap_donors(fold: int) -> list[str]:
    """A ROSMAP-style partition: fold ``f`` holds its own two donors, no overlap."""
    return [f"d{fold}a", f"d{fold}b"]


# Both rosters share one offset table so a donor is distinguishable in the
# written values on either cohort path.
_DONOR_BASE = {
    donor: float(i + 1)
    for i, donor in enumerate(
        _SEAAD_ROSTER + [d for fold in range(5) for d in _rosmap_donors(fold)]
    )
}


def _donor_base(donor: str) -> float:
    """A per-donor offset, so donors are distinguishable in the written values."""
    return _DONOR_BASE[donor]


def _cell_gene_ramp() -> np.ndarray:
    """A fixed [C, G] ramp, so the (cell type, gene) axes are not constant."""
    return 0.1 * np.arange(_N_CT * _N_GENES, dtype=np.float32).reshape(_N_CT, _N_GENES)


def _fold_arrays(donors: list[str], fold: int, keys: tuple[str, ...]) -> dict:
    """One fold's attribution dict, in the schema ``attribute_one_fold`` returns.

    Every value depends on ``fold``, so an implementation that keeps a single
    fold instead of averaging lands on the wrong numbers rather than merely the
    wrong row count.
    """
    n = len(donors)
    out: dict[str, np.ndarray] = {
        "subject_ids": np.array(donors, dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        "predictions_residual": np.array(
            [_donor_base(d) + fold for d in donors], dtype=np.float32
        ),
    }
    for key_index, key in enumerate(keys):
        arr = np.empty((n, _N_CT, _N_GENES), dtype=np.float32)
        for i, donor in enumerate(donors):
            arr[i] = _donor_base(donor) + fold + 10.0 * key_index + _cell_gene_ramp()
        out[key] = arr
    return out


def _expected_attribution(donor: str, key_index: int, n_folds: int) -> np.ndarray:
    """Per-donor mean over folds ``0 .. n_folds-1`` of ``_fold_arrays``."""
    mean_fold = float(np.mean(np.arange(n_folds)))
    return (
        _donor_base(donor) + mean_fold + 10.0 * key_index + _cell_gene_ramp()
    ).astype(np.float32)


def _expected_prediction(donor: str, n_folds: int) -> float:
    return _donor_base(donor) + float(np.mean(np.arange(n_folds)))


# --------------------------------------------------------------------------- #
# The shared collapse helper, driven directly
# --------------------------------------------------------------------------- #
def test_collapse_helper_averages_over_folds():
    """2 folds x 3 donors collapse to one sorted row per donor, equal to the mean."""
    per_fold = {f: _fold_arrays(_SEAAD_ROSTER, f, ("attributions",)) for f in range(2)}

    out = ig_mod.ensemble_folds_by_donor(
        per_fold, ("attributions", "predictions_residual"), expected_n_folds=2
    )

    assert list(out["subject_ids"]) == sorted(_SEAAD_ROSTER)
    assert out["attributions"].shape == (len(_SEAAD_ROSTER), _N_CT, _N_GENES)
    for i, donor in enumerate(sorted(_SEAAD_ROSTER)):
        np.testing.assert_allclose(
            out["attributions"][i], _expected_attribution(donor, 0, 2), rtol=1e-6
        )
    # predictions_residual is one scalar per donor per fold; it must come back
    # 1-D rather than as a [N, 1] column.
    assert out["predictions_residual"].ndim == 1
    assert out["predictions_residual"].shape == (len(_SEAAD_ROSTER),)
    np.testing.assert_allclose(
        out["predictions_residual"],
        [_expected_prediction(d, 2) for d in sorted(_SEAAD_ROSTER)],
        rtol=1e-6,
    )
    np.testing.assert_array_equal(out["fold"], np.full(len(_SEAAD_ROSTER), -1))
    assert out["fold"].dtype == np.int32
    assert int(out["n_folds_ensembled"]) == 2


def test_collapse_helper_rejects_wrong_fold_count():
    """A truncated run must not pass as whole: 2 folds where 5 were intended raises."""
    per_fold = {f: _fold_arrays(_SEAAD_ROSTER, f, ("attributions",)) for f in range(2)}
    with pytest.raises(ValueError, match="fold"):
        ig_mod.ensemble_folds_by_donor(
            per_fold, ("attributions", "predictions_residual"), expected_n_folds=5
        )


# --------------------------------------------------------------------------- #
# captum_composite_attribution.main
# --------------------------------------------------------------------------- #
def _ig_args(out_dir, **overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "out_dir": str(out_dir),
        "n_steps": 2,
        "internal_batch_size": 1,
        "top_k": 5,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "seaad",
        "region": "MTG",
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _install_ig_fakes(monkeypatch, fold_dict_for) -> None:
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(
        ig_mod, "attribute_one_fold", lambda args, fold, device: fold_dict_for(fold)
    )
    monkeypatch.setattr(
        ig_mod, "_load_gene_names", lambda precomputed_dir, n_genes: (_GENE_NAMES, True)
    )


def test_ig_seaad_collapses_to_one_row_per_donor(monkeypatch, tmp_path):
    """cohort=seaad: 5 full-roster folds -> one mean row per donor, sorted."""
    _install_ig_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, ("attributions",)),
    )

    assert ig_mod.main(_ig_args(tmp_path)) == 0

    npz = np.load(tmp_path / "composite_attributions.npz", allow_pickle=True)
    assert npz["attributions"].shape[0] == len(_SEAAD_ROSTER)
    assert list(npz["subject_ids"]) == sorted(_SEAAD_ROSTER)
    for i, donor in enumerate(sorted(_SEAAD_ROSTER)):
        np.testing.assert_allclose(
            npz["attributions"][i], _expected_attribution(donor, 0, 5), rtol=1e-6
        )
    assert npz["predictions_residual"].shape == (len(_SEAAD_ROSTER),)
    np.testing.assert_allclose(
        npz["predictions_residual"],
        [_expected_prediction(d, 5) for d in sorted(_SEAAD_ROSTER)],
        rtol=1e-6,
    )
    np.testing.assert_array_equal(npz["fold"], np.full(len(_SEAAD_ROSTER), -1))
    assert int(npz["n_folds_ensembled"]) == 5

    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    assert summary["fold_ensembled"] is True
    assert summary["n_folds_ensembled"] == 5
    assert summary["n_subjects"] == len(_SEAAD_ROSTER)


def test_ig_rosmap_still_concatenates(monkeypatch, tmp_path):
    """cohort=rosmap: folds partition, so rows stay one-per-subject in fold order."""
    _install_ig_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, ("attributions",)),
    )

    assert ig_mod.main(_ig_args(tmp_path, cohort="rosmap", region=None)) == 0

    npz = np.load(tmp_path / "composite_attributions.npz", allow_pickle=True)
    expected_ids = [d for fold in range(5) for d in _rosmap_donors(fold)]
    assert list(npz["subject_ids"]) == expected_ids
    assert npz["attributions"].shape == (len(expected_ids), _N_CT, _N_GENES)
    np.testing.assert_array_equal(
        npz["fold"], np.repeat(np.arange(5), 2).astype(np.int32)
    )
    assert "n_folds_ensembled" not in npz.files

    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    assert "fold_ensembled" not in summary
    assert "n_folds_ensembled" not in summary


# --------------------------------------------------------------------------- #
# gradient_shap_smoothgrad_attribution.main
# --------------------------------------------------------------------------- #
_GS_KEYS = ("gradientshap", "smoothgrad")


def _gs_args(out_dir, **overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "out_dir": str(out_dir),
        "n_steps": 2,
        "internal_batch_size": 1,
        "top_k": 5,
        "gs_n_samples": 2,
        "gs_n_baselines": 1,
        "gs_stdevs": 0.1,
        "sg_n_samples": 2,
        "sg_stdevs": 0.1,
        "sg_nt_batch_size": 0,
        "ig_npz_path": "",
        "baseline_seed": 42,
        "smoke": False,
        "smoke_max_min": 10.0,
        "metadata_path": None,
        "precomputed_dir": None,
        "attribution_batch_size": 1,
        "cohort": "seaad",
        "region": "MTG",
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _install_gs_fakes(monkeypatch, fold_dict_for) -> None:
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(
        gs_mod, "attribute_one_fold", lambda args, fold, device: fold_dict_for(fold)
    )
    monkeypatch.setattr(
        gs_mod, "_load_gene_names", lambda precomputed_dir, n_genes: (_GENE_NAMES, True)
    )
    monkeypatch.setattr(gs_mod, "git_sha", lambda root: "deadbeef")


def _assert_gs_collapsed(out_dir, n_folds: int) -> None:
    for key_index, npz_name in enumerate(
        ["gradientshap_attributions.npz", "smoothgrad_attributions.npz"]
    ):
        npz = np.load(out_dir / npz_name, allow_pickle=True)
        assert npz["attributions"].shape[0] == len(_SEAAD_ROSTER)
        assert list(npz["subject_ids"]) == sorted(_SEAAD_ROSTER)
        for i, donor in enumerate(sorted(_SEAAD_ROSTER)):
            np.testing.assert_allclose(
                npz["attributions"][i],
                _expected_attribution(donor, key_index, n_folds),
                rtol=1e-6,
            )
        assert npz["predictions_residual"].shape == (len(_SEAAD_ROSTER),)
        np.testing.assert_allclose(
            npz["predictions_residual"],
            [_expected_prediction(d, n_folds) for d in sorted(_SEAAD_ROSTER)],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(npz["fold"], np.full(len(_SEAAD_ROSTER), -1))
        assert int(npz["n_folds_ensembled"]) == n_folds

    for summary_name in [
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ]:
        summary = json.loads((out_dir / summary_name).read_text())
        assert summary["fold_ensembled"] is True
        assert summary["n_folds_ensembled"] == n_folds


def test_gs_seaad_collapses_to_one_row_per_donor(monkeypatch, tmp_path):
    """cohort=seaad: both GradientSHAP and SmoothGrad collapse to one row per donor."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path)) == 0

    _assert_gs_collapsed(tmp_path, n_folds=5)


def test_gs_seaad_smoke_ensembles_the_folds_it_ran(monkeypatch, tmp_path):
    """--smoke runs ONE fold, so the intended count is 1: a hardcoded 5 would raise."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path, smoke=True)) == 0

    _assert_gs_collapsed(tmp_path, n_folds=1)


def test_gs_rosmap_still_concatenates(monkeypatch, tmp_path):
    """cohort=rosmap: folds partition, so rows stay one-per-subject in fold order."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path, cohort="rosmap", region=None)) == 0

    expected_ids = [d for fold in range(5) for d in _rosmap_donors(fold)]
    for npz_name in [
        "gradientshap_attributions.npz",
        "smoothgrad_attributions.npz",
    ]:
        npz = np.load(tmp_path / npz_name, allow_pickle=True)
        assert list(npz["subject_ids"]) == expected_ids
        assert npz["attributions"].shape == (len(expected_ids), _N_CT, _N_GENES)
        np.testing.assert_array_equal(
            npz["fold"], np.repeat(np.arange(5), 2).astype(np.int32)
        )
        assert "n_folds_ensembled" not in npz.files

    for summary_name in [
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ]:
        summary = json.loads((tmp_path / summary_name).read_text())
        assert "fold_ensembled" not in summary
        assert "n_folds_ensembled" not in summary
