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
  * the collapsed arrays keep the per-fold float32 even though the mean
    accumulates in float64.
  * the collapsed outputs carry the ``fold = -1`` sentinel, the
    ``n_folds_ensembled`` count and the ``folds_ensembled`` ids.
  * the fold count actually intended by the run is enforced, so a truncated run
    cannot pass as whole (including the gradient-shap script's ``--smoke``
    single-fold mode, whose intended count is 1, not 5).
  * each of the adapter's own guards (duplicate donor, empty ``array_keys``,
    row-count-vs-subject-ids, rank across folds) raises on its own defect.
  * ``--cohort rosmap`` still CONCATENATES: one row per subject, original fold
    ordering, the raw per-fold values, and none of the collapse-only keys.

The ROSMAP fixture's donor ids DESCEND as the fold index ascends, so fold order
and lexicographic order disagree. With ascending ids a ROSMAP path that sorted
rows by donor id would leave both ``subject_ids`` and the ``fold`` column
unchanged, and the row-order assertion, which pins the G1-anchored published
property, could not see it.

They are GPU-free and run no real attribution: ``attribute_one_fold`` is
monkeypatched to a fixture that returns per-fold arrays differing by fold, so
any failure to average is visible in the written values.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as ig_mod,
)
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as gs_mod,
)
from tests.support.driver_args import args_for
from src.analysis.whole_model.fold_ensemble import (
    PER_FOLD_ATTRIBUTIONS_FILENAME,
    PER_FOLD_ESTIMAND,
)
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

# Deliberately UNSORTED so a collapse that preserves arrival order rather than
# sorting by donor id is caught.
_SEAAD_ROSTER = ["dB", "dA", "dC"]
_N_CT, _N_GENES = 2, 3
_GENE_NAMES = [f"g{i}" for i in range(_N_GENES)]

# The universal stamps go on BOTH cohorts so a consumer can identify the arm without
# first knowing the cohort; the three ensemble keys are
# SEA-AD only, because the PRESENCE of fold_ensembled is the content-derived
# cohort discriminator and would die silently if it ever appeared on ROSMAP.
_BASE_SUMMARY_KEYS = {
    "n_subjects", "n_cell_types", "n_genes", "top_global_genes",
    "top_genes_per_cell_type", "top_cell_type_gene_pairs",
    "cell_types_ranked_by_total_attribution", "_no_gene_names",
}
_UNIVERSAL_STAMPS = {
    "cohort", "region", "input_shuffle", "shuffle_seed_rule", "smoke", "estimand",
}
_SEAAD_ONLY_STAMPS = {"fold_ensembled", "n_folds_ensembled", "folds_ensembled"}
# The per-run cost block (checkpoint-and-datamodule load versus attribute). Universal
# for the same reason the stamps above are: it must not become a second cohort
# discriminator competing with fold_ensembled.
_TIMING_KEYS = {"timing"}
# Which folds came off a per-fold spill rather than being run by the invocation
# that wrote the artifact. Universal for the same reason the timing block is, and
# it qualifies that block: the two are read together or the wall time of a
# resumed run is read as the wall time of the whole artifact.
_RESUME_KEYS = {"resumed_folds"}
_ROSMAP_SUMMARY_KEYS = (
    _BASE_SUMMARY_KEYS | _UNIVERSAL_STAMPS | _TIMING_KEYS | _RESUME_KEYS
)
_SEAAD_SUMMARY_KEYS = _ROSMAP_SUMMARY_KEYS | _SEAAD_ONLY_STAMPS
# The IG producer additionally stamps the SEA-AD encoder donor-chunk size it ran.
# GradientSHAP batches one donor per batch and has no such knob, so the two producers
# differ by exactly this one seaad-only key.
_IG_SEAAD_SUMMARY_KEYS = _SEAAD_SUMMARY_KEYS | {"encoder_chunk_size"}
# The GradientSHAP producer additionally stamps WHICH SAMPLING PATH produced the
# numbers. Both arms of each of those knobs stay runnable and they disagree, while the
# npz schema is identical across them, so the summary is the only place the path
# survives. The IG producer has no equivalent knob and legitimately omits these.
_GS_SAMPLING_ARM_STAMPS = {
    "gs_batched_samples", "sg_nt_batch_size", "internal_batch_size",
}
_GS_ROSMAP_SUMMARY_KEYS = _ROSMAP_SUMMARY_KEYS | _GS_SAMPLING_ARM_STAMPS
_GS_SEAAD_SUMMARY_KEYS = _SEAAD_SUMMARY_KEYS | _GS_SAMPLING_ARM_STAMPS


def _rosmap_donors(fold: int) -> list[str]:
    """A ROSMAP-style partition: fold ``f`` holds its own two donors, no overlap.

    Donor ids run OPPOSITE to fold order (fold 0 holds ``d4a``/``d4b``) so that
    fold order and lexicographic order disagree. Row order on the ROSMAP path is
    the G1-anchored published property, and with ascending ids a path that sorted
    rows by donor id would leave both ``subject_ids`` and the ``fold`` column
    unchanged and pass a row-order assertion that cannot see it.
    """
    return [f"d{4 - fold}a", f"d{4 - fold}b"]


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
        "input_shuffle": "none",
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


class _FakeCohort:
    """A ``SeaadCohort`` stand-in exposing only what the roster lookup reads.

    ``main``'s seaad pre-flight resolves the region roster through
    ``SeaadCohort.from_config`` to validate ``--internal-batch-size`` before any
    checkpoint is loaded. That call is NOT covered by the ``attribute_one_fold`` fake
    below, and a real cohort reads ``outputs/replication/seaad/``, which a unit test has
    no claim on. ``seaad_region_roster`` takes the outcome index and nothing else on that
    path touches the cohort, so this is the whole surface.
    """

    @classmethod
    def from_config(cls, config_path, *, region):
        return cls()

    def outcome(self, name):
        return pd.Series(np.zeros(len(_SEAAD_ROSTER)), index=list(_SEAAD_ROSTER))


def _install_ig_fakes(monkeypatch, fold_dict_for) -> None:
    monkeypatch.chdir(_WORKTREE_ROOT)
    # Set to what the pre-flight wants, so on a machine with a visible GPU it takes its
    # already-configured branch instead of mutating the environment for later tests.
    monkeypatch.setenv(ig_mod._ALLOC_CONF_ENV, ig_mod._EXPANDABLE_SEGMENTS)
    monkeypatch.setattr(ig_mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(
        ig_mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None, timing=None: fold_dict_for(fold),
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
    np.testing.assert_array_equal(npz["folds_ensembled"], [0, 1, 2, 3, 4])
    # Pin the whole key inventory: an asymmetry where a stamp reaches the
    # summary JSON but not the npz, the primary data artifact, hides otherwise.
    assert set(npz.files) == {
        "subject_ids", "attributions", "predictions_residual", "fold",
        "n_folds_ensembled", "folds_ensembled",
    }
    # The mean accumulates in float64, but the written arrays must keep the
    # per-fold float32 so a collapsed npz matches the ROSMAP one's schema.
    # assert_allclose is dtype-blind, so without these the cast is uncovered.
    assert npz["attributions"].dtype == np.float32
    assert npz["predictions_residual"].dtype == np.float32
    # Donor IDS, not row positions.
    assert all(isinstance(s, str) for s in npz["subject_ids"])

    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    assert set(summary) == _IG_SEAAD_SUMMARY_KEYS
    assert summary["fold_ensembled"] is True
    assert summary["n_folds_ensembled"] == 5
    assert summary["folds_ensembled"] == [0, 1, 2, 3, 4]
    assert summary["smoke"] is False
    assert summary["estimand"] == "signed_mean_then_abs"
    assert summary["cohort"] == "seaad"
    assert summary["region"] == "MTG"
    assert summary["input_shuffle"] == "none"
    assert summary["shuffle_seed_rule"] is None
    assert summary["n_subjects"] == len(_SEAAD_ROSTER)

    absfirst = json.loads(
        (tmp_path / "composite_attribution_summary_absfirst.json").read_text()
    )
    assert set(absfirst) == _IG_SEAAD_SUMMARY_KEYS
    assert absfirst["estimand"] == "abs_first"


def _opposite_sign_fold(fold: int, keys: tuple[str, ...]) -> dict:
    """One donor, two folds whose attributions are exact sign flips.

    Fold 0 is ``+v`` and fold 1 is ``-v``, so ``|mean_f attr|`` cancels to zero
    while ``mean_f |attr|`` keeps ``|v|``. A fixture where the folds agree in
    sign makes the two estimands coincide and proves nothing.
    """
    signed = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32)
    out: dict[str, np.ndarray] = {
        "subject_ids": np.array(["dA"], dtype=object),
        "fold": np.full(1, fold, dtype=np.int32),
        "predictions_residual": np.array([1.0], dtype=np.float32),
    }
    for key in keys:
        out[key] = signed if fold == 0 else -signed
    return out


def test_ig_seaad_emits_both_estimands_and_they_differ(monkeypatch, tmp_path):
    """Opposite-sign folds: primary cancels to 0, sensitivity keeps the magnitude."""
    _install_ig_fakes(
        monkeypatch,
        lambda fold: _opposite_sign_fold(fold, ("attributions",)),
    )
    monkeypatch.setattr(ig_mod, "N_FOLDS", 2)

    assert ig_mod.main(_ig_args(tmp_path)) == 0

    primary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    absfirst = json.loads(
        (tmp_path / "composite_attribution_summary_absfirst.json").read_text()
    )
    assert primary["estimand"] == "signed_mean_then_abs"
    assert absfirst["estimand"] == "abs_first"

    def _per_ct(summary):
        return {
            row["cell_type"]: row["total_abs_attribution"]
            for row in summary["cell_types_ranked_by_total_attribution"]
        }

    primary_ct, absfirst_ct = _per_ct(primary), _per_ct(absfirst)
    assert set(primary_ct) == set(absfirst_ct)
    # The whole point of the arm: the two estimands DISAGREE per cell type.
    assert primary_ct != absfirst_ct
    # |mean(+v, -v)| == 0 for every cell type.
    assert all(v == pytest.approx(0.0) for v in primary_ct.values())
    # mean(|+v|, |-v|) == |v|, summed over genes: 1+2+3 and 4+5+6.
    assert sorted(absfirst_ct.values()) == [pytest.approx(6.0), pytest.approx(15.0)]
    # The npz keeps the PRIMARY (signed) collapse, not the sensitivity array.
    npz = np.load(tmp_path / "composite_attributions.npz", allow_pickle=True)
    np.testing.assert_allclose(npz["attributions"][0], np.zeros((2, 3)), atol=1e-7)


def test_ig_rosmap_still_concatenates(monkeypatch, tmp_path):
    """cohort=rosmap: folds partition, so rows stay one-per-subject in fold order."""
    _install_ig_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, ("attributions",)),
    )

    assert ig_mod.main(_ig_args(tmp_path, cohort="rosmap", region=None)) == 0

    npz = np.load(tmp_path / "composite_attributions.npz", allow_pickle=True)
    expected_ids = [d for fold in range(5) for d in _rosmap_donors(fold)]
    # The fixture ids descend as the fold index ascends, so fold order and
    # lexicographic order genuinely disagree and this assertion can see a path
    # that reordered rows by donor id.
    assert expected_ids != sorted(expected_ids)
    assert list(npz["subject_ids"]) == expected_ids
    assert npz["attributions"].shape == (len(expected_ids), _N_CT, _N_GENES)
    np.testing.assert_array_equal(
        npz["fold"], np.repeat(np.arange(5), 2).astype(np.int32)
    )
    # The collapse-only keys must not appear, and the ROSMAP inventory is
    # exactly what it was before the seaad path existed.
    assert set(npz.files) == {
        "subject_ids", "attributions", "predictions_residual", "fold",
    }
    assert not (tmp_path / "composite_attribution_summary_absfirst.json").exists()
    # Values, not just ids and shapes: a path that mis-sourced these arrays
    # would otherwise be invisible. Rows are raw per-fold values, NOT means.
    np.testing.assert_allclose(
        npz["predictions_residual"],
        [
            _donor_base(donor) + fold
            for fold in range(5)
            for donor in _rosmap_donors(fold)
        ],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        npz["attributions"][0],
        _donor_base(expected_ids[0]) + 0 + _cell_gene_ramp(),
        rtol=1e-6,
    )

    summary = json.loads(
        (tmp_path / "composite_attribution_summary.json").read_text()
    )
    # ROSMAP carries the universal stamps and NONE of the seaad-only trio.
    assert set(summary) == _ROSMAP_SUMMARY_KEYS
    assert not (_SEAAD_ONLY_STAMPS & set(summary))
    assert summary["cohort"] == "rosmap"
    assert summary["region"] is None
    assert summary["input_shuffle"] == "none"
    assert summary["shuffle_seed_rule"] is None
    assert summary["smoke"] is False
    assert summary["estimand"] == "signed_mean_then_abs"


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
        "gs_batched_samples": False,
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
        "input_shuffle": "none",
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # DERIVED from the GradientSHAP/SmoothGrad producer's parser, which the dict already
    # covers dest for dest. Kept so the next flag added to that CLI arrives here at its
    # deployed default rather than being absent.
    return args_for(gs_mod, **base)


def _install_gs_fakes(monkeypatch, fold_dict_for) -> None:
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(
        gs_mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None, timing=None: fold_dict_for(fold),
    )
    monkeypatch.setattr(
        gs_mod, "_load_gene_names", lambda precomputed_dir, n_genes: (_GENE_NAMES, True)
    )
    monkeypatch.setattr(gs_mod, "git_sha", lambda root: "deadbeef")


def _assert_gs_collapsed(out_dir, n_folds: int, folds_ensembled: list[int]) -> None:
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
        np.testing.assert_array_equal(npz["folds_ensembled"], folds_ensembled)
        # Pin the whole key inventory: an asymmetry where a stamp reaches the
        # summary JSON but not the npz, the primary artifact, hides otherwise.
        assert set(npz.files) == {
            "subject_ids", "attributions", "predictions_residual", "fold",
            "n_folds_ensembled", "folds_ensembled",
        }
        # The mean accumulates in float64, but the written arrays must keep the
        # per-fold float32 so a collapsed npz matches the ROSMAP one's schema.
        # assert_allclose is dtype-blind, so without these the cast is uncovered.
        assert npz["attributions"].dtype == np.float32
        assert npz["predictions_residual"].dtype == np.float32
        # Donor IDS, not row positions.
        assert all(isinstance(s, str) for s in npz["subject_ids"])

    for summary_name in [
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ]:
        summary = json.loads((out_dir / summary_name).read_text())
        assert set(summary) == _GS_SEAAD_SUMMARY_KEYS
        assert summary["cohort"] == "seaad"
        assert summary["region"] == "MTG"
        assert summary["input_shuffle"] == "none"
        assert summary["shuffle_seed_rule"] is None
        assert summary["fold_ensembled"] is True
        assert summary["n_folds_ensembled"] == n_folds
        # WHICH folds, not just how many: a smoke artifact is otherwise
        # shape-identical to a full run bar the count.
        assert summary["folds_ensembled"] == folds_ensembled
        assert summary["estimand"] == "signed_mean_then_abs"

    # The sensitivity arm is written beside each primary and self-labels.
    for absfirst_name in [
        "gradientshap_attribution_summary_absfirst.json",
        "smoothgrad_attribution_summary_absfirst.json",
    ]:
        absfirst = json.loads((out_dir / absfirst_name).read_text())
        assert set(absfirst) == _GS_SEAAD_SUMMARY_KEYS
        assert absfirst["estimand"] == "abs_first"
        assert absfirst["fold_ensembled"] is True

    # The rho matrix must say which cohort and region it describes, and whether
    # the rows behind it are per-donor means.
    comparison = json.loads(
        (out_dir / "attribution_methods_comparison.json").read_text()
    )
    assert comparison["cohort"] == "seaad"
    assert comparison["region"] == "MTG"
    assert comparison["fold_ensembled"] is True


def _write_observed_arm_summary(out_dir, *, region: str | None = None) -> None:
    """The sibling summary ``_load_ig_attribution``'s ARM and REGION guards read.

    Written on the OBSERVED arm, and with the region the tests below demand, so neither
    guard can fire and the COHORT guard each test is actually about is the only one left
    that can. A presence-only check has already been found here passing its own tests
    because a different guard fired first.
    """
    (out_dir / "composite_attribution_summary.json").write_text(
        json.dumps({"input_shuffle": "none", "region": region})
    )


def test_seaad_refuses_a_non_ensembled_ig_npz(tmp_path):
    """The default --ig-npz-path is the ROSMAP IG tree, and the caller's shape
    check compares only (C, G), which matches across cohorts. Loading it on a
    seaad run would report a cohort difference as a method-robustness rho."""
    rosmap_ig = tmp_path / "composite_attributions.npz"
    np.savez(rosmap_ig, subject_ids=np.array(["r1"], dtype=object),
             attributions=np.zeros((1, _N_CT, _N_GENES), dtype=np.float32),
             predictions_residual=np.zeros(1, dtype=np.float32),
             fold=np.zeros(1, dtype=np.int32))
    _write_observed_arm_summary(tmp_path)

    with pytest.raises(ValueError, match="not a fold-ensembled SEA-AD IG"):
        gs_mod._load_ig_attribution(
            rosmap_ig, require_fold_ensembled=True, require_input_shuffle="none",
            require_region=None,
        )

    # The same file is fine on the ROSMAP path, which is what it belongs to.
    arr = gs_mod._load_ig_attribution(
        rosmap_ig, require_fold_ensembled=False, require_input_shuffle="none",
        require_region=None,
    )
    assert arr is not None
    assert arr.shape == (1, _N_CT, _N_GENES)


def test_seaad_accepts_an_ensembled_ig_npz(tmp_path):
    """A real SEA-AD IG artifact carries the ensemble stamp and is accepted."""
    seaad_ig = tmp_path / "composite_attributions.npz"
    np.savez(seaad_ig, subject_ids=np.array(["dA"], dtype=object),
             attributions=np.zeros((1, _N_CT, _N_GENES), dtype=np.float32),
             predictions_residual=np.zeros(1, dtype=np.float32),
             fold=np.full(1, -1, dtype=np.int32),
             n_folds_ensembled=np.array(5, dtype=np.int32),
             folds_ensembled=np.arange(5, dtype=np.int32))
    _write_observed_arm_summary(tmp_path, region="MTG")

    arr = gs_mod._load_ig_attribution(
        seaad_ig, require_fold_ensembled=True, require_input_shuffle="none",
        require_region="MTG",
    )
    assert arr is not None
    assert arr.shape == (1, _N_CT, _N_GENES)


def test_per_fold_consumer_refuses_a_fold_ensembled_npz():
    """The differential driver groups rows by the npz ``fold`` column. A collapsed
    npz carries only the -1 sentinel, so that grouping would hand its paired
    per-fold statistic a single group while looking like a real result."""
    from scripts.resdec_mhe.cogn_residual.run_differential_analysis import (
        _per_fold_mean_abs,
    )

    attr = np.zeros((3, _N_CT, _N_GENES), dtype=np.float32)
    with pytest.raises(ValueError, match="fold-ensembled sentinel"):
        _per_fold_mean_abs(attr, np.full(3, -1, dtype=np.int32))

    # A real per-(fold, donor) npz still groups as before.
    out = _per_fold_mean_abs(attr, np.array([0, 0, 1], dtype=np.int32))
    assert out.shape == (2, _N_CT, _N_GENES)


def test_gs_seaad_collapses_to_one_row_per_donor(monkeypatch, tmp_path):
    """cohort=seaad: both GradientSHAP and SmoothGrad collapse to one row per donor."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path)) == 0

    _assert_gs_collapsed(tmp_path, n_folds=5, folds_ensembled=[0, 1, 2, 3, 4])


def test_gs_seaad_smoke_ensembles_the_folds_it_ran(monkeypatch, tmp_path):
    """--smoke runs ONE fold, so the intended count is 1: a hardcoded 5 would raise."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path, smoke=True)) == 0

    _assert_gs_collapsed(tmp_path, n_folds=1, folds_ensembled=[0])


def test_gs_rosmap_still_concatenates(monkeypatch, tmp_path):
    """cohort=rosmap: folds partition, so rows stay one-per-subject in fold order."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path, cohort="rosmap", region=None)) == 0

    expected_ids = [d for fold in range(5) for d in _rosmap_donors(fold)]
    # The fixture ids descend as the fold index ascends, so fold order and
    # lexicographic order genuinely disagree and this assertion can see a path
    # that reordered rows by donor id.
    assert expected_ids != sorted(expected_ids)
    expected_preds = [
        _donor_base(donor) + fold
        for fold in range(5)
        for donor in _rosmap_donors(fold)
    ]
    for key_index, npz_name in enumerate(
        ["gradientshap_attributions.npz", "smoothgrad_attributions.npz"]
    ):
        npz = np.load(tmp_path / npz_name, allow_pickle=True)
        assert list(npz["subject_ids"]) == expected_ids
        assert npz["attributions"].shape == (len(expected_ids), _N_CT, _N_GENES)
        np.testing.assert_array_equal(
            npz["fold"], np.repeat(np.arange(5), 2).astype(np.int32)
        )
        # The collapse-only keys must not appear, and the ROSMAP inventory is
        # exactly what it was before the seaad path existed.
        assert set(npz.files) == {
            "subject_ids", "attributions", "predictions_residual", "fold",
        }
        # Values, not just ids and shapes: a path that mis-sourced these arrays
        # would otherwise be invisible. Rows are raw per-fold values, NOT means.
        np.testing.assert_allclose(npz["predictions_residual"], expected_preds,
                                   rtol=1e-6)
        np.testing.assert_allclose(
            npz["attributions"][0],
            _donor_base(expected_ids[0]) + 0 + 10.0 * key_index + _cell_gene_ramp(),
            rtol=1e-6,
        )

    for summary_name in [
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ]:
        summary = json.loads((tmp_path / summary_name).read_text())
        # ROSMAP carries the universal stamps and NONE of the seaad-only trio.
        assert set(summary) == _GS_ROSMAP_SUMMARY_KEYS
        assert not (_SEAAD_ONLY_STAMPS & set(summary))
        assert summary["cohort"] == "rosmap"
        assert summary["region"] is None
        assert summary["input_shuffle"] == "none"
        assert summary["shuffle_seed_rule"] is None
    # The ROSMAP path has no collapse, so it gains no sensitivity arm either.
    assert not list(tmp_path.glob("*_absfirst.json"))


# --------------------------------------------------------------------------- #
# the SIGNED per-fold stack, persisted beside the collapsed primary
# --------------------------------------------------------------------------- #
# The keys the per-fold sidecar's provenance block carries. Identical to what the
# run's PRIMARY summary is stamped with, minus the summarize() content keys, so a
# stamp that reached one artifact and not the other is visible rather than a
# judgement call about which subset was intended.
_IG_PER_FOLD_PROVENANCE_KEYS = _IG_SEAAD_SUMMARY_KEYS - _BASE_SUMMARY_KEYS
_GS_PER_FOLD_PROVENANCE_KEYS = _GS_SEAAD_SUMMARY_KEYS - _BASE_SUMMARY_KEYS


def _capturing(fold_dict_for):
    """Wrap a per-fold fixture so the exact arrays handed to ``main`` are kept.

    The round-trip assertions compare the written file against the arrays the
    producer actually received, not against a second construction of the fixture,
    so a reduction that mutated its input in place would be visible.
    """
    captured: dict[int, dict] = {}

    def _fold_dict(fold: int) -> dict:
        captured[int(fold)] = fold_dict_for(fold)
        return captured[int(fold)]

    return captured, _fold_dict


def _assert_stack_round_trips(npz, captured: dict[int, dict]) -> None:
    """Every array of every fold survives, keyed ``<name>_fold<f>``."""
    expected_keys = {
        f"{name}_fold{fold}"
        for fold, arrays in captured.items()
        for name in arrays
    } | {"folds_ensembled", "n_folds_ensembled", "provenance_json"}
    assert set(npz.files) == expected_keys
    for fold, arrays in captured.items():
        for name, value in arrays.items():
            written = npz[f"{name}_fold{fold}"]
            assert written.dtype == np.asarray(value).dtype, f"{name}_fold{fold}"
            np.testing.assert_array_equal(written, value, err_msg=f"{name}_fold{fold}")
    np.testing.assert_array_equal(npz["folds_ensembled"], sorted(captured))
    assert int(npz["n_folds_ensembled"]) == len(captured)


def test_ig_seaad_persists_the_signed_per_fold_stack(monkeypatch, tmp_path):
    """The collapse discards the per-fold rows, so the run writes them out first.

    Without this file any third collapse estimand (a per-fold variance, a
    cross-fold sign-agreement rate, a fold-dropout sensitivity) costs a re-run of
    the whole GPU grid rather than a read.
    """
    captured, fold_dict = _capturing(
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, ("attributions",)),
    )
    _install_ig_fakes(monkeypatch, fold_dict)

    assert ig_mod.main(_ig_args(tmp_path)) == 0

    npz = np.load(tmp_path / PER_FOLD_ATTRIBUTIONS_FILENAME, allow_pickle=True)
    _assert_stack_round_trips(npz, captured)
    # The rows are SIGNED and uncollapsed: fold 0 and fold 4 differ, and neither
    # equals the collapsed row the primary npz carries.
    donor = min(_SEAAD_ROSTER)
    row = list(captured[0]["subject_ids"]).index(donor)
    assert not np.allclose(
        npz["attributions_fold0"][row], npz["attributions_fold4"][row],
    )

    provenance = json.loads(str(npz["provenance_json"]))
    assert set(provenance) == _IG_PER_FOLD_PROVENANCE_KEYS
    # The estimand names the UNCOLLAPSED rows. Stamping either collapse's label
    # would let a consumer read a pre-collapse stack as a collapsed score.
    assert provenance["estimand"] == PER_FOLD_ESTIMAND
    assert provenance["estimand"] not in {"signed_mean_then_abs", "abs_first"}
    assert provenance["cohort"] == "seaad"
    assert provenance["region"] == "MTG"
    assert provenance["input_shuffle"] == "none"
    assert provenance["folds_ensembled"] == [0, 1, 2, 3, 4]


def test_gs_seaad_persists_the_signed_per_fold_stack(monkeypatch, tmp_path):
    """Both methods' per-fold rows survive in ONE sidecar, under their own keys."""
    captured, fold_dict = _capturing(
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )
    _install_gs_fakes(monkeypatch, fold_dict)

    assert gs_mod.main(_gs_args(tmp_path)) == 0

    npz = np.load(tmp_path / PER_FOLD_ATTRIBUTIONS_FILENAME, allow_pickle=True)
    _assert_stack_round_trips(npz, captured)
    # The two methods are separable, which one shared "attributions" key would not be.
    assert not np.allclose(npz["gradientshap_fold0"], npz["smoothgrad_fold0"])

    provenance = json.loads(str(npz["provenance_json"]))
    assert set(provenance) == _GS_PER_FOLD_PROVENANCE_KEYS
    assert provenance["estimand"] == PER_FOLD_ESTIMAND
    assert provenance["cohort"] == "seaad"
    assert provenance["region"] == "MTG"
    assert provenance["folds_ensembled"] == [0, 1, 2, 3, 4]


def test_gs_seaad_smoke_stack_carries_only_the_fold_it_ran(monkeypatch, tmp_path):
    """--smoke runs ONE fold, so the sidecar holds one fold's rows and says so."""
    captured, fold_dict = _capturing(
        lambda fold: _fold_arrays(_SEAAD_ROSTER, fold, _GS_KEYS),
    )
    _install_gs_fakes(monkeypatch, fold_dict)

    assert gs_mod.main(_gs_args(tmp_path, smoke=True)) == 0

    npz = np.load(tmp_path / PER_FOLD_ATTRIBUTIONS_FILENAME, allow_pickle=True)
    _assert_stack_round_trips(npz, captured)
    assert json.loads(str(npz["provenance_json"]))["folds_ensembled"] == [0]


def test_ig_rosmap_writes_no_per_fold_stack(monkeypatch, tmp_path):
    """ROSMAP folds PARTITION the cohort, so there is no cross-fold stack to keep.

    Each donor is attributed in exactly ONE fold and the primary npz already
    carries that row with its real fold id. A sidecar here would be a second copy
    of the primary under a name that promises per-fold structure it does not have.
    """
    _install_ig_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, ("attributions",)),
    )

    assert ig_mod.main(_ig_args(tmp_path, cohort="rosmap", region=None)) == 0

    assert not (tmp_path / PER_FOLD_ATTRIBUTIONS_FILENAME).exists()


def test_gs_rosmap_writes_no_per_fold_stack(monkeypatch, tmp_path):
    """The same, on the producer that would otherwise duplicate two arrays."""
    _install_gs_fakes(
        monkeypatch,
        lambda fold: _fold_arrays(_rosmap_donors(fold), fold, _GS_KEYS),
    )

    assert gs_mod.main(_gs_args(tmp_path, cohort="rosmap", region=None)) == 0

    assert not (tmp_path / PER_FOLD_ATTRIBUTIONS_FILENAME).exists()
