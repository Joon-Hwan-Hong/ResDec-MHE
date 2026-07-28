"""The transport consumer's identity seam on the attention-attribution producer.

A transport-concordance consumer identifies an attribution summary from its CONTENT
rather than from the directory it was found in: the cohort, the region, the arm and,
on SEA-AD, the fold roster that was collapsed. These tests pin what this producer
writes into that seam, and the two properties the seam rests on.

The first is the fold reduction. ROSMAP's folds PARTITION the cohort, so
concatenating them already yields one out-of-fold row per subject and that order is
the published property. On SEA-AD every ROSMAP-trained fold model attributes the
FULL roster, so the same concatenation would yield one row per (fold, donor) and
every per-donor statistic downstream would count a donor once per fold.

The second is that the seaad-only stamps are ABSENT on ROSMAP. Their presence is the
consumer's cohort discriminator, so a producer that wrote them on both cohorts would
make every such consumer silently agree with whatever it was handed.
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.whole_model import batch_provider as provider
from src.analysis.whole_model.fold_ensemble import (
    ABSFIRST_ESTIMAND,
    PRIMARY_ESTIMAND,
)
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from src.data.constants import N_CELL_TYPES
from tests.conftest import WORKTREE_ROOT
from tests.unit.interpretability.test_attention_encoder_chunk import (
    _REAL_DONORS,
    _REAL_REGION,
    _DiskCohort,
    _write_seaad_substrate,
)

from scripts.resdec_mhe.interpretability import (
    run_attention_attribution as mod,
)

_SUMMARY = "attention_attribution_summary.json"
_ABSFIRST_SUMMARY = "attention_attribution_summary_absfirst.json"
_NPZ = "per_subject_attribution.npz"

# The roster every SEA-AD fold attributes in these fixtures. Deliberately not the
# fold count, so a summary reporting donors x folds cannot coincide with one
# reporting donors.
_SEAAD_ROSTER = ("d0", "d1", "d2", "d3", "d4", "d5", "d6")
_N_FOLDS = 5


def _main_args(out_dir: Path, **overrides) -> argparse.Namespace:
    base = {
        "config": Path("configs/resdec_mhe/canonical.yaml"),
        "pred_root": Path("outputs/canonical/p5_canonical_seed42"),
        "splits_path": Path("outputs/splits.json"),
        "out_dir": out_dir,
        "n_folds": _N_FOLDS,
        "top_k": 5,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "rosmap",
        "region": None,
        "seaad_encoder_chunk": None,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _fold_rows(subject_ids, fold: int, values: dict[str, np.ndarray]) -> dict:
    """One fold's dict in the shape ``attribute_one_fold`` returns."""
    n = len(subject_ids)
    return {
        "subject_ids": np.array(list(subject_ids), dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        **{k: np.asarray(v, dtype=np.float32) for k, v in values.items()},
    }


def _constant_fold(subject_ids, fold: int, *, attnlrp: float) -> dict:
    """A fold whose readouts are constant per cell type, ``attnlrp`` signed."""
    n = len(subject_ids)
    return _fold_rows(subject_ids, fold, {
        "attnlrp": np.full((n, N_CELL_TYPES), attnlrp),
        "gmar": np.full((n, N_CELL_TYPES), 0.25),
        "gaf_af": np.full((n, N_CELL_TYPES), 0.5),
        "gaf_gf": np.full((n, N_CELL_TYPES), 0.75),
        "gaf_agf": np.full((n, N_CELL_TYPES), 1.5),
    })


def _run_main(tmp_path, monkeypatch, fold_fn, **overrides) -> Path:
    """The REAL ``main`` over a stubbed per-fold attribution, returning its out-dir."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None: fold_fn(fold),
    )
    out_dir = tmp_path / "run"
    assert mod.main(_main_args(out_dir, **overrides)) == 0
    return out_dir


def _seaad_signed_folds(fold: int) -> dict:
    """Folds that DISAGREE in sign on ``attnlrp`` and agree on the other four.

    The sign disagreement is what separates the two estimands: mean-then-abs shrinks
    a cell type where the folds cancel, abs-first does not. A fixture whose folds
    agreed in sign would make the sensitivity arm identical to the primary and the
    comparison vacuous.
    """
    return _constant_fold(_SEAAD_ROSTER, fold, attnlrp=1.0 if fold % 2 == 0 else -1.0)


def _rosmap_partitioned_folds(fold: int) -> dict:
    """Folds that PARTITION the cohort, as ROSMAP's do: disjoint ids per fold."""
    return _constant_fold([f"r{fold}_{i}" for i in range(3)], fold, attnlrp=1.0)


# --------------------------------------------------------------------------- #
# The fixture's own sign disagreement, asserted rather than assumed
# --------------------------------------------------------------------------- #
def test_the_seaad_fixture_folds_disagree_in_sign_on_attnlrp():
    """Without this the abs-first comparison below would pass on a no-op transform."""
    signs = {float(np.sign(_seaad_signed_folds(f)["attnlrp"]).ravel()[0])
             for f in range(_N_FOLDS)}
    assert signs == {1.0, -1.0}
    # And the four non-negative readouts carry one sign, so any difference the
    # sensitivity arm shows on them would be a real defect rather than the fixture.
    for key in ("gmar", "gaf_af", "gaf_gf", "gaf_agf"):
        assert (_seaad_signed_folds(0)[key] > 0).all()


# --------------------------------------------------------------------------- #
# The consumer's identity stamps
# --------------------------------------------------------------------------- #
def test_seaad_summary_carries_the_consumer_identity_stamps(tmp_path, monkeypatch):
    out_dir = _run_main(tmp_path, monkeypatch, _seaad_signed_folds,
                        cohort="seaad", region="MTG")
    payload = json.loads((out_dir / _SUMMARY).read_text())

    assert payload["cohort"] == "seaad"
    assert payload["region"] == "MTG"
    assert payload["input_shuffle"] == INPUT_SHUFFLE_NONE
    assert payload["shuffle_seed_rule"] is None
    assert payload["smoke"] is False
    assert payload["estimand"] == PRIMARY_ESTIMAND
    assert payload["fold_ensembled"] is True
    assert payload["folds_ensembled"] == list(range(_N_FOLDS))
    assert payload["n_folds_ensembled"] == _N_FOLDS
    # One row per DONOR, not per (fold, donor).
    assert payload["n_subjects"] == len(_SEAAD_ROSTER)
    assert payload["n_cell_types"] == N_CELL_TYPES
    assert payload["n_folds"] == _N_FOLDS


def test_the_collapsed_npz_holds_one_row_per_donor(tmp_path, monkeypatch):
    """The npz and the summary must agree on what a row is."""
    out_dir = _run_main(tmp_path, monkeypatch, _seaad_signed_folds,
                        cohort="seaad", region="MTG")
    with np.load(out_dir / _NPZ, allow_pickle=True) as data:
        assert [str(s) for s in data["subject_ids"]] == sorted(_SEAAD_ROSTER)
        assert data["attnlrp"].shape == (len(_SEAAD_ROSTER), N_CELL_TYPES)
        # No single fold owns a collapsed row.
        assert set(data["fold"].tolist()) == {-1}
        assert data["folds_ensembled"].tolist() == list(range(_N_FOLDS))
        assert int(data["n_folds_ensembled"]) == _N_FOLDS


def test_rosmap_summary_carries_no_fold_ensemble_stamp(tmp_path, monkeypatch):
    """The stamp's ABSENCE is the consumer's cohort discriminator."""
    out_dir = _run_main(tmp_path, monkeypatch, _rosmap_partitioned_folds,
                        cohort="rosmap", region="MTG")
    payload = json.loads((out_dir / _SUMMARY).read_text())

    assert "fold_ensembled" not in payload
    assert "n_folds_ensembled" not in payload
    assert "folds_ensembled" not in payload
    assert "encoder_chunk_size" not in payload
    assert payload["cohort"] == "rosmap"
    # A stray --region must not stamp a region onto a cohort that has none.
    assert payload["region"] is None
    assert payload["input_shuffle"] == INPUT_SHUFFLE_NONE
    assert payload["estimand"] == PRIMARY_ESTIMAND
    # Concatenated, so every fold's rows survive and the fold column is real.
    assert payload["n_subjects"] == 3 * _N_FOLDS
    with np.load(out_dir / _NPZ, allow_pickle=True) as data:
        assert data["fold"].tolist() == [f for f in range(_N_FOLDS) for _ in range(3)]
        assert "folds_ensembled" not in data.files


def test_the_cohort_key_is_the_cohort_string(tmp_path, monkeypatch):
    """The counts live at top level, so ``cohort`` is free for the cohort name."""
    out_dir = _run_main(tmp_path, monkeypatch, _rosmap_partitioned_folds)
    payload = json.loads((out_dir / _SUMMARY).read_text())
    assert isinstance(payload["cohort"], str)
    assert {"n_subjects", "n_cell_types", "n_folds"} <= set(payload)


# --------------------------------------------------------------------------- #
# The abs-first sensitivity arm
# --------------------------------------------------------------------------- #
def test_the_absfirst_sidecar_is_seaad_only_and_names_its_estimand(
    tmp_path, monkeypatch,
):
    out_dir = _run_main(tmp_path, monkeypatch, _seaad_signed_folds,
                        cohort="seaad", region="MTG")
    absfirst = json.loads((out_dir / _ABSFIRST_SUMMARY).read_text())
    assert absfirst["estimand"] == ABSFIRST_ESTIMAND
    assert absfirst["cohort"] == "seaad"
    assert absfirst["region"] == "MTG"
    assert absfirst["input_shuffle"] == INPUT_SHUFFLE_NONE
    assert absfirst["folds_ensembled"] == list(range(_N_FOLDS))
    assert absfirst["n_subjects"] == len(_SEAAD_ROSTER)

    rosmap_root = tmp_path / "rosmap"
    rosmap_root.mkdir()
    rosmap_dir = _run_main(rosmap_root, monkeypatch,
                           _rosmap_partitioned_folds, cohort="rosmap")
    # There is no fold collapse on ROSMAP, so there is no second reading to take.
    assert not (rosmap_dir / _ABSFIRST_SUMMARY).exists()


def _mean_importance(payload: dict, method: str) -> dict[str, float]:
    return {
        entry["cell_type"]: entry["mean_importance"]
        for entry in payload[method]["rank_by_mean_importance"]
    }


def test_absfirst_differs_from_the_primary_only_on_the_signed_readout(
    tmp_path, monkeypatch,
):
    """The two estimands part company exactly where the folds disagree in sign.

    ``attnlrp`` is the only signed readout, and the fixture's folds cancel on it, so
    mean-then-abs reads 0 where abs-first reads the per-fold magnitude. The other
    four are non-negative by construction and must be untouched by the transform.
    """
    out_dir = _run_main(tmp_path, monkeypatch, _seaad_signed_folds,
                        cohort="seaad", region="MTG")
    primary = json.loads((out_dir / _SUMMARY).read_text())
    absfirst = json.loads((out_dir / _ABSFIRST_SUMMARY).read_text())

    primary_attnlrp = _mean_importance(primary, "attnlrp")
    absfirst_attnlrp = _mean_importance(absfirst, "attnlrp")
    assert set(primary_attnlrp) == set(absfirst_attnlrp)
    assert any(primary_attnlrp[ct] != absfirst_attnlrp[ct] for ct in primary_attnlrp)

    for method in ("gmar", "gaf_af", "gaf_gf", "gaf_agf"):
        assert _mean_importance(primary, method) == _mean_importance(absfirst, method)


def test_the_absfirst_sidecar_is_guarded_against_being_clobbered(
    tmp_path, monkeypatch,
):
    """A directory holding only the sidecar still refuses a rerun."""
    monkeypatch.chdir(tmp_path)
    # The attribution is stubbed so an unguarded rerun would SUCCEED and overwrite,
    # rather than dying on some unrelated input it never reaches today.
    monkeypatch.setattr(
        mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None: _seaad_signed_folds(fold),
    )
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    (out_dir / _ABSFIRST_SUMMARY).write_text("{}")
    with pytest.raises(FileExistsError, match=_ABSFIRST_SUMMARY):
        mod.main(_main_args(out_dir, cohort="seaad", region="MTG"))


# --------------------------------------------------------------------------- #
# The REAL driver, over an ON-DISK SEA-AD substrate
# --------------------------------------------------------------------------- #
class _FakePA:
    compute_attention_with_grad = False


class _FakeEncoder:
    def __init__(self) -> None:
        self.pathology_attention = _FakePA()


class _FakeModel:
    _d_metadata = 8

    def __init__(self) -> None:
        self.encoder = _FakeEncoder()


def test_the_real_driver_collapses_an_on_disk_seaad_roster(tmp_path, monkeypatch):
    """main -> attribute_one_fold -> the real region loader, off disk, five folds.

    A unit test that builds its own per-fold dicts cannot see the wiring between the
    fold loop and the reduction. This one runs the real driver over the real region
    provider and collate on an on-disk substrate, so the roster the summary reports
    is the roster the loader actually assembled. Only the attention forward is stood
    in for: it needs the trained weights, and the reduction does not depend on the
    values it produces.
    """
    monkeypatch.chdir(WORKTREE_ROOT)
    roots = _write_seaad_substrate(tmp_path)
    cohort = _DiskCohort(_REAL_DONORS)

    class _Stub:
        @staticmethod
        def from_config(config_path, *, region):
            return cohort

    monkeypatch.setattr(mod, "SeaadCohort", _Stub)
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * _N_FOLDS, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0),
    )
    monkeypatch.setattr(
        mod, "build_seaad_region_batch",
        functools.partial(provider.build_seaad_region_batch, **roots),
    )
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), None, None),
    )

    folds_seen: list[int] = []

    def _forward(model, encoder_inputs):
        chunks = ([encoder_inputs] if isinstance(encoder_inputs, dict)
                  else list(encoder_inputs))
        rows = sum(int(c["region_pseudobulk"].shape[0]) for c in chunks)
        folds_seen.append(rows)
        # Signed on purpose: the collapse must be able to cancel.
        sign = -1.0 if len(folds_seen) % 2 == 0 else 1.0
        H = 4
        base = torch.full((rows, H, N_CELL_TYPES), 0.5)
        return base, sign * base, base

    monkeypatch.setattr(mod, "attention_forward_backward", _forward)

    out_dir = tmp_path / "run"
    assert mod.main(_main_args(
        out_dir, cohort="seaad", region=_REAL_REGION,
        metadata_path=tmp_path, seaad_encoder_chunk=2,
    )) == 0

    assert folds_seen == [len(_REAL_DONORS)] * _N_FOLDS
    payload = json.loads((out_dir / _SUMMARY).read_text())
    assert payload["cohort"] == "seaad"
    assert payload["region"] == _REAL_REGION
    assert payload["folds_ensembled"] == list(range(_N_FOLDS))
    assert payload["encoder_chunk_size"] == 2
    assert payload["n_subjects"] == len(_REAL_DONORS)
    with np.load(out_dir / _NPZ, allow_pickle=True) as data:
        assert [str(s) for s in data["subject_ids"]] == sorted(_REAL_DONORS)
        assert set(data["fold"].tolist()) == {-1}
    assert (out_dir / _ABSFIRST_SUMMARY).exists()


def test_a_seaad_run_whose_folds_disagree_on_the_roster_is_refused(
    tmp_path, monkeypatch,
):
    """A fold that attributed a partial roster is fatal, not a shorter ensemble."""
    def _short_fold(fold: int) -> dict:
        roster = _SEAAD_ROSTER if fold else _SEAAD_ROSTER[:-1]
        return _constant_fold(roster, fold, attnlrp=1.0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None: _short_fold(fold),
    )
    with pytest.raises(ValueError, match="full donor roster"):
        mod.main(_main_args(tmp_path / "run", cohort="seaad", region="MTG"))
