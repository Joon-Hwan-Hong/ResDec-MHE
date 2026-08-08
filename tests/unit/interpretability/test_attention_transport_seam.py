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

The structural-floor arm is pinned here too: which directory each arm writes to, what
it stamps, and the property the arm rests on. The shuffle leaves each batch's
``region_pseudobulk`` an invalid multi-slot image, so the producer must keep rebuilding
the region tensor from ``pseudobulk``; a producer that read the batch's region tensor
would feed the floor real unshuffled data from the rows' other active slots and report a
plausible, meaningless ``input_driven``.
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
from src.analysis.whole_model import structural_floor
from src.analysis.whole_model.fold_ensemble import (
    ABSFIRST_ESTIMAND,
    PRIMARY_ESTIMAND,
)
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SHUFFLE_SEED_RULE,
    shuffle_arm_dir_name,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.data.constants import N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX
from tests.conftest import WORKTREE_ROOT
from tests.unit.interpretability.test_attention_encoder_chunk import (
    _FAKE_DONORS,
    _REAL_DONORS,
    _REAL_REGION,
    _DiskCohort,
    _install_seaad_fakes,
    _write_seaad_substrate,
)

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as captum_mod,
)
from tests.support.driver_args import args_for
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
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # Pure derivation: this fixture already lists every dest the parser declares, INCLUDING
    # `seaad_encoder_chunk`, so the Namespace is identical to the hand-built one and nothing
    # about the tested behaviour changes. `_argv` supplies only the two arguments the parser
    # marks REQUIRED, both of which the dict above then overrides.
    return args_for(mod, _argv=["--pred-root", "x", "--out-dir", "y"], **base)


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


def _constant_forward(model, encoder_inputs):
    """An attention forward standing in for the trained weights, sized to its input."""
    chunks = ([encoder_inputs] if isinstance(encoder_inputs, dict)
              else list(encoder_inputs))
    rows = sum(int(c["region_pseudobulk"].shape[0]) for c in chunks)
    base = torch.full((rows, 4, N_CELL_TYPES), 0.5)
    return base, base, base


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


# --------------------------------------------------------------------------- #
# The structural-floor arm: where it writes and what it stamps
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_arm_writes_a_sibling_dir_and_stamps_its_kind(
    tmp_path, monkeypatch, kind,
):
    """An arm is a SIBLING directory, never nested and never a filename suffix."""
    _run_main(tmp_path, monkeypatch, _seaad_signed_folds,
              cohort="seaad", region="MTG", input_shuffle=kind)

    arm = tmp_path / shuffle_arm_dir_name("run", kind)
    assert arm.is_dir()
    # Not nested under the observed dir, and not a suffixed filename inside it.
    assert not (tmp_path / "run").exists()

    payload = json.loads((arm / _SUMMARY).read_text())
    assert payload["input_shuffle"] == kind
    assert payload["shuffle_seed_rule"] == SHUFFLE_SEED_RULE
    # The arm stamp reaches the sensitivity summary through the same call site.
    absfirst = json.loads((arm / _ABSFIRST_SUMMARY).read_text())
    assert absfirst["input_shuffle"] == kind
    assert absfirst["shuffle_seed_rule"] == SHUFFLE_SEED_RULE


def test_the_observed_arm_writes_out_dir_itself_and_no_arm_dir(tmp_path, monkeypatch):
    """The observed path keeps --out-dir exactly, so the deployed layout is unchanged."""
    out_dir = _run_main(tmp_path, monkeypatch, _rosmap_partitioned_folds)
    assert (out_dir / _SUMMARY).exists()
    assert not list(tmp_path.glob("*_shuffle_*"))
    payload = json.loads((out_dir / _SUMMARY).read_text())
    assert payload["input_shuffle"] == INPUT_SHUFFLE_NONE
    assert payload["shuffle_seed_rule"] is None


def test_the_canonical_refusal_runs_on_the_DERIVED_arm_directory(tmp_path, monkeypatch):
    """The refusal must name the directory that would actually be written."""
    monkeypatch.chdir(tmp_path)
    deployed = tmp_path / "outputs" / "canonical" / "interpretability"
    deployed.mkdir(parents=True)
    with pytest.raises(ValueError) as excinfo:
        mod.main(_main_args(deployed / "attention_attribution",
                            input_shuffle="gene_axis"))
    message = str(excinfo.value)
    assert "attention_attribution_shuffle_gene_axis" in message
    assert not (deployed / "attention_attribution").exists()


def test_an_occupied_observed_dir_does_not_block_its_shuffle_arm(tmp_path, monkeypatch):
    """The overwrite guard reads the ARM directory, so the arms are independent."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None: _rosmap_partitioned_folds(fold),
    )
    observed = tmp_path / "run"
    observed.mkdir()
    (observed / _SUMMARY).write_text("{}")

    assert mod.main(_main_args(observed, input_shuffle="gene_axis")) == 0
    arm = tmp_path / shuffle_arm_dir_name("run", "gene_axis")
    assert json.loads((arm / _SUMMARY).read_text())["input_shuffle"] == "gene_axis"
    # The occupied observed summary is left exactly as it was.
    assert (observed / _SUMMARY).read_text() == "{}"

    # And the same guard still fires when the ARM directory is the occupied one.
    with pytest.raises(FileExistsError, match=str(arm)):
        mod.main(_main_args(observed, input_shuffle="gene_axis"))


# --------------------------------------------------------------------------- #
# The property the arm rests on: the region tensor is REBUILT, never read
# --------------------------------------------------------------------------- #
# A value that appears nowhere in the fixture's pseudobulk, parked in a SECOND active
# region slot. The shuffle overwrites one slot per row, so this one keeps real
# unshuffled data; any of it reaching the encoder is the contamination.
_UNSHUFFLED_SENTINEL = 1000.0
_N_GENES = 6


def _multi_slot_rosmap_batch(n_donors: int = 3, *, seed: int = 7,
                             prefix: str = "s") -> dict:
    """A deployed-shape ROSMAP batch: TWO active region slots per donor row."""
    rng = np.random.default_rng(seed)
    pseudobulk = torch.tensor(
        rng.normal(size=(n_donors, N_CELL_TYPES, _N_GENES)), dtype=torch.float32,
    )
    other_slot = (PFC_REGION_IDX + 1) % N_REGIONS
    region_mask = torch.zeros(n_donors, N_REGIONS, dtype=torch.bool)
    region_mask[:, PFC_REGION_IDX] = True
    region_mask[:, other_slot] = True
    region_pseudobulk = torch.zeros(
        n_donors, N_REGIONS, N_CELL_TYPES, _N_GENES, dtype=torch.float32,
    )
    region_pseudobulk[:, PFC_REGION_IDX] = pseudobulk
    region_pseudobulk[:, other_slot] = _UNSHUFFLED_SENTINEL
    return {
        "subject_ids": [f"{prefix}{i}" for i in range(n_donors)],
        "pseudobulk": pseudobulk,
        "region_mask": region_mask,
        "region_pseudobulk": region_pseudobulk,
    }


class _RecordingDataModule:
    """A ``dm`` stand-in that records how its val loader was asked for.

    ``make_batches`` is called with the fold's ordinal and returns that fold's batch
    LIST, so a caller can hand out a genuinely multi-batch fold. The deployed ROSMAP
    val fold is several batches at the configured batch size, and a single-batch
    stand-in cannot distinguish a per-fold shuffle from a per-batch one.
    """

    def __init__(self, make_batches) -> None:
        self._make_batches = make_batches
        self.calls: list[dict] = []

    def val_dataloader(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self._make_batches(len(self.calls) - 1)


def _run_one_rosmap_fold(monkeypatch, kind: str) -> tuple[dict, dict, list[dict]]:
    """One REAL ``attribute_one_fold`` on a multi-slot ROSMAP batch.

    Returns the batch it was built from, the encoder kwargs the attention call
    received, and the datamodule's recorded ``val_dataloader`` calls.
    """
    monkeypatch.chdir(WORKTREE_ROOT)
    batch = _multi_slot_rosmap_batch()
    dm = _RecordingDataModule(lambda fold: [batch])
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )

    seen: list[dict] = []

    def _forward(model, encoder_inputs):
        kwargs = (encoder_inputs if isinstance(encoder_inputs, dict)
                  else list(encoder_inputs)[0])
        seen.append(kwargs)
        rows = int(kwargs["region_pseudobulk"].shape[0])
        base = torch.full((rows, 4, N_CELL_TYPES), 0.5)
        return base, base, base

    monkeypatch.setattr(mod, "attention_forward_backward", _forward)
    mod.attribute_one_fold(
        _main_args(Path("unused"), input_shuffle=kind), 0, torch.device("cpu"),
    )
    assert len(seen) == 1
    return batch, seen[0], dm.calls


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_the_floor_arm_encodes_a_rebuilt_region_tensor_not_the_shuffled_one(
    monkeypatch, kind,
):
    """No unshuffled slot reaches the encoder on a floor arm.

    ``apply_input_shuffle`` writes the shuffled values into each row's FIRST active
    slot only, so a deployed multi-slot batch comes back with real unshuffled data in
    its other active slots. Reading that tensor would hand the floor genuine biological
    structure and produce an ``input_driven`` that looks plausible and means nothing.
    """
    batch, kwargs, _ = _run_one_rosmap_fold(monkeypatch, kind)

    region = kwargs["region_pseudobulk"]
    assert not bool((region == _UNSHUFFLED_SENTINEL).any())
    # The shuffle reached the encoder at all.
    assert not torch.equal(region[:, PFC_REGION_IDX], batch["pseudobulk"])
    # Rebuilt: only the PFC slot is populated, every other slot is zero. A multi-slot
    # row falls back to PFC for every row.
    cleared = region.clone()
    cleared[:, PFC_REGION_IDX] = 0.0
    assert not bool(cleared.any())
    assert bool(kwargs["region_mask"][:, PFC_REGION_IDX].all())
    assert int(kwargs["region_mask"].sum()) == region.shape[0]


def test_the_observed_arm_encodes_the_loaders_own_pseudobulk(monkeypatch):
    """The pass-through arm hands the encoder the tensor the loader yielded."""
    batch, kwargs, calls = _run_one_rosmap_fold(monkeypatch, INPUT_SHUFFLE_NONE)
    region = kwargs["region_pseudobulk"]
    assert torch.equal(region[:, PFC_REGION_IDX], batch["pseudobulk"])
    assert not bool((region == _UNSHUFFLED_SENTINEL).any())
    # No override at all on the observed arm, so the datamodule is reached as always.
    assert calls == [{}]


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_floor_arm_builds_the_rosmap_loader_unpinned(monkeypatch, kind):
    """A materialized fold must not page-lock every batch of the roster at once."""
    _, _, calls = _run_one_rosmap_fold(monkeypatch, kind)
    assert calls == [{"pin_memory": False}]


# --------------------------------------------------------------------------- #
# The four non-negative readouts, through the real per-subject function
# --------------------------------------------------------------------------- #
def test_the_four_non_signed_readouts_are_non_negative():
    """``summarize``'s ``|.|`` is the identity on all but ``attnlrp``, and this is why.

    The primary and the abs-first estimands are allowed to differ on the signed readout
    alone. That licence is a property of ``_per_subject_attribution``: ``gmar`` weights a
    softmax output by a non-negative head weight, ``gaf_af`` averages that output, and
    ``gaf_gf`` / ``gaf_agf`` are relu'd. Asserted through the real function on a gradient
    of BOTH signs, so dropping one of those relus fails here rather than silently
    splitting the two estimands on a second readout.
    """
    rng = np.random.default_rng(11)
    scores = rng.normal(size=(4, N_CELL_TYPES))
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    A = exp / exp.sum(axis=-1, keepdims=True)
    grad_A = rng.normal(size=(4, N_CELL_TYPES))
    # The fixture's gradient is genuinely mixed-sign, so the relus are load-bearing.
    assert (grad_A < 0).any() and (grad_A > 0).any()

    result = mod._per_subject_attribution(A, grad_A, scores)
    for key in ("gmar", "gaf_af", "gaf_gf", "gaf_agf"):
        assert (result[key] >= 0).all(), key
    # And the signed readout does take both signs on the same inputs, so the four
    # above are non-negative by their own construction rather than by the fixture's.
    assert (result["attnlrp"] < 0).any()


# --------------------------------------------------------------------------- #
# The shuffle's SCOPE: once per fold, over the fold's WHOLE roster
# --------------------------------------------------------------------------- #
# The deployed ROSMAP val fold is several batches at the configured batch size, so
# every ROSMAP floor arm runs the multi-batch case. Narrowing the shuffle's scope to
# one batch corrupts the floor twice over and raises nothing: marginal_matched would
# take its moments over a 24-donor slice instead of the fold roster, and the fold-index
# seed would hand every batch of a fold the SAME draw.
_N_BATCHES_PER_FOLD = 3
_DONORS_PER_BATCH = 2


def _rosmap_fold_batches(fold: int) -> list[dict]:
    """One fold as SEVERAL batches, with ids and values distinct per (fold, batch)."""
    return [
        _multi_slot_rosmap_batch(
            n_donors=_DONORS_PER_BATCH, seed=100 * fold + b, prefix=f"f{fold}b{b}_",
        )
        for b in range(_N_BATCHES_PER_FOLD)
    ]


def _spy_on_the_shuffle_primitive(monkeypatch) -> tuple[list[tuple], list[bool]]:
    """Record every call the producer makes to the pinned shuffle primitive.

    Patched in the helper module the producer IMPORTS ``apply_input_shuffle`` from, so
    this pins the shared helper rather than a local copy of it.

    Returns the call log and, per call, whether the draw actually MOVED the input. A
    constant pseudobulk is a fixed point of both kinds, so a fixture that supplied one
    would let every assertion about a floor arm pass on an unshuffled input.
    """
    calls: list[tuple] = []
    moved: list[bool] = []

    def _spy(chunk_batches, kind, *, seed):
        calls.append((
            kind, seed, len(chunk_batches),
            tuple(str(sid) for cb in chunk_batches for sid in cb["subject_ids"]),
        ))
        out = structural_floor.shuffle_chunk_batches(chunk_batches, kind, seed=seed)
        moved.append(all(
            not torch.equal(before["pseudobulk"], after["pseudobulk"])
            for before, after in zip(chunk_batches, out)
        ))
        return out

    monkeypatch.setattr(captum_mod, "shuffle_chunk_batches", _spy)
    return calls, moved


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_rosmap_floor_arm_shuffles_once_per_fold_over_every_batch(
    tmp_path, monkeypatch, kind,
):
    """One call per fold, carrying the fold's WHOLE roster, seeded with the fold index."""
    monkeypatch.chdir(WORKTREE_ROOT)
    dm = _RecordingDataModule(_rosmap_fold_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )
    monkeypatch.setattr(mod, "attention_forward_backward", _constant_forward)
    calls, moved = _spy_on_the_shuffle_primitive(monkeypatch)

    assert mod.main(_main_args(tmp_path / "run", input_shuffle=kind)) == 0

    assert moved == [True] * _N_FOLDS
    assert calls == [
        (kind, fold, _N_BATCHES_PER_FOLD,
         tuple(str(sid) for batch in _rosmap_fold_batches(fold)
               for sid in batch["subject_ids"]))
        for fold in range(_N_FOLDS)
    ]


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_seaad_floor_arm_shuffles_once_per_fold_over_every_donor_chunk(
    tmp_path, monkeypatch, kind,
):
    """The encoder's donor-chunking must not rescope the draw either.

    The chunks are an execution artifact of the encoder's memory profile, so a shuffle
    that saw one chunk at a time would make the floor a function of the chunk size.
    """
    monkeypatch.chdir(WORKTREE_ROOT)
    built: list = []
    _install_seaad_fakes(monkeypatch, built)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), None, None),
    )
    monkeypatch.setattr(mod, "attention_forward_backward", _constant_forward)
    calls, moved = _spy_on_the_shuffle_primitive(monkeypatch)

    assert mod.main(_main_args(
        tmp_path / "run", cohort="seaad", region="MTG",
        metadata_path=tmp_path, seaad_encoder_chunk=2, input_shuffle=kind,
    )) == 0

    # The region fixture is not a fixed point of either shuffle, so these assertions
    # are about the producer rather than about an input the draw could not move.
    assert moved == [True] * _N_FOLDS
    n_chunks = -(-len(_FAKE_DONORS) // 2)
    assert n_chunks > 1
    assert calls == [
        (kind, fold, n_chunks, tuple(_FAKE_DONORS)) for fold in range(_N_FOLDS)
    ]


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_the_fold_roster_draw_differs_from_a_per_batch_draw(monkeypatch, kind):
    """The scope assertions above are only worth making because the two DIFFER.

    Shuffling a fold's batches together is a different draw from shuffling each batch
    on its own, so a narrowed scope changes the floor's numbers rather than merely its
    call pattern.
    """
    batches = _rosmap_fold_batches(0)
    whole = structural_floor.shuffle_chunk_batches(batches, kind, seed=0)
    per_batch = [
        structural_floor.shuffle_chunk_batches([b], kind, seed=0)[0] for b in batches
    ]
    assert any(
        not torch.equal(w["pseudobulk"], p["pseudobulk"])
        for w, p in zip(whole, per_batch)
    )
