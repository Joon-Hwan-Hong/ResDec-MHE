"""The input-shuffle seam on the two gradient-trio attribution producers.

A transported concordance without its structural floor is not a result: an earlier
phase read a per-cell-type concordance of +0.951 that dissolved to about 0 once its
own floor was subtracted. These tests cover the seam that PRODUCES those floors, the
``--input-shuffle {none,gene_axis,marginal_matched}`` arm on
``captum_composite_attribution`` and ``gradient_shap_smoothgrad_attribution``.

What each test is here to catch:

  * ``none`` passes the val loader through untouched and never materialises it, so
    the deployed ROSMAP arm keeps its streaming memory profile and hands the wrapper
    the very tensor objects the loader yielded.
  * each shuffle kind reaches ``structural_floor.shuffle_chunk_batches`` with that
    kind and with the FOLD INDEX as the seed, the seeding rule
    ``run_structural_floor.py:401,404`` already ships.
  * a shuffled run reports DIFFERENT attributions than the observed one. This is the
    failure that matters most: a floor arm that silently returned the observed value
    would read as ``input_driven = 0`` and be reported as "the concordance is
    entirely structural", a specific wrong conclusion rather than an absence a
    reader would question.
  * the arm's output directory carries the shuffle name, so no two arms can
    overwrite one another and the observed directory is not touched at all, and the
    name the PRODUCER writes is the one the CONSUMER's path builder resolves. Neither
    may import the other, so the shared definition lives in ``inputs.py`` and a
    divergence has to be caught by comparing the two ends.
  * the SINGLE-slot primitive used on both cohorts agrees on ``pseudobulk`` with the
    multi-slot variant under ``scheme="shared"``, which is the premise that lets the
    gradient scripts use the single-slot function on a deployed multi-slot ROSMAP
    batch (this is pure-numpy, seeded, CPU-only code, so an exact-equality assertion
    is the right one here).
  * ``_ResDecCompositeWrapper.set_fixed_inputs`` does NOT cache
    ``region_pseudobulk``, which is what makes the previous point sufficient. This
    fails loudly if someone later caches it, which would silently invalidate the
    equality pin's premise.
  * the summary JSON stamps carry the real kind and the real seed rule, on both
    producers.

Every seam test runs on BOTH cohorts. The seam sits after the cohort's batch source is
chosen, so on ``--cohort seaad`` it is reached through ``_seaad_val_batches`` rather than
``dm.val_dataloader()``, and that is where 10 of the pilot's 11 roots and the bulk of its
GPU time go. Reading the placement off the source is not a guard.

They are GPU-free: the checkpoint load, the wrapper, the captum attributors and the
SEA-AD batch build are replaced by fakes, and the fake attributor returns the INPUT it
was handed, so an arm that failed to shuffle lands on the observed attribution and the
difference test can see it.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as ig_mod,
)
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as gs_mod,
)
from scripts.resdec_mhe.whole_model import run_gradient_trio_transport as consumer_mod
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from src.analysis.whole_model.structural_floor import (
    SHUFFLE_KINDS,
    shuffle_chunk_batches,
    shuffle_chunk_batches_multi_slot,
)
from src.data.constants import N_REGIONS
from tests.support.driver_args import args_for
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

_N_CT, _N_GENES = 2, 4
_N_DONORS_PER_FOLD = 3
_N_FOLDS = 5
_GENE_NAMES = [f"g{i}" for i in range(_N_GENES)]

# Restated as a literal here on purpose: a test that imported the producer's own
# constant would agree with any value the producer happened to hold.
_SEED_RULE = "np.random.default_rng(fold_index) per shuffle (P-floor)"

_BASE_SUMMARY_KEYS = {
    "n_subjects", "n_cell_types", "n_genes", "top_global_genes",
    "top_genes_per_cell_type", "top_cell_type_gene_pairs",
    "cell_types_ranked_by_total_attribution", "_no_gene_names",
}
_UNIVERSAL_STAMPS = {
    "cohort", "region", "input_shuffle", "shuffle_seed_rule", "smoke", "estimand",
}
# The per-run cost block (checkpoint-and-datamodule load versus attribute), universal
# for the same reason the stamps are.
_TIMING_KEYS = {"timing"}
# Which folds came off a per-fold spill rather than being run by the invocation
# that wrote the artifact, universal for the same reason and read together with
# the timing block it qualifies.
_RESUME_KEYS = {"resumed_folds"}
_ROSMAP_SUMMARY_KEYS = (
    _BASE_SUMMARY_KEYS | _UNIVERSAL_STAMPS | _TIMING_KEYS | _RESUME_KEYS
)
_SEAAD_ONLY_STAMPS = {"fold_ensembled", "n_folds_ensembled", "folds_ensembled"}
_SEAAD_SUMMARY_KEYS = _ROSMAP_SUMMARY_KEYS | _SEAAD_ONLY_STAMPS

# The GradientSHAP producer additionally stamps WHICH SAMPLING PATH produced the
# numbers. Both arms of each of those knobs stay runnable and they disagree, while the
# npz schema is identical across them, so the summary is the only place the path
# survives. The IG producer has no equivalent knob and legitimately omits these.
_GS_SAMPLING_ARM_STAMPS = {
    "gs_batched_samples", "sg_nt_batch_size", "internal_batch_size",
}

_ROSMAP_NPZ_KEYS = {"subject_ids", "attributions", "predictions_residual", "fold"}
_SEAAD_NPZ_KEYS = _ROSMAP_NPZ_KEYS | {"n_folds_ensembled", "folds_ensembled"}

_COHORTS = ("rosmap", "seaad")


def _summary_keys(
    cohort: str, *, encoder_chunked: bool = False, sampling_arm: bool = False,
) -> set[str]:
    """The exact key set a producer's summary carries on ``cohort``.

    ``encoder_chunked`` is the IG producer only. It chunks the SEA-AD encoder and stamps
    the size it used (``encoder_chunk_size``), because the grid runs different regions
    at different sizes and the size perturbs the numbers at float level.
    The GradientSHAP producer batches one donor per batch and has no such knob, so the two
    producers legitimately differ by this one seaad-only key.

    ``sampling_arm`` is the GradientSHAP producer only, and is the mirror image: it owns
    the sampling-path knobs and stamps which arm it ran, on BOTH cohorts.
    """
    keys = _SEAAD_SUMMARY_KEYS if cohort == "seaad" else _ROSMAP_SUMMARY_KEYS
    if encoder_chunked and cohort == "seaad":
        keys = keys | {"encoder_chunk_size"}
    if sampling_arm:
        keys = keys | _GS_SAMPLING_ARM_STAMPS
    return keys


def _npz_keys(cohort: str) -> set[str]:
    return _SEAAD_NPZ_KEYS if cohort == "seaad" else _ROSMAP_NPZ_KEYS


# --------------------------------------------------------------------------- #
# fixtures: batches shaped like a DEPLOYED ROSMAP val batch
# --------------------------------------------------------------------------- #
def _fold_pseudobulk(fold: int) -> torch.Tensor:
    """A fold's ``[n_donors, C, G]`` pseudobulk, non-degenerate on every axis.

    A row constant along the gene axis is invariant under ``gene_axis``, and a
    (CT, gene) feature with zero variance across donors is invariant under
    ``marginal_matched``, so a degenerate fixture would let a seam that never
    shuffled pass the difference test.
    """
    rng = np.random.default_rng(1000 + fold)
    return torch.as_tensor(
        rng.normal(size=(_N_DONORS_PER_FOLD, _N_CT, _N_GENES)), dtype=torch.float32,
    )


def _region_path(pseudobulk: torch.Tensor) -> dict[str, torch.Tensor]:
    """A MULTI-slot region path, the regime real ROSMAP val batches carry.

    Two active slots per donor row, which is exactly what
    ``structural_floor.region_path_matches_pseudobulk`` rejects and what the
    gradient wrapper does not care about: it rebuilds the region tensor from its
    pseudobulk argument. Included so the seam is exercised against the deployed
    batch shape rather than a single-slot simplification of it.
    """
    n = pseudobulk.shape[0]
    mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1] = True
    rpb = torch.zeros(n, N_REGIONS, _N_CT, _N_GENES)
    rpb[:, 0] = pseudobulk
    rpb[:, 1] = pseudobulk * 0.5
    return {"region_pseudobulk": rpb, "region_mask": mask}


def _single_slot_region_path(pseudobulk: torch.Tensor) -> dict[str, torch.Tensor]:
    """A SINGLE-slot region path, the regime a SEA-AD region batch actually carries.

    THE TWO REQUIREMENTS GENUINELY CONFLICT, which is why this exists beside
    ``_region_path`` rather than replacing it. ``_region_path`` is deliberately MULTI-slot
    because that is the deployed ROSMAP val-batch shape, and the seam must be exercised
    against it. But ``_ChunkedEncoderCompositeWrapper`` requires exactly ONE active slot per
    donor row and DECLINES a multi-slot batch rather than guessing which slot a region's
    pseudobulk belongs to, which is correct behaviour and not a defect to work around.

    So the SEA-AD cases get their own batch. Before this existed they ran with
    ``seaad_encoder_chunk=None``, selecting a whole-roster encoder path that no CLI
    invocation of this producer can reach, because the CLI default is
    ``SEAAD_ENCODER_CHUNK_DEFAULT`` and ``seaad_encoder_chunk_size`` only sees ``None`` from
    a hand-built Namespace.
    """
    n = pseudobulk.shape[0]
    mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
    mask[:, 0] = True
    rpb = torch.zeros(n, N_REGIONS, _N_CT, _N_GENES)
    rpb[:, 0] = pseudobulk
    return {"region_pseudobulk": rpb, "region_mask": mask}


def _one_batch(
    donors: list[str], pseudobulk: torch.Tensor, *, single_slot: bool = False,
) -> dict:
    path = _single_slot_region_path if single_slot else _region_path
    return {
        "subject_ids": donors,
        "pseudobulk": pseudobulk,
        **path(pseudobulk),
    }


def _fold_donors(fold: int, cohort: str = "rosmap") -> list[str]:
    """ROSMAP's folds PARTITION the cohort; every SEA-AD fold attributes the SAME roster.

    A fold-varying seaad roster would fail ``average_over_folds``' full-roster invariant
    inside the collapse, so the run would raise for a reason unrelated to the seam under
    test and the seam would go uncovered.
    """
    if cohort == "seaad":
        return [f"d{i}" for i in range(_N_DONORS_PER_FOLD)]
    return [f"f{fold}d{i}" for i in range(_N_DONORS_PER_FOLD)]


def _ig_fold_batches(fold: int, cohort: str = "rosmap") -> list[dict]:
    """One multi-donor batch per fold, the canonical IG batching.

    SEA-AD gets the SINGLE-slot region path, because that is the shape a real SEA-AD region
    batch has and the shape the chunked encoder the CLI always selects will accept. ROSMAP
    keeps the multi-slot path, which is the deployed val-batch shape.
    """
    return [
        _one_batch(
            _fold_donors(fold, cohort), _fold_pseudobulk(fold),
            single_slot=(cohort == "seaad"),
        )
    ]


def _gs_fold_batches(fold: int, cohort: str = "rosmap") -> list[dict]:
    """One SINGLE-donor batch per donor, the batching GradientSHAP requires.

    Several batches per fold also make the roster-wide shuffle contract visible:
    ``shuffle_chunk_batches`` concatenates them and shuffles once.
    """
    pseudobulk = _fold_pseudobulk(fold)
    return [
        _one_batch([donor], pseudobulk[i : i + 1], single_slot=(cohort == "seaad"))
        for i, donor in enumerate(_fold_donors(fold, cohort))
    ]


def _batches_for(module, cohort: str):
    """The per-fold batch fixture for one producer on one cohort."""
    build = _ig_fold_batches if module is ig_mod else _gs_fold_batches
    return lambda fold: build(int(fold), cohort)


class _CountingIterable:
    """Stands in for a ``DataLoader``: iterable, NOT a ``Sequence``, counts passes.

    ``shuffle_chunk_batches`` needs a materialized ``Sequence`` because it shuffles
    the whole roster at once, and the observed arm must not pay for that
    materialisation. Counting iteration passes is what lets a test see which of the
    two happened.
    """

    def __init__(self, batches):
        self._batches = list(batches)
        self.n_iters = 0

    def __iter__(self):
        self.n_iters += 1
        return iter(self._batches)


class _StubLit(torch.nn.Module):
    """The one attribute ``_ResDecCompositeWrapper.__init__`` reads off the module.

    A real ``torch.nn.Module`` because the producers freeze the loaded model's parameters
    before wrapping it, which a bare object cannot answer.
    """

    _d_metadata = 3


class _FakeWrapper(torch.nn.Module):
    """Records the batches it was handed; predicts a per-row scalar from the input."""

    def __init__(self, inner=None):
        super().__init__()
        self.seen: list[dict] = []

    def set_fixed_inputs(self, batch: dict) -> None:
        self.seen.append(batch)

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        return pseudobulk.sum(dim=(1, 2))


class _FakeChunkedWrapper(_FakeWrapper):
    """Stands in for ``_ChunkedEncoderCompositeWrapper`` on the SEA-AD path.

    Its constructor signature MIRRORS the real one, ``(lit_module, chunk_batches, *,
    region)``, rather than absorbing extras through ``**kwargs``: the whole point of this
    stand-in is that the seaad path constructs the CHUNKED wrapper, so a signature that
    silently accepted anything would keep passing if the producer changed how it builds it.

    It records what it was built over, so a test can assert the chunking happened without
    depending on a stub encoder rich enough to actually run ``forward_encoder_only``.
    """

    def __init__(self, lit_module, chunk_batches, *, region):
        super().__init__(lit_module)
        self.region = region
        # Named `chunk_sizes` because that is what the PRODUCER reads off the real
        # wrapper. A stand-in that renamed it would raise AttributeError inside the
        # producer, which is how this was caught.
        self.chunk_sizes = tuple(len(b["subject_ids"]) for b in chunk_batches)


class _FakeAttributor:
    """Stands in for a captum attributor, returning the input it was handed.

    Making the attribution the INPUT ITSELF is what gives the difference test its
    teeth: an arm that failed to shuffle attributes the observed input and so lands
    on the observed attribution exactly.
    """

    def __init__(self, forward_func):
        self.forward_func = forward_func

    def attribute(self, inputs: torch.Tensor, **kwargs) -> torch.Tensor:
        return inputs.clone()


# --------------------------------------------------------------------------- #
# driver args + fakes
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
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    # PINNED TO THE PRODUCER'S OWN CONSTANT, matching test_captum_cohort_seam. A literal 6
    # goes stale when the default moves and a None silently selects a different branch;
    # both failure modes occurred here. This fixture used to set None, which chose the
    # un-chunked whole-roster encoder that no CLI invocation of this producer can reach,
    # so the seaad cases were covering a configuration production never runs.
    #
    # Unconditional rather than seaad-only because the dest is READ on `--cohort seaad`
    # alone, so the value is inert on the rosmap cases and one branch here would be a
    # second place for the two cohorts to diverge.
    base.setdefault("seaad_encoder_chunk", ig_mod.SEAAD_ENCODER_CHUNK_DEFAULT)
    base.update(overrides)
    return args_for(ig_mod, **base)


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
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # Pure derivation: this fixture omits NO dest its parser supplies, so the Namespace is
    # identical to the hand-built one. Note this producer does NOT declare
    # `seaad_encoder_chunk`; passing it here would raise, which is the override check working.
    return args_for(gs_mod, **base)


def _cohort_args(module, out_dir, cohort: str, **overrides) -> argparse.Namespace:
    """Driver args for one producer on one cohort. ``--region`` is required on seaad."""
    build = _ig_args if module is ig_mod else _gs_args
    return build(
        out_dir, cohort=cohort,
        region="MTG" if cohort == "seaad" else None,
        **overrides,
    )


def _fake_cohort_class(roster: list[str]):
    """A ``SeaadCohort`` stand-in exposing only what the roster lookup reads.

    ``seaad_region_roster`` takes the cohort's outcome index, and nothing else on the
    pre-flight path touches the cohort, so this is the whole surface.
    """
    class _FakeCohort:
        @classmethod
        def from_config(cls, config_path, *, region):
            return cls()

        def outcome(self, name):
            return pd.Series(np.zeros(len(roster)), index=list(roster))

    return _FakeCohort


def _install_fakes(monkeypatch, module, batches_for_fold) -> dict[int, _FakeDataModule]:
    """Replace the GPU-bound pieces of ``attribute_one_fold`` with fakes.

    The loader SELECTION, the shuffle seam, the batch device move and the per-batch
    loop all stay real, so this covers the wiring rather than only the helpers.

    ``_seaad_val_batches`` is faked rather than left alone so the seaad BRANCH reaches
    the same seam: it builds a real ``SeaadCohort`` off disk and re-reads the ROSMAP
    splits and metadata, none of which a unit test has. Without this, every test here
    would silently be a rosmap-only test.

    ``SeaadCohort`` is faked SEPARATELY for the same reason, and it is not redundant with
    that: ``main``'s seaad pre-flight resolves the region roster through its own
    ``SeaadCohort.from_config`` call, which the ``_seaad_val_batches`` fake does not
    intercept, so a real one would go to ``outputs/replication/seaad/`` and fail on any
    machine without that tree. The fake's roster is derived from the fold-0 batches this
    test itself uses, so the size the pre-flight validates against is the size the fold
    loop really attributes.

    ``PYTORCH_CUDA_ALLOC_CONF`` is set to the value the pre-flight wants so that, on a
    machine with a visible GPU, the pre-flight takes its already-configured branch instead
    of mutating the process environment for every test that runs afterwards.
    """
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setenv(ig_mod._ALLOC_CONF_ENV, ig_mod._EXPANDABLE_SEGMENTS)
    monkeypatch.setattr(
        module, "SeaadCohort",
        _fake_cohort_class([
            str(sid)
            for batch in batches_for_fold(0)
            for sid in batch["subject_ids"]
        ]),
    )
    loaders: dict[int, _FakeDataModule] = {}

    def _fake_load(cfg, ckpt_path, splits_path, fold, device, **kwargs):
        dm = _FakeDataModule(batches_for_fold(int(fold)))
        loaders[int(fold)] = dm
        return _StubLit(), dm, None

    monkeypatch.setattr(module, "pick_max_r2_ckpt", lambda d: d / "best-fake.ckpt")
    monkeypatch.setattr(module, "load_fold_model_and_val_batches", _fake_load)
    monkeypatch.setattr(
        module, "_seaad_val_batches",
        lambda args, cfg, fold, cache=None: list(batches_for_fold(int(fold))),
    )
    monkeypatch.setattr(module, "_ResDecCompositeWrapper", _FakeWrapper)
    if module is ig_mod:
        # The SEA-AD path now selects the CHUNKED wrapper, because the args fixture pins the
        # producer's own chunk default instead of the None that chose a whole-roster encoder
        # no CLI invocation can reach. Faked for the same reason the un-chunked wrapper is:
        # THIS FILE OWNS THE SHUFFLE SEAM, and the chunked encoder is owned by
        # test_captum_chunked_encoder, which drives the REAL one against a real head. Leaving
        # it real here would make every seaad seam test depend on a stub encoder rich enough
        # to run `forward_encoder_only`, so a defect in that stub would fail tests about
        # shuffling.
        monkeypatch.setattr(module, "_ChunkedEncoderCompositeWrapper", _FakeChunkedWrapper)
    monkeypatch.setattr(module, "IntegratedGradients", _FakeAttributor)
    monkeypatch.setattr(
        module, "_load_gene_names", lambda precomputed_dir, n_genes: (_GENE_NAMES, True)
    )
    if module is gs_mod:
        monkeypatch.setattr(module, "_BatchTilingWrapper", _FakeWrapper)
        monkeypatch.setattr(module, "GradientShap", _FakeAttributor)
        monkeypatch.setattr(module, "NoiseTunnel", _FakeAttributor)
        monkeypatch.setattr(module, "git_sha", lambda root: "deadbeef")
    return loaders


class _FakeDataModule:
    """Records the keyword arguments each ``val_dataloader`` call was built with.

    The real datamodule takes a ``pin_memory`` override there, so the keywords are the
    only place the caller's choice of host-allocation attribute survives: the object it
    gets back is a loader either way.
    """

    def __init__(self, batches):
        self.batches = list(batches)
        self.loader = _CountingIterable(self.batches)
        self.val_dataloader_kwargs: list[dict] = []

    def val_dataloader(self, **kwargs):
        self.val_dataloader_kwargs.append(dict(kwargs))
        return self.loader


def _ig_attributions(out_dir):
    return np.load(out_dir / "composite_attributions.npz", allow_pickle=True)


# --------------------------------------------------------------------------- #
# 1. the observed arm is passed through, unmaterialised and unmodified
# --------------------------------------------------------------------------- #
def test_none_passes_the_loader_through_without_materialising_it():
    """The deployed ROSMAP arm must keep its streaming memory profile."""
    loader = _CountingIterable(_ig_fold_batches(0))

    out = ig_mod.apply_input_shuffle(loader, INPUT_SHUFFLE_NONE, fold=0)

    assert out is loader
    assert loader.n_iters == 0


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_kind_materialises_the_loader_exactly_once(kind):
    """``shuffle_chunk_batches`` needs a Sequence; iterating a loader twice is not one."""
    loader = _CountingIterable(_ig_fold_batches(0))

    out = ig_mod.apply_input_shuffle(loader, kind, fold=0)

    assert loader.n_iters == 1
    assert isinstance(out, list)


def _attributed_pseudobulk(monkeypatch, tmp_path, kind: str) -> tuple[list, list]:
    """Run one fold and return ``(what the loader held, what the wrapper received)``."""
    loaders = _install_fakes(monkeypatch, ig_mod, _ig_fold_batches)
    seen: list[dict] = []

    class _Recording(_FakeWrapper):
        def set_fixed_inputs(self, batch):
            seen.append(batch)
            super().set_fixed_inputs(batch)

    monkeypatch.setattr(ig_mod, "_ResDecCompositeWrapper", _Recording)
    ig_mod.attribute_one_fold(
        _ig_args(tmp_path, input_shuffle=kind), 0, torch.device("cpu"),
    )
    return loaders[0].batches, [b["pseudobulk"] for b in seen]


def test_none_hands_the_wrapper_the_loaders_own_tensor_objects(monkeypatch, tmp_path):
    """Unchanged means unchanged: the same tensor OBJECT, not merely equal values.

    This is a CPU input-batch assertion taken before any attribution work, so object
    identity is both achievable and the strongest statement available. ``.to(cpu)``
    and ``.float()`` on a cpu float32 tensor return the tensor itself, so the object
    that reaches the wrapper on the observed arm is the one the loader yielded.
    """
    held, received = _attributed_pseudobulk(monkeypatch, tmp_path, INPUT_SHUFFLE_NONE)

    assert len(received) == len(held) == 1
    assert received[0] is held[0]["pseudobulk"]


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_arm_hands_the_wrapper_a_replaced_tensor(monkeypatch, tmp_path, kind):
    """The counterpart that gives the identity assertion above its teeth."""
    held, received = _attributed_pseudobulk(monkeypatch, tmp_path, kind)

    assert len(received) == len(held) == 1
    assert received[0] is not held[0]["pseudobulk"]
    assert not torch.equal(received[0], held[0]["pseudobulk"])


# --------------------------------------------------------------------------- #
# 2. each kind reaches the pinned primitive with a fold-index seed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cohort", _COHORTS)
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_each_kind_calls_the_pinned_primitive_with_the_fold_index_seed(
    monkeypatch, tmp_path, kind, module, cohort
):
    """Single-slot primitive, ``seed=fold``, once per fold.

    Run on both cohorts because the seam sits AFTER the batch-source branch, so the
    seaad path reaches it through a different source and 10 of the 11 pilot roots are
    seaad.
    """
    _install_fakes(monkeypatch, module, _batches_for(module, cohort))

    calls: list[tuple[str, int, int]] = []

    def _spy(chunk_batches, shuffle_kind, *, seed):
        calls.append((shuffle_kind, seed, len(chunk_batches)))
        return shuffle_chunk_batches(chunk_batches, shuffle_kind, seed=seed)

    # Both producers route through the IG module's helper, so this one patch covers
    # both and pins that they share it.
    monkeypatch.setattr(ig_mod, "shuffle_chunk_batches", _spy)

    args = _cohort_args(module, tmp_path, cohort, input_shuffle=kind)
    assert module.main(args) == 0

    expected_n_batches = 1 if module is ig_mod else _N_DONORS_PER_FOLD
    assert calls == [(kind, fold, expected_n_batches) for fold in range(_N_FOLDS)]


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_two_seeds_produce_two_different_shuffles(kind):
    """The call spy above is the only thing standing between a fold-index seed and a
    CONSTANT one, and a spy asserts the argument rather than its effect.

    A constant seed hands every fold the identical permutation matrix or standardised
    draw, which is the exact defect ``shuffle_chunk_batches``' own docstring warns about
    (``structural_floor.py:275-278``): the floor's sampling spread is understated because
    one shuffle is replicated across the roster instead of five being drawn. That reads
    as a tighter floor, not as an error. Asserted on the VALUES, with no mock involved.
    """
    batches = _ig_fold_batches(0)

    first = ig_mod.apply_input_shuffle(batches, kind, fold=0)
    second = ig_mod.apply_input_shuffle(batches, kind, fold=1)

    first_pb = torch.cat([b["pseudobulk"] for b in first])
    second_pb = torch.cat([b["pseudobulk"] for b in second])
    assert not torch.equal(first_pb, second_pb)
    # And neither is the observed input, so "different" is not two no-ops disagreeing.
    observed = torch.cat([b["pseudobulk"] for b in batches])
    assert not torch.equal(first_pb, observed)
    assert not torch.equal(second_pb, observed)


# --------------------------------------------------------------------------- #
# 3. a shuffled run reports a DIFFERENT attribution than the observed one
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_ig_shuffled_run_differs_from_the_observed_run(monkeypatch, tmp_path, kind):
    """A floor arm that returned the observed value would read as input_driven = 0."""
    _install_fakes(monkeypatch, ig_mod, _ig_fold_batches)

    observed_root = tmp_path / "captum_ig"
    assert ig_mod.main(_ig_args(observed_root)) == 0
    assert ig_mod.main(_ig_args(observed_root, input_shuffle=kind)) == 0

    shuffled_root = tmp_path / f"captum_ig_shuffle_{kind}"
    observed = _ig_attributions(observed_root)
    shuffled = _ig_attributions(shuffled_root)

    # Same rows, same donors, same schema: only the VALUES may move.
    assert list(observed["subject_ids"]) == list(shuffled["subject_ids"])
    assert observed["attributions"].shape == shuffled["attributions"].shape
    assert not np.array_equal(observed["attributions"], shuffled["attributions"])

    # And the difference must survive into the REPORTED statistic, which is what
    # the concordance and its floor are computed from.
    obs_summary = json.loads(
        (observed_root / "composite_attribution_summary.json").read_text()
    )
    shuf_summary = json.loads(
        (shuffled_root / "composite_attribution_summary.json").read_text()
    )

    def _per_ct(summary):
        return {
            ct: [g["mean_abs_attribution"] for g in genes]
            for ct, genes in summary["top_genes_per_cell_type"].items()
        }

    assert _per_ct(obs_summary) != _per_ct(shuf_summary)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_gs_shuffled_run_differs_from_the_observed_run(monkeypatch, tmp_path, kind):
    """The same guard on the GradientSHAP + SmoothGrad producer, both methods."""
    _install_fakes(monkeypatch, gs_mod, _gs_fold_batches)

    observed_root = tmp_path / "captum_robustness"
    assert gs_mod.main(_gs_args(observed_root)) == 0
    assert gs_mod.main(_gs_args(observed_root, input_shuffle=kind)) == 0

    shuffled_root = tmp_path / f"captum_robustness_shuffle_{kind}"
    for npz_name in ("gradientshap_attributions.npz", "smoothgrad_attributions.npz"):
        observed = np.load(observed_root / npz_name, allow_pickle=True)
        shuffled = np.load(shuffled_root / npz_name, allow_pickle=True)
        assert list(observed["subject_ids"]) == list(shuffled["subject_ids"])
        assert not np.array_equal(
            observed["attributions"], shuffled["attributions"]
        ), npz_name


# --------------------------------------------------------------------------- #
# 4. the arm directory carries the shuffle name
# --------------------------------------------------------------------------- #
def test_the_observed_arm_keeps_the_out_dir_it_was_given(tmp_path):
    base = tmp_path / "captum_ig"
    assert ig_mod.shuffle_arm_out_dir(base, INPUT_SHUFFLE_NONE) == base


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_arm_is_a_suffixed_sibling_directory(tmp_path, kind):
    """A SIBLING directory, never a nested one, never a filename suffix."""
    base = tmp_path / "captum_ig"
    arm = ig_mod.shuffle_arm_out_dir(base, kind)
    assert arm == tmp_path / f"captum_ig_shuffle_{kind}"
    assert arm.parent == base.parent


def test_an_unknown_kind_is_refused_by_the_arm_resolver(tmp_path):
    """Unreachable from the CLI, where argparse ``choices`` filters first, so this
    branch exists for the programmatic caller and is only covered here."""
    with pytest.raises(ValueError, match="unknown input shuffle kind"):
        ig_mod.shuffle_arm_out_dir(tmp_path / "captum_ig", "donor_axis")


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
@pytest.mark.parametrize(
    ("method", "subdir"),
    [("ig", "captum_ig"),
     ("gradientshap", "captum_robustness"),
     ("smoothgrad", "captum_robustness")],
)
def test_the_producer_and_the_consumer_agree_on_the_arm_directory_name(
    tmp_path, kind, method, subdir
):
    """The producer WRITES an arm directory and the consumer RESOLVES one, and neither
    may import the other, so both call ``inputs.shuffle_arm_dir_name``, the single home
    of the arm-naming convention. This compares the two ENDS through the paths they
    actually build, so a divergence, whether from a restated local copy or from one end
    resolving against the wrong base, fails here rather than as an empty read across 99
    candidate files."""
    produced = ig_mod.shuffle_arm_out_dir(tmp_path / subdir, kind)
    resolved = consumer_mod.summary_path(tmp_path, method, shuffle=kind).parent

    assert produced.name == resolved.name
    assert produced == resolved


def test_the_three_arms_write_to_three_directories(monkeypatch, tmp_path):
    """One arm must not be able to overwrite another's summary."""
    _install_fakes(monkeypatch, ig_mod, _ig_fold_batches)
    base = tmp_path / "captum_ig"

    written: dict[str, str] = {}
    for kind in (INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS):
        assert ig_mod.main(_ig_args(base, input_shuffle=kind)) == 0
        arm = ig_mod.shuffle_arm_out_dir(base, kind)
        written[kind] = (arm / "composite_attribution_summary.json").read_text()

    assert base.is_dir()
    for kind in SHUFFLE_KINDS:
        assert (tmp_path / f"captum_ig_shuffle_{kind}").is_dir()
    assert len(set(written.values())) == 3


def test_a_shuffle_arm_does_not_create_the_observed_directory(monkeypatch, tmp_path):
    """The observed ROSMAP artifact must not be touched by a floor run."""
    _install_fakes(monkeypatch, ig_mod, _ig_fold_batches)
    base = tmp_path / "captum_ig"

    assert ig_mod.main(_ig_args(base, input_shuffle="gene_axis")) == 0

    assert not base.exists()
    assert (tmp_path / "captum_ig_shuffle_gene_axis").is_dir()


# --------------------------------------------------------------------------- #
# 5. the equality pin the single-slot choice rests on
# --------------------------------------------------------------------------- #
def _multi_slot_batches(dtype: torch.dtype) -> list[dict]:
    """A DEPLOYED-shape ROSMAP roster: several active region slots per donor row.

    Split over two batches so the concatenate-shuffle-slice path is exercised, and
    with a DIFFERENT active-slot pattern per row so a shuffle that ignored
    ``region_mask`` could not accidentally agree.
    """
    rng = np.random.default_rng(7)
    n = 6
    pb = torch.as_tensor(rng.normal(size=(n, _N_CT, _N_GENES)), dtype=dtype)
    mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
    for i in range(n):
        mask[i, 0] = True
        mask[i, 1 + (i % (N_REGIONS - 1))] = True
    rpb = torch.as_tensor(
        rng.normal(size=(n, N_REGIONS, _N_CT, _N_GENES)), dtype=dtype,
    ) * mask.to(dtype)[:, :, None, None]
    out, start = [], 0
    for size in (2, 4):
        out.append({
            "pseudobulk": pb[start : start + size].clone(),
            "region_pseudobulk": rpb[start : start + size].clone(),
            "region_mask": mask[start : start + size].clone(),
        })
        start += size
    return out


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_single_slot_and_multi_slot_shared_agree_on_pseudobulk(kind, seed):
    """The premise for using the SINGLE-slot primitive on a multi-slot ROSMAP batch.

    The committed occlusion floor branches to
    ``shuffle_chunk_batches_multi_slot(..., scheme="shared")`` on ROSMAP
    (``run_structural_floor.py:398-404``). The gradient wrapper reads only
    ``pseudobulk``, so the gradient floors may use the single-slot function on both
    cohorts PROVIDED the two agree on that array. Pure numpy, one seeded
    ``default_rng``, same draw order, and the deployed container dtype is float32
    (``src/data/collate.py:262,371``), so exact equality is the right assertion.
    """
    single = shuffle_chunk_batches(
        _multi_slot_batches(torch.float32), kind, seed=seed,
    )
    multi = shuffle_chunk_batches_multi_slot(
        _multi_slot_batches(torch.float32), kind, scheme="shared", seed=seed,
    )
    single_pb = torch.cat([b["pseudobulk"] for b in single])
    multi_pb = torch.cat([b["pseudobulk"] for b in multi])
    assert torch.equal(single_pb, multi_pb)
    # A shuffle that was a no-op would trivially satisfy the equality above.
    observed = torch.cat([b["pseudobulk"] for b in _multi_slot_batches(torch.float32)])
    assert not torch.equal(single_pb, observed)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_the_two_primitives_agree_to_float64_rounding_in_a_float64_container(kind):
    """The same pin in float64, where ``marginal_matched`` is equal only to rounding.

    ``shuffle_marginal_matched`` takes the standard deviation of its draw AFTER
    centring it in place (``structural_floor.py:180-181``) while ``_standardize``
    takes it BEFORE (``:365-366``). The two are algebraically the same quantity and
    differ by one to two ulp of float64, which the deployed float32 container
    absorbs entirely (the test above). Pinned here so the difference is a recorded
    fact rather than something a future float64 caller rediscovers as a failure.

    The measured disagreement is 6.66e-16 max absolute on this toy fixture and
    1.776e-15 at deployed shapes (31 cell types x 4785 genes), both on UNIT-SCALE
    standard-normal data. ``atol=1e-14`` therefore assumes that scale: it is an
    absolute tolerance, so data an order of magnitude larger would need a
    correspondingly larger one, and ``rtol=1e-12`` is what carries the check where
    values are not near zero.
    """
    single = shuffle_chunk_batches(
        _multi_slot_batches(torch.float64), kind, seed=1,
    )
    multi = shuffle_chunk_batches_multi_slot(
        _multi_slot_batches(torch.float64), kind, scheme="shared", seed=1,
    )
    single_pb = torch.cat([b["pseudobulk"] for b in single]).numpy()
    multi_pb = torch.cat([b["pseudobulk"] for b in multi]).numpy()
    np.testing.assert_allclose(single_pb, multi_pb, rtol=1e-12, atol=1e-14)
    # A shuffle that was a no-op would trivially satisfy the closeness above, and this
    # test was verified to stay green with both primitives stubbed to identity.
    observed = torch.cat(
        [b["pseudobulk"] for b in _multi_slot_batches(torch.float64)]
    ).numpy()
    assert not np.array_equal(single_pb, observed)


# --------------------------------------------------------------------------- #
# 6. the wrapper pin that keeps test 5 sufficient
# --------------------------------------------------------------------------- #
def test_set_fixed_inputs_does_not_cache_region_pseudobulk():
    """``forward`` rebuilds the region tensor from its pseudobulk argument.

    That is why shuffling ``pseudobulk`` alone shuffles the whole attributed
    function, and therefore why the single-slot primitive's disagreement with the
    multi-slot one on ``region_pseudobulk`` does not matter here. Caching
    ``region_pseudobulk`` would silently reintroduce un-shuffled real structure into
    the floor.
    """
    pseudobulk = _fold_pseudobulk(0)
    batch = _one_batch(_fold_donors(0), pseudobulk)
    # ``_d_metadata`` is the only attribute the constructor reads, so a stub stands in
    # for the Lightning module and keeps this test free of a checkpoint.
    lit_module: Any = _StubLit()
    wrapper = ig_mod._ResDecCompositeWrapper(lit_module)

    wrapper.set_fixed_inputs(batch)

    assert "region_pseudobulk" not in wrapper._fixed_kwargs
    # Also catch it being cached under some other key.
    assert not any(
        v is batch["region_pseudobulk"]
        for v in wrapper._fixed_kwargs.values()
        if torch.is_tensor(v)
    )


# --------------------------------------------------------------------------- #
# 7. the summary stamps carry the real kind and seed rule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cohort", _COHORTS)
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_ig_summary_stamps_the_real_kind_and_seed_rule(
    monkeypatch, tmp_path, kind, cohort
):
    _install_fakes(monkeypatch, ig_mod, _batches_for(ig_mod, cohort))
    base = tmp_path / "captum_ig"

    assert ig_mod.main(_cohort_args(ig_mod, base, cohort, input_shuffle=kind)) == 0

    summary = json.loads(
        (ig_mod.shuffle_arm_out_dir(base, kind) / "composite_attribution_summary.json")
        .read_text()
    )
    assert set(summary) == _summary_keys(cohort, encoder_chunked=True)
    assert summary["input_shuffle"] == kind
    assert summary["shuffle_seed_rule"] == _SEED_RULE
    assert summary["cohort"] == cohort
    assert summary["region"] == ("MTG" if cohort == "seaad" else None)
    # A floor arm changes the VALUES, never the npz key set.
    npz = _ig_attributions(ig_mod.shuffle_arm_out_dir(base, kind))
    assert set(npz.files) == _npz_keys(cohort)


@pytest.mark.parametrize("cohort", _COHORTS)
def test_ig_observed_summary_still_stamps_none_and_no_seed_rule(
    monkeypatch, tmp_path, cohort
):
    _install_fakes(monkeypatch, ig_mod, _batches_for(ig_mod, cohort))
    base = tmp_path / "captum_ig"

    assert ig_mod.main(_cohort_args(ig_mod, base, cohort)) == 0

    summary = json.loads((base / "composite_attribution_summary.json").read_text())
    assert set(summary) == _summary_keys(cohort, encoder_chunked=True)
    assert summary["input_shuffle"] == INPUT_SHUFFLE_NONE == "none"
    assert summary["shuffle_seed_rule"] is None
    npz = np.load(base / "composite_attributions.npz", allow_pickle=True)
    assert set(npz.files) == _npz_keys(cohort)


@pytest.mark.parametrize("cohort", _COHORTS)
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_gs_summaries_stamp_the_real_kind_and_seed_rule(
    monkeypatch, tmp_path, kind, cohort
):
    _install_fakes(monkeypatch, gs_mod, _batches_for(gs_mod, cohort))
    base = tmp_path / "captum_robustness"

    assert gs_mod.main(_cohort_args(gs_mod, base, cohort, input_shuffle=kind)) == 0

    arm = gs_mod.shuffle_arm_out_dir(base, kind)
    for name in (
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ):
        summary = json.loads((arm / name).read_text())
        assert set(summary) == _summary_keys(cohort, sampling_arm=True), name
        assert summary["input_shuffle"] == kind, name
        assert summary["shuffle_seed_rule"] == _SEED_RULE, name
    comparison = json.loads((arm / "attribution_methods_comparison.json").read_text())
    assert comparison["input_shuffle"] == kind


@pytest.mark.parametrize("cohort", _COHORTS)
def test_gs_observed_summaries_still_stamp_none(monkeypatch, tmp_path, cohort):
    _install_fakes(monkeypatch, gs_mod, _batches_for(gs_mod, cohort))
    base = tmp_path / "captum_robustness"

    assert gs_mod.main(_cohort_args(gs_mod, base, cohort)) == 0

    for name in (
        "gradientshap_attribution_summary.json",
        "smoothgrad_attribution_summary.json",
    ):
        summary = json.loads((base / name).read_text())
        assert summary["input_shuffle"] == INPUT_SHUFFLE_NONE
        assert summary["shuffle_seed_rule"] is None
    comparison = json.loads(
        (base / "attribution_methods_comparison.json").read_text()
    )
    assert comparison["input_shuffle"] == INPUT_SHUFFLE_NONE


# --------------------------------------------------------------------------- #
# 8. the materialised arm's loader is not page-locked
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("module", [ig_mod, gs_mod])
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_arm_builds_the_rosmap_val_loader_unpinned(
    monkeypatch, tmp_path, kind, module
):
    """A materialised fold must not page-lock all of its batches at once.

    ``apply_input_shuffle`` drains the loader into a list on a shuffle arm, so under the
    configured pinning the whole fold sits in page-locked host memory simultaneously and
    charges one process's locked-memory limit for the duration. The arm gains nothing
    from it: each batch is consumed once and its copy to the device overlaps with
    nothing.
    """
    loaders = _install_fakes(monkeypatch, module, _batches_for(module, "rosmap"))
    base = tmp_path / "arm"

    assert module.main(_cohort_args(module, base, "rosmap", input_shuffle=kind)) == 0

    assert sorted(loaders) == list(range(_N_FOLDS))
    for fold in range(_N_FOLDS):
        assert loaders[fold].val_dataloader_kwargs == [{"pin_memory": False}]


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_observed_arm_keeps_the_configured_pinning(monkeypatch, tmp_path, module):
    """The deployed arm streams one batch at a time and passes no override.

    It reaches the datamodule exactly as it always did, so the pinning it runs under
    stays a property of the configuration rather than of this seam.
    """
    loaders = _install_fakes(monkeypatch, module, _batches_for(module, "rosmap"))
    base = tmp_path / "arm"

    assert module.main(_cohort_args(module, base, "rosmap")) == 0

    assert sorted(loaders) == list(range(_N_FOLDS))
    for fold in range(_N_FOLDS):
        assert loaders[fold].val_dataloader_kwargs == [{}]


# --------------------------------------------------------------------------- #
# the flag itself
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_flag_defaults_to_none_and_accepts_exactly_the_pinned_kinds(module):
    parser = module.build_parser()
    assert parser.parse_args([]).input_shuffle == INPUT_SHUFFLE_NONE
    for kind in SHUFFLE_KINDS:
        assert parser.parse_args(["--input-shuffle", kind]).input_shuffle == kind
    with pytest.raises(SystemExit):
        parser.parse_args(["--input-shuffle", "donor_axis"])


# --------------------------------------------------------------------------- #
# 8. the SEA-AD cases run the CHUNKED encoder, the only one the CLI can select
# --------------------------------------------------------------------------- #
def test_the_seaad_path_runs_the_chunked_encoder_the_cli_always_selects(
    monkeypatch, tmp_path
):
    """THE DEFECT THIS NAMES: these seaad cases used to run the whole-roster encoder.

    ``seaad_encoder_chunk_size`` reads the dest through ``getattr(args, ..., None)``, so a
    hand-built Namespace omitting it selected an un-chunked path that NO CLI invocation of
    this producer can reach, because the flag's CLI default is
    ``SEAAD_ENCODER_CHUNK_DEFAULT``. Every seaad test in this file was therefore covering a
    configuration production never runs.

    ASSERTED ON THE WRAPPER, not only on the stamp. ``encoder_chunk_size`` is stamped from
    the same function that gates the path, so it is a fair proxy, but a stamp is a number a
    summary carries and the claim here is that a different CODE PATH executed. The spy is
    what makes that observable, exactly as ``test_captum_chunked_encoder`` asserts the
    ROSMAP path does NOT construct it.
    """
    spy_constructed: list[int] = []

    class _CountingChunked(_FakeChunkedWrapper):
        def __init__(self, lit_module, chunk_batches, *, region):
            super().__init__(lit_module, chunk_batches, region=region)
            spy_constructed.append(len(chunk_batches))

    _install_fakes(monkeypatch, ig_mod, _batches_for(ig_mod, "seaad"))
    # AFTER _install_fakes, which installs the plain fake chunked wrapper; this replaces it
    # with the counting subclass. Installing it first would be silently overwritten.
    monkeypatch.setattr(ig_mod, "_ChunkedEncoderCompositeWrapper", _CountingChunked)
    base = tmp_path / "captum_ig"

    assert ig_mod.main(_cohort_args(ig_mod, base, "seaad")) == 0

    summary = json.loads((base / "composite_attribution_summary.json").read_text())
    # The value, not merely the key: None is what the old fixture produced and it is the
    # value that selects the un-chunked branch.
    assert summary["encoder_chunk_size"] == ig_mod.SEAAD_ENCODER_CHUNK_DEFAULT
    assert summary["encoder_chunk_size"] is not None
    # The path: the chunked wrapper was actually built, once per fold.
    assert spy_constructed, (
        "the chunked encoder wrapper was never constructed, so this seaad run took the "
        "whole-roster path the CLI cannot select"
    )


def test_the_rosmap_path_still_gets_the_deployed_multi_slot_batch():
    """The SEA-AD single-slot batch must not have quietly become the ROSMAP one too.

    ``_region_path`` is multi-slot ON PURPOSE: it is the deployed ROSMAP val-batch shape,
    and ``structural_floor.region_path_matches_pseudobulk`` rejects it, which is what makes
    the shuffle seam worth testing against it. A change that made every batch single-slot
    to satisfy the chunked encoder would delete that coverage silently, so the two regimes
    are pinned apart here.
    """
    pb = _fold_pseudobulk(0)
    rosmap = _one_batch(_fold_donors(0, "rosmap"), pb)
    seaad = _one_batch(_fold_donors(0, "seaad"), pb, single_slot=True)

    assert rosmap["region_mask"].sum(dim=1).unique().tolist() == [2]
    assert seaad["region_mask"].sum(dim=1).unique().tolist() == [1]
