"""The run-efficiency round on the two gradient-trio attribution producers.

Task 3 runs a 99-job grid (3 methods x 11 roots x 3 arms), so every per-fold cost is
paid five times per job and 495 times over the grid. Three properties are pinned here,
plus the measurement the gate needs.

1. THE SEA-AD REGION BATCHES ARE BUILT ONCE PER RUN, not once per fold. Only
   ``age_mean`` / ``age_std`` (the ROSMAP fold-train age stats) enter
   ``build_seaad_region_batch`` fold-dependently, and they reach exactly one output,
   the ``[B, 8]`` FiLM metadata vector (``batch_provider.py:376-378``). Everything else
   is fold-invariant and was being re-read from disk once per fold, 3.1 GB for MTG
   alone, on a shared filesystem.

   The hoist must not change a number, so the equality test compares, fold by fold, the
   hoisted batches against a fresh per-fold rebuild, which is what the code did before.
   The defect the refactor could introduce is reusing ONE fold's metadata for every
   fold, and no schema check would catch it: the batch stays well-formed and the FiLM
   vector is merely stale. That is what the equality test is aimed at, and what its
   mutation probe (make ``for_fold`` ignore its age stats) was verified to fail on.

2. CHUNKING THE ROSTER DOES NOT CHANGE WHAT THE STRUCTURAL-FLOOR SHUFFLE PRODUCES.
   ``shuffle_chunk_batches`` deliberately shuffles across the CONCATENATED roster and
   slices back (``structural_floor.py:277-297``), because a per-batch shuffle would
   mis-scope ``marginal_matched``'s moments and replicate one draw across the roster.
   The two producers already hand it different batchings of the same roster, one batch
   for the roster (IG) versus one batch per donor (GradientSHAP), so this invariance is
   load-bearing today rather than only for a future chunking.

3. THE ATTRIBUTED FUNCTION IS BATCH-COMPOSITION DEPENDENT, which is why the IG SEA-AD
   path batches the region roster WHOLE and why splitting it is a method change rather
   than a memory tweak. Pinned on the real head so the constraint is a measured fact in
   the repo rather than a comment.

Only the tests marked with the substrate skip touch disk; the rest are GPU-free and
disk-free, with the checkpoint load, the cohort and the batch provider faked.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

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
from src.analysis.replication.seaad_batch import build_seaad_metadata_vector
from src.analysis.whole_model.batch_provider import (
    DEFAULT_CELL_TENSORS_ROOT,
    DEFAULT_LIANA_ROOT,
    DEFAULT_PSEUDOBULK_ROOT,
    build_seaad_region_batch,
)
from src.analysis.whole_model.structural_floor import (
    SHUFFLE_KINDS,
    shuffle_chunk_batches,
)
from src.data.constants import N_REGIONS

_N_CT, _N_GENES = 2, 4
_N_FOLDS = 5
_ROSTER = ["dA", "dB", "dC", "dD", "dE", "dF", "dG"]
# Per-fold ROSMAP train age stats. DIFFERENT per fold on purpose: identical stats would
# make the metadata fold-invariant too, and the equality test would then pass for an
# implementation that never refreshed it. The mean and the sd move by different factors
# because a proportional pair maps some ages to the SAME z-score in every fold, which is
# a fixture coincidence, not a property of the code under test.
_FOLD_AGE_STATS = {f: (80.0 + 3.0 * f, 5.0 + f) for f in range(_N_FOLDS)}


# --------------------------------------------------------------------------- #
# fakes: a cohort and a batch provider that reproduce the real metadata wiring
# --------------------------------------------------------------------------- #
class _FakeCohort:
    """Exposes exactly what the batch build and the per-fold metadata refresh read.

    ``covariates`` carries a NaN age so the refresh is exercised on the missing-value
    branch of ``build_seaad_metadata_vector`` as well as the z-scored one.
    """

    def __init__(self, region: str) -> None:
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        return cls(region)

    def outcome(self, name):
        return pd.Series(np.zeros(len(_ROSTER)), index=list(_ROSTER))

    def covariates(self):
        sex = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        age = np.array([70.0, 82.5, 91.0, np.nan, 66.0, 78.0, 88.5])
        return pd.DataFrame({"sex": sex, "age": age}, index=list(_ROSTER))


def _donor_pseudobulk(donor: str) -> torch.Tensor:
    """A fixed per-donor ``[C, G]`` signature, so donors stay distinguishable."""
    rng = np.random.default_rng(abs(hash(donor)) % (2**32))
    return torch.as_tensor(rng.normal(size=(_N_CT, _N_GENES)), dtype=torch.float32)


class _RecordingProvider:
    """Stands in for ``build_seaad_region_batch``, recording every build.

    Reproduces the real provider's metadata wiring EXACTLY (the real builder, over the
    same cohort covariates, reindexed to the batch's donors), because that wiring is
    what the hoist reimplements. Every other key is a fold-invariant per-donor
    signature, which is what makes "the hoist changed nothing" a claim about real
    content rather than a comparison of two constants.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, region, cohort, *, donors, age_mean, age_std,
                 metadata_mode="faithful"):
        self.calls.append(list(donors))
        covariates = cohort.covariates().reindex(donors)
        metadata = build_seaad_metadata_vector(
            covariates["sex"].to_numpy(dtype=float),
            covariates["age"].to_numpy(dtype=float),
            age_mean, age_std, mode=metadata_mode,
        )
        pseudobulk = torch.stack([_donor_pseudobulk(d) for d in donors])
        return {
            "subject_ids": list(donors),
            "pseudobulk": pseudobulk,
            "metadata": torch.as_tensor(metadata, dtype=torch.float32),
            "cell_type_mask": torch.ones(len(donors), _N_CT, dtype=torch.bool),
        }


def _install_seaad_fakes(monkeypatch, module) -> _RecordingProvider:
    """Fake the cohort, the splits and the age stats; keep the seam itself real."""
    provider = _RecordingProvider()
    monkeypatch.setattr(module, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(module, "build_seaad_region_batch", provider)
    monkeypatch.setattr(
        module, "load_splits",
        lambda path: {"folds": [{"train": [f"fold{f}"]} for f in range(_N_FOLDS)]},
    )
    monkeypatch.setattr(
        module, "compute_age_stats_from_training",
        lambda csv, ids: _FOLD_AGE_STATS[int(str(ids[0]).removeprefix("fold"))],
    )
    return provider


def _seaad_args(**overrides) -> argparse.Namespace:
    """DELIBERATELY NARROW, and not a candidate for parser derivation.

    ``_seaad_val_batches`` reads ``splits_path`` and ``region`` and nothing else, by
    plain attribute access rather than a defaulting ``getattr``; the other three fields
    are read by the callers exercised alongside it. Naming only those makes the helper's
    contract the thing this fixture states. Deriving the producer's full namespace here
    would add twenty-one dests the code under test never touches, and would convert a
    newly-read dest from a loud ``AttributeError`` into a silently-defaulted value.
    """
    base = {
        "splits_path": "outputs/splits.json",
        "region": "MTG",
        "cohort": "seaad",
        "internal_batch_size": 4,
        "attribution_batch_size": 1,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _cfg() -> SimpleNamespace:
    """The one field ``_seaad_val_batches`` reads off the merged config."""
    return SimpleNamespace(data=SimpleNamespace(metadata_path="/nonexistent"))


def _concat(batches: list[dict], key: str) -> torch.Tensor:
    """One key's rows over a whole batch list, in batch order."""
    return torch.cat([b[key] for b in batches])


def _assert_batch_lists_equal(actual: list[dict], expected: list[dict]) -> None:
    """Every key of every batch, by value, with tensors compared exactly."""
    assert len(actual) == len(expected)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert set(a) == set(b), i
        for key in a:
            if torch.is_tensor(a[key]):
                assert torch.equal(a[key], b[key]), (i, key)
            else:
                assert a[key] == b[key], (i, key)


# --------------------------------------------------------------------------- #
# 1. the hoist yields, fold by fold, what the per-fold rebuild yielded
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_hoisted_batches_equal_the_per_fold_rebuild(monkeypatch, module):
    """The refactor must not change a number, on either producer.

    ``cache=None`` IS the pre-change behaviour (build the whole region from disk for
    this fold), so it is the reference the hoisted path is held to.
    """
    provider = _install_seaad_fakes(monkeypatch, module)
    args, cfg = _seaad_args(), _cfg()

    rebuilt = {
        fold: module._seaad_val_batches(args, cfg, fold) for fold in range(_N_FOLDS)
    }
    provider.calls.clear()
    cache: dict = {}
    hoisted = {
        fold: module._seaad_val_batches(args, cfg, fold, cache=cache)
        for fold in range(_N_FOLDS)
    }

    for fold in range(_N_FOLDS):
        _assert_batch_lists_equal(hoisted[fold], rebuilt[fold])
    # The equality above is only meaningful if the metadata really does move per fold.
    # Compared over the whole roster: a donor with a missing age carries the same
    # missing-flag row in every fold, so a single-donor check can be vacuous.
    assert not torch.equal(
        _concat(hoisted[0], "metadata"), _concat(hoisted[1], "metadata"),
    )


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_region_is_built_once_for_the_whole_fold_loop(monkeypatch, module):
    """The point of the hoist: one build per region per RUN, not per fold.

    The per-fold rebuild is measured in the same test so the saving is a comparison
    rather than an assertion about an implementation detail.
    """
    provider = _install_seaad_fakes(monkeypatch, module)
    args, cfg = _seaad_args(), _cfg()

    for fold in range(_N_FOLDS):
        module._seaad_val_batches(args, cfg, fold)
    per_fold_builds = len(provider.calls)

    provider.calls.clear()
    cache: dict = {}
    for fold in range(_N_FOLDS):
        module._seaad_val_batches(args, cfg, fold, cache=cache)
    hoisted_builds = len(provider.calls)

    assert hoisted_builds * _N_FOLDS == per_fold_builds
    # And that one build still covered the WHOLE roster, in order: a cache that served
    # every fold from a partial build would also divide the build count by five.
    assert [donor for chunk in provider.calls for donor in chunk] == list(_ROSTER)


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_a_second_region_is_not_served_the_first_regions_batches(monkeypatch, module):
    """The cache is keyed by REGION. One process per region today, but a cache that
    ignored the key would serve MTG's donors for a DFC run with no shape error to
    show for it, because both are ``[B, 31, 4785]``."""
    provider = _install_seaad_fakes(monkeypatch, module)
    cfg = _cfg()
    cache: dict = {}

    module._seaad_val_batches(_seaad_args(region="MTG"), cfg, 0, cache=cache)
    builds_after_first = len(provider.calls)
    module._seaad_val_batches(_seaad_args(region="DFC"), cfg, 0, cache=cache)

    assert len(provider.calls) > builds_after_first
    assert set(cache) == {"MTG", "DFC"}


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_cached_batches_are_not_mutated_by_a_later_fold(monkeypatch, module):
    """Each fold gets its OWN batch dicts over the shared tensors, so holding fold 0's
    list while fold 1 runs cannot silently rewrite fold 0's FiLM vector."""
    _install_seaad_fakes(monkeypatch, module)
    args, cfg = _seaad_args(), _cfg()
    cache: dict = {}

    first = module._seaad_val_batches(args, cfg, 0, cache=cache)
    first_metadata = [b["metadata"].clone() for b in first]
    module._seaad_val_batches(args, cfg, 1, cache=cache)

    for batch, before in zip(first, first_metadata):
        assert torch.equal(batch["metadata"], before)


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_a_batch_without_a_metadata_key_is_refused(monkeypatch, module):
    """The refresh OVERWRITES the FiLM vector, so a provider that stopped emitting one
    would have the refresh silently ADD a key the rebuild never had."""
    _install_seaad_fakes(monkeypatch, module)
    monkeypatch.setattr(
        module, "build_seaad_region_batch",
        lambda region, cohort, **kwargs: {
            "subject_ids": list(kwargs["donors"]),
            "pseudobulk": torch.zeros(len(kwargs["donors"]), _N_CT, _N_GENES),
        },
    )

    with pytest.raises(KeyError, match="metadata"):
        module._seaad_val_batches(_seaad_args(), _cfg(), 0)


# --------------------------------------------------------------------------- #
# 2. the roster batching does not change the structural-floor draw
# --------------------------------------------------------------------------- #
def _roster_pseudobulk() -> torch.Tensor:
    rng = np.random.default_rng(11)
    return torch.as_tensor(
        rng.normal(size=(len(_ROSTER), _N_CT, _N_GENES)), dtype=torch.float32,
    )


def _batches_of(sizes: list[int]) -> list[dict]:
    """The same roster, in the same order, split into ``sizes``-sized batches.

    Carries the region path too: ``_apply_pseudobulk`` writes the shuffled values into
    each row's active region slot, so a chunking that changed the row-to-slot mapping
    would show up there rather than in ``pseudobulk``.
    """
    pseudobulk = _roster_pseudobulk()
    mask = torch.zeros(len(_ROSTER), N_REGIONS, dtype=torch.bool)
    for i in range(len(_ROSTER)):
        mask[i, i % N_REGIONS] = True
    region_pb = torch.zeros(len(_ROSTER), N_REGIONS, _N_CT, _N_GENES)
    region_pb[torch.arange(len(_ROSTER)), mask.long().argmax(dim=1)] = pseudobulk

    out, start = [], 0
    for size in sizes:
        stop = start + size
        out.append({
            "subject_ids": _ROSTER[start:stop],
            "pseudobulk": pseudobulk[start:stop].clone(),
            "region_pseudobulk": region_pb[start:stop].clone(),
            "region_mask": mask[start:stop].clone(),
        })
        start = stop
    assert start == len(_ROSTER)
    return out


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_the_shuffle_is_invariant_to_how_the_roster_is_batched(kind, seed):
    """The trap in any roster re-batching, and the reason it is safe here.

    ``shuffle_chunk_batches`` concatenates the roster, draws ONCE with
    ``default_rng(seed)``, then slices back by the original sizes, so the batching it
    is handed cannot reach the draw. If it could, the two producers would already
    disagree: IG hands it one batch for the roster and GradientSHAP one batch per
    donor. Pure numpy, seeded, CPU-only, so exact equality is the right assertion.

    The ragged tail is deliberate: ``[3, 3, 1]`` is what any chunk size that does not
    divide the roster produces, and a final short batch is where a moment rescoped to
    the batch would be most visible.
    """
    whole = shuffle_chunk_batches(_batches_of([len(_ROSTER)]), kind, seed=seed)
    chunked = shuffle_chunk_batches(_batches_of([3, 3, 1]), kind, seed=seed)

    assert torch.equal(_concat(whole, "pseudobulk"), _concat(chunked, "pseudobulk"))
    assert torch.equal(
        _concat(whole, "region_pseudobulk"), _concat(chunked, "region_pseudobulk"),
    )
    # A shuffle that was a no-op would satisfy both equalities trivially.
    assert not torch.equal(
        _concat(whole, "pseudobulk"), _concat(_batches_of([len(_ROSTER)]), "pseudobulk"),
    )


# --------------------------------------------------------------------------- #
# 3. why the IG SEA-AD roster stays one batch
# --------------------------------------------------------------------------- #
def test_the_attributed_head_is_batch_composition_dependent():
    """Splitting the roster changes the attributed function, so it is not a free knob.

    ``_ResDecCompositeWrapper.forward`` returns ``lit_module.head(z, metadata)``'s
    prediction, and every ResDec-MHE stage routes through ``NPTStage``, whose attention
    runs over the BATCH axis (``npt_stage.py:104-121``): a donor's ``f_hat_1`` depends on
    the donors co-batched with it. ``run_occlusion.py:331-335`` makes the same call
    explicitly on this cohort, chunking the ENCODER for memory while still running the
    head ONCE over the full roster so its deltas match a single full-roster forward.

    Measured here on the real head at small dims rather than asserted: the split moves
    the prediction by a fifth of the batch's own spread, which is not float noise.
    """
    from src.models.resdec_head.resdec_mhe_head import ResDecMHEHead

    torch.manual_seed(0)
    head = ResDecMHEHead(
        d_subject=16, d_metadata=8, n_heads=2, n_hc_streams=2, k_tabm=2,
        n_stages=1, use_diff_attn=False,
    ).eval()
    z, metadata = torch.randn(8, 16), torch.zeros(8, 8)

    with torch.no_grad():
        whole = head(z, metadata)["prediction"]
        split = torch.cat([
            head(z[:4], metadata[:4])["prediction"],
            head(z[4:], metadata[4:])["prediction"],
        ])

    assert (whole - split).abs().max() > 0.01 * whole.std()


@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_each_producer_keeps_the_roster_batching_it_had(monkeypatch, module):
    """IG batches the region roster WHOLE; GradientSHAP batches ONE donor per batch.

    Neither is arbitrary. IG's whole-roster batch is the co-batch context the test
    above shows the attributed function depends on. GradientSHAP's per-donor batch is
    forced by ``_make_gradient_shap_baselines``, which refuses a multi-subject batch
    because the input-stdev baseline scale would otherwise mix subjects.
    """
    provider = _install_seaad_fakes(monkeypatch, module)

    batches = module._seaad_val_batches(_seaad_args(), _cfg(), 0)

    expected = [list(_ROSTER)] if module is ig_mod else [[d] for d in _ROSTER]
    assert provider.calls == expected
    assert [b["subject_ids"] for b in batches] == expected


# --------------------------------------------------------------------------- #
# 4. the timing the Task-3 gate reads
# --------------------------------------------------------------------------- #
def test_the_timing_totals_sum_the_per_fold_records():
    timing = ig_mod.RunTiming()

    timing.record(0, load_seconds=1.5, attribute_seconds=4.0)
    timing.record(1, load_seconds=0.5, attribute_seconds=2.0)

    assert timing.summary_block() == {"load_seconds": 2.0, "attribute_seconds": 6.0}


def test_an_unrecorded_run_reports_zero_rather_than_dividing_by_it():
    """``main`` stamps the block whatever happened, and a fold loop that recorded
    nothing (every fold raised, or a test replaced the per-fold call) must not turn the
    load-share log into a ZeroDivisionError on the way out."""
    timing = ig_mod.RunTiming()

    timing.log_totals()

    assert timing.summary_block() == {"load_seconds": 0.0, "attribute_seconds": 0.0}


# --------------------------------------------------------------------------- #
# 5. the same equality, against the REAL provider and real SEA-AD tensors
# --------------------------------------------------------------------------- #
_REAL_REGION = "LEC"


def _substrate_present(region: str) -> bool:
    return (
        (DEFAULT_PSEUDOBULK_ROOT / region).is_dir()
        and (DEFAULT_CELL_TENSORS_ROOT / region).is_dir()
        and (DEFAULT_LIANA_ROOT / f"seaad_{region}").is_dir()
    )


def _real_donors(region: str, n: int) -> list[str]:
    return sorted(p.stem for p in (DEFAULT_PSEUDOBULK_ROOT / region).glob("*.pt"))[:n]


def _install_real_substrate_fakes(monkeypatch, module, donors) -> None:
    """Fake ONLY the ROSMAP-side inputs (splits, age stats) and the roster size.

    The cohort, the batch provider and the SEA-AD tensors on disk are real, so this
    covers the wiring a self-built fixture cannot see: that the refreshed metadata
    tensor really does equal the one the deployed collate produces.
    """
    monkeypatch.setattr(
        module, "load_splits",
        lambda path: {"folds": [{"train": [f"fold{f}"]} for f in range(_N_FOLDS)]},
    )
    monkeypatch.setattr(
        module, "compute_age_stats_from_training",
        lambda csv, ids: _FOLD_AGE_STATS[int(str(ids[0]).removeprefix("fold"))],
    )
    monkeypatch.setattr(module, "seaad_region_roster", lambda cohort: list(donors))


@pytest.mark.skipif(
    not _substrate_present(_REAL_REGION),
    reason=f"SEA-AD Phase-0 {_REAL_REGION} substrate not present",
)
@pytest.mark.parametrize("module", [ig_mod, gs_mod])
def test_the_hoisted_batch_equals_a_real_rebuild_for_each_folds_age_stats(
    monkeypatch, module
):
    """The on-disk version of the equality, on two folds with different age stats."""
    donors = _real_donors(_REAL_REGION, 3)
    _install_real_substrate_fakes(monkeypatch, module, donors)
    args, cfg = _seaad_args(region=_REAL_REGION), _cfg()
    folds = (0, 3)

    rebuilt = {fold: module._seaad_val_batches(args, cfg, fold) for fold in folds}
    cache: dict = {}
    hoisted = {
        fold: module._seaad_val_batches(args, cfg, fold, cache=cache) for fold in folds
    }

    for fold in folds:
        _assert_batch_lists_equal(hoisted[fold], rebuilt[fold])
    assert not torch.equal(
        _concat(hoisted[folds[0]], "metadata"), _concat(hoisted[folds[1]], "metadata"),
    )


@pytest.mark.skipif(
    not _substrate_present(_REAL_REGION),
    reason=f"SEA-AD Phase-0 {_REAL_REGION} substrate not present",
)
def test_a_per_donor_batching_preserves_every_per_donor_row(monkeypatch):
    """GradientSHAP's per-donor batches carry the same donors, in the same order, with
    the same row content as the one-batch build the IG producer uses.

    ``cell_offsets`` and ``ccc_edge_index`` are excluded because they are BATCH-RELATIVE
    by construction (the collate's running cell offset and its ``31 * i`` node offset),
    so they must differ between a 3-donor batch and three 1-donor batches. Every
    row-indexed key must not.
    """
    donors = _real_donors(_REAL_REGION, 3)
    _install_real_substrate_fakes(monkeypatch, gs_mod, donors)

    per_donor = gs_mod._seaad_val_batches(_seaad_args(region=_REAL_REGION), _cfg(), 0)
    whole = build_seaad_region_batch(
        _REAL_REGION,
        gs_mod.SeaadCohort.from_config(gs_mod._SEAAD_COHORT_CONFIG, region=_REAL_REGION),
        donors=donors,
        age_mean=_FOLD_AGE_STATS[0][0],
        age_std=_FOLD_AGE_STATS[0][1],
    )

    assert [b["subject_ids"] for b in per_donor] == [[d] for d in donors]
    for key in ("pseudobulk", "metadata", "pathology", "cognition", "cell_type_mask",
                "cell_counts", "region_pseudobulk", "region_mask"):
        rows = torch.cat([b[key] for b in per_donor])
        assert torch.equal(rows, whole[key]), key
