"""Tests for the SEA-AD chunked, gradient-checkpointed encoder path on the IG producer.

The whole-roster SEA-AD IG forward does not fit: the HGT edge step saves 31,366 B per
edge across the 3 layers and DFC's roster carries 3,556,597 edges, so the graph asks for
111.6 GB. ``_ChunkedEncoderCompositeWrapper`` runs the ENCODER one donor-chunk at a time
under ``torch.utils.checkpoint``, then concatenates the per-chunk embeddings for ONE head
call over the whole roster.

What is pinned here, in the order the change rests on it:

  * the chunked-plus-checkpointed output equals a single full-roster
    ``_ResDecCompositeWrapper`` forward, at every chunk size including the degenerate
    boundaries (1, and larger than the roster). This is the test the change rests on.
  * the checkpointing is really on: the encoder is re-entered during backward, which is
    the only observable difference between a checkpointed chunk and a plain one.
  * exactly ONE head call, over all the roster's rows. ``NPTStage`` attends over the
    batch axis (``npt_stage.py:104-121``), so a per-chunk head call would silently change
    the attributed function.
  * gradients reach the input, finite and non-zero, through the checkpointed chunks.
  * the ROSMAP path never constructs the chunked wrapper and never chunks a roster.

The head is the REAL ``ResDecMHEHead`` so the one-head-call requirement is a property of
the deployed batch-coupled head rather than of a stub. The encoder is a stub, because the
real one needs a checkpoint and a region's ``.pt`` tree; it is built to be sensitive to
the two defects a stub CAN see, per-chunk fixed-input mis-pairing (it reads ``pathology``,
which is row-aligned) and region-slot mis-routing (it weights the region axis per SLOT).
Whether the real encoder is per-donor independent is not assumed here: it is the same
premise ``occlusion.residual_ct_deltas_chunked`` already ships on this cohort, measured
at ``max|diff| 1.2e-7`` (D20).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as mod,
)
from src.data.constants import N_REGIONS

_N_CT, _N_GENES, _D_SUBJECT, _D_METADATA = 3, 4, 8, 8
_ROSTER = ["dA", "dB", "dC", "dD", "dE", "dF", "dG"]

# The measured D20 precedent for this same encoder-chunk-plus-whole-head split is
# max|diff| 1.2e-7 in float32. A decade above it is tight enough that any real defect
# (a mis-paired chunk, a per-chunk head call, a mis-routed region slot) lands orders of
# magnitude outside, and loose enough not to encode float32 reduction order as a spec.
_EQUIVALENCE_ATOL = 1e-6


# --------------------------------------------------------------------------- #
# fixtures: a stub encoder that reads its fixed inputs, and the REAL head
# --------------------------------------------------------------------------- #
class _StubEncoder(torch.nn.Module):
    """Per-donor-independent encoder that READS the per-chunk fixed inputs.

    ``pathology`` and ``cell_type_mask`` are row-aligned, so pairing chunk i's pseudobulk
    with chunk j's fixed inputs moves the output. The region path is read with a
    per-SLOT weight rather than by looking the row's own slot back up, so writing a row
    into the wrong region slot moves the output too; reading the slot back out of
    ``region_mask`` would have made any mis-routing invisible, because a wrapper that
    mis-places a row marks the same wrong slot in the mask.

    ``calls`` records the row count of every entry, which is how the tests below see both
    the chunking and the checkpoint recompute.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(_N_CT * _N_GENES, _D_SUBJECT)
        self.path = torch.nn.Linear(3, _D_SUBJECT)
        # A plain attribute, not a registered buffer: these tests are CPU-only, and
        # ``register_buffer`` types the attribute as ``Tensor | Module | Callable``,
        # which the type checker then refuses to let us call ``.view`` on.
        self.slot_weight = torch.arange(1, N_REGIONS + 1, dtype=torch.float32)
        self.calls: list[int] = []

    def forward_encoder_only(self, **kwargs) -> dict:
        region_pseudobulk = kwargs["region_pseudobulk"]
        region_mask = kwargs["region_mask"]
        pathology = kwargs["pathology"]
        cell_type_mask = kwargs["cell_type_mask"]
        n_rows = int(region_pseudobulk.shape[0])
        self.calls.append(n_rows)
        routed = (
            region_pseudobulk * self.slot_weight.view(1, N_REGIONS, 1, 1)
        ).sum(dim=1)  # [B, C, G], slot-sensitive
        attended = (
            self.proj(routed.reshape(n_rows, -1))
            + self.path(pathology)
            + cell_type_mask.float().sum(dim=1, keepdim=True)
            + region_mask.float().sum(dim=1, keepdim=True)
        )
        return {"attended": attended, "attention_weights": None}


class _CountingHead(torch.nn.Module):
    """The REAL ResDec-MHE head, with every call's row count recorded."""

    def __init__(self) -> None:
        super().__init__()
        from src.models.resdec_head.resdec_mhe_head import ResDecMHEHead

        self.head = ResDecMHEHead(
            d_subject=_D_SUBJECT, d_metadata=_D_METADATA, n_heads=2,
            n_hc_streams=2, k_tabm=2, n_stages=1, use_diff_attn=False,
        ).eval()
        self.calls: list[int] = []

    def forward(self, z, metadata):
        self.calls.append(int(z.shape[0]))
        return self.head(z, metadata)


class _StubLitModule(torch.nn.Module):
    """The three attributes the wrappers read off a ``ResDecLightningModule``."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.encoder = _StubEncoder()
        self.head = _CountingHead()
        self._d_metadata = _D_METADATA


def _full_batch(n: int = len(_ROSTER)) -> dict:
    """A whole-roster batch with a SINGLE active region slot per row, varying by row.

    Varying the slot exercises the per-row routing rather than a batch-wide constant, and
    a single active slot per row is the SEA-AD regime the chunked path serves.
    """
    rng = np.random.default_rng(7)
    mask = torch.zeros(n, N_REGIONS, dtype=torch.bool)
    for i in range(n):
        mask[i, i % N_REGIONS] = True
    return {
        "subject_ids": list(_ROSTER[:n]),
        "pseudobulk": torch.as_tensor(
            rng.normal(size=(n, _N_CT, _N_GENES)), dtype=torch.float32,
        ),
        "pathology": torch.as_tensor(rng.normal(size=(n, 3)), dtype=torch.float32),
        "cell_type_mask": torch.as_tensor(
            rng.integers(0, 2, size=(n, _N_CT)), dtype=torch.bool,
        ),
        "region_mask": mask,
    }


_FULL_BATCH = _full_batch()


def _chunk_rows(batch: dict, chunk_size: int) -> list[dict]:
    """Row-slice a whole-roster batch into donor-chunks.

    Stands in for ``build_seaad_region_batch(donors=chunk)``: every key this fixture
    carries is row-aligned, so slicing reproduces what a per-chunk build would emit. The
    real batch's ``cell_offsets`` / ``ccc_edge_index`` are batch-RELATIVE and could not be
    sliced, which is exactly why ``_seaad_val_batches`` rebuilds per chunk rather than
    splitting a full-roster batch.
    """
    n = int(batch["pseudobulk"].shape[0])
    out = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        out.append({key: value[start:stop] for key, value in batch.items()})
    return out


# --------------------------------------------------------------------------- #
# 1. the equivalence the whole change rests on
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, len(_ROSTER), len(_ROSTER) + 5])
def test_the_chunked_forward_matches_a_single_full_roster_forward(chunk_size):
    """Chunked encoder + checkpoint + one head call == one whole-roster forward.

    Not bit-exact in production and not asserted as such (contract section 8): on CUDA
    ``scatter_add_`` is nondeterministic by atomic-add ordering and ``CellTransformer``
    pads to the chunk's own ``max_cells``. The tolerance is the D20 precedent's decade.
    """
    lit = _StubLitModule()
    batch = _full_batch()
    pseudobulk = batch["pseudobulk"]

    reference = mod._ResDecCompositeWrapper(lit)
    reference.set_fixed_inputs(batch)
    with torch.no_grad():
        expected = reference(pseudobulk)

    chunked = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, chunk_size))
    with torch.no_grad():
        actual = chunked(pseudobulk)

    max_diff = float((actual - expected).abs().max())
    assert max_diff <= _EQUIVALENCE_ATOL, f"max|diff| {max_diff:.3e} at chunk {chunk_size}"
    # A wrapper that returned a constant, or that never routed the input, would satisfy
    # the equality above trivially.
    assert float(expected.abs().max()) > 1e-3


def test_the_chunk_boundaries_really_do_split_the_encoder():
    """The equivalence test is only meaningful if the chunk sizes reach the encoder.

    Guards against the whole parametrization degenerating into one full-roster call.
    """
    lit = _StubLitModule()
    batch = _full_batch()

    for chunk_size, expected_calls in ((1, len(_ROSTER)), (3, 3), (len(_ROSTER) + 5, 1)):
        lit.encoder.calls.clear()
        wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, chunk_size))
        with torch.no_grad():
            wrapper(batch["pseudobulk"])
        assert lit.encoder.calls == [
            min(chunk_size, len(_ROSTER) - i * chunk_size)
            for i in range(expected_calls)
        ], chunk_size


# --------------------------------------------------------------------------- #
# 2. the checkpointing is actually on
# --------------------------------------------------------------------------- #
def test_the_encoder_is_re_entered_during_backward():
    """Gradient checkpointing's one observable signature: the chunk is recomputed.

    Chunking alone bounds nothing here, because the gradient flows through the whole
    graph and every chunk's activations stay alive until backward. A plain (uncheckpointed)
    chunk loop would enter the encoder n_chunks times in total; a checkpointed one enters
    it n_chunks times in the forward and n_chunks times again in the backward recompute.
    """
    lit = _StubLitModule()
    batch = _full_batch()
    chunks = _chunk_rows(batch, 3)
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, chunks)
    pseudobulk = batch["pseudobulk"].clone().requires_grad_(True)

    prediction = wrapper(pseudobulk)
    calls_after_forward = len(lit.encoder.calls)
    prediction.sum().backward()

    assert calls_after_forward == len(chunks)
    assert len(lit.encoder.calls) == 2 * len(chunks)


def test_no_recompute_happens_when_no_gradient_is_needed():
    """The prediction pass runs under ``torch.no_grad``; nothing is recomputed there."""
    lit = _StubLitModule()
    batch = _full_batch()
    chunks = _chunk_rows(batch, 3)
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, chunks)

    with torch.no_grad():
        wrapper(batch["pseudobulk"])

    assert len(lit.encoder.calls) == len(chunks)


# --------------------------------------------------------------------------- #
# 3. exactly one head call, over the whole roster
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("chunk_size", [1, 3, len(_ROSTER)])
def test_the_head_is_called_once_over_every_roster_row(chunk_size):
    """The pinned invariant. ``NPTStage`` attends over the BATCH axis, so a donor's
    ``f_hat_1`` depends on its co-batch; splitting the head call would change the
    attributed function rather than only its memory profile (contract section 7)."""
    lit = _StubLitModule()
    batch = _full_batch()
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, chunk_size))

    with torch.no_grad():
        wrapper(batch["pseudobulk"])

    assert lit.head.calls == [len(_ROSTER)]


def test_the_head_really_is_co_batch_dependent_here():
    """Makes the test above load-bearing rather than an assertion about a counter.

    Measured on the real head at these dims: splitting the roster moves the prediction by
    far more than float noise, so a per-chunk head call could not have passed the
    equivalence test either.
    """
    lit = _StubLitModule()
    z, metadata = torch.randn(len(_ROSTER), _D_SUBJECT), torch.zeros(
        len(_ROSTER), _D_METADATA
    )

    with torch.no_grad():
        whole = lit.head(z, metadata)["prediction"]
        split = torch.cat([
            lit.head(z[:3], metadata[:3])["prediction"],
            lit.head(z[3:], metadata[3:])["prediction"],
        ])

    assert float((whole - split).abs().max()) > _EQUIVALENCE_ATOL


# --------------------------------------------------------------------------- #
# 4. gradients survive the chunked, checkpointed path
# --------------------------------------------------------------------------- #
def test_integrated_gradients_through_the_chunked_wrapper_is_finite_and_nonzero():
    """The real Captum driver, on the chunked wrapper, end to end."""
    from captum.attr import IntegratedGradients

    lit = _StubLitModule()
    batch = _full_batch()
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, 2))
    pseudobulk = batch["pseudobulk"]

    attributions = IntegratedGradients(wrapper).attribute(
        pseudobulk, baselines=torch.zeros_like(pseudobulk),
        n_steps=8, internal_batch_size=len(_ROSTER),
    )

    assert attributions.shape == pseudobulk.shape
    assert torch.isfinite(attributions).all()
    assert float(attributions.abs().max()) > 0.0


def test_the_gradient_reaches_every_roster_row():
    """A chunk whose gradient was severed (a detach, a chunk left out of the cat) would
    leave that chunk's rows at exactly zero while the rest looked healthy."""
    lit = _StubLitModule()
    batch = _full_batch()
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, 2))
    pseudobulk = batch["pseudobulk"].clone().requires_grad_(True)

    wrapper(pseudobulk).sum().backward()

    per_row = pseudobulk.grad.abs().sum(dim=(1, 2))
    assert torch.isfinite(per_row).all()
    assert float(per_row.min()) > 0.0


# --------------------------------------------------------------------------- #
# 5. degenerate boundaries and refusals
# --------------------------------------------------------------------------- #
def test_a_row_count_that_does_not_match_the_chunks_is_refused():
    """Captum forwards ``internal_batch_size // n_examples`` interpolation steps at once,
    so an --internal-batch-size at or above twice the roster hands the wrapper a stacked
    input the per-chunk fixed inputs cannot be mapped onto. Fatal, never silently
    reinterpreted (contract section 9)."""
    lit = _StubLitModule()
    batch = _full_batch()
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, 3))

    with pytest.raises(ValueError, match="donor row"):
        wrapper(torch.cat([batch["pseudobulk"], batch["pseudobulk"]], dim=0))


def test_an_empty_chunk_list_is_refused():
    with pytest.raises(ValueError, match="at least one donor-chunk"):
        mod._ChunkedEncoderCompositeWrapper(_StubLitModule(), [])


def test_set_fixed_inputs_is_refused_on_the_chunked_wrapper():
    """The parent's single-batch entry point would be silently ignored by this forward."""
    lit = _StubLitModule()
    batch = _full_batch()
    wrapper = mod._ChunkedEncoderCompositeWrapper(lit, _chunk_rows(batch, 3))

    with pytest.raises(TypeError, match="per donor-chunk"):
        wrapper.set_fixed_inputs(batch)


def test_the_inherited_single_batch_state_is_cleared_after_construction():
    """Otherwise the LAST chunk's fixed inputs would be left staged for the whole
    roster, ready for any future call that fell through to the parent forward."""
    wrapper = mod._ChunkedEncoderCompositeWrapper(
        _StubLitModule(), _chunk_rows(_full_batch(), 3),
    )

    assert wrapper._fixed_kwargs == {}
    assert wrapper._active_slot_per_row is None


# --------------------------------------------------------------------------- #
# 6. the chunk-size resolver and the roster split
# --------------------------------------------------------------------------- #
def test_the_parser_default_chunk_size_is_the_measured_one():
    args = mod.build_parser().parse_args([])

    assert args.seaad_encoder_chunk == mod.SEAAD_ENCODER_CHUNK_DEFAULT == 10
    assert mod.seaad_encoder_chunk_size(args) == 10


def test_a_namespace_without_the_field_keeps_the_whole_roster_path():
    """Hand-built Namespaces (every pre-existing test harness) must not be re-routed."""
    assert mod.seaad_encoder_chunk_size(argparse.Namespace()) is None


@pytest.mark.parametrize("chunk", [0, -1])
def test_a_chunk_size_below_one_is_refused(chunk):
    """Refused rather than clamped to 1 the way ``run_occlusion.py:281`` does: this is
    the one knob the memory bound depends on, so a silent reinterpretation of it is a
    silent change of the peak."""
    args = mod.build_parser().parse_args(["--seaad-encoder-chunk", str(chunk)])

    with pytest.raises(ValueError, match="seaad-encoder-chunk"):
        mod.seaad_encoder_chunk_size(args)


@pytest.mark.parametrize(
    ("chunk_size", "expected"),
    [
        (None, [_ROSTER]),
        (1, [[d] for d in _ROSTER]),
        (3, [_ROSTER[:3], _ROSTER[3:6], _ROSTER[6:]]),
        (len(_ROSTER), [_ROSTER]),
        (len(_ROSTER) + 5, [_ROSTER]),
    ],
)
def test_the_roster_splits_into_contiguous_order_preserving_chunks(chunk_size, expected):
    assert mod._donor_chunks(_ROSTER, chunk_size) == expected


# --------------------------------------------------------------------------- #
# 7. the driver seam: seaad chunks, rosmap does not
# --------------------------------------------------------------------------- #
class _RecordingProvider:
    """``build_seaad_region_batch`` stand-in that records each chunk's donors.

    Returns the requested donors' own rows out of the shared fixture, so the chunked
    forward that runs on top of these batches sees per-donor content rather than zeros
    and the driver test can check the roster order it gets back.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, region, cohort, *, donors, age_mean, age_std,
                 metadata_mode="faithful"):
        self.calls.append(list(donors))
        rows = [_ROSTER.index(donor) for donor in donors]
        chunk = {
            key: (value[rows] if torch.is_tensor(value) else [value[i] for i in rows])
            for key, value in _FULL_BATCH.items()
        }
        chunk["metadata"] = torch.zeros(len(donors), _D_METADATA)
        return chunk


class _FakeCohort:
    def __init__(self, region: str) -> None:
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        return cls(region)

    def outcome(self, name):
        return pd.Series(np.zeros(len(_ROSTER)), index=list(_ROSTER))

    def covariates(self):
        return pd.DataFrame(
            {"sex": np.zeros(len(_ROSTER)), "age": np.full(len(_ROSTER), 80.0)},
            index=list(_ROSTER),
        )


def _install_seaad_fakes(monkeypatch) -> _RecordingProvider:
    provider = _RecordingProvider()
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(mod, "build_seaad_region_batch", provider)
    monkeypatch.setattr(
        mod, "load_splits", lambda path: {"folds": [{"train": ["s1"]}] * 5},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (80.0, 5.0),
    )
    return provider


class _Cfg:
    class data:  # the one field _seaad_val_batches reads off the merged config
        metadata_path = "/nonexistent"


@pytest.mark.parametrize(
    ("chunk_size", "expected"),
    [(None, [_ROSTER]), (3, [_ROSTER[:3], _ROSTER[3:6], _ROSTER[6:]])],
)
def test_the_batch_provider_is_called_once_per_donor_chunk(monkeypatch, chunk_size,
                                                           expected):
    """Per-chunk BUILD, not a slice of a full-roster batch: the collate's running
    ``cell_offsets`` and its ``31 * i`` CCC node offset are batch-relative, so a chunk has
    to be built as its own batch to be a faithful encoder input."""
    provider = _install_seaad_fakes(monkeypatch)
    args = argparse.Namespace(
        splits_path="outputs/splits.json", region="MTG", cohort="seaad",
    )
    if chunk_size is not None:
        args.seaad_encoder_chunk = chunk_size

    batches = mod._seaad_val_batches(args, _Cfg(), 0)

    assert provider.calls == expected
    assert [b["subject_ids"] for b in batches] == expected


class _WrapperSpy:
    """Records whether the chunked wrapper was constructed, and over how many chunks."""

    def __init__(self) -> None:
        self.constructed = 0
        self.chunk_counts: list[int] = []

    def install(self, monkeypatch) -> None:
        real = mod._ChunkedEncoderCompositeWrapper

        def _spy(model, chunk_batches):
            self.constructed += 1
            self.chunk_counts.append(len(chunk_batches))
            return real(model, chunk_batches)

        monkeypatch.setattr(mod, "_ChunkedEncoderCompositeWrapper", _spy)


class _FakeWrapper:
    """Stands in for ``_ResDecCompositeWrapper`` on the ROSMAP path."""

    def __init__(self, model):
        self.model = model
        self.fixed_batches: list[dict] = []

    def to(self, device):
        return self

    def set_fixed_inputs(self, batch):
        self.fixed_batches.append(batch)

    def __call__(self, pseudobulk):
        return torch.zeros(pseudobulk.shape[0])


class _FakeIG:
    def __init__(self, wrapper):
        self.wrapper = wrapper

    def attribute(self, pseudobulk, *, baselines, n_steps, internal_batch_size):
        return torch.zeros_like(pseudobulk)


class _FakeDataModule:
    def __init__(self, batches):
        self._batches = batches
        self.val_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return list(self._batches)


def _args(**overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "out_dir": "outputs/tmp",
        "n_steps": 2,
        "internal_batch_size": 1,
        "top_k": 5,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": "none",
        "seaad_encoder_chunk": mod.SEAAD_ENCODER_CHUNK_DEFAULT,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_the_rosmap_path_takes_the_unchanged_forward(monkeypatch):
    """The deployed ROSMAP path must not see the chunked wrapper, even with the flag at
    its default: its as-trained inference batch is 24 donors and it is the G1 anchor.

    Asserted on the WRAPPER rather than on the output, because both wrappers return a
    ``[B]`` tensor and no shape or schema check could tell them apart.
    """
    from tests.conftest import WORKTREE_ROOT

    monkeypatch.chdir(WORKTREE_ROOT)
    spy = _WrapperSpy()
    spy.install(monkeypatch)
    # A batch and a model the CHUNKED path could also run to completion on. Otherwise a
    # ROSMAP run that wrongly took the chunked path would fail on the stand-in model
    # rather than on the assertion below, and the assertion would never be the thing
    # that caught it.
    dm = _FakeDataModule([_full_batch(2)])
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_StubLitModule(), dm, None),
    )
    monkeypatch.setattr(mod, "_ResDecCompositeWrapper", _FakeWrapper)
    monkeypatch.setattr(mod, "IntegratedGradients", _FakeIG)
    monkeypatch.setattr(
        mod, "_seaad_val_batches",
        lambda *a, **k: pytest.fail("the rosmap path must not build SEA-AD batches"),
    )

    out = mod.attribute_one_fold(_args(), fold=0, device=torch.device("cpu"))

    assert spy.constructed == 0
    assert dm.val_dataloader_calls == 1
    assert out["attributions"].shape == (2, _N_CT, _N_GENES)


def test_the_seaad_path_chunks_the_encoder_and_attributes_the_whole_roster(monkeypatch):
    """The end-to-end wiring: ``--seaad-encoder-chunk`` reaches BOTH the per-chunk batch
    build and the chunked wrapper, and the roster comes back whole and in order.

    A unit test of either piece alone cannot see this seam: the wrapper is correct on any
    chunks it is handed, and the batch build is correct for any size it is passed, so a
    driver that built chunks and then attributed them one Captum call each, or that
    resolved the size and never threaded it through, would pass both.
    """
    from tests.conftest import WORKTREE_ROOT

    monkeypatch.chdir(WORKTREE_ROOT)
    provider = _install_seaad_fakes(monkeypatch)
    spy = _WrapperSpy()
    spy.install(monkeypatch)
    lit = _StubLitModule()
    dm = _FakeDataModule([])
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches", lambda *a, **k: (lit, dm, None),
    )
    monkeypatch.setattr(mod, "IntegratedGradients", _FakeIG)
    monkeypatch.setattr(
        mod, "_ResDecCompositeWrapper",
        lambda model: pytest.fail("the chunked seaad path must not build the "
                                  "single-batch wrapper"),
    )

    out = mod.attribute_one_fold(
        _args(cohort="seaad", region="MTG", seaad_encoder_chunk=3),
        fold=0, device=torch.device("cpu"),
    )

    assert provider.calls == [_ROSTER[:3], _ROSTER[3:6], _ROSTER[6:]]
    assert spy.constructed == 1
    assert spy.chunk_counts == [3]
    assert lit.encoder.calls == [3, 3, 1]
    assert lit.head.calls == [len(_ROSTER)]
    assert list(out["subject_ids"]) == _ROSTER
    assert out["attributions"].shape == (len(_ROSTER), _N_CT, _N_GENES)
    assert dm.val_dataloader_calls == 0


def test_the_floor_arm_shuffles_the_whole_roster_not_a_chunk(monkeypatch):
    """The structural floor still sees the fold's whole roster once the roster arrives as
    donor-chunks.

    ``shuffle_chunk_batches`` concatenates the chunks, draws once with
    ``default_rng(fold)`` and slices back, so the chunking cannot reach the draw
    (``structural_floor.py:277-297``). What this pins is that the driver hands it ALL the
    chunks in one call rather than one call per chunk, which would rescope
    ``marginal_matched``'s moments to a chunk and hand every chunk the same rng stream.
    """
    from tests.conftest import WORKTREE_ROOT

    monkeypatch.chdir(WORKTREE_ROOT)
    _install_seaad_fakes(monkeypatch)
    _WrapperSpy().install(monkeypatch)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_StubLitModule(), _FakeDataModule([]), None),
    )
    monkeypatch.setattr(mod, "IntegratedGradients", _FakeIG)
    calls: list[tuple[list[int], str, int]] = []
    real_shuffle = mod.shuffle_chunk_batches

    def _spy(chunk_batches, kind, *, seed):
        calls.append(
            ([int(b["pseudobulk"].shape[0]) for b in chunk_batches], kind, seed)
        )
        return real_shuffle(chunk_batches, kind, seed=seed)

    monkeypatch.setattr(mod, "shuffle_chunk_batches", _spy)

    mod.attribute_one_fold(
        _args(cohort="seaad", region="MTG", seaad_encoder_chunk=3,
              input_shuffle="marginal_matched"),
        fold=2, device=torch.device("cpu"),
    )

    assert calls == [([3, 3, 1], "marginal_matched", 2)]
