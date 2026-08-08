"""Tests for the --cohort/--region seam on captum_composite_attribution.py.

The seam lets the deployed IG attribution run on either ROSMAP (default, with its
source path and its artifact schema unchanged, NOT its numbers: GPU arithmetic here
is not deterministic and must not be forced to be) or a SEA-AD region (``--cohort
seaad --region <R>``, batches from ``build_seaad_region_batch``). These
tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error.
  * the seaad branch sources its batch from ``build_seaad_region_batch`` and does
    NOT touch ``dm.val_dataloader()``.
  * the rosmap (default) branch never calls ``build_seaad_region_batch`` (the
    deployed path is untouched).

They are deliberately GPU-free and run NO real attribution: the wrapper, the
IntegratedGradients driver, the checkpoint load, the cohort build, the splits /
age-stats, and the batch provider are all monkeypatched to lightweight fakes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401
from tests.support.driver_args import args_for

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    captum_composite_attribution as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / attribution)
# --------------------------------------------------------------------------- #
class _FakeWrapper:
    """Stands in for ``_ResDecCompositeWrapper`` — records the fixed batch, and
    returns a tiny per-donor prediction with no real encoder forward."""

    def __init__(self, model):
        self.model = model
        self.fixed = None

    def to(self, device):  # noqa: D401 - mirror nn.Module.to chaining
        return self

    def set_fixed_inputs(self, batch):
        self.fixed = batch

    def __call__(self, pseudobulk):
        return torch.zeros(pseudobulk.shape[0])


class _FakeChunkedWrapper(_FakeWrapper):
    """Stands in for ``_ChunkedEncoderCompositeWrapper``, which the seaad path builds.

    Takes its chunks and its region at construction, exactly as the real one does, and
    records them so a caller can see the chunking the batch source produced. The real
    class runs a real encoder, which these tests deliberately do not have.
    """

    def __init__(self, model, chunk_batches, *, region):
        super().__init__(model)
        self.chunk_batches = list(chunk_batches)
        self.region = region

    @property
    def chunk_sizes(self) -> tuple[int, ...]:
        return tuple(int(c["pseudobulk"].shape[0]) for c in self.chunk_batches)


class _FakeIG:
    """Stands in for ``IntegratedGradients`` — ``attribute`` returns a same-shape
    zero tensor without running the real path-integral."""

    def __init__(self, wrapper):
        self.wrapper = wrapper

    def attribute(self, pseudobulk, *, baselines, n_steps, internal_batch_size):
        return torch.zeros_like(pseudobulk)


class _FakeDataModule:
    """dm stub whose ``val_dataloader`` is a spy so we can assert it is NOT called
    on the seaad path (and IS the source on the rosmap path)."""

    def __init__(self, batches):
        self._batches = batches
        self.val_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return list(self._batches)


class _FakeCohort:
    """SeaadCohort stub — ``from_config`` records the region it was built for.

    ``outcome`` carries the donor roster (``seaad_region_roster`` reads it) and
    ``covariates`` the sex / age the per-fold FiLM metadata refresh recomputes from.
    """

    last_region = None
    _roster = ("donor_0", "donor_1")

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series(np.zeros(len(self._roster)), index=list(self._roster))

    def covariates(self):
        return pd.DataFrame(
            {"sex": [1.0, 0.0], "age": [80.0, 90.0]}, index=list(self._roster),
        )


def _fake_batch(n=2, n_ct=31, n_genes=8):
    """A minimal batch dict the fold IG loop consumes.

    ``metadata`` is present because the seaad path REPLACES it per fold rather than
    creating it, and refuses a batch that carries none.
    """
    return {
        "subject_ids": [f"donor_{i}" for i in range(n)],
        "pseudobulk": torch.zeros(n, n_ct, n_genes),
        "metadata": torch.zeros(n, 8),
    }


def _args(**overrides) -> argparse.Namespace:
    """A Namespace with every field attribute_one_fold reads, defaults for rosmap.

    ``seaad_encoder_chunk`` is here because ``attribute_one_fold`` reads it to choose
    between the chunked and un-chunked SEA-AD attribution paths. It is resolved with a
    defaulting ``getattr``, so omitting it would leave these tests green while quietly
    exercising a whole-roster configuration the CLI can never produce.
    """
    base = dict(
        config="configs/resdec_mhe/canonical.yaml",
        pred_root="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        out_dir="outputs/tmp",
        n_steps=2,
        internal_batch_size=1,
        top_k=5,
        metadata_path=None,
        precomputed_dir=None,
        cohort="rosmap",
        region=None,
        input_shuffle="none",
        seaad_encoder_chunk=mod.SEAAD_ENCODER_CHUNK_DEFAULT,
    )
    base.update(overrides)
    # DERIVED from the driver's own parser, so a dest added to the CLI cannot go missing
    # here. The dict above omits only ``allow_overwrite`` and ``allow_canonical_overwrite``,
    # which the parser supplies at their default of False, the value every deployed
    # invocation runs under. ``seaad_encoder_chunk`` stays pinned to the producer's own
    # constant rather than being inherited: a constant cannot drift when the default moves.
    return args_for(mod, **base)


def _install_common_fakes(monkeypatch, *, dm_batches):
    """Fake the heavy machinery shared by the branch tests (ckpt / model-load /
    wrapper / IG). Returns the _FakeDataModule so callers can inspect the spy."""
    dm = _FakeDataModule(dm_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (torch.nn.Module(), dm, None),
    )
    monkeypatch.setattr(mod, "_ResDecCompositeWrapper", _FakeWrapper)
    monkeypatch.setattr(mod, "_ChunkedEncoderCompositeWrapper", _FakeChunkedWrapper)
    monkeypatch.setattr(mod, "IntegratedGradients", _FakeIG)
    return dm


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap():
    """The parser default for --cohort is 'rosmap'; no cohort arg -> 'rosmap'."""
    parser = mod.build_parser()
    args = parser.parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None


def test_seaad_requires_region():
    """cohort=seaad with region=None raises a clear ValueError (before any load)."""
    args = _args(cohort="seaad", region=None)
    with pytest.raises(ValueError, match="region"):
        mod.attribute_one_fold(args, fold=0, device=torch.device("cpu"))


def test_seaad_branch_calls_batch_provider(monkeypatch):
    """cohort=seaad sources the batch from build_seaad_region_batch (with the right
    region) and does NOT call dm.val_dataloader()."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

    # Splits + age stats + cohort are monkeypatched so no disk / ROSMAP metadata
    # is touched; the batch provider is a spy returning a tiny fake batch.
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    calls = {}

    def _fake_provider(region, cohort, **kwargs):
        calls["region"] = region
        calls["cohort"] = cohort
        calls["kwargs"] = kwargs
        return _fake_batch()

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    out = mod.attribute_one_fold(
        _args(cohort="seaad", region="MTG"), fold=0, device=torch.device("cpu")
    )

    # The batch provider was the source, called for the requested region.
    assert calls["region"] == "MTG"
    assert _FakeCohort.last_region == "MTG"
    # Faithful FiLM metadata age stats were sourced and passed through.
    assert calls["kwargs"]["age_mean"] == 70.0
    assert calls["kwargs"]["age_std"] == 5.0
    # The ROSMAP val dataloader was NOT touched on the seaad path.
    assert dm.val_dataloader_calls == 0
    # The seaad branch still produced the standard per-fold attribution dict.
    assert set(out) == {"subject_ids", "attributions", "predictions_residual", "fold"}
    assert out["attributions"].ndim == 3


def test_rosmap_branch_does_not_touch_seaad(monkeypatch):
    """cohort=rosmap (default) uses dm.val_dataloader() and never calls the SEA-AD
    batch provider (the deployed path is untouched)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    out = mod.attribute_one_fold(
        _args(cohort="rosmap"), fold=0, device=torch.device("cpu")
    )

    # The ROSMAP path used the deployed val dataloader exactly once.
    assert dm.val_dataloader_calls == 1
    assert isinstance(out["attributions"], np.ndarray)
