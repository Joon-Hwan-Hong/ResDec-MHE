"""Tests for the --cohort/--region seam on run_attention_attribution.py.

The seam lets the deployed AttnLRP / GMAR / GAF attention attribution run on
either ROSMAP (default, byte unchanged) or a SEA-AD region (``--cohort seaad
--region <R>``, batches from ``build_seaad_region_batch``). These tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error.
  * the seaad branch sources its batch from ``build_seaad_region_batch`` and does
    NOT touch ``dm.val_dataloader()``.
  * the rosmap (default) branch never calls ``build_seaad_region_batch`` (the
    deployed path is untouched).

They are deliberately GPU-free and run NO real model: the checkpoint load, the
encoder / head, the cohort build, the splits / age-stats, and the batch provider
are all monkeypatched to lightweight fakes. The forward / backward step is faked
too; the real one runs against a real encoder in
``test_attention_attribution_grad_path.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from tests.support.driver_args import args_for  # noqa: E402
from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_attention_attribution as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / attribution)
# --------------------------------------------------------------------------- #
class _FakePA:
    """Stands in for ``PathologyStratifiedAttention`` — carries the in-graph flag the
    producer sets on the loaded module."""

    def __init__(self):
        self.compute_attention_with_grad = False


class _FakeEncoder:
    def __init__(self):
        self.pathology_attention = _FakePA()


class _FakeModel:
    """Model stub with the encoder / head / _d_metadata the loop body reaches."""

    _d_metadata = 8

    def __init__(self):
        self.encoder = _FakeEncoder()

    def head(self, z, metadata):
        return {"prediction": z.sum(dim=1)}  # [B]


def _fake_forward_backward(model, kwargs):
    """Stand-in for the real forward / backward: A, grad_A and scores on trivial
    tensors, so the per-subject attribution loop still runs for real."""
    B = int(kwargs["region_pseudobulk"].shape[0])
    H, C = 4, 31
    return torch.rand(B, H, C), torch.rand(B, H, C), torch.rand(B, H, C)


class _FakeDataModule:
    """dm stub whose ``val_dataloader`` is a spy so we can assert it is NOT called
    on the seaad path (and IS the source on the rosmap path)."""

    def __init__(self, batches):
        self._batches = batches
        self.val_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return list(self._batches)


_FAKE_DONORS = ["donor_0", "donor_1"]


class _FakeCohort:
    """SeaadCohort stub — ``from_config`` records the region it was built for, and
    ``covariates`` feeds the region cache's per-fold FiLM metadata refresh."""

    last_region = None
    build_count = 0

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        cls.build_count += 1
        return cls(region)

    def outcome(self, name):
        return pd.Series([0.0, 1.0], index=_FAKE_DONORS, name=name)

    def covariates(self):
        return pd.DataFrame(
            {"sex": [0.0, 1.0], "age": [80.0, 90.0]}, index=_FAKE_DONORS,
        )


def _fake_batch(n=2, n_ct=31, n_genes=8):
    """A minimal batch dict the fold attn-attr loop consumes (subject_ids +
    pseudobulk + the metadata the region cache refreshes; every other key is read
    via ``.get`` and may be absent)."""
    return {
        "subject_ids": [f"donor_{i}" for i in range(n)],
        "pseudobulk": torch.zeros(n, n_ct, n_genes),
        "metadata": torch.zeros(n, 8),
    }


def _args(**overrides) -> argparse.Namespace:
    """A Namespace with every field attribute_one_fold reads, defaults for rosmap."""
    base = dict(
        config="configs/resdec_mhe/canonical.yaml",
        pred_root="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        out_dir="outputs/tmp",
        n_folds=5,
        top_k=5,
        metadata_path=None,
        precomputed_dir=None,
        cohort="rosmap",
        region=None,
        input_shuffle=INPUT_SHUFFLE_NONE,
        allow_overwrite=False,
        allow_canonical_overwrite=False,
    )
    # PINS THE UN-CHUNKED WHOLE-ROSTER PATH. `seaad_encoder_chunk` is the ONLY dest this
    # driver's parser supplies that this fixture omitted, and its CLI default is nonzero, so
    # deriving without this would silently switch the seaad cases onto the chunked encoder.
    # Setting it preserves the path these tests have always run rather than changing it.
    base.setdefault("seaad_encoder_chunk", None)
    base.update(overrides)
    # DERIVED from the driver's own parser. `_argv` supplies the two arguments the parser
    # marks REQUIRED (--pred-root, --out-dir); the dict above then overrides both with the
    # fixture's own values, so the argv exists only to satisfy the parser.
    return args_for(mod, _argv=["--pred-root", "x", "--out-dir", "y"], **base)


def _install_common_fakes(monkeypatch, *, dm_batches):
    """Fake the heavy machinery shared by the branch tests (ckpt / model-load /
    forward-backward). Returns the _FakeDataModule spy and the loaded-model stub."""
    dm = _FakeDataModule(dm_batches)
    model = _FakeModel()
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (model, dm, None),
    )
    monkeypatch.setattr(mod, "attention_forward_backward", _fake_forward_backward)
    return dm, model


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap():
    """The parser default for --cohort is 'rosmap'; no cohort arg -> 'rosmap'."""
    parser = mod._build_argparser()
    args = parser.parse_args(["--pred-root", "x", "--out-dir", "y"])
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
    dm, _model = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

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
    assert set(out) == {
        "subject_ids", "attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf", "fold"
    }
    assert out["attnlrp"].ndim == 2  # [N, C]


def test_seaad_region_is_built_once_across_folds(monkeypatch):
    """A run's region cache rebuilds the SEA-AD region from disk once, not per fold,
    while every fold still gets its own FiLM metadata refresh."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    _dm, _model = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training",
        lambda csv, ids: (70.0, 5.0),
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    _FakeCohort.build_count = 0

    provider_calls = []

    def _fake_provider(region, cohort, **kwargs):
        provider_calls.append(region)
        return _fake_batch()

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    cache: dict = {}
    args = _args(cohort="seaad", region="MTG")
    for fold in range(3):
        mod.attribute_one_fold(args, fold=fold, device=torch.device("cpu"),
                               seaad_cache=cache)

    assert provider_calls == ["MTG"]
    assert _FakeCohort.build_count == 1
    assert set(cache) == {"MTG"}


def test_rosmap_branch_does_not_touch_seaad(monkeypatch):
    """cohort=rosmap (default) uses dm.val_dataloader() and never calls the SEA-AD
    batch provider (the deployed path is untouched)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm, model = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    out = mod.attribute_one_fold(
        _args(cohort="rosmap"), fold=0, device=torch.device("cpu")
    )

    # The ROSMAP path used the deployed val dataloader exactly once.
    assert dm.val_dataloader_calls == 1
    assert isinstance(out["attnlrp"], np.ndarray)
    # The loaded module was switched onto its in-graph attention branch.
    assert model.encoder.pathology_attention.compute_attention_with_grad is True
