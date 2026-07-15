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
grad monkey-patch, the encoder / head, the cohort build, the splits / age-stats,
and the batch provider are all monkeypatched to lightweight fakes. The tiny fake
encoder DOES keep a real (CPU) autograd connection from the stashed attention
weights to the head scalar, so the seam's ``torch.autograd.grad`` +
per-subject attribution loop runs for real on trivial tensors.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_attention_attribution as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / attribution)
# --------------------------------------------------------------------------- #
class _FakePA:
    """Stands in for ``PathologyStratifiedAttention`` — just a holder for the
    ``_last_*`` grad stashes the loop reads back off the instance."""

    def __init__(self):
        self._last_attention_weights = None
        self._last_scores = None
        self._last_values = None


class _FakeEncoder:
    """Encoder stub: ``forward_encoder_only`` stashes a grad-tracked attention
    tensor on ``pathology_attention`` and returns ``attended`` derived from it,
    so the seam's ``torch.autograd.grad(scalar, _last_attention_weights)`` has a
    real (tiny, CPU) graph to differentiate."""

    def __init__(self):
        self.pathology_attention = _FakePA()

    def forward_encoder_only(self, **kwargs):
        rp = kwargs["region_pseudobulk"]
        B = int(rp.shape[0])
        H, C = 4, 31
        A = torch.rand(B, H, C, requires_grad=True)  # [B, H, C]
        self.pathology_attention._last_attention_weights = A
        self.pathology_attention._last_scores = torch.rand(B, H, C)
        z = A.reshape(B, H * C)  # keep z on A's graph
        return {"attended": z}


class _FakeModel:
    """Model stub with the encoder / head / _d_metadata the loop body reaches."""

    _d_metadata = 8

    def __init__(self):
        self.encoder = _FakeEncoder()

    def head(self, z, metadata):
        return {"prediction": z.sum(dim=1)}  # [B]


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
    """SeaadCohort stub — ``from_config`` records the region it was built for."""

    last_region = None

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)


def _fake_batch(n=2, n_ct=31, n_genes=8):
    """A minimal batch dict the fold attn-attr loop consumes (subject_ids +
    pseudobulk; every other key is read via ``.get`` and may be absent)."""
    return {
        "subject_ids": [f"donor_{i}" for i in range(n)],
        "pseudobulk": torch.zeros(n, n_ct, n_genes),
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
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _install_common_fakes(monkeypatch, *, dm_batches):
    """Fake the heavy machinery shared by the branch tests (ckpt / model-load /
    grad monkey-patch). Returns the _FakeDataModule so callers inspect the spy."""
    dm = _FakeDataModule(dm_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )
    # The real grad monkey-patch reaches into a torch attention module; on the
    # fake encoder there is nothing to patch, so no-op it.
    monkeypatch.setattr(mod, "_patch_pathology_attention_for_grad", lambda pa: None)
    return dm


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
    assert set(out) == {
        "subject_ids", "attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf", "fold"
    }
    assert out["attnlrp"].ndim == 2  # [N, C]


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
    assert isinstance(out["attnlrp"], np.ndarray)
