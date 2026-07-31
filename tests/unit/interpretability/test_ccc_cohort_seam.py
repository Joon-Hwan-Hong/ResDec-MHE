"""Tests for the --cohort/--region seam on ccc_composite_attribution.py.

The seam lets the deployed CCC interpretability sweep run on either ROSMAP
(default, byte unchanged) or a SEA-AD region (``--cohort seaad --region <R>``,
batches from ``build_seaad_region_batch``). These tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error.
  * the seaad branch sources its batch from ``build_seaad_region_batch`` (with the
    right region) and feeds it to BOTH consumers -- the HGT edge-attention
    extractor and the per-edge-type ablation -- and does NOT touch
    ``dm.val_dataloader()``.
  * the rosmap (default) branch never calls ``build_seaad_region_batch`` (the
    deployed path is untouched).

They are deliberately GPU-free and run NO real model: the checkpoint load, the
HGT attention extractor, the per-edge-type ablation, the cohort build, the splits
/ age-stats, and the batch provider are all monkeypatched to lightweight fakes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    ccc_composite_attribution as mod,
)

_N_EDGE_TYPES = 5


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / extraction / ablation)
# --------------------------------------------------------------------------- #
class _FakeLitModule:
    """Stands in for the loaded ResDec Lightning module. Only ``.encoder`` is
    read by analyze_one_fold (handed to the mocked extractor)."""

    def __init__(self):
        self.encoder = object()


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
    """SeaadCohort stub -- ``from_config`` records the region it was built for.

    ``outcome`` and ``covariates`` are the two region-wide reads the batch-building
    path makes: the roster comes from the outcome index, and the FiLM metadata
    refresh reads sex / age off the covariate frame.
    """

    last_region = None
    donors = ("donor_0", "donor_1")

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series(
            [0.0] * len(self.donors),
            index=pd.Index(self.donors, name="subject_id"),
            name=name,
        )

    def covariates(self):
        return pd.DataFrame(
            {"sex": [0.0, 1.0], "age": [80.0, 90.0]},
            index=pd.Index(self.donors, name="subject_id"),
        )


def _empty_pair_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["source_ct_idx", "target_ct_idx", "edge_type", "mean_attention", "n_edges"]
    )


def _fake_extract(encoder, batch, **kwargs):
    """Mocked extract_hgt_edge_attention -- records the batch it consumed and
    returns an all-absent (empty) attention summary so analyze_one_fold's
    aggregation takes the empty-pair path (no real data / GPU needed)."""
    _fake_extract.batches.append(batch)
    return {
        "per_edge_type_attention": np.full(_N_EDGE_TYPES, np.nan, dtype=np.float64),
        "per_edge_type_counts": np.zeros(_N_EDGE_TYPES, dtype=np.int64),
        "per_pair_attention": _empty_pair_df(),
    }


def _fake_ablation(**kwargs):
    """Mocked per_edge_type_ablation -- records the val_dataloader it received and
    returns a minimal baseline dict."""
    _fake_ablation.val_dataloaders.append(kwargs.get("val_dataloader"))
    return {"baseline_r2": 0.0, "baseline_n": 0, "per_edge_type": []}


def _fake_batch(n=2):
    """A minimal batch dict analyze_one_fold consumes (subject_ids + a tensor the
    device-move touches + the FiLM metadata the per-fold refresh replaces)."""
    return {
        "subject_ids": [f"donor_{i}" for i in range(n)],
        "ccc_edge_type": torch.zeros(0, dtype=torch.long),
        "metadata": torch.zeros(n, 8),
    }


def _args(**overrides) -> argparse.Namespace:
    """The producer's REAL parser defaults, overridden per test.

    Hand-listing the fields ``analyze_one_fold`` reads makes the fixture go stale on
    every new flag: the function then raises ``AttributeError`` on an argument the
    test does not care about, which reads as a seam failure rather than a stale
    fixture. Deriving from ``build_parser`` keeps them in step.
    """
    args = mod.build_parser().parse_args([])
    args.out_dir = "outputs/tmp"
    for key, value in overrides.items():
        assert hasattr(args, key), (
            f"{key!r} is not a parser argument; the override would create an "
            "attribute the producer never reads"
        )
        setattr(args, key, value)
    return args


def _install_common_fakes(monkeypatch, *, dm_batches):
    """Fake the heavy machinery shared by the branch tests (ckpt / model-load /
    extractor / ablation). Returns the _FakeDataModule so callers inspect the spy."""
    dm = _FakeDataModule(dm_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeLitModule(), dm, None),
    )
    _fake_extract.batches = []
    _fake_ablation.val_dataloaders = []
    monkeypatch.setattr(mod, "extract_hgt_edge_attention", _fake_extract)
    monkeypatch.setattr(mod, "per_edge_type_ablation", _fake_ablation)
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
        mod.analyze_one_fold(args, fold=0, device=torch.device("cpu"))


def test_seaad_branch_feeds_batch_to_extract_and_ablation(monkeypatch):
    """cohort=seaad sources the batch from build_seaad_region_batch (right region)
    and feeds it to BOTH the extractor and the ablation, without calling
    dm.val_dataloader()."""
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
    seaad_batch = _fake_batch()

    def _fake_provider(region, cohort, **kwargs):
        calls["region"] = region
        calls["cohort"] = cohort
        calls["kwargs"] = kwargs
        return seaad_batch

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    out = mod.analyze_one_fold(
        _args(cohort="seaad", region="MTG"), fold=0, device=torch.device("cpu")
    )

    # The batch provider was the source, built for the requested region.
    assert calls["region"] == "MTG"
    assert _FakeCohort.last_region == "MTG"
    # Faithful FiLM metadata age stats were sourced and passed through.
    assert calls["kwargs"]["age_mean"] == 70.0
    assert calls["kwargs"]["age_std"] == 5.0
    # The ROSMAP val dataloader was NOT touched on the seaad path.
    assert dm.val_dataloader_calls == 0
    # BOTH consumers received the SEA-AD batch: the extractor consumed it (its
    # subject_ids survive the device-move), and the ablation's val_dataloader is the
    # one-element seaad list holding that same batch object.
    assert _fake_extract.batches
    assert _fake_extract.batches[0]["subject_ids"] == seaad_batch["subject_ids"]
    assert _fake_ablation.val_dataloaders
    # The ablation receives the one-element seaad list. Its element is the per-fold
    # metadata refresh of the provider's batch: a shallow copy over the same tensors,
    # so identity holds key by key everywhere except the refreshed FiLM vector.
    ablation_batches = list(_fake_ablation.val_dataloaders[0])
    assert len(ablation_batches) == 1
    assert ablation_batches[0]["subject_ids"] is seaad_batch["subject_ids"]
    assert ablation_batches[0]["ccc_edge_type"] is seaad_batch["ccc_edge_type"]
    assert ablation_batches[0]["metadata"].shape == seaad_batch["metadata"].shape
    # The seaad branch still produced the standard per-fold result dict.
    assert set(out) == {
        "fold", "ckpt_path", "val_subject_ids",
        "per_edge_type_attention_mean", "per_edge_type_edge_counts",
        "pair_agg", "ablation",
    }


def test_rosmap_branch_does_not_touch_seaad(monkeypatch):
    """cohort=rosmap (default) uses dm.val_dataloader() and never calls the SEA-AD
    batch provider (the deployed path is untouched)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    out = mod.analyze_one_fold(
        _args(cohort="rosmap"), fold=0, device=torch.device("cpu")
    )

    # The ROSMAP path used the deployed val dataloader exactly once, and the
    # ablation received THAT rosmap loader.
    assert dm.val_dataloader_calls == 1
    assert _fake_ablation.val_dataloaders
    assert isinstance(out["ablation"], dict)
