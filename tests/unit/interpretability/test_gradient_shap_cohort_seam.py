"""Tests for the --cohort/--region seam on gradient_shap_smoothgrad_attribution.py.

The seam lets the deployed GradientSHAP + SmoothGrad robustness attribution run on
either ROSMAP (default, byte unchanged) or a SEA-AD region (``--cohort seaad
--region <R>``, batches from ``build_seaad_region_batch``). These tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error.
  * the seaad branch sources its batches from ``build_seaad_region_batch`` ONCE PER
    DONOR (``donors=[donor]``), keeping each batch single-subject to satisfy this
    script's ``batch_size=1`` / single-subject-baseline contract, and does NOT touch
    ``dm.val_dataloader()``.
  * the rosmap (default) branch never calls ``build_seaad_region_batch`` (the
    deployed path is untouched).

They are deliberately GPU-free and run NO real attribution: the wrappers, the
GradientSHAP / SmoothGrad / IntegratedGradients drivers, the checkpoint load, the
cohort build, the splits / age-stats, and the batch provider are all monkeypatched
to lightweight fakes.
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
    gradient_shap_smoothgrad_attribution as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / attribution)
# --------------------------------------------------------------------------- #
class _FakeWrapper:
    """Stands in for BOTH ``_ResDecCompositeWrapper`` and ``_BatchTilingWrapper``.

    Records the fixed batch and returns a tiny per-donor prediction with no real
    encoder forward. ``__init__`` accepts either a model or a base wrapper (the
    script wraps ``_ResDecCompositeWrapper(model)`` inside ``_BatchTilingWrapper``)."""

    def __init__(self, model_or_base):
        self._inner = model_or_base
        self.fixed = None

    def to(self, device):  # noqa: D401 - mirror nn.Module.to chaining
        return self

    def set_fixed_inputs(self, batch):
        self.fixed = batch

    def __call__(self, pseudobulk):
        return torch.zeros(pseudobulk.shape[0])


class _FakeGradientShap:
    """Stands in for ``captum.attr.GradientShap`` — ``attribute`` returns a
    same-shape zero tensor without running the real sampling."""

    def __init__(self, wrapper):
        self.wrapper = wrapper

    def attribute(self, pseudobulk, *, baselines, n_samples, stdevs):
        return torch.zeros_like(pseudobulk)


class _FakeIG:
    """Stands in for ``captum.attr.IntegratedGradients`` (wrapped by NoiseTunnel)."""

    def __init__(self, wrapper):
        self.wrapper = wrapper


class _FakeNoiseTunnel:
    """Stands in for ``captum.attr.NoiseTunnel`` — ``attribute`` returns a
    same-shape zero tensor without running the real smoothgrad path."""

    def __init__(self, ig):
        self.ig = ig

    def attribute(self, pseudobulk, **kwargs):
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
    """SeaadCohort stub — ``from_config`` records the region, ``outcome`` returns
    the donor roster (a pandas Series whose index is the sorted donors), and
    ``covariates`` the sex / age the per-fold FiLM metadata refresh recomputes from."""

    last_region = None
    _roster = ["dMTG1", "dMTG2", "dMTG3"]

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series([0.0] * len(self._roster), index=list(self._roster))

    def covariates(self):
        return pd.DataFrame(
            {"sex": [1.0, 0.0, 1.0], "age": [80.0, 90.0, 75.0]},
            index=list(self._roster),
        )


def _fake_batch(n=1, n_ct=31, n_genes=8):
    """A minimal single-subject batch dict the fold GS+SG loop consumes.

    ``n=1`` by default: ``_make_gradient_shap_baselines`` asserts a single-subject
    batch, so the seam's batches must be single-subject. ``metadata`` is present
    because the seaad path REPLACES it per fold rather than creating it, and refuses a
    batch that carries none."""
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
        n_steps=2,
        internal_batch_size=1,
        top_k=5,
        gs_n_samples=2,
        gs_n_baselines=1,
        gs_stdevs=0.1,
        gs_batched_samples=False,
        sg_n_samples=2,
        sg_stdevs=0.1,
        sg_nt_batch_size=0,
        baseline_seed=42,
        metadata_path=None,
        precomputed_dir=None,
        attribution_batch_size=1,
        cohort="rosmap",
        region=None,
        input_shuffle="none",
    )
    base.update(overrides)
    # DERIVED from the producer's parser. The dests the dict omits, ``ig_npz_path``,
    # ``smoke``, ``smoke_max_min`` and the two overwrite guards, are read inside ``main``
    # only, and every test here drives ``attribute_one_fold`` directly, so supplying them
    # at their parser defaults changes nothing that executes.
    return args_for(mod, **base)


def _install_common_fakes(monkeypatch, *, dm_batches):
    """Fake the heavy machinery shared by the branch tests (ckpt / model-load /
    wrappers / GradientSHAP / SmoothGrad). Returns the _FakeDataModule spy."""
    dm = _FakeDataModule(dm_batches)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (torch.nn.Module(), dm, None),
    )
    monkeypatch.setattr(mod, "_ResDecCompositeWrapper", _FakeWrapper)
    monkeypatch.setattr(mod, "_BatchTilingWrapper", _FakeWrapper)
    monkeypatch.setattr(mod, "GradientShap", _FakeGradientShap)
    monkeypatch.setattr(mod, "IntegratedGradients", _FakeIG)
    monkeypatch.setattr(mod, "NoiseTunnel", _FakeNoiseTunnel)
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


def test_seaad_branch_calls_batch_provider_per_donor(monkeypatch):
    """cohort=seaad sources ONE batch PER donor from build_seaad_region_batch (with
    donors=[donor] and the right region) and does NOT call dm.val_dataloader()."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _install_common_fakes(monkeypatch, dm_batches=[_fake_batch()])

    # Splits + age stats + cohort are monkeypatched so no disk / ROSMAP metadata
    # is touched; the batch provider is a spy returning a tiny single-subject batch.
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    provider_calls: list[dict] = []

    def _fake_provider(region, cohort, **kwargs):
        provider_calls.append({"region": region, "cohort": cohort, "kwargs": kwargs})
        return _fake_batch(n=1)

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    out = mod.attribute_one_fold(
        _args(cohort="seaad", region="MTG"), fold=0, device=torch.device("cpu")
    )

    # One provider call per donor in the roster, each with donors=[donor].
    assert len(provider_calls) == len(_FakeCohort._roster)
    assert [c["region"] for c in provider_calls] == ["MTG"] * len(_FakeCohort._roster)
    assert [c["kwargs"]["donors"] for c in provider_calls] == [
        ["dMTG1"], ["dMTG2"], ["dMTG3"]
    ]
    assert _FakeCohort.last_region == "MTG"
    # Faithful FiLM metadata age stats were sourced and passed through every call.
    assert all(c["kwargs"]["age_mean"] == 70.0 for c in provider_calls)
    assert all(c["kwargs"]["age_std"] == 5.0 for c in provider_calls)
    # The ROSMAP val dataloader was NOT touched on the seaad path.
    assert dm.val_dataloader_calls == 0
    # The seaad branch still produced the standard per-fold attribution dict.
    assert set(out) == {
        "subject_ids", "gradientshap", "smoothgrad", "predictions_residual", "fold",
    }
    assert out["gradientshap"].ndim == 3
    assert out["smoothgrad"].ndim == 3
    # One row per donor (3 single-subject batches concatenated).
    assert out["gradientshap"].shape[0] == len(_FakeCohort._roster)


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
    assert isinstance(out["gradientshap"], np.ndarray)
