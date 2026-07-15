"""Tests for the --cohort/--region seam on run_loco_zero_out.py.

The seam lets the deployed LOCO zero-out ablation run on either ROSMAP (default,
byte unchanged) or a SEA-AD region (``--cohort seaad --region <R>``, val batches
from ``build_seaad_region_batch`` instead of the ROSMAP val dataloader). These
tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error.
  * the seaad branch sources its val batches from ``build_seaad_region_batch``
    (with the right region + faithful fold-train age stats) and the batches fed to
    ``_zero_out_and_predict`` are the SEA-AD roster, NOT the ROSMAP val batches the
    shared model-load materialised.
  * the rosmap (default) branch never calls ``build_seaad_region_batch`` and feeds
    the deployed ROSMAP val batches to ``_zero_out_and_predict`` (untouched path).

Unlike captum/attention (which seam a per-fold ``attribute_one_fold`` helper), LOCO
acquires its batches INLINE in ``main()``, so these tests drive ``main()`` directly
with the heavy machinery (ckpt pick, model-load, tabpfn outer map, the zero-out
forward, the cohort build / splits / age-stats / batch provider) monkeypatched to
lightweight fakes. They are deliberately GPU-free and run NO real model forward.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_loco_zero_out as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / forward)
# --------------------------------------------------------------------------- #
class _FakeCohort:
    """SeaadCohort stub -- ``from_config`` records the region it was built for."""

    last_region = None

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)


def _fake_batch(subject_ids):
    """A minimal batch dict standing in for a collated val batch."""
    n = len(subject_ids)
    return {
        "subject_ids": list(subject_ids),
        "pseudobulk": torch.zeros(n, 2, 4),
        "region_pseudobulk": torch.zeros(n, 6, 2, 4),
        "cognition": torch.zeros(n, 1),
    }


# Distinct sentinel batch lists so a test can tell which SOURCE fed _zero_out.
_ROSMAP_SENTINEL = [_fake_batch(["rosmap_1", "rosmap_2", "rosmap_3"])]
_SEAAD_BATCH = _fake_batch(["seaad_1", "seaad_2", "seaad_3"])


def _args(tmp_path, **overrides) -> argparse.Namespace:
    """A Namespace with every field main() reads, defaults for a tiny rosmap run."""
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        canonical_dir=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        tabpfn_dir=_WORKTREE_ROOT / "data/canonical",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        n_folds=2,
        n_cell_types=2,
        device="cpu",
        out_dir=tmp_path,
        metadata_path=None,
        precomputed_dir=None,
        cohort="rosmap",
        region=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _fake_zero_out(received):
    """Build a spy for ``_zero_out_and_predict`` that records the val_batches it was
    handed on each call, and returns tiny r2-scoreable arrays."""

    def _spy(model, val_batches, ct_to_zero, tabpfn_outer_map, device):
        received.append(val_batches)
        sids = np.asarray(["a", "b", "c"], dtype=object)
        comp = np.asarray([0.1, 1.1, 2.1], dtype=np.float64)
        true_y = np.asarray([0.0, 1.0, 2.0], dtype=np.float64)
        return sids, comp, true_y

    return _spy


def _install_common_fakes(monkeypatch, received, *, rosmap_val_batches):
    """Fake the heavy per-fold machinery shared by the branch tests (ckpt pick,
    model-load, tabpfn map, zero-out forward). ``rosmap_val_batches`` is what the
    shared model-load returns as its materialised val batches."""
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )
    monkeypatch.setattr(
        mod,
        "load_fold_model_and_val_batches",
        lambda *a, **k: (object(), object(), rosmap_val_batches),
    )
    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", lambda d, fold: {})
    monkeypatch.setattr(mod, "_zero_out_and_predict", _fake_zero_out(received))


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap():
    """The parser default for --cohort is 'rosmap'; no cohort arg -> 'rosmap'."""
    parser = mod.build_parser()
    args = parser.parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None


def test_seaad_requires_region(tmp_path):
    """cohort=seaad with region=None raises a clear ValueError (before any load)."""
    args = _args(tmp_path, cohort="seaad", region=None)
    with pytest.raises(ValueError, match="region"):
        mod.main(args)


def test_seaad_branch_calls_batch_provider(monkeypatch, tmp_path):
    """cohort=seaad sources its val batches from build_seaad_region_batch (with the
    right region + faithful fold-train age stats) and feeds THOSE (not the ROSMAP
    model-load's val batches) to _zero_out_and_predict."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    received: list = []
    _install_common_fakes(monkeypatch, received, rosmap_val_batches=_ROSMAP_SENTINEL)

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
        return _SEAAD_BATCH

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    rc = mod.main(_args(tmp_path, cohort="seaad", region="MTG"))
    assert rc == 0

    # The batch provider was the source, built for the requested region.
    assert calls["region"] == "MTG"
    assert _FakeCohort.last_region == "MTG"
    # Faithful FiLM metadata age stats were sourced and passed through.
    assert calls["kwargs"]["age_mean"] == 70.0
    assert calls["kwargs"]["age_std"] == 5.0

    # Every _zero_out call (canonical + per-CT) got the SEA-AD roster batch, NOT the
    # ROSMAP val batches the shared model-load materialised.
    assert received, "expected _zero_out_and_predict to be called"
    for vb in received:
        assert vb == [_SEAAD_BATCH]
        assert vb is not _ROSMAP_SENTINEL


def test_rosmap_branch_does_not_touch_seaad(monkeypatch, tmp_path):
    """cohort=rosmap (default) feeds the deployed ROSMAP val batches to _zero_out and
    never calls the SEA-AD batch provider (the deployed path is untouched)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    received: list = []
    _install_common_fakes(monkeypatch, received, rosmap_val_batches=_ROSMAP_SENTINEL)

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0

    # Every _zero_out call got the deployed ROSMAP val batches (identity-preserved).
    assert received, "expected _zero_out_and_predict to be called"
    for vb in received:
        assert vb is _ROSMAP_SENTINEL
