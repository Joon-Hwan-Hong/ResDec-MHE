"""Tests for the 3-target LOCO driver run_loco_zero_out.py (Task 2.2 + the cohort seam).

LOCO reports Delta(predictive accuracy vs the true label) as BOTH delta_r2 and
delta_spearman at THREE targets (design D18): residual-LOCO (the deployed cache path,
its delta-R2 field kept as ``delta_r2_vs_canonical``), base-LOCO, and true-composite. The
cohort seam runs it on ROSMAP (default, the residual path byte-unchanged) or a SEA-AD
region (``--cohort seaad --region <R>``, donor-chunk encoder split + the P4 base). These
tests prove:

  * ``--cohort`` defaults to ``rosmap``; ``--cohort seaad`` needs ``--region``.
  * the ROSMAP residual-LOCO ``delta_r2_vs_canonical`` is computed from the SAME
    cache-based ``_zero_out_and_predict`` outputs as the pre-change single-target script
    (the new base/true machinery does not perturb it).
  * ``delta_spearman`` is FINITE on a non-degenerate fixture (all 3 targets).
  * true-composite differs from residual-LOCO exactly when the base USES the CT
    (base_delta[:, c] != 0), and matches it when the base does NOT (base_delta[:, c] == 0).
  * SEA-AD builds donor-chunk batches (right sublists), uses the CHUNKED forward + the P4
    ``base_ct_deltas``, and loads NO tabpfn_outer cache.

The tests drive ``main()`` directly with the heavy machinery (ckpt pick, model-load, base
context, the zero-out forward, the occlusion primitives, the cohort build) monkeypatched
to lightweight fakes. They are GPU-free and run NO real model forward / TabPFN.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from tests.support.driver_args import args_for  # noqa: E402
from tests.support.encoder_double import CachedCellEmbDouble
from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_loco_zero_out as mod,
)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / forward)
# --------------------------------------------------------------------------- #
class _FakeCohort:
    """SeaadCohort stub -- from_config records the region; outcome() gives the roster."""

    last_region = None
    roster = ["d0", "d1", "d2", "d3", "d4"]

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        # seaad_region_roster derives the roster from list(outcome(...).index); only the
        # index (donor order) is consumed, not the values.
        return pd.Series(range(len(self.roster)), index=list(self.roster))


def _rosmap_batch(subject_ids):
    """A minimal ROSMAP val batch (the residual path + _rosmap_base_true_arrays are
    mocked, so only subject_ids / pseudobulk / cognition need to be present)."""
    n = len(subject_ids)
    return {
        "subject_ids": list(subject_ids),
        "pseudobulk": torch.zeros(n, 2, 4),
        "region_pseudobulk": torch.zeros(n, 6, 2, 4),
        "cognition": torch.zeros(n, 1),
    }


def _seaad_batch(donors, nan_donors=()):
    """A SEA-AD donor-chunk batch: cognition maps donor 'd{i}' -> i (non-constant true_y),
    or NaN for any donor in ``nan_donors`` (the D19 finite-cognition-mask fixture).
    pseudobulk is the query base_ct_deltas would read (mocked, so only its shape matters)."""
    n = len(donors)
    cog = torch.tensor(
        [[float("nan") if d in nan_donors else float(d[1:])] for d in donors],
        dtype=torch.float32,
    )
    return {
        "subject_ids": list(donors),
        "pseudobulk": torch.zeros(n, 2, 4),
        "region_pseudobulk": torch.zeros(n, 6, 2, 4),
        "cognition": cog,
    }


_ROSMAP_SENTINEL = [_rosmap_batch(["r1", "r2", "r3"])]


def _args(tmp_path, **overrides) -> argparse.Namespace:
    """Defaults for a tiny rosmap run, DERIVED from the driver's own parser.

    The dict below is applied as OVERRIDES on top of ``build_parser().parse_args([])``, so the
    values this fixture deliberately differs on are preserved while any dest the parser declares
    and this dict omits arrives at its real default instead of being absent.

    That absence was the bug. This docstring used to claim "every field main() reads", which a
    hand-built Namespace cannot enforce, and on 2026-08-06 it was false: adding
    ``--predict-chunk-size`` made main() read a dest not listed here and three tests in this file
    failed with AttributeError at runtime, with nothing in the change pointing here.
    """
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        canonical_dir=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        tabpfn_dir=_WORKTREE_ROOT / "data/canonical",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        top_k=2000,
        seed=42,
        n_folds=2,
        n_cell_types=2,
        device="cpu",
        out_dir=tmp_path,
        metadata_path=None,
        precomputed_dir=None,
        cohort="rosmap",
        region=None,
        seaad_encoder_chunk=2,
        bracket="raw",
        predict_chunk_size=1,
        # These fixtures PLANT the base context (a fake `_load_base_context` returning
        # zeros) while `tabpfn_dir` points at the real deployed cache, so the runtime
        # faithfulness check would compare a planted base against real values and raise.
        # The tests that exercise that check set it back on.
        check_base=False,
    )
    base.update(overrides)
    return args_for(mod, **base)


def _install_shared_fakes(monkeypatch):
    """Fakes common to every main()-driving test (config load stays real)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(mod, "resolve_tabpfn_cache_dir", lambda **k: "")
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )
    monkeypatch.setattr(
        mod, "_load_base_context",
        lambda cfg, args, fold, splits: (
            np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32),
            [0, 1, 2, 3, 4],
        ),
    )
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)


def _install_rosmap_fakes(monkeypatch, *, val_batches=_ROSMAP_SENTINEL, load_kwargs=None):
    _install_shared_fakes(monkeypatch)

    def _fake_load(cfg, ckpt, splits, fold, device, **kwargs):
        if load_kwargs is not None:
            load_kwargs.append(kwargs)
        return object(), object(), val_batches

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _fake_load)
    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", lambda d, fold: {})
    # _zero_out_and_predict is separately faked in these tests, so the cached cell
    # branch/metadata it would read are never touched: pass batches through untouched.
    monkeypatch.setattr(
        mod, "_prepare_val_batches_cached",
        lambda model, val_batches, device: [(b, None, None) for b in val_batches],
    )


# --------------------------------------------------------------------------- #
# Parser / guard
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


# --------------------------------------------------------------------------- #
# Test 3: ROSMAP residual-LOCO delta_r2_vs_canonical == the cache-path value
# --------------------------------------------------------------------------- #
def _make_zero_out(true_y, comp_canon, comp_by_ct):
    """A _zero_out_and_predict spy: canonical for ct=None, comp_by_ct[c] per CT."""
    true_y = np.asarray(true_y, dtype=np.float64)

    def _spy(model, prepared_batches, ct_to_zero, tabpfn_outer_map):
        sids = np.array([f"s{i}" for i in range(true_y.size)], dtype=object)
        comp = comp_canon if ct_to_zero is None else comp_by_ct[ct_to_zero]
        return sids, np.asarray(comp, dtype=np.float64), true_y

    return _spy


def _make_base_true(base_unocc, f1_unocc, base_delta, residual_delta, true_bt):
    """A _rosmap_base_true_arrays spy returning fixed per-fold arrays."""

    def _spy(model, val_batches, X, y, idx, args, device):
        return (
            # The producer returns the base arm's subject ids first, so the runtime base
            # self-check can align its recompute against the arm's own cached OOF base.
            [str(s) for b in val_batches for s in b["subject_ids"]],
            np.asarray(base_unocc, dtype=np.float64),
            np.asarray(f1_unocc, dtype=np.float64),
            np.asarray(base_delta, dtype=np.float64),
            np.asarray(residual_delta, dtype=np.float64),
            np.asarray(true_bt, dtype=np.float64),
        )

    return _spy


def test_rosmap_residual_delta_r2_matches_cache_path(monkeypatch, tmp_path):
    """The residual-LOCO delta_r2_vs_canonical equals mean_f R2(loco_c) - mean_f
    R2(canonical) computed from the SAME cache-based _zero_out_and_predict outputs the
    single-target script used, and is INDEPENDENT of the new base/true machinery."""
    _install_rosmap_fakes(monkeypatch)
    true_y = [0.0, 1.0, 2.0, 3.0]
    comp_canon = [0.0, 1.0, 2.0, 3.0]           # residual canonical: R2 = 1.0
    comp_ct0 = [0.2, 1.0, 2.0, 3.0]             # CT0 zeroed
    comp_ct1 = [0.0, 1.0, 2.0, 3.3]             # CT1 zeroed
    monkeypatch.setattr(
        mod, "_zero_out_and_predict",
        _make_zero_out(true_y, comp_canon, [comp_ct0, comp_ct1]),
    )
    # The base/true machinery is set to arbitrary (different-looking) arrays: the residual
    # field must NOT depend on it.
    monkeypatch.setattr(
        mod, "_rosmap_base_true_arrays",
        _make_base_true(
            base_unocc=[5.0, 6.0, 7.0, 8.0], f1_unocc=[0.1, 0.2, 0.3, 0.4],
            base_delta=[[9.0, 9.0], [9.0, 9.0], [9.0, 9.0], [9.0, 9.0]],
            residual_delta=[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
            true_bt=[0.0, 1.0, 2.0, 3.0],
        ),
    )

    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0

    rows = json.loads((tmp_path / "loco_per_celltype.json").read_text())["per_cell_type"]
    by_ct = {r["cell_type_index"]: r for r in rows}

    # Analytic expectation = the pre-change single-target aggregation (2 identical folds).
    r2_canon = r2_score(true_y, comp_canon)
    for ct, comp_ct in [(0, comp_ct0), (1, comp_ct1)]:
        expected = float(np.mean([r2_score(true_y, comp_ct)] * 2)) - float(
            np.mean([r2_canon] * 2)
        )
        assert by_ct[ct]["delta_r2_vs_canonical"] == pytest.approx(expected, abs=0.0)
        # The existing residual fields are preserved.
        assert by_ct[ct]["per_fold_r2"] == pytest.approx([r2_score(true_y, comp_ct)] * 2)
    # provenance keeps the byte-identical residual canonical field.
    prov = json.loads((tmp_path / "loco_per_celltype.json").read_text())["provenance"]
    assert prov["canonical_5fold_r2"] == pytest.approx([r2_canon, r2_canon])
    assert prov["cohort"] == "rosmap"
    assert prov["targets"] == ["residual", "base", "true_composite"]


# --------------------------------------------------------------------------- #
# INTEGRATION: the real (non-mocked) _prepare_val_batches_cached +
# _zero_out_and_predict composition matches a naive full-forward reference.
# --------------------------------------------------------------------------- #
class _FakeCachedEncoder(CachedCellEmbDouble):
    """Cell-branch stand-in exposing the cached-forward API
    (``compute_cell_emb_only`` / ``forward_with_cached_cell_emb``) that
    ``_prepare_val_batches_cached`` + ``_zero_out_and_predict`` call for real (neither
    is mocked in :func:`test_zero_out_and_predict_real_composition_matches_naive_reference`)."""

    def compute_cell_emb_only(self, batch):
        B = int(batch["pseudobulk"].shape[0])
        return torch.zeros(B, 1)  # fixed; the fake head reads ``attended``, not cell_emb

    def _forward_cached(self, batch, cell_emb):
        return {"attended": batch["pseudobulk"]}  # [B, C, G]


class _FakeCachedResidualModel:
    """f_hat_1 = sum of ``used_ct``'s pseudobulk row + the cognition-derived FiLM sum
    (mirrors ``ResDecLightningModule``'s ``encoder -> attended -> head`` shape, exposing
    the real cached-path API)."""

    def __init__(self, used_ct):
        self.encoder = _FakeCachedEncoder()
        self.used_ct = used_ct

    @staticmethod
    def _get_metadata(batch, batch_size):
        return batch["cognition"].reshape(batch_size, -1)

    def head(self, attended, metadata):
        pred = attended[:, self.used_ct, :].sum(dim=1)  # [B]
        return {"prediction": pred + metadata.sum(dim=-1)}


def test_zero_out_and_predict_real_composition_matches_naive_reference():
    """Neither ``_prepare_val_batches_cached`` nor ``_zero_out_and_predict`` is mocked
    here (unlike every other test in this file): this proves the real composition
    reproduces a naive full-forward reference for the canonical (ct_to_zero=None), the
    USED CT zeroed (residual collapses to the metadata term), and an UNUSED CT zeroed
    (prediction unchanged from canonical) -- the gap the code-reviewer flagged after the
    D20-caching-extension refactor (every other test spies out both functions)."""
    n, C, G = 3, 4, 5
    used_ct = 2
    batch = {
        "subject_ids": ["s0", "s1", "s2"],
        "pseudobulk": torch.arange(n * C * G, dtype=torch.float32).reshape(n, C, G) + 1.0,
        "region_pseudobulk": torch.zeros(n, 6, C, G),
        "cognition": torch.tensor([[1.0], [2.0], [3.0]]),
    }
    model = _FakeCachedResidualModel(used_ct)
    tabpfn_map = {"s0": 10.0, "s1": 20.0, "s2": 30.0}

    prepared = mod._prepare_val_batches_cached(model, [batch], torch.device("cpu"))

    meta_sum = batch["cognition"].sum(dim=-1).numpy()
    tabpfn_add = np.array([10.0, 20.0, 30.0])

    # canonical: f_hat_1 = used_ct's row sum + metadata sum.
    sids, comp_canon, true_y = mod._zero_out_and_predict(model, prepared, None, tabpfn_map)
    naive_canon = batch["pseudobulk"][:, used_ct, :].sum(dim=1).numpy() + meta_sum
    np.testing.assert_allclose(comp_canon, naive_canon + tabpfn_add)
    np.testing.assert_array_equal(sids, ["s0", "s1", "s2"])
    np.testing.assert_allclose(true_y, [1.0, 2.0, 3.0])

    # the USED ct zeroed: f_hat_1 collapses to just the metadata sum.
    _, comp_used, _ = mod._zero_out_and_predict(model, prepared, used_ct, tabpfn_map)
    np.testing.assert_allclose(comp_used, meta_sum + tabpfn_add)

    # an UNUSED ct zeroed: prediction is unchanged from canonical (proves the cached
    # cell branch / metadata are correctly reused, not stale-zeroed across calls).
    unused_ct = 0
    assert unused_ct != used_ct
    _, comp_unused, _ = mod._zero_out_and_predict(model, prepared, unused_ct, tabpfn_map)
    np.testing.assert_allclose(comp_unused, naive_canon + tabpfn_add)


# --------------------------------------------------------------------------- #
# Test 1: delta_spearman is FINITE on a non-degenerate fixture (all 3 targets)
# --------------------------------------------------------------------------- #
def test_delta_spearman_finite_on_nondegenerate_fixture(monkeypatch, tmp_path):
    _install_rosmap_fakes(monkeypatch)
    true_y = [0.0, 1.0, 2.0, 3.0, 4.0]
    monkeypatch.setattr(
        mod, "_zero_out_and_predict",
        _make_zero_out(
            true_y,
            comp_canon=[0.1, 0.9, 2.1, 2.9, 4.1],
            comp_by_ct=[
                [0.2, 1.1, 1.9, 3.1, 3.8],
                [0.0, 1.2, 2.0, 2.8, 4.2],
            ],
        ),
    )
    monkeypatch.setattr(
        mod, "_rosmap_base_true_arrays",
        _make_base_true(
            base_unocc=[0.1, 1.0, 2.0, 3.0, 4.0],
            f1_unocc=[0.05, -0.05, 0.1, -0.1, 0.0],
            base_delta=[[0.2, -0.1], [-0.1, 0.2], [0.15, -0.1], [-0.2, 0.1], [0.1, -0.2]],
            residual_delta=[[0.03, 0.02], [-0.02, 0.01], [0.01, -0.01], [0.04, 0.0], [-0.03, 0.03]],
            true_bt=true_y,
        ),
    )

    rc = mod.main(_args(tmp_path, cohort="rosmap", n_cell_types=2))
    assert rc == 0

    rows = json.loads((tmp_path / "loco_per_celltype.json").read_text())["per_cell_type"]
    for r in rows:
        for prefix in (
            "residual_delta_spearman", "base_delta_spearman",
            "true_composite_delta_spearman",
        ):
            assert np.isfinite(r[prefix]), f"{prefix} not finite for CT {r['cell_type_index']}"
            assert r[f"{prefix}_finite_folds"] == 2  # both folds finite
            assert all(np.isfinite(v) for v in r[f"{prefix}_per_fold"])


# --------------------------------------------------------------------------- #
# SEA-AD common install (chunked forward + P4 base)
# --------------------------------------------------------------------------- #
# Fixed SEA-AD fold arrays (roster d0..d4, C=2). base_delta col 0 nonzero, col 1 zero.
_SEAAD_BASE_UNOCC = np.array([0.10, 1.05, 1.95, 3.10, 3.90])
_SEAAD_F1_UNOCC = np.array([0.00, 0.05, -0.05, 0.10, 0.00])
_SEAAD_RESIDUAL_DELTA = np.array(
    [[0.03, 0.02], [-0.02, 0.01], [0.01, -0.01], [0.04, 0.00], [-0.03, 0.03]]
)
_SEAAD_BASE_DELTA = np.array(
    [[0.20, 0.0], [-0.10, 0.0], [0.15, 0.0], [-0.20, 0.0], [0.10, 0.0]]
)


def _install_seaad_fakes(monkeypatch, *, provider_calls, load_kwargs=None, nan_donors=()):
    _install_shared_fakes(monkeypatch)

    def _fake_load(cfg, ckpt, splits, fold, device, **kwargs):
        if load_kwargs is not None:
            load_kwargs.append(kwargs)
        # On seaad the ROSMAP val dataloader is discarded (collect_val_batches=False).
        return object(), None, None

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _fake_load)
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    def _fake_provider(region, cohort, *, donors, age_mean, age_std, **kwargs):
        provider_calls.append(
            {"region": region, "donors": list(donors),
             "age_mean": age_mean, "age_std": age_std}
        )
        return _seaad_batch(donors, nan_donors)

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    def _fake_res_chunked(model, chunk_batches, **kwargs):
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        return _SEAAD_RESIDUAL_DELTA.copy(), sids

    def _fake_f1_chunked(model, chunk_batches):
        return _SEAAD_F1_UNOCC.copy()

    # Signature kept EXPLICIT rather than absorbing extras with **kwargs. A fake that accepts
    # anything cannot notice the real `base_ct_deltas` growing a parameter, and this stub exists
    # to stand in for that function faithfully. The cost is that a new kwarg breaks this line
    # (it did, with --predict-chunk-size on 2026-08-06); the benefit is that the break is visible
    # here rather than silently swallowed. #450 removes the duplication properly.
    def _fake_base(query_pb, X, y, idx, *, seed=42, device="cpu", return_unoccluded=False,
                   predict_chunk_size=1):
        n = np.asarray(query_pb).shape[0]
        bd = _SEAAD_BASE_DELTA[:n].copy()
        if return_unoccluded:
            return bd, _SEAAD_BASE_UNOCC[:n].copy()
        return bd

    monkeypatch.setattr(mod, "residual_ct_deltas_chunked", _fake_res_chunked)
    monkeypatch.setattr(mod, "deployed_residual_forward_chunked", _fake_f1_chunked)
    monkeypatch.setattr(mod, "base_ct_deltas", _fake_base)
    # The single-batch residual + the tabpfn cache must NOT be touched on seaad.
    monkeypatch.setattr(
        mod, "residual_ct_deltas",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("chunked path only on seaad")),
    )
    monkeypatch.setattr(
        mod, "_load_tabpfn_outer_map",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no tabpfn cache on seaad")),
    )


# --------------------------------------------------------------------------- #
# Test 4: SEA-AD builds donor-chunks + chunked forward + P4 base, NO tabpfn cache
# --------------------------------------------------------------------------- #
def test_seaad_builds_donor_chunks_and_uses_chunked_forward(monkeypatch, tmp_path):
    provider_calls: list = []
    load_kwargs: list = []
    _install_seaad_fakes(monkeypatch, provider_calls=provider_calls, load_kwargs=load_kwargs)

    rc = mod.main(_args(tmp_path, cohort="seaad", region="MTG", seaad_encoder_chunk=2))
    assert rc == 0

    # Region batches built PER donor-chunk (roster of 5, chunk 2 -> 3 chunks/fold, 2 folds),
    # for the requested region with faithful ROSMAP fold-train age stats.
    assert [c["donors"] for c in provider_calls] == [
        ["d0", "d1"], ["d2", "d3"], ["d4"],
        ["d0", "d1"], ["d2", "d3"], ["d4"],
    ]
    assert all(c["region"] == "MTG" for c in provider_calls)
    assert _FakeCohort.last_region == "MTG"
    assert all(c["age_mean"] == 70.0 and c["age_std"] == 5.0 for c in provider_calls)
    # F2: the seaad model-load must NOT build the discarded ROSMAP val dataloader.
    assert load_kwargs and all(k.get("collect_val_batches") is False for k in load_kwargs)

    prov = json.loads((tmp_path / "loco_per_celltype.json").read_text())["provenance"]
    assert prov["cohort"] == "seaad"
    assert prov["region"] == "MTG"
    assert prov["n_folds"] == 2


def test_rosmap_does_not_touch_seaad_paths(monkeypatch, tmp_path):
    """cohort=rosmap (default) never calls the SEA-AD chunk builder / chunked forward /
    batch provider (the deployed path is untouched)."""
    _install_rosmap_fakes(monkeypatch)
    monkeypatch.setattr(
        mod, "_zero_out_and_predict",
        _make_zero_out([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0],
                       [[0.1, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 2.9]]),
    )
    monkeypatch.setattr(
        mod, "_rosmap_base_true_arrays",
        _make_base_true([0.1, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0],
                        [[0.1, 0.2]] * 4, [[0.0, 0.1]] * 4, [0.0, 1.0, 2.0, 3.0]),
    )
    for name in ("build_seaad_region_batch", "residual_ct_deltas_chunked",
                 "deployed_residual_forward_chunked", "_seaad_chunk_batches"):
        monkeypatch.setattr(
            mod, name,
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError(f"{name} must NOT run for rosmap")
            ),
        )
    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0


# --------------------------------------------------------------------------- #
# Test 2: true-composite differs from residual-LOCO iff the base uses the CT
# --------------------------------------------------------------------------- #
def test_true_composite_differs_iff_base_uses_ct(monkeypatch, tmp_path):
    """On SEA-AD (all 3 targets share the base_unocc + f_hat_1 canonical), the
    true-composite composite = residual composite + base_delta[:, c]. So the
    true_composite delta_r2 equals the residual delta_r2_vs_canonical exactly when
    base_delta[:, c] == 0 (CT 1 here) and differs when base_delta[:, c] != 0 (CT 0)."""
    provider_calls: list = []
    _install_seaad_fakes(monkeypatch, provider_calls=provider_calls)

    rc = mod.main(_args(tmp_path, cohort="seaad", region="DFC", seaad_encoder_chunk=2))
    assert rc == 0

    rows = json.loads((tmp_path / "loco_per_celltype.json").read_text())["per_cell_type"]
    by_ct = {r["cell_type_index"]: r for r in rows}

    # CT1: base does NOT use it (base_delta[:, 1] == 0) -> true-composite == residual.
    assert by_ct[1]["true_composite_delta_r2"] == pytest.approx(
        by_ct[1]["delta_r2_vs_canonical"], abs=1e-12
    )
    # CT0: base USES it (base_delta[:, 0] != 0) -> true-composite differs from residual.
    assert by_ct[0]["true_composite_delta_r2"] != pytest.approx(
        by_ct[0]["delta_r2_vs_canonical"], abs=1e-9
    )

    # Independent analytic cross-check of the SEA-AD composite math for CT0.
    true_y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    canonical = _SEAAD_BASE_UNOCC + _SEAAD_F1_UNOCC
    resid0 = canonical + _SEAAD_RESIDUAL_DELTA[:, 0]
    true0 = resid0 + _SEAAD_BASE_DELTA[:, 0]
    exp_resid = r2_score(true_y, resid0) - r2_score(true_y, canonical)
    exp_true = r2_score(true_y, true0) - r2_score(true_y, canonical)
    assert by_ct[0]["delta_r2_vs_canonical"] == pytest.approx(exp_resid)
    assert by_ct[0]["true_composite_delta_r2"] == pytest.approx(exp_true)

    # base-LOCO delta_spearman is finite + matches the analytic per-fold value.
    base0 = canonical + _SEAAD_BASE_DELTA[:, 0]
    exp_base_sp = spearmanr(true_y, base0)[0] - spearmanr(true_y, canonical)[0]
    assert by_ct[0]["base_delta_spearman"] == pytest.approx(exp_base_sp)
    assert by_ct[0]["base_delta_spearman_finite_folds"] == 2


# --------------------------------------------------------------------------- #
# D19: SEA-AD masks NaN-cognition donors at scoring (score the finite subset)
# --------------------------------------------------------------------------- #
def test_seaad_masks_nan_cognition_donors(monkeypatch, tmp_path):
    """D19 (EXP-074 estimand): a SEA-AD fold with a NaN-cognition donor scores the FINITE
    subset, so every delta is FINITE (NOT the degenerate all-NaN that PROPAGATE gives).
    The forward + deltas stay full-roster (5 donors); only R2 / Spearman drop the NaN
    donor. The masked count (4/5) is recorded per fold."""
    provider_calls: list = []
    _install_seaad_fakes(monkeypatch, provider_calls=provider_calls, nan_donors={"d2"})

    rc = mod.main(_args(tmp_path, cohort="seaad", region="MEC", seaad_encoder_chunk=2))
    assert rc == 0

    out = json.loads((tmp_path / "loco_per_celltype.json").read_text())
    # Masked count recorded: 4/5 finite-cognition donors per fold (d2 dropped), 2 folds.
    assert out["provenance"]["scored_donors_per_fold"] == [[4, 5], [4, 5]]

    scalar_fields = (
        "delta_r2_vs_canonical", "base_delta_r2", "true_composite_delta_r2",
        "residual_delta_spearman", "base_delta_spearman", "true_composite_delta_spearman",
    )
    for r in out["per_cell_type"]:
        for f in scalar_fields:
            assert np.isfinite(r[f]), f"{f} not finite for CT {r['cell_type_index']}"
        for f in ("residual_delta_spearman", "base_delta_spearman",
                  "true_composite_delta_spearman"):
            assert r[f"{f}_finite_folds"] == 2  # both folds finite on the masked subset

    # The residual delta_r2 is scored on the finite subset (d2 dropped), not the full 5.
    by_ct = {r["cell_type_index"]: r for r in out["per_cell_type"]}
    finite = np.array([True, True, False, True, True])
    true_y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])[finite]
    canonical = (_SEAAD_BASE_UNOCC + _SEAAD_F1_UNOCC)[finite]
    resid0 = (_SEAAD_BASE_UNOCC + _SEAAD_F1_UNOCC + _SEAAD_RESIDUAL_DELTA[:, 0])[finite]
    exp_resid0 = r2_score(true_y, resid0) - r2_score(true_y, canonical)
    assert by_ct[0]["delta_r2_vs_canonical"] == pytest.approx(exp_resid0)


def test_a_subject_missing_from_the_base_cache_is_NAMED_not_silently_NaNed():
    """THE DEFECT THIS NAMES: `tabpfn_outer_map.get(sid, np.nan)` substituted NaN for a
    subject absent from the out-of-fold base cache. It did not reach a reported number,
    because sklearn's r2_score raises on a NaN prediction, so the run hard-stopped
    anyway. It stopped in a DIFFERENT module with a message that never said WHICH subject
    was missing. Diagnosability, not correctness, and cheap to fix.

    Driven through the real `_zero_out_and_predict` with a deliberately incomplete map.
    """
    import numpy as np
    import torch

    from scripts.resdec_mhe.interpretability.run_loco_zero_out import (
        _zero_out_and_predict,
    )

    batch = {
        "subject_ids": ["S_present", "S_MISSING"],
        "cognition": torch.tensor([0.5, -0.5]),
        "pseudobulk": torch.ones(2, 3, 4),
    }

    # The residual forward legitimately runs BEFORE the per-subject loop, so it is
    # stubbed rather than asserted against; the guard sits inside that loop.
    import scripts.resdec_mhe.interpretability.run_loco_zero_out as loco_mod

    original = loco_mod.deployed_residual_forward_cached
    loco_mod.deployed_residual_forward_cached = (
        lambda *a, **k: np.array([0.01, 0.02], dtype=np.float64)
    )
    try:
        prepared = [(batch, torch.zeros(2, 2), {})]
        incomplete = {"S_present": 0.1}  # S_MISSING deliberately absent
        with pytest.raises(KeyError, match="S_MISSING"):
            _zero_out_and_predict(object(), prepared, None, incomplete)
    finally:
        loco_mod.deployed_residual_forward_cached = original
