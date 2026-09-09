"""Tests for the per-gene bake-off + importance driver run_per_gene_faithfulness.py (Task 2.3).

The driver runs the P1 bake-off (occlusion vs permutation, residual target, P10
deletion-AUC) on ROSMAP, SELECTS a primitive, and computes per-gene importance for three
targets (base / residual / composite) on either ROSMAP (out-of-fold PARTITION) or a SEA-AD
region (per-donor fold ENSEMBLE, reading the ROSMAP-selected primitive, bake-off NOT
re-run).

These tests are GPU-free and run NO real model / TabPFN: the heavy per-fold machinery
(model-load, base context, the base TabPFN per-gene deltas, the residual encoder per-gene
forwards, the deletion-AUC, the SEA-AD cohort build) is monkeypatched to lightweight
fakes returning [N, n_genes] arrays. They pin the seam + the bake-off contract:

  * ROSMAP runs the bake-off, records BOTH deletion-AUCs, and selects (tie -> occlusion).
  * SEA-AD reads the selected primitive and does NOT re-run the bake-off (deletion-AUC
    is never called; the CHUNKED residual is used, never the single-batch one).
  * ROSMAP folds PARTITION -> deltas concatenated; SEA-AD folds -> per-donor mean.
  * 3-target per-gene importance vectors are [n_genes]; composite = base + residual.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.whole_model import run_per_gene_faithfulness as mod
from tests.support.driver_args import args_for


_C = 2       # fake cell-type count (real run = 31)
_G = 4785    # real gene-panel width (the mocked per-gene fakes return this width)


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / TabPFN)
# --------------------------------------------------------------------------- #
class _FakeCohort:
    last_region = None
    roster = ["d0", "d1", "d2", "d3", "d4"]

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        # seaad_region_roster derives the roster from the outcome index (donors=None).
        return pd.Series(range(len(self.roster)), index=list(self.roster))


def _batch(sids):
    n = len(sids)
    return {
        "subject_ids": list(sids),
        "pseudobulk": torch.zeros(n, _C, 4),
        "region_pseudobulk": torch.zeros(n, 6, _C, 4),
        "cognition": torch.zeros(n, 1),
    }


def _args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        pred_root=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        metadata_path=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        precomputed_dir=_WORKTREE_ROOT / "data/precomputed",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        base_oof_dir=tmp_path,
        top_k=2000,
        out_dir=tmp_path,
        device="cpu",
        seed=42,
        n_folds=2,
        deletion_step=0.5,
        # The wiring tests default the base self-check OFF (it needs a synthetic OOF cache);
        # the dedicated M3 tests turn it ON explicitly.
        check_base=False,
        primitive="auto",
        rosmap_bakeoff_json=tmp_path / "rosmap" / "per_gene_importance.json",
        cohort="rosmap",
        region=None,
        seaad_encoder_chunk=20,
        bracket="raw",
    )
    # 1 is the deployed default: one predict per occluded query, reproducing every recorded
    # number exactly. Kept explicit because this fixture's callers rely on that value, not
    # because the dest list must be maintained by hand any more.
    base.setdefault("predict_chunk_size", 1)
    base.update(overrides)
    # DERIVED from the driver's own parser: the dict above is applied as OVERRIDES on top of
    # `build_parser().parse_args([])`, so these deliberate values survive while any dest the
    # parser declares and this dict omits arrives at its REAL default instead of being absent.
    return args_for(mod, **base)


# deletion-AUC by primitive: occlusion ranking (importance mean 1.0) -> 0.40; permutation
# ranking (importance mean 2.0) -> 0.50. Occlusion is lower -> occlusion selected.
_OCC_AUC = 0.40
_PERM_AUC = 0.50


def _install_common_fakes(monkeypatch, *, ctx_calls, load_kwargs=None):
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )

    def _fake_load(cfg, ckpt, splits, fold, device, **kwargs):
        if load_kwargs is not None:
            load_kwargs.append(kwargs)
        collect = kwargs.get("collect_val_batches", True)
        val = [_batch([f"f{fold}_a", f"f{fold}_b"])] if collect else None
        return object(), None, val

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _fake_load)
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)
    monkeypatch.setattr(mod, "resolve_tabpfn_cache_dir", lambda **k: "")
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )

    def _fake_ctx(cfg, args, fold, splits):
        ctx_calls.append(int(fold))
        return np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32), [0, 1, 2, 3, 4]

    monkeypatch.setattr(mod, "_load_base_context", _fake_ctx)

    def _fake_base(query_pb, X_ctx_topk, y_ctx, top_k_indices, *, primitive,
                   return_unoccluded=False, **kwargs):
        n = int(np.asarray(query_pb).shape[0])
        deltas = np.full((n, _G), 10.0 if primitive == "occlusion" else 20.0)
        if return_unoccluded:  # the M3 base self-check reads the unoccluded base
            return deltas, np.zeros(n)
        return deltas

    monkeypatch.setattr(mod, "base_per_gene_deltas", _fake_base)


# --------------------------------------------------------------------------- #
# Parser / guard
# --------------------------------------------------------------------------- #
def test_cohort_and_primitive_defaults():
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    assert args.primitive == "auto"
    assert args.region is None
    assert args.check_base is True  # M3: the ROSMAP base self-check defaults ON


def test_seaad_requires_region(tmp_path):
    args = _args(tmp_path, cohort="seaad", region=None)
    with pytest.raises(ValueError, match="region"):
        mod.main(args)


# --------------------------------------------------------------------------- #
# ROSMAP bake-off + partition
# --------------------------------------------------------------------------- #
def test_rosmap_runs_bakeoff_selects_and_records_both_aucs(monkeypatch, tmp_path):
    ctx_calls: list = []
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls)

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    res_occ_calls: list = []
    res_perm_calls: list = []
    monkeypatch.setattr(
        mod, "per_gene_occlusion_deltas",
        lambda model, batch, **k: (
            res_occ_calls.append(list(batch["subject_ids"]))
            or np.full((len(batch["subject_ids"]), _G), 1.0)
        ),
    )
    monkeypatch.setattr(
        mod, "per_gene_permutation_deltas",
        lambda model, batch, *, seed, **k: (
            res_perm_calls.append((list(batch["subject_ids"]), seed))
            or np.full((len(batch["subject_ids"]), _G), 2.0)
        ),
    )

    def _fake_deletion_auc(predict_fn, importance, true_y, **kwargs):
        m = float(np.mean(importance))
        auc = _OCC_AUC if abs(m - 1.0) < abs(m - 2.0) else _PERM_AUC
        return auc, np.array([0.0, 1.0]), np.array([0.0, 0.0])

    monkeypatch.setattr(mod, "deletion_auc", _fake_deletion_auc)

    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0

    # Bake-off computed BOTH residual primitives, per fold, on that fold's val subjects.
    assert res_occ_calls == [["f0_a", "f0_b"], ["f1_a", "f1_b"]]
    # residual permutation seeded by the fold index (P1/P10: seed = fold).
    assert res_perm_calls == [(["f0_a", "f0_b"], 0), (["f1_a", "f1_b"], 1)]
    assert ctx_calls == [0, 1]  # ROSMAP fold-train base context per fold

    summary = json.loads((tmp_path / "per_gene_importance.json").read_text())
    bake = summary["bake_off"]
    # BOTH deletion-AUCs recorded (mean + per fold); occlusion selected (0.40 < 0.50).
    assert bake["occlusion_deletion_auc_mean"] == pytest.approx(_OCC_AUC)
    assert bake["permutation_deletion_auc_mean"] == pytest.approx(_PERM_AUC)
    assert bake["occlusion_deletion_auc_per_fold"] == [_OCC_AUC, _OCC_AUC]
    assert bake["permutation_deletion_auc_per_fold"] == [_PERM_AUC, _PERM_AUC]
    assert bake["auto_selected_primitive"] == "occlusion"
    assert bake["selected_primitive"] == "occlusion"
    assert summary["selected_primitive"] == "occlusion"

    # Partition -> 4 unique subjects concatenated; 3-target per-gene importance is [4785].
    npz = np.load(tmp_path / "per_gene_deltas.npz", allow_pickle=True)
    assert list(npz["subject_ids"]) == ["f0_a", "f0_b", "f1_a", "f1_b"]
    assert npz["base_delta"].shape == (4, _G)
    np.testing.assert_array_equal(npz["fold"], [0, 0, 1, 1])
    # occlusion selected -> base = base_occ (10.0), residual = res_occ (1.0), composite 11.
    np.testing.assert_allclose(npz["base_delta"], 10.0)
    np.testing.assert_allclose(npz["residual_delta"], 1.0)
    np.testing.assert_allclose(npz["composite_delta"], 11.0)
    for t in ("base", "residual", "composite"):
        assert len(summary["per_gene_importance"][t]) == _G
    np.testing.assert_allclose(summary["per_gene_importance"]["composite"], [11.0] * _G)
    assert "pseudobulk-only" in summary["caveat"].lower()


def test_rosmap_primitive_override_forces_permutation_but_keeps_bakeoff(monkeypatch, tmp_path):
    """--primitive permutation still RUNS the bake-off (records both AUCs) but uses the
    forced primitive for the 3-target importance."""
    ctx_calls: list = []
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls)
    monkeypatch.setattr(mod, "build_seaad_region_batch", lambda *a, **k: None)
    monkeypatch.setattr(
        mod, "per_gene_occlusion_deltas",
        lambda model, batch, **k: np.full((len(batch["subject_ids"]), _G), 1.0),
    )
    monkeypatch.setattr(
        mod, "per_gene_permutation_deltas",
        lambda model, batch, *, seed, **k: np.full((len(batch["subject_ids"]), _G), 2.0),
    )
    monkeypatch.setattr(
        mod, "deletion_auc",
        lambda predict_fn, importance, true_y, **k: (
            (_OCC_AUC if abs(float(np.mean(importance)) - 1.0) < 1.0 else _PERM_AUC),
            np.array([0.0, 1.0]), np.array([0.0, 0.0]),
        ),
    )

    rc = mod.main(_args(tmp_path, cohort="rosmap", primitive="permutation"))
    assert rc == 0

    summary = json.loads((tmp_path / "per_gene_importance.json").read_text())
    bake = summary["bake_off"]
    # both AUCs still recorded; auto choice = occlusion, but the CLI forced permutation.
    assert bake["auto_selected_primitive"] == "occlusion"
    assert bake["primitive_arg"] == "permutation"
    assert bake["selected_primitive"] == "permutation"
    # I1/P11: base = base_perm (20.0), residual = res_perm (2.0), but the COMPOSITE is the
    # OCCLUSION prediction-change base_occ + res_occ = 10 + 1 = 11 (NOT the permutation sum 22).
    npz = np.load(tmp_path / "per_gene_deltas.npz", allow_pickle=True)
    np.testing.assert_allclose(npz["base_delta"], 20.0)
    np.testing.assert_allclose(npz["residual_delta"], 2.0)
    np.testing.assert_allclose(npz["composite_delta"], 11.0)


# --------------------------------------------------------------------------- #
# SEA-AD ensemble: reads the choice, skips the bake-off
# --------------------------------------------------------------------------- #
def _seaad_common(monkeypatch, ctx_calls, load_kwargs):
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls, load_kwargs=load_kwargs)
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    # The bake-off must NOT run on seaad: the deletion-AUC + single-batch residual are unused.
    def _no_deletion(*a, **k):
        raise AssertionError("deletion_auc must NOT run on the seaad path (bake-off is ROSMAP-only)")

    def _no_single(*a, **k):
        raise AssertionError("single-batch residual must NOT run on seaad (chunked only)")

    monkeypatch.setattr(mod, "deletion_auc", _no_deletion)
    monkeypatch.setattr(mod, "per_gene_occlusion_deltas", _no_single)
    monkeypatch.setattr(mod, "per_gene_permutation_deltas", _no_single)

    provider_calls: list = []

    def _fake_provider(region, cohort, *, donors, age_mean, age_std, **kwargs):
        provider_calls.append(
            {"region": region, "donors": list(donors), "age_mean": age_mean, "age_std": age_std}
        )
        return _batch(donors)

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)
    return provider_calls


def test_seaad_reads_choice_skips_bakeoff_and_ensembles(monkeypatch, tmp_path):
    ctx_calls: list = []
    load_kwargs: list = []
    provider_calls = _seaad_common(monkeypatch, ctx_calls, load_kwargs)

    # ROSMAP bake-off json on disk selecting OCCLUSION (auto reads it).
    bakeoff_dir = tmp_path / "rosmap"
    bakeoff_dir.mkdir()
    (bakeoff_dir / "per_gene_importance.json").write_text(
        json.dumps({"bake_off": {"selected_primitive": "occlusion"}})
    )

    occ_chunk_calls: list = []

    def _fake_occ_chunked(model, chunk_batches, **k):
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        occ_chunk_calls.append(sids)
        return np.full((len(sids), _G), 1.0), sids

    def _no_perm_chunked(*a, **k):
        raise AssertionError("permutation chunked must NOT run when occlusion is selected")

    monkeypatch.setattr(mod, "per_gene_occlusion_deltas_chunked", _fake_occ_chunked)
    monkeypatch.setattr(mod, "per_gene_permutation_deltas_chunked", _no_perm_chunked)

    rc = mod.main(
        _args(tmp_path, cohort="seaad", region="MTG", primitive="auto",
              seaad_encoder_chunk=2)
    )
    assert rc == 0

    # SEA-AD region batches built PER donor-chunk (roster 5, chunk 2 -> 3 chunks per fold,
    # 2 folds), faithful ROSMAP age stats, correct region.
    assert [c["donors"] for c in provider_calls] == [
        ["d0", "d1"], ["d2", "d3"], ["d4"],
        ["d0", "d1"], ["d2", "d3"], ["d4"],
    ]
    assert all(c["region"] == "MTG" for c in provider_calls)
    assert _FakeCohort.last_region == "MTG"
    assert all(c["age_mean"] == 70.0 and c["age_std"] == 5.0 for c in provider_calls)

    # The CHUNKED residual saw the FULL roster per fold (head once over the cohort).
    assert occ_chunk_calls == [
        ["d0", "d1", "d2", "d3", "d4"], ["d0", "d1", "d2", "d3", "d4"],
    ]
    # seaad model-load did NOT build the discarded ROSMAP val dataloader.
    assert load_kwargs and all(k.get("collect_val_batches") is False for k in load_kwargs)
    assert ctx_calls == [0, 1]  # ROSMAP fold-train base context still per fold

    summary = json.loads((tmp_path / "per_gene_importance.json").read_text())
    assert summary["cohort"] == "seaad"
    assert summary["region"] == "MTG"
    assert summary["selected_primitive"] == "occlusion"
    assert summary["bake_off"]["source"].endswith("per_gene_importance.json")
    # ensemble over 2 folds keeps the roster (5 donors); 3-target importance [4785].
    npz = np.load(tmp_path / "per_gene_deltas.npz", allow_pickle=True)
    assert list(npz["subject_ids"]) == ["d0", "d1", "d2", "d3", "d4"]
    assert npz["base_delta"].shape == (5, _G)
    assert "fold" not in npz.files
    np.testing.assert_allclose(npz["composite_delta"], 11.0)  # base 10 + residual 1
    for t in ("base", "residual", "composite"):
        assert len(summary["per_gene_importance"][t]) == _G


def test_seaad_encoder_chunk_defaults_to_full_cohort():
    # D20: the default is a SINGLE full-cohort forward (no encoder split); the cached cell
    # branch frees ~12 GiB so the full forward fits. Chunking is an opt-in OOM lever.
    args = mod.build_parser().parse_args([])
    assert args.seaad_encoder_chunk is None


def test_seaad_default_chunk_is_single_full_cohort_forward(monkeypatch, tmp_path):
    """Default seaad_encoder_chunk=None -> ONE full-cohort batch per fold (no encoder split);
    the chunked residual is called with a single full-roster chunk (D20)."""
    ctx_calls: list = []
    load_kwargs: list = []
    provider_calls = _seaad_common(monkeypatch, ctx_calls, load_kwargs)
    bakeoff_dir = tmp_path / "rosmap"
    bakeoff_dir.mkdir()
    (bakeoff_dir / "per_gene_importance.json").write_text(
        json.dumps({"bake_off": {"selected_primitive": "occlusion"}})
    )

    n_chunks_seen: list = []

    def _fake_occ_chunked(model, chunk_batches, **k):
        n_chunks_seen.append(len(chunk_batches))  # 1 = a single full-cohort chunk
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        return np.full((len(sids), _G), 1.0), sids

    monkeypatch.setattr(mod, "per_gene_occlusion_deltas_chunked", _fake_occ_chunked)
    monkeypatch.setattr(
        mod, "per_gene_permutation_deltas_chunked",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("occlusion selected")),
    )

    rc = mod.main(
        _args(tmp_path, cohort="seaad", region="MTG", primitive="auto",
              seaad_encoder_chunk=None)
    )
    assert rc == 0
    # ONE provider batch per fold = the full roster (no chunk split); one chunk per call.
    assert [c["donors"] for c in provider_calls] == [
        ["d0", "d1", "d2", "d3", "d4"], ["d0", "d1", "d2", "d3", "d4"],
    ]
    assert n_chunks_seen == [1, 1]  # a single full-cohort chunk each fold


def test_seaad_forced_permutation_uses_permutation_and_occlusion_composite(monkeypatch, tmp_path):
    """I1/P11: permutation drives base/residual; the composite is the OCCLUSION
    prediction-change, so BOTH chunked forwards run on the permutation-selected seaad path."""
    ctx_calls: list = []
    load_kwargs: list = []
    _seaad_common(monkeypatch, ctx_calls, load_kwargs)

    perm_chunk_calls: list = []
    occ_chunk_calls: list = []

    def _fake_perm_chunked(model, chunk_batches, *, seed, **k):
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        perm_chunk_calls.append((sids, seed))
        return np.full((len(sids), _G), 2.0), sids

    def _fake_occ_chunked(model, chunk_batches, **k):
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        occ_chunk_calls.append(sids)
        return np.full((len(sids), _G), 1.0), sids

    monkeypatch.setattr(mod, "per_gene_permutation_deltas_chunked", _fake_perm_chunked)
    monkeypatch.setattr(mod, "per_gene_occlusion_deltas_chunked", _fake_occ_chunked)

    rc = mod.main(
        _args(tmp_path, cohort="seaad", region="DFC", primitive="permutation",
              seaad_encoder_chunk=20)
    )
    assert rc == 0
    # permutation drives base/residual (seeded by fold); occlusion drives the composite (P11).
    assert perm_chunk_calls == [
        (["d0", "d1", "d2", "d3", "d4"], 0), (["d0", "d1", "d2", "d3", "d4"], 1),
    ]
    assert occ_chunk_calls == [
        ["d0", "d1", "d2", "d3", "d4"], ["d0", "d1", "d2", "d3", "d4"],
    ]
    summary = json.loads((tmp_path / "per_gene_importance.json").read_text())
    assert summary["selected_primitive"] == "permutation"
    assert summary["bake_off"]["source"] == "cli --primitive"
    npz = np.load(tmp_path / "per_gene_deltas.npz", allow_pickle=True)
    np.testing.assert_allclose(npz["base_delta"], 20.0)       # permutation base
    np.testing.assert_allclose(npz["residual_delta"], 2.0)    # permutation residual
    np.testing.assert_allclose(npz["composite_delta"], 11.0)  # OCCLUSION composite (10+1), NOT 22


def test_seaad_auto_without_bakeoff_json_raises(monkeypatch, tmp_path):
    ctx_calls: list = []
    load_kwargs: list = []
    _seaad_common(monkeypatch, ctx_calls, load_kwargs)
    monkeypatch.setattr(
        mod, "per_gene_occlusion_deltas_chunked",
        lambda model, chunks, **k: (np.zeros((5, _G)), ["d0", "d1", "d2", "d3", "d4"]),
    )
    # --primitive auto but the ROSMAP bake-off json does not exist -> STOP.
    args = _args(tmp_path, cohort="seaad", region="MEC", primitive="auto",
                 rosmap_bakeoff_json=tmp_path / "missing" / "per_gene_importance.json")
    with pytest.raises(ValueError, match="bake-off"):
        mod.main(args)


# --------------------------------------------------------------------------- #
# M2: a non-finite deletion-AUC must HALT the bake-off (not a spurious occlusion win)
# --------------------------------------------------------------------------- #
def _install_rosmap_residual_fakes(monkeypatch):
    monkeypatch.setattr(mod, "build_seaad_region_batch", lambda *a, **k: None)
    monkeypatch.setattr(
        mod, "per_gene_occlusion_deltas",
        lambda model, batch, **k: np.full((len(batch["subject_ids"]), _G), 1.0),
    )
    monkeypatch.setattr(
        mod, "per_gene_permutation_deltas",
        lambda model, batch, *, seed, **k: np.full((len(batch["subject_ids"]), _G), 2.0),
    )


def test_rosmap_nonfinite_deletion_auc_raises(monkeypatch, tmp_path):
    ctx_calls: list = []
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls)
    _install_rosmap_residual_fakes(monkeypatch)

    def _nan_auc(predict_fn, importance, true_y, **kwargs):
        # occlusion ranking (importance mean 1.0) -> NaN; a degenerate forward must halt.
        m = float(np.mean(importance))
        auc = float("nan") if abs(m - 1.0) < abs(m - 2.0) else 0.5
        return auc, np.array([0.0, 1.0]), np.array([0.0, 0.0])

    monkeypatch.setattr(mod, "deletion_auc", _nan_auc)
    with pytest.raises(ValueError, match="[Nn]on-[Ff]inite|NaN"):
        mod.main(_args(tmp_path, cohort="rosmap"))


# --------------------------------------------------------------------------- #
# M3: ROSMAP base self-check (recomputed UNoccluded base vs the deployed OOF cache)
# --------------------------------------------------------------------------- #
def _write_oof_npz(path, sids, y_tabpfn):
    np.savez(
        path,
        val_subject_ids=np.array(sids, dtype=object),
        y_tabpfn=np.asarray(y_tabpfn, dtype=np.float32),
    )


def test_check_base_faithfulness_passes_when_reproduced(tmp_path):
    sids = ["a", "b", "c", "d"]
    y = [0.1, 0.5, 0.9, 0.3]
    _write_oof_npz(tmp_path / "tabpfn_outer_fold0.npz", sids, y)
    mod._check_base_faithfulness(0, sids, np.array(y, dtype=np.float64), tmp_path)  # no raise


def test_check_base_faithfulness_raises_when_degraded(tmp_path):
    sids = ["a", "b", "c", "d"]
    _write_oof_npz(tmp_path / "tabpfn_outer_fold0.npz", sids, [0.1, 0.5, 0.9, 0.3])
    degraded = np.array([0.9, 0.1, 0.3, 0.5])  # rank scrambled vs the cache
    with pytest.raises(ValueError, match="[Ss]pearman"):
        mod._check_base_faithfulness(0, sids, degraded, tmp_path)


def test_check_base_faithfulness_skips_when_cache_absent(tmp_path):
    # No cached npz -> warn + return (no raise), so a fresh checkout does not block.
    mod._check_base_faithfulness(0, ["a", "b", "c"], np.zeros(3), tmp_path)


def test_rosmap_check_base_on_invokes_self_check_per_fold(monkeypatch, tmp_path):
    ctx_calls: list = []
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls)
    _install_rosmap_residual_fakes(monkeypatch)
    monkeypatch.setattr(
        mod, "deletion_auc",
        lambda pf, imp, ty, **k: (
            (_OCC_AUC if abs(float(np.mean(imp)) - 1.0) < 1.0 else _PERM_AUC),
            np.array([0.0, 1.0]), np.array([0.0, 0.0]),
        ),
    )
    checked: list = []
    monkeypatch.setattr(
        mod, "_check_base_faithfulness",
        lambda fold, sids, unocc, oof_dir: checked.append((fold, list(sids))),
    )
    rc = mod.main(_args(tmp_path, cohort="rosmap", check_base=True))
    assert rc == 0
    # the self-check ran once per fold with that fold's val subjects (default ON).
    assert checked == [(0, ["f0_a", "f0_b"]), (1, ["f1_a", "f1_b"])]


def test_rosmap_check_base_off_skips_self_check(monkeypatch, tmp_path):
    ctx_calls: list = []
    _install_common_fakes(monkeypatch, ctx_calls=ctx_calls)
    _install_rosmap_residual_fakes(monkeypatch)
    monkeypatch.setattr(
        mod, "deletion_auc",
        lambda pf, imp, ty, **k: (
            (_OCC_AUC if abs(float(np.mean(imp)) - 1.0) < 1.0 else _PERM_AUC),
            np.array([0.0, 1.0]), np.array([0.0, 0.0]),
        ),
    )
    monkeypatch.setattr(
        mod, "_check_base_faithfulness",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must be skipped")),
    )
    rc = mod.main(_args(tmp_path, cohort="rosmap", check_base=False))
    assert rc == 0
