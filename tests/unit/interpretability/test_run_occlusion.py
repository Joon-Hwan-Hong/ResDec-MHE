"""Tests for the prediction-change occlusion driver run_occlusion.py (Task 2.1).

The driver computes per-(subject, CT) occlusion deltas for three targets (base /
residual / composite) on either ROSMAP (default, out-of-fold PARTITION) or a SEA-AD
region (``--cohort seaad --region <R>``, per-donor fold ENSEMBLE), then writes per-CT
importance vectors + the per-(subject, CT) delta arrays.

These tests are GPU-free and run NO real model / TabPFN: the heavy per-fold machinery
(ckpt pick, model-load, ROSMAP base context, the base TabPFN occlusion, the encoder
residual forward, the SEA-AD cohort build) is monkeypatched to lightweight fakes. They
pin the seam + the aggregation contract:

  * ``--cohort`` defaults to ``rosmap``; ``--cohort seaad`` needs ``--region``.
  * ROSMAP folds PARTITION -> deltas are concatenated (unique subjects, one per fold).
  * SEA-AD folds score the FULL roster -> deltas are the per-donor MEAN over folds.
  * the base context is ALWAYS the ROSMAP fold-train (P4), on BOTH cohorts.
  * composite = base + residual; the pseudobulk-only caveat (D14) is emitted.
"""
from __future__ import annotations

import argparse
import ast
import json

import numpy as np
import pandas as pd
import pytest
import torch

from pathlib import Path

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.support.driver_args import args_for

from scripts.resdec_mhe.whole_model import run_occlusion as mod


_C = 2  # fake cell-type count (real run = 31)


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
        # The chunk builder derives the full roster from
        # list(cohort.outcome("harmonized_composite").index) (== build_seaad_region_batch
        # donors=None); only the index (donor order) is consumed, not the values.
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
        base_oof_dir=_WORKTREE_ROOT / "data/canonical",
        top_k=2000,
        out_dir=tmp_path,
        device="cpu",
        seed=42,
        n_folds=2,
        cohort="rosmap",
        region=None,
        seaad_encoder_chunk=20,
        bracket="raw",
        # The aggregation tests exercise the wiring, not the TabPFN-vs-cache base
        # self-check (which needs a real/synthetic OOF cache); default it OFF and turn
        # it ON explicitly in the dedicated F1 tests.
        check_base=False,
    )
    base.setdefault("predict_chunk_size", 1)
    base.update(overrides)
    # DERIVED from the driver's own parser: the dict above is applied as OVERRIDES on top of
    # `build_parser().parse_args([])`, so this fixture's deliberate values survive while any dest
    # the parser declares and this dict omits arrives at its REAL default instead of being absent.
    # That is what keeps a newly added flag from reaching the driver as an AttributeError here.
    # The `predict_chunk_size` setdefault above is therefore a deliberate value, not a patch: 1 is
    # the deployed setting, one predict per occluded query, reproducing every recorded number.
    return args_for(mod, **base)


def _install_common_fakes(monkeypatch, *, base_calls, res_calls, ctx_calls, load_kwargs=None):
    """Fake the heavy per-fold machinery shared by both branch tests."""
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )

    def _fake_load(cfg, ckpt, splits, fold, device, **kwargs):
        if load_kwargs is not None:
            load_kwargs.append(kwargs)
        # ROSMAP val batch is fold-specific so a PARTITION yields distinct subjects.
        return object(), None, [_batch([f"f{fold}_a", f"f{fold}_b"])]

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _fake_load)
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)
    monkeypatch.setattr(mod, "resolve_tabpfn_cache_dir", lambda **k: "")
    # F3: main() reads splits ONCE and threads it through; keep the tests hermetic.
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )

    def _fake_ctx(cfg, args, fold, splits):
        ctx_calls.append(int(fold))
        return np.zeros((3, 5), dtype=np.float32), np.zeros(3, dtype=np.float32), [0, 1, 2, 3, 4]

    monkeypatch.setattr(mod, "_load_base_context", _fake_ctx)

    def _fake_base(query_pb, X_ctx_topk, y_ctx, top_k_indices, *, return_unoccluded=False, **kwargs):
        base_calls.append(np.asarray(query_pb).shape)
        n = np.asarray(query_pb).shape[0]
        deltas = np.full((n, _C), 10.0)
        if return_unoccluded:
            return deltas, np.zeros(n)  # unocc placeholder (the self-check is spied)
        return deltas

    def _fake_res(model, batch, **kwargs):
        res_calls.append(list(batch["subject_ids"]))
        n = len(batch["subject_ids"])
        return np.full((n, _C), 1.0)

    monkeypatch.setattr(mod, "base_ct_deltas", _fake_base)
    monkeypatch.setattr(mod, "residual_ct_deltas", _fake_res)


# --------------------------------------------------------------------------- #
# Parser / guard
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap():
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None


def test_seaad_requires_region(tmp_path):
    args = _args(tmp_path, cohort="seaad", region=None)
    with pytest.raises(ValueError, match="region"):
        mod.main(args)


# --------------------------------------------------------------------------- #
# ROSMAP (partition) branch
# --------------------------------------------------------------------------- #
def test_rosmap_partition_concatenates_and_composes(monkeypatch, tmp_path):
    base_calls: list = []
    res_calls: list = []
    ctx_calls: list = []
    _install_common_fakes(
        monkeypatch, base_calls=base_calls, res_calls=res_calls, ctx_calls=ctx_calls
    )

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0

    # Base context computed for each fold (ROSMAP fold-train, both cohorts).
    assert ctx_calls == [0, 1]

    npz = np.load(tmp_path / "occlusion_deltas.npz", allow_pickle=True)
    sids = list(npz["subject_ids"])
    # 2 folds partition -> 4 unique subjects concatenated (one occurrence each).
    assert sids == ["f0_a", "f0_b", "f1_a", "f1_b"]
    np.testing.assert_allclose(npz["base_delta"], 10.0)
    np.testing.assert_allclose(npz["residual_delta"], 1.0)
    np.testing.assert_allclose(npz["composite_delta"], 11.0)  # base + residual
    # per-subject fold provenance for the partition.
    np.testing.assert_array_equal(npz["fold"], [0, 0, 1, 1])

    summary = json.loads((tmp_path / "occlusion_per_ct_importance.json").read_text())
    assert summary["cohort"] == "rosmap"
    assert summary["region"] is None
    assert summary["n_subjects"] == 4
    # per-CT importance = mean over subjects of |delta|.
    np.testing.assert_allclose(summary["per_ct_importance"]["base"], [10.0] * _C)
    np.testing.assert_allclose(summary["per_ct_importance"]["residual"], [1.0] * _C)
    np.testing.assert_allclose(summary["per_ct_importance"]["composite"], [11.0] * _C)
    # D14 pseudobulk-only caveat is emitted.
    assert "pseudobulk-only" in summary["caveat"].lower()


def test_process_fold_passes_per_fold_cfg_to_model_loader(monkeypatch, tmp_path):
    """Regression (real-run bug, 2026-07-16): the ResDec lightning-module __init__
    REQUIRES cfg.data.fold so its TabPFN residual base loads the right fold's .npz
    (resdec_lightning_module.py raises "TabPFN residual base requires cfg.data.fold to
    be set" otherwise). process_fold must hand the loader a per-fold cfg copy with
    data.fold=fold; the shared cfg carries none. The mocked branch tests stub the loader
    so they never exercised the real __init__ and missed this; here we spy the cfg the
    loader actually receives and assert each fold's own index rode along (never None)."""
    base_calls: list = []
    res_calls: list = []
    ctx_calls: list = []
    _install_common_fakes(
        monkeypatch, base_calls=base_calls, res_calls=res_calls, ctx_calls=ctx_calls
    )
    # Re-stub the loader AFTER the common fakes (so this spy wins) to record cfg.data.fold.
    seen_folds: list = []

    def _spy_load(cfg, ckpt, splits, fold, device, **kwargs):
        seen_folds.append(cfg.data.get("fold"))
        return object(), None, [_batch([f"f{fold}_a", f"f{fold}_b"])]

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _spy_load)

    rc = mod.main(_args(tmp_path, cohort="rosmap"))
    assert rc == 0
    # Each fold's cfg carried ITS OWN fold index; the old shared-cfg code left it None.
    assert seen_folds == [0, 1]
    assert None not in seen_folds


# --------------------------------------------------------------------------- #
# SEA-AD (ensemble) branch
# --------------------------------------------------------------------------- #
def test_seaad_ensembles_over_folds_and_keeps_rosmap_base_context(monkeypatch, tmp_path):
    base_calls: list = []
    res_calls: list = []
    ctx_calls: list = []
    load_kwargs: list = []
    _install_common_fakes(
        monkeypatch, base_calls=base_calls, res_calls=res_calls, ctx_calls=ctx_calls,
        load_kwargs=load_kwargs,
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    # F1: the ROSMAP-only base self-check must NOT run on the seaad path.
    def _no_check(*a, **k):
        raise AssertionError("base self-check must NOT run on the seaad path")

    monkeypatch.setattr(mod, "_check_base_faithfulness", _no_check)

    # The SEA-AD encoder runs per donor-chunk; record the per-chunk donor sublists.
    provider_calls: list = []

    def _fake_provider(region, cohort, *, donors, age_mean, age_std, **kwargs):
        provider_calls.append(
            {"region": region, "donors": list(donors),
             "age_mean": age_mean, "age_std": age_std}
        )
        return _batch(donors)

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    # The seaad branch uses the CHUNKED residual (NPT head ONCE over the full cohort),
    # never the single-batch residual_ct_deltas; spy the roster it is handed.
    res_chunked_calls: list = []

    def _fake_res_chunked(model, chunk_batches, **kwargs):
        sids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        res_chunked_calls.append(sids)
        return np.full((len(sids), _C), 1.0), sids

    monkeypatch.setattr(mod, "residual_ct_deltas_chunked", _fake_res_chunked)

    rc = mod.main(
        _args(tmp_path, cohort="seaad", region="MTG", check_base=True,
              seaad_encoder_chunk=2)
    )
    assert rc == 0

    # SEA-AD region batches built PER donor-chunk (roster of 5, chunk size 2 -> 3 chunks
    # per fold, over 2 folds) for the requested region with faithful ROSMAP age stats.
    assert [c["donors"] for c in provider_calls] == [
        ["d0", "d1"], ["d2", "d3"], ["d4"],
        ["d0", "d1"], ["d2", "d3"], ["d4"],
    ]
    assert all(c["region"] == "MTG" for c in provider_calls)
    assert _FakeCohort.last_region == "MTG"
    assert all(c["age_mean"] == 70.0 and c["age_std"] == 5.0 for c in provider_calls)

    # The seaad branch feeds the CHUNKED residual the FULL roster (not residual_ct_deltas).
    assert res_chunked_calls == [
        ["d0", "d1", "d2", "d3", "d4"], ["d0", "d1", "d2", "d3", "d4"],
    ]
    assert res_calls == []  # the single-batch residual_ct_deltas is NOT used on seaad

    # F2: the seaad model-load must NOT build the discarded ROSMAP val dataloader.
    assert load_kwargs and all(k.get("collect_val_batches") is False for k in load_kwargs)

    # Base context STILL computed from ROSMAP fold-train for every fold (P4).
    assert ctx_calls == [0, 1]
    # The base query is the per-chunk pseudobulk CONCATENATED to the full roster (5 donors).
    assert base_calls == [(5, _C, 4), (5, _C, 4)]

    npz = np.load(tmp_path / "occlusion_deltas.npz", allow_pickle=True)
    # Ensemble over 2 folds keeps the roster size (NOT 2x): 5 donors.
    assert list(npz["subject_ids"]) == ["d0", "d1", "d2", "d3", "d4"]
    assert npz["base_delta"].shape == (5, _C)
    np.testing.assert_allclose(npz["composite_delta"], 11.0)  # base 10 + residual 1
    assert "fold" not in npz.files  # no per-subject fold for the ensemble

    summary = json.loads((tmp_path / "occlusion_per_ct_importance.json").read_text())
    assert summary["cohort"] == "seaad"
    assert summary["region"] == "MTG"
    assert summary["n_subjects"] == 5
    assert summary["n_folds"] == 2


# --------------------------------------------------------------------------- #
# F1: ROSMAP base self-check (unoccluded base reproduces the deployed OOF cache)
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
    # unoccluded base (in sids order) reproduces the cache -> no raise.
    mod._check_base_faithfulness(0, sids, np.array(y, dtype=np.float64), tmp_path)


def test_check_base_faithfulness_aligns_on_subject_id(tmp_path):
    # Cache stored in a DIFFERENT order than sids; alignment is by id, not position.
    sids = ["a", "b", "c", "d"]
    unocc = np.array([0.1, 0.5, 0.9, 0.3])  # sids order
    _write_oof_npz(tmp_path / "tabpfn_outer_fold2.npz", ["d", "c", "b", "a"], [0.3, 0.9, 0.5, 0.1])
    mod._check_base_faithfulness(2, sids, unocc, tmp_path)  # no raise


def test_check_base_faithfulness_raises_when_base_degraded(tmp_path):
    sids = ["a", "b", "c", "d"]
    _write_oof_npz(tmp_path / "tabpfn_outer_fold0.npz", sids, [0.1, 0.5, 0.9, 0.3])
    degraded = np.array([0.9, 0.1, 0.3, 0.5])  # rank scrambled vs the cache
    with pytest.raises(ValueError, match="[Ss]pearman"):
        mod._check_base_faithfulness(0, sids, degraded, tmp_path)


def test_check_base_faithfulness_skips_when_cache_absent(tmp_path):
    # No cached npz -> warn + return (no raise), so a fresh checkout does not block.
    mod._check_base_faithfulness(0, ["a", "b", "c"], np.zeros(3), tmp_path)


def test_rosmap_check_base_on_invokes_self_check_per_fold(monkeypatch, tmp_path):
    base_calls: list = []
    res_calls: list = []
    ctx_calls: list = []
    load_kwargs: list = []
    _install_common_fakes(
        monkeypatch, base_calls=base_calls, res_calls=res_calls, ctx_calls=ctx_calls,
        load_kwargs=load_kwargs,
    )

    checked: list = []
    monkeypatch.setattr(
        mod, "_check_base_faithfulness",
        lambda fold, sids, unocc, oof_dir: checked.append((fold, list(sids))),
    )

    rc = mod.main(_args(tmp_path, cohort="rosmap", check_base=True))
    assert rc == 0
    # The self-check ran once per fold with that fold's val subjects (rosmap default ON).
    assert checked == [(0, ["f0_a", "f0_b"]), (1, ["f1_a", "f1_b"])]
    # F2: rosmap DOES collect the deployed val dataloader (the batch source).
    assert load_kwargs and all(k.get("collect_val_batches") is True for k in load_kwargs)


def test_rosmap_check_base_off_skips_self_check(monkeypatch, tmp_path):
    base_calls: list = []
    res_calls: list = []
    ctx_calls: list = []
    _install_common_fakes(
        monkeypatch, base_calls=base_calls, res_calls=res_calls, ctx_calls=ctx_calls
    )
    monkeypatch.setattr(
        mod, "_check_base_faithfulness",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must be skipped")),
    )
    rc = mod.main(_args(tmp_path, cohort="rosmap", check_base=False))
    assert rc == 0


# ─────────────────────────────────────────────────────────────────────────────
# The per-subject residual control's driver wiring (EXP-098 / #423).
# ─────────────────────────────────────────────────────────────────────────────

def test_the_control_writes_to_its_OWN_directory():
    """THE DEFECT THIS NAMES: the control is a different estimand under identical
    filenames, so sharing a directory would overwrite the deployed arm it exists to be
    compared against. A stamp alone cannot help, because every deployed occlusion
    artifact predates the flag and carries no opinion about it (D190)."""
    args = mod.build_parser().parse_args([])
    deployed = mod._resolve_out_dir(args)
    args.residual_per_subject = True
    control = mod._resolve_out_dir(args)
    assert control != deployed
    assert "residual_per_subject" in str(control)


def test_the_flag_is_OFF_by_default_so_the_deployed_estimand_is_unchanged():
    args = mod.build_parser().parse_args([])
    assert args.residual_per_subject is False


def test_main_dispatches_to_the_PER_SUBJECT_helper_when_the_flag_is_set():
    """An AST check on the call sites: the flag must select
    `residual_ct_deltas_per_subject`, not merely be read somewhere. Per the project's
    AST rule this sees presence and argument identity only, which is why the behaviour
    of the helper itself is pinned separately in test_occlusion.py."""
    tree = ast.parse(Path(mod.__file__).read_text())
    called = {
        n.func.id for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "residual_ct_deltas_per_subject" in called
    assert "residual_ct_deltas" in called, "the deployed path must still exist"


# ─────────────────────────────────────────────────────────────────────────────
# The two cohorts compute DIFFERENT quantities (D207). ROSMAP's folds PARTITION the
# cohort so each subject has one out-of-fold delta; SEA-AD ensembles 5 folds per donor.
# Both are correct for their own cohort; ONE unbranched label for both was the defect.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_scoring_string_BRANCHES_on_cohort():
    """THE DEFECT THIS NAMES: a single literal claiming 'mean over subjects of |Delta|'
    was carried verbatim by the deployed ROSMAP artifact AND all ten SEA-AD regions,
    while SEA-AD actually computes mean_subj |mean_fold Delta|. By Jensen that is
    strictly smaller, and the gap scales with cross-fold sign disagreement, so it is not
    a uniform shrink and it can move the per-cell-type ranking."""
    rosmap = mod._scoring_string("rosmap")
    seaad = mod._scoring_string("seaad")
    assert rosmap != seaad
    assert "mean over the 5 folds" in seaad
    assert "mean over the 5 folds" not in rosmap
    assert "PARTITION" in rosmap


def test_the_SEAAD_scoring_string_warns_against_comparing_MAGNITUDES():
    """The cross-cohort claim reads ranks, not magnitudes, and the artifact must say so
    where a reader will see it rather than only in a handoff file."""
    seaad = mod._scoring_string("seaad")
    assert "compare RANKS" in seaad
    assert "DO NOT compare these magnitudes" in seaad


def test_the_NPT_head_context_size_is_RECORDED_and_differs_by_cohort():
    """THE DEFECT THIS NAMES: neither artifact recorded how many donors shared each
    residual-head forward. The head attends ACROSS the batch axis, so that number is
    part of what produced every residual and composite value. ROSMAP ran per canonical
    24-donor batch; SEA-AD ran the head ONCE over a 34-to-84 donor roster, which the
    codebase's own guard calls a regime change. A reader comparing the two had no way
    to see it."""
    agg = {"subject_ids": [f"S{i}" for i in range(77)]}

    args = mod.build_parser().parse_args([])
    args.cohort = "rosmap"
    ros = mod._npt_head_context(args, agg)
    assert ros["mode"] == "canonical_val_batches"
    assert ros["n_donors_in_context"] == 24

    args.cohort = "seaad"
    sea = mod._npt_head_context(args, agg)
    assert sea["mode"] == "full_roster_single_forward"
    assert sea["n_donors_in_context"] == 77, "must report the ACTUAL roster, not a constant"
    assert sea["n_donors_in_context"] != ros["n_donors_in_context"]
    assert "DISCARDED ROSMAP dataloader" in sea["note"]


def test_the_seaad_context_tracks_the_ROSTER_not_a_hardcoded_number():
    """A constant here would look right on the region that happens to match it and be
    wrong on the other nine."""
    args = mod.build_parser().parse_args([])
    args.cohort = "seaad"
    for n in (34, 77, 84):
        got = mod._npt_head_context(args, {"subject_ids": [f"S{i}" for i in range(n)]})
        assert got["n_donors_in_context"] == n


# --------------------------------------------------------------------------- #
# The base self-check is POOLED PER FOLD, because Spearman is quantized by n
# --------------------------------------------------------------------------- #
def _two_adjacent_transpositions(y):
    """Swap two disjoint adjacent pairs: the exact disturbance a GPU rerun produces."""
    out = list(y)
    out[0], out[1] = out[1], out[0]
    out[2], out[3] = out[3], out[2]
    return np.asarray(out, dtype=np.float64)


def test_two_adjacent_transpositions_FAIL_at_batch_n_but_PASS_at_fold_n(tmp_path):
    """The exact failure that killed a clean 5-fold run, and why pooling fixes it.

    Spearman is quantized by n. At a batch's n=24, n(n^2-1)=13800, so two adjacent
    transpositions land on 0.998261 and trip a >=0.999 threshold. At a fold's n=103 the
    same TWO transpositions are far inside it. The threshold is unchanged; only the
    sample it is computed over differs, which is the whole point.
    """
    rng = np.random.default_rng(0)

    small = [f"s{i}" for i in range(24)]
    y_small = np.sort(rng.normal(size=24))
    _write_oof_npz(tmp_path / "tabpfn_outer_fold0.npz", small, y_small)
    with pytest.raises(ValueError, match="[Ss]pearman"):
        mod._check_base_faithfulness(
            0, small, _two_adjacent_transpositions(y_small), tmp_path
        )

    big = [f"b{i}" for i in range(103)]
    y_big = np.sort(rng.normal(size=103))
    _write_oof_npz(tmp_path / "tabpfn_outer_fold1.npz", big, y_big)
    mod._check_base_faithfulness(
        1, big, _two_adjacent_transpositions(y_big), tmp_path
    )  # no raise


def test_pooled_check_still_RAISES_on_real_drift_at_fold_n(tmp_path):
    """Pooling must not blunt the guard: real drift moves many ranks, not two.

    Without this, 'make the guard quieter' and 'make the guard useless' are the same
    edit, and every other test here would still pass.
    """
    rng = np.random.default_rng(1)
    sids = [f"b{i}" for i in range(103)]
    y = np.sort(rng.normal(size=103))
    _write_oof_npz(tmp_path / "tabpfn_outer_fold3.npz", sids, y)

    drifted = y.copy()
    rng.shuffle(drifted)  # a genuinely different recipe
    with pytest.raises(ValueError, match="[Ss]pearman"):
        mod._check_base_faithfulness(3, sids, drifted, tmp_path)

    # And a subtler but still systematic drift: a monotone-breaking local reversal
    # across a tenth of the fold, far beyond GPU noise.
    partial = y.copy()
    partial[:12] = partial[:12][::-1]
    with pytest.raises(ValueError, match="[Ss]pearman"):
        mod._check_base_faithfulness(3, sids, partial, tmp_path)


def test_driver_calls_the_base_check_ONCE_PER_FOLD_not_per_batch(monkeypatch, tmp_path):
    """Wiring, not arithmetic: the pooled call must see every batch's subjects.

    A unit test on the helper cannot see HOW the driver calls it, and the seam was what
    was actually wrong. This drives the real per-fold loop over three batches per fold
    and asserts one call per fold carrying all of them.
    """
    calls: list[tuple[int, list[str], int]] = []

    def _spy(fold, sids, unocc, base_oof_dir):
        calls.append((fold, list(sids), int(np.asarray(unocc).reshape(-1).size)))

    _install_common_fakes(monkeypatch, base_calls=[], res_calls=[], ctx_calls=[])

    def _load_three_batches(cfg, ckpt, splits, fold, device, **kwargs):
        return (
            object(),
            None,
            [_batch([f"f{fold}_b{b}_s{i}" for i in range(8)]) for b in range(3)],
        )

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _load_three_batches)
    monkeypatch.setattr(mod, "_check_base_faithfulness", _spy)

    rc = mod.main(_args(tmp_path, cohort="rosmap", check_base=True))
    assert rc == 0

    # n_folds=2 in the fixture, so exactly one pooled call per fold.
    assert len(calls) == 2, f"expected ONE pooled call per fold, got {len(calls)}"
    assert [c[0] for c in calls] == [0, 1]
    for fold, sids, n_vals in calls:
        assert len(sids) == 24, f"fold {fold}: pooled call must carry 3x8, got {len(sids)}"
        assert n_vals == 24, f"fold {fold}: value array must match the subject list"
        assert len(set(sids)) == 24, f"fold {fold}: subjects duplicated across batches"
