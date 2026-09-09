"""Tests for the structural-floor driver run_structural_floor.py (Task 2.5, P-floor + P12).

The driver recomputes the 3-target per-CT prediction-change occlusion on the two pinned
input shuffles (the FLOOR), runs the label-permutation null on the 3 LOCO targets, and
scores a random-model control (untrained encoder for residual/composite, shuffled-ROSMAP-
context base), writing ONE JSON per cohort/region.

These tests are GPU-free and run NO real model / TabPFN: the heavy per-fold work is
monkeypatched. They pin the seam + the output contract:

  * ``--cohort`` defaults to ``rosmap``; ``--cohort seaad`` needs ``--region``.
  * out-dir routing mirrors the sibling occlusion driver (canonical vs seaad/<REGION>).
  * both shuffles x 3 occlusion targets appear in the floor block; every recorded
    quantity is finite; provenance (git_commit, seeds, n_perm, elapsed_min) + a
    ``scoring`` string are stamped.
  * the label-perm null covers LOCO's 3 targets with add-one p >= 1/(n_perm+1).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.support.driver_args import args_for

from src.data.constants import PFC_REGION_IDX

from scripts.resdec_mhe.whole_model import run_structural_floor as mod


_C = 2  # fake cell-type count (real run = 31)
_N = 6  # fake donors per fold


def _args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        pred_root=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        metadata_path=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        precomputed_dir=_WORKTREE_ROOT / "data/precomputed",
        top_k_dir=_WORKTREE_ROOT / "data/canonical",
        tabpfn_dir=_WORKTREE_ROOT / "data/canonical",
        base_oof_dir=_WORKTREE_ROOT / "data/canonical",
        check_base=False,
        top_k=2000,
        out_dir=tmp_path,
        device="cpu",
        seed=42,
        n_folds=2,
        n_perm=1000,
        cohort="rosmap",
        region=None,
        seaad_encoder_chunk=20,
        predict_chunk_size=1,
    )
    base.update(overrides)
    # DERIVED from the driver's own parser, not hand-assembled. Every key above is applied as an
    # OVERRIDE on top of `build_parser().parse_args([])`, so the values this fixture deliberately
    # differs on (n_folds=2 for speed, device="cpu", tmp out_dir) are preserved exactly, while any
    # dest the parser declares and this dict omits arrives at its REAL default instead of being
    # absent.
    #
    # That absence was the bug. A hand-built Namespace is a second definition of the driver's
    # argument list: add a dest and it goes stale, and the failure surfaces as AttributeError at
    # RUNTIME inside whatever test reaches the new code path, pointing nowhere near the parser
    # change. It happened here on 2026-08-06 (--predict-chunk-size, six tests) and it was the
    # SIXTH occurrence of that shape. `args_for` also rejects an override naming a dest the parser
    # does not declare, which catches the silent typo where a test sets a field nothing reads.
    return args_for(mod, **base)


def _fake_fold(fold: int, *, shared_roster: bool) -> dict:
    """A synthetic per-fold payload with the shape ``process_fold`` returns."""
    rng = np.random.default_rng(fold)
    sids = ([f"d{i}" for i in range(_N)] if shared_roster
            else [f"f{fold}_d{i}" for i in range(_N)])
    # On SEA-AD every fold re-scores the IDENTICAL roster, so the outcome vector is the
    # same array in every fold (what the shared-permutation null asserts).
    y = np.random.default_rng(0).normal(size=_N) if shared_roster else rng.normal(size=_N)

    def _deltas(scale):
        return rng.normal(size=(_N, _C)) * scale

    canonical = {t: y + rng.normal(size=_N) * 0.3 for t in mod.LOCO_TARGETS}
    loco = {t: np.stack([canonical[t] + rng.normal(size=_N) * (c + 1)
                         for c in range(_C)], axis=1) for t in mod.LOCO_TARGETS}
    return {
        "subject_ids": sids,
        "observed": {t: _deltas(1.0) for t in mod.TARGETS},
        "floor": {k: {t: _deltas(0.1) for t in mod.TARGETS} for k in mod.SHUFFLE_KINDS},
        "random_model": {t: _deltas(0.05) for t in mod.TARGETS},
        "loco": {"true_y": y, "canonical": canonical, "loco": loco},
        "region_path_verified": True,
    }


def _install(monkeypatch, *, shared_roster: bool, seen: list | None = None):
    def _fake_process_fold(args, cfg, fold, device, splits):
        if seen is not None:
            seen.append(int(fold))
        return _fake_fold(fold, shared_roster=shared_roster)

    monkeypatch.setattr(mod, "process_fold", _fake_process_fold)
    monkeypatch.setattr(mod, "resolve_tabpfn_cache_dir", lambda **k: "")
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )


def _finite_scan(node, path="root"):
    """Yield the path of every non-finite number reachable in a JSON payload."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _finite_scan(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _finite_scan(v, f"{path}[{i}]")
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        if not np.isfinite(node):
            yield path


# --------------------------------------------------------------------------- #
# Parser / seam
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap_and_n_perm_is_1000():
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None
    assert args.n_perm >= 1000


def test_seaad_requires_region(tmp_path):
    with pytest.raises(ValueError, match="region"):
        mod.main(_args(tmp_path, cohort="seaad", region=None, out_dir=None))


def test_out_dir_routing_mirrors_the_sibling_drivers():
    rosmap = mod._resolve_out_dir(argparse.Namespace(out_dir=None, cohort="rosmap", region=None))
    seaad = mod._resolve_out_dir(argparse.Namespace(out_dir=None, cohort="seaad", region="MTG"))
    assert rosmap.as_posix().endswith(
        "outputs/canonical/interpretability/whole_model/structural_floor"
    )
    assert seaad.as_posix().endswith(
        "outputs/replication/seaad/whole_model/structural_floor/MTG"
    )


# --------------------------------------------------------------------------- #
# Output contract
# --------------------------------------------------------------------------- #
def test_rosmap_run_writes_the_full_json_contract(monkeypatch, tmp_path):
    seen: list = []
    _install(monkeypatch, shared_roster=False, seen=seen)
    assert mod.main(_args(tmp_path)) == 0
    assert seen == [0, 1]

    summary = json.loads((tmp_path / "structural_floor.json").read_text())
    assert summary["cohort"] == "rosmap"
    assert summary["region"] is None
    assert summary["n_subjects"] == 2 * _N  # folds PARTITION -> concatenated
    assert summary["targets"] == list(mod.TARGETS)

    # both shuffles x 3 occlusion targets, all present and finite
    assert set(summary["structural_floor"]) == set(mod.SHUFFLE_KINDS)
    for kind in mod.SHUFFLE_KINDS:
        block = summary["structural_floor"][kind]["per_ct_importance"]
        assert set(block) == set(mod.TARGETS)
        for t in mod.TARGETS:
            assert len(block[t]) == _C

    # observed reference + input-driven (observed - floor) + random-model control
    assert set(summary["observed"]["per_ct_importance"]) == set(mod.TARGETS)
    assert set(summary["input_driven"]) == set(mod.SHUFFLE_KINDS)
    assert set(summary["random_model_control"]["per_ct_importance"]) == set(mod.TARGETS)

    # label-perm null over LOCO's 3 targets
    null = summary["label_permutation_null"]["loco"]
    assert set(null) == set(mod.LOCO_TARGETS)
    for t in mod.LOCO_TARGETS:
        assert len(null[t]["p"]) == _C
        assert len(null[t]["score_obs"]) == _C
        assert null[t]["n_perm"] == 1000
        assert all(p >= 1.0 / 1001 - 1e-12 for p in null[t]["p"])
        assert all(p <= 1.0 for p in null[t]["p"])

    assert isinstance(summary["scoring"], str) and summary["scoring"]
    prov = summary["provenance"]
    for key in ("git_commit", "seed", "shuffle_seed_rule", "n_perm", "elapsed_min",
                "region_path_single_slot_verified", "label_permutation_scheme"):
        assert key in prov

    assert list(_finite_scan(summary)) == []


def test_input_driven_is_observed_minus_floor(monkeypatch, tmp_path):
    _install(monkeypatch, shared_roster=False)
    mod.main(_args(tmp_path))
    s = json.loads((tmp_path / "structural_floor.json").read_text())
    for kind in mod.SHUFFLE_KINDS:
        for t in mod.TARGETS:
            np.testing.assert_allclose(
                s["input_driven"][kind][t],
                np.asarray(s["observed"]["per_ct_importance"][t])
                - np.asarray(s["structural_floor"][kind]["per_ct_importance"][t]),
                rtol=1e-12,
            )


def test_seaad_run_routes_region_and_ensembles_the_shared_roster(monkeypatch, tmp_path):
    _install(monkeypatch, shared_roster=True)
    assert mod.main(_args(tmp_path, cohort="seaad", region="MTG")) == 0
    summary = json.loads((tmp_path / "structural_floor.json").read_text())
    assert summary["cohort"] == "seaad"
    assert summary["region"] == "MTG"
    # every fold scores the SAME roster -> per-donor mean, not concatenation
    assert summary["n_subjects"] == _N
    assert list(_finite_scan(summary)) == []


def test_null_draws_are_written_to_the_npz(monkeypatch, tmp_path):
    _install(monkeypatch, shared_roster=False)
    mod.main(_args(tmp_path))
    npz = np.load(tmp_path / "structural_floor_nulls.npz", allow_pickle=True)
    for t in mod.LOCO_TARGETS:
        assert npz[f"loco_{t}_null"].shape == (1000, _C)
        assert np.isfinite(npz[f"loco_{t}_null"]).all()


def test_n_perm_below_1000_is_rejected_before_any_fold_work(monkeypatch, tmp_path):
    def _boom(*a, **k):
        raise AssertionError("process_fold must not run before --n-perm is validated")

    monkeypatch.setattr(mod, "process_fold", _boom)
    with pytest.raises(ValueError, match="1000"):
        mod.main(_args(tmp_path, n_perm=100))


def test_non_finite_quantity_stops_the_run(monkeypatch, tmp_path):
    """STOP condition 5: a NaN where finite is expected must raise, not be written."""
    def _fake_process_fold(args, cfg, fold, device, splits):
        payload = _fake_fold(fold, shared_roster=False)
        payload["observed"]["base"][0, 0] = np.nan
        return payload

    _install(monkeypatch, shared_roster=False)
    monkeypatch.setattr(mod, "process_fold", _fake_process_fold)
    with pytest.raises(ValueError, match="non-finite"):
        mod.main(_args(tmp_path))


# --------------------------------------------------------------------------- #
# LOCO prediction rebuild (D18) -- exercised directly, not through a stub
# --------------------------------------------------------------------------- #
def _observed_for_loco(n=4, c=2):
    rng = np.random.default_rng(0)
    return {
        "subject_ids": [f"d{i}" for i in range(n)],
        "base_unocc": rng.normal(size=n),
        "f1_unocc": rng.normal(size=n),
        "base": rng.normal(size=(n, c)),
        "residual": rng.normal(size=(n, c)),
        "true_y": rng.normal(size=n),
    }


def test_loco_predictions_rosmap_uses_the_deployed_fixed_base(monkeypatch, tmp_path):
    obs = _observed_for_loco()
    fixed = {sid: 10.0 + i for i, sid in enumerate(obs["subject_ids"])}
    calls: list = []

    def _fake_map(tabpfn_dir, fold):
        calls.append((tabpfn_dir, fold))
        return fixed

    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", _fake_map)
    out = mod._loco_predictions(obs, _args(tmp_path), fold=3, cohort="rosmap")
    assert calls and calls[0][1] == 3

    fixed_base = np.array([fixed[s] for s in obs["subject_ids"]])
    np.testing.assert_allclose(out["canonical"]["residual"], fixed_base + obs["f1_unocc"])
    canonical_bt = obs["base_unocc"] + obs["f1_unocc"]
    np.testing.assert_allclose(out["canonical"]["base"], canonical_bt)
    np.testing.assert_allclose(out["canonical"]["true_composite"], canonical_bt)
    # base and true_composite SHARE the canonical array object (the R2 hoist keys on it)
    assert out["canonical"]["base"] is out["canonical"]["true_composite"]

    for c in range(obs["base"].shape[1]):
        np.testing.assert_allclose(
            out["loco"]["residual"][:, c],
            fixed_base + obs["f1_unocc"] + obs["residual"][:, c],
        )
        np.testing.assert_allclose(
            out["loco"]["base"][:, c],
            obs["base_unocc"] + obs["base"][:, c] + obs["f1_unocc"],
        )
        np.testing.assert_allclose(
            out["loco"]["true_composite"][:, c],
            obs["base_unocc"] + obs["base"][:, c] + obs["f1_unocc"]
            + obs["residual"][:, c],
        )


def test_loco_predictions_seaad_uses_the_p4_unoccluded_base(monkeypatch, tmp_path):
    obs = _observed_for_loco()

    def _boom(*a, **k):
        raise AssertionError("no SEA-AD tabpfn cache may be loaded (D18)")

    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", _boom)
    out = mod._loco_predictions(obs, _args(tmp_path), fold=0, cohort="seaad")
    canonical = obs["base_unocc"] + obs["f1_unocc"]
    for t in mod.LOCO_TARGETS:
        np.testing.assert_allclose(out["canonical"][t], canonical)


# --------------------------------------------------------------------------- #
# process_fold shuffle wiring (C1/C2 regression) -- the floor's input itself
# --------------------------------------------------------------------------- #
def _rosmap_batch(sids, c=3, g=5, seed=0, loc=0.0):
    n = len(sids)
    rng = np.random.default_rng(seed)
    pb = torch.as_tensor((loc + rng.random((n, c, g))).astype(np.float32))
    rpb = torch.zeros(n, 6, c, g)
    rpb[:, PFC_REGION_IDX] = pb
    mask = torch.zeros(n, 6, dtype=torch.bool)
    mask[:, PFC_REGION_IDX] = True
    return {"subject_ids": list(sids), "pseudobulk": pb, "region_pseudobulk": rpb,
            "region_mask": mask, "cognition": torch.zeros(n, 1)}


def _rosmap_multi_slot_batch(sids, c=3, g=5, seed=0):
    """A ROSMAP batch with a SECOND real active region slot (D29-followup, §4b), unlike
    ``_rosmap_batch``'s PFC-only fixture. PFC's slot is independently drawn, NOT copied
    from ``pseudobulk`` -- matching real multi-region ROSMAP donors, where ``pseudobulk``
    (whole-donor pooled) and the PFC region slot (PFC-only pooled) are different
    quantities by construction (verified against real data)."""
    n = len(sids)
    rng = np.random.default_rng(seed)
    pb = torch.as_tensor((rng.random((n, c, g))).astype(np.float32))
    rpb = torch.zeros(n, 6, c, g)
    rpb[:, PFC_REGION_IDX] = torch.as_tensor((rng.random((n, c, g)) * 3.0).astype(np.float32))
    other = 1
    rpb[:, other] = torch.as_tensor((rng.random((n, c, g)) * 5.0).astype(np.float32))
    mask = torch.zeros(n, 6, dtype=torch.bool)
    mask[:, PFC_REGION_IDX] = True
    mask[:, other] = True
    return {"subject_ids": list(sids), "pseudobulk": pb, "region_pseudobulk": rpb,
            "region_mask": mask, "cognition": torch.zeros(n, 1)}


def test_process_fold_computes_both_region_shuffle_schemes_on_real_multi_slot_rosmap(
    monkeypatch,
):
    """D29-followup (§4b): a genuinely multi-slot ROSMAP batch (2 active regions, not
    the PFC-only fixture every other test uses) does NOT hit the contamination stop, and
    ``process_fold`` returns BOTH the primary (shared) and sensitivity (independent)
    region-shuffle floors."""
    batches = [_rosmap_multi_slot_batch([f"a{i}" for i in range(6)], seed=2)]
    out, seen, _checks = _run_process_fold(monkeypatch, batches)
    assert len(seen) == 6  # observed + 2 kinds x 2 schemes + control
    assert "floor_region_independent" in out
    assert set(out["floor_region_independent"]) == set(mod.SHUFFLE_KINDS)
    for kind in mod.SHUFFLE_KINDS:
        for t in mod.TARGETS:
            assert t in out["floor"][kind]
            assert t in out["floor_region_independent"][kind]


def test_build_summary_reports_region_shuffle_sensitivity_for_rosmap(monkeypatch):
    """The sensitivity block appears in the final JSON, additive (structural_floor /
    input_driven above it keep the SEA-AD-compatible schema unchanged)."""
    batches = [_rosmap_multi_slot_batch([f"a{i}" for i in range(6)], seed=3)]
    out, _seen, _checks = _run_process_fold(monkeypatch, batches)
    args = argparse.Namespace(**vars(_args(_WORKTREE_ROOT / "unused")))
    summary, _nulls = mod.build_summary([out], args, elapsed_min=0.1)
    sens = summary["region_shuffle_sensitivity"]
    assert sens is not None
    assert sens["region_shuffle_scheme"] == "independent"
    for kind in mod.SHUFFLE_KINDS:
        assert kind in sens["structural_floor"]
        assert kind in sens["input_driven"]
        for t in mod.TARGETS:
            assert all(np.isfinite(v) for v in sens["input_driven"][kind][t])
    assert summary["provenance"]["region_shuffle_scheme"] is not None


def test_build_summary_region_shuffle_sensitivity_is_none_on_seaad(monkeypatch, tmp_path):
    """SEA-AD's single-slot regime has no scheme ambiguity: the sensitivity block is
    explicitly None, not silently omitted. Uses the main()-level SEA-AD fixture
    (``_install``/``_fake_fold``), whose payload never carries
    ``floor_region_independent`` -- exactly what SEA-AD's real ``process_fold`` produces."""
    _install(monkeypatch, shared_roster=True)
    assert mod.main(_args(tmp_path, cohort="seaad", region="MTG")) == 0
    s = json.loads((tmp_path / "structural_floor.json").read_text())
    assert s["region_shuffle_sensitivity"] is None
    assert s["provenance"]["region_shuffle_scheme"] is None


def _install_process_fold_stubs(monkeypatch, batches, seen, *, check_calls=None):
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: tmp_ckpt())
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda cfg, ckpt, splits, fold, device, **kw: (object(), None, batches),
    )
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)
    monkeypatch.setattr(
        mod, "_load_base_context",
        lambda cfg, args, fold, splits: (np.zeros((3, 5), np.float32),
                                         np.arange(3, dtype=np.float32), [0, 1, 2, 3, 4]),
    )
    monkeypatch.setattr(mod, "_untrained_model", lambda cfg, device, seed: object())
    monkeypatch.setattr(mod, "_load_tabpfn_outer_map",
                        lambda d, f: {s: 1.0 for b in batches for s in b["subject_ids"]})
    if check_calls is not None:
        monkeypatch.setattr(
            mod, "_check_base_faithfulness",
            lambda fold, sids, base_unocc, oof: check_calls.append((fold, list(sids))),
        )

    def _fake_target_deltas(model, bs, *a, want_unocc=False, **kw):
        seen.append([b["pseudobulk"].numpy().copy() for b in bs])
        sids = [s for b in bs for s in b["subject_ids"]]
        n, c = len(sids), int(bs[0]["pseudobulk"].shape[1])
        out = {"subject_ids": sids}
        out.update({t: np.ones((n, c)) for t in mod.TARGETS})
        if want_unocc:
            out.update({"base_unocc": np.zeros(n), "f1_unocc": np.zeros(n),
                        "true_y": np.arange(float(n))})
        return out

    monkeypatch.setattr(mod, "_target_deltas", _fake_target_deltas)


def tmp_ckpt():
    return _WORKTREE_ROOT / "fake" / "best.ckpt"


def _run_process_fold(monkeypatch, batches, **arg_overrides):
    from omegaconf import OmegaConf

    seen: list = []
    check_calls: list = []
    _install_process_fold_stubs(monkeypatch, batches, seen, check_calls=check_calls)
    cfg = OmegaConf.create({"data": {"fold": None}})
    args = argparse.Namespace(
        **{**vars(_args(_WORKTREE_ROOT / "unused")), **arg_overrides}
    )
    out = mod.process_fold(args, cfg, fold=1, device="cpu", splits={})
    return out, seen, check_calls


_C1_BATCHES = [
    (24, 1, 0.0),
    (24, 2, 9.0),
    (7, 3, 0.0),  # ragged tail, same location as batch 0 so the roster mean separates
]


def _c1_fixture():
    return [
        _rosmap_batch([f"{chr(97 + i)}{j}" for j in range(n)], seed=s, loc=loc)
        for i, (n, s, loc) in enumerate(_C1_BATCHES)
    ]


def test_floor_marginal_matched_is_matched_to_the_roster_not_the_batch(monkeypatch):
    """C1 regression: the shuffle must run over the fold's FULL roster, ONCE.

    marginal_matched must be matched to the 55-donor ROSTER. A per-batch call also
    happens to reproduce the pooled roster mean/variance (pooling is determined by the
    within-batch moments and the batch means, both of which per-batch matching preserves),
    so the detectable signature is the BATCH-LEVEL structure it additionally preserves:
    with batches drawn from different locations, per-batch matching keeps each output
    batch near its OWN input mean, while a roster-level draw sends every batch to the
    ROSTER mean. That batch structure is a dataloader artifact and must not survive into
    a floor that is supposed to be input-independent.
    """
    batches = _c1_fixture()
    full = np.concatenate([b["pseudobulk"].numpy() for b in batches], axis=0)
    _out, seen, _checks = _run_process_fold(monkeypatch, batches)

    # calls (ROSMAP, D29-followup/§4b): observed, floor[gene_axis](shared),
    # floor[gene_axis](independent), floor[marginal_matched](shared),
    # floor[marginal_matched](independent), random-model control.
    assert len(seen) == 6
    marginal = seen[3]
    assert [a.shape[0] for a in marginal] == [24, 24, 7]  # batch split restored

    # the roster's per-(CT,gene) moments are preserved exactly
    got = np.concatenate(marginal, axis=0)
    np.testing.assert_allclose(got.mean(axis=0), full.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(got.var(axis=0), full.var(axis=0), rtol=1e-3)

    # C1: each output batch sits at the ROSTER mean, not at its own input batch mean.
    roster_mean = full.mean(axis=0)
    for b, out_b in zip(batches, marginal):
        own_mean = b["pseudobulk"].numpy().mean(axis=0)
        assert not np.allclose(own_mean, roster_mean, atol=1.0)  # fixture is separable
        d_roster = float(np.abs(out_b.mean(axis=0) - roster_mean).mean())
        d_own = float(np.abs(out_b.mean(axis=0) - own_mean).mean())
        assert d_roster < d_own


def test_floor_gene_axis_draws_a_distinct_permutation_per_batch(monkeypatch):
    """C2 regression: a per-batch call would construct default_rng(fold) afresh for each
    batch, handing every same-shaped batch of a fold the IDENTICAL permutation matrix and
    replicating one shuffle across the roster."""
    batches = _c1_fixture()
    _out, seen, _checks = _run_process_fold(monkeypatch, batches)
    gene_axis = seen[1]

    def _applied_perm(orig, out):
        """Index map P with out[..., j] == orig[..., P[..., j]] (rows have distinct values)."""
        return np.take_along_axis(
            np.argsort(orig, axis=2), np.argsort(np.argsort(out, axis=2), axis=2), axis=2
        )

    perm0 = _applied_perm(batches[0]["pseudobulk"].numpy(), gene_axis[0])
    perm1 = _applied_perm(batches[1]["pseudobulk"].numpy(), gene_axis[1])
    assert not np.array_equal(perm0, perm1)
    # gene_axis still preserves every row's value multiset, batch by batch
    for orig, new in zip(batches, gene_axis):
        np.testing.assert_allclose(
            np.sort(new, axis=2), np.sort(orig["pseudobulk"].numpy(), axis=2), rtol=1e-6
        )


def test_process_fold_runs_the_rosmap_base_self_check(monkeypatch):
    batches = [_rosmap_batch([f"a{i}" for i in range(6)], seed=1)]
    _out, _seen, checks = _run_process_fold(monkeypatch, batches, check_base=True)
    assert checks and checks[0][0] == 1
    assert checks[0][1] == batches[0]["subject_ids"]


def test_process_fold_stops_on_a_contaminated_region_path(monkeypatch):
    """I5: a nonzero non-PFC region slot would survive the PFC-only shuffle."""
    batches = [_rosmap_batch([f"a{i}" for i in range(6)], seed=1)]
    other = next(r for r in range(6) if r != PFC_REGION_IDX)
    batches[0]["region_pseudobulk"][:, other] = 1.0
    with pytest.raises(ValueError, match="multi-slot image"):
        _run_process_fold(monkeypatch, batches)


# --------------------------------------------------------------------------- #
# Random-model control: untrained encoder
# --------------------------------------------------------------------------- #
def test_untrained_model_loads_no_state_dict_and_leaves_the_global_rng_alone(monkeypatch):
    class _Fake(torch.nn.Module):
        def __init__(self, config=None):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(8))

        @classmethod
        def load_from_checkpoint(cls, *a, **k):
            raise AssertionError("the random-model control must NOT load a checkpoint")

    monkeypatch.setattr(mod, "ResDecLightningModule", _Fake)

    torch.manual_seed(1234)
    before = torch.randn(3)
    torch.manual_seed(1234)

    a = mod._untrained_model(None, torch.device("cpu"), seed=7)
    b = mod._untrained_model(None, torch.device("cpu"), seed=7)
    c = mod._untrained_model(None, torch.device("cpu"), seed=8)

    # fresh init, reproducible per seed, different across seeds
    torch.testing.assert_close(a.w, b.w)
    assert not torch.equal(a.w, c.w)
    # a checkpoint-loaded module's weights are not what the control carries
    trained = torch.full((8,), 0.5)
    assert not torch.equal(a.w.detach(), trained)
    # M2: the process-wide torch RNG stream is untouched (fork_rng)
    torch.testing.assert_close(torch.randn(3), before)


def test_the_OBSERVED_pass_receives_UNSHUFFLED_input(monkeypatch):
    """THE DEFECT THIS NAMES: passing `shuffled` where `batches` belongs at the observed
    call site. Every existing assertion in this file inspects `seen[1]` and `seen[3]`,
    the floor arms; `seen[0]` is never touched. So that one-word slip would leave all six
    calls present, both existing assertions green, and the whole file passing, while
    collapsing `input_driven` toward zero for every target and every cell type.

    That is the wrong-conclusion class, not the absence class: a floor equal to the
    observed arm reads as a complete dissolution, which is a publishable-looking result.
    """
    batches = _c1_fixture()
    _out, seen, _checks = _run_process_fold(monkeypatch, batches)

    assert len(seen) == 6
    observed = seen[0]
    assert len(observed) == len(batches), "the observed pass must see the same batching"
    for got, want in zip(observed, batches):
        np.testing.assert_array_equal(
            np.asarray(got), want["pseudobulk"].numpy(),
            err_msg="the OBSERVED pass received shuffled input",
        )

    # And it must differ from every floor arm, or the assertion above could pass on a
    # fixture whose shuffle happens to be a no-op.
    for idx in (1, 3):
        floor_cat = np.concatenate([np.asarray(a) for a in seen[idx]], axis=0)
        obs_cat = np.concatenate([np.asarray(a) for a in observed], axis=0)
        assert not np.array_equal(obs_cat, floor_cat), (
            f"floor arm seen[{idx}] is identical to the observed arm; the fixture cannot "
            "express the defect this test names"
        )


# --------------------------------------------------------------------------- #
# --residual-per-subject: the floor must share the OBSERVED arm's protocol
# --------------------------------------------------------------------------- #
def test_per_subject_flag_gets_its_own_out_dir():
    """The deployed floor must be unreachable from the per-subject arm.

    Same filenames, different estimand. Every deployed floor artifact predates the flag
    and so carries no opinion about it, which is how a deployed arm ends up unable to
    protect itself from an overwrite.
    """
    off = mod._resolve_out_dir(
        argparse.Namespace(out_dir=None, cohort="rosmap", region=None,
                           residual_per_subject=False)
    )
    on = mod._resolve_out_dir(
        argparse.Namespace(out_dir=None, cohort="rosmap", region=None,
                           residual_per_subject=True)
    )
    assert off.as_posix().endswith("whole_model/structural_floor")
    assert on.as_posix().endswith("whole_model/structural_floor_residual_per_subject")
    assert on != off


def test_per_subject_flag_is_REFUSED_on_the_seaad_chunked_path():
    """Silently ignoring it would produce a floor that differs from the arm it bounds
    in the PROTOCOL as well as the structure, which is the defect the flag removes."""
    batches = [{"pseudobulk": torch.zeros(2, 31, 4), "subject_ids": ["a", "b"]}]
    args = argparse.Namespace(seed=42, residual_per_subject=True)
    with pytest.raises(ValueError, match="ROSMAP-only"):
        mod._target_deltas(
            object(), batches, np.zeros((2, 3)), np.zeros(2), np.arange(3),
            args, torch.device("cpu"), chunked=True,
        )


def test_the_flag_ROUTES_to_the_per_subject_primitive_and_the_default_does_not(monkeypatch):
    """The wiring, which is what actually went wrong on the counterfactual driver.

    A test that only checks the primitive exists, or only that the flag parses, cannot
    see which function the driver calls. This spies BOTH primitives and asserts exactly
    one of them ran, in each direction.
    """
    calls: list[str] = []
    monkeypatch.setattr(
        mod, "residual_ct_deltas",
        lambda model, batch: calls.append("batch_wide") or np.zeros((2, 31)),
    )
    monkeypatch.setattr(
        mod, "residual_ct_deltas_per_subject",
        lambda model, batch: calls.append("per_subject") or np.zeros((2, 31)),
    )
    monkeypatch.setattr(
        mod, "base_ct_deltas",
        lambda *a, **k: (np.zeros((2, 31)), np.zeros(2)),
    )
    monkeypatch.setattr(
        mod, "align_deltas_by_subject",
        lambda b, bs, r, rs: (b, r, list(bs)),
    )
    monkeypatch.setattr(mod, "composite_ct_deltas", lambda b, r: b + r)

    batches = [{"pseudobulk": torch.zeros(2, 31, 4), "subject_ids": ["a", "b"]}]
    common = dict(
        batches=batches, X_ctx_topk=np.zeros((2, 3)), y_ctx=np.zeros(2),
        top_k_indices=np.arange(3), device=torch.device("cpu"), chunked=False,
    )

    calls.clear()
    mod._target_deltas(
        object(), common["batches"], common["X_ctx_topk"], common["y_ctx"],
        common["top_k_indices"],
        argparse.Namespace(seed=42, residual_per_subject=True),
        common["device"], chunked=False,
    )
    assert calls == ["per_subject"], f"flag ON must use the per-subject primitive, got {calls}"

    calls.clear()
    mod._target_deltas(
        object(), common["batches"], common["X_ctx_topk"], common["y_ctx"],
        common["top_k_indices"],
        argparse.Namespace(seed=42, residual_per_subject=False),
        common["device"], chunked=False,
    )
    assert calls == ["batch_wide"], f"flag OFF must keep the deployed protocol, got {calls}"


# --------------------------------------------------------------------------- #
# Floored LOCO: the floor must use the FLOOR ARM'S OWN base, not the deployed cache
# --------------------------------------------------------------------------- #
def test_loco_floor_uses_the_override_base_and_not_the_deployed_cache(monkeypatch):
    """A floor must differ from its arm in the SHUFFLE variable alone.

    On ROSMAP the observed LOCO deliberately reads the deployed `tabpfn_outer` OOF cache
    so the null matches the deployed estimand byte-for-byte. Reusing that real base for a
    FLOORED arm would splice a real base onto shuffled deltas, so the result would not
    bound the arm it sits beside. This pins that the override wins and that the cache is
    not even consulted.
    """
    called = []
    n, n_ct = 6, 4

    def _spy_map(*a, **k):
        # POPULATED on purpose: an empty map would make the mutation fail with a
        # KeyError, which is a failure for the wrong reason. With a usable cache the
        # test fails on its own assertion and names the defect.
        called.append("cache")
        return {f"s{i}": 5.0 for i in range(n)}

    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", _spy_map)
    obs = {
        "subject_ids": [f"s{i}" for i in range(n)],
        "base_unocc": np.full(n, 7.0),
        "f1_unocc": np.zeros(n),
        "true_y": np.zeros(n),
        "base": np.zeros((n, n_ct)),
        "residual": np.zeros((n, n_ct)),
    }
    args = argparse.Namespace(tabpfn_dir="unused", seed=42)

    override = np.full(n, -3.0)
    got = mod._loco_predictions(obs, args, 0, "rosmap", fixed_base_override=override)

    assert called == [], "the deployed OOF cache must NOT be read for a floored arm"
    # residual canonical = fixed_base + f1_unocc, so the override must show through.
    np.testing.assert_allclose(got["canonical"]["residual"], override)


def test_loco_without_the_override_still_reads_the_deployed_cache(monkeypatch):
    """The OBSERVED arm's behaviour must be untouched by adding the override."""
    called = []

    def _fake_map(*a, **k):
        called.append("cache")
        return {f"s{i}": 5.0 for i in range(6)}

    monkeypatch.setattr(mod, "_load_tabpfn_outer_map", _fake_map)
    n, n_ct = 6, 4
    obs = {
        "subject_ids": [f"s{i}" for i in range(n)],
        "base_unocc": np.full(n, 7.0),
        "f1_unocc": np.zeros(n),
        "true_y": np.zeros(n),
        "base": np.zeros((n, n_ct)),
        "residual": np.zeros((n, n_ct)),
    }
    args = argparse.Namespace(tabpfn_dir="unused", seed=42)
    got = mod._loco_predictions(obs, args, 0, "rosmap")
    assert called == ["cache"], "the observed arm must still read the deployed cache"
    np.testing.assert_allclose(got["canonical"]["residual"], np.full(n, 5.0))


# --------------------------------------------------------------------------- #
# LOCO's own structural floor must REACH the artifact, not just be computed
# --------------------------------------------------------------------------- #
def _fake_fold_with_floor_loco(fold: int) -> dict:
    """A per-fold record that also carries the floored LOCO arms.

    ``process_fold`` builds ``floor_loco[kind]`` via
    ``_loco_predictions(..., fixed_base_override=...)``, whose return shape is
    ``{true_y, canonical, loco}`` exactly like the observed arm.
    """
    out = _fake_fold(fold, shared_roster=False)
    rng = np.random.default_rng(1000 + fold)
    y = np.asarray(out["loco"]["true_y"], dtype=float)
    floor_loco = {}
    for kind in mod.SHUFFLE_KINDS:
        canonical = {t: y + rng.normal(size=_N) * 0.7 for t in mod.LOCO_TARGETS}
        loco = {
            t: np.stack(
                [canonical[t] + rng.normal(size=_N) * (c + 1) for c in range(_C)],
                axis=1,
            )
            for t in mod.LOCO_TARGETS
        }
        floor_loco[kind] = {"true_y": y, "canonical": canonical, "loco": loco}
    out["floor_loco"] = floor_loco
    return out


def test_floor_loco_reaches_the_summary_not_just_the_per_fold_record():
    """The floored LOCO must be PERSISTED, which is a different claim from computing it.

    ``floor_loco`` was built per fold and placed in the per-fold dict, and the unit
    tests covering it asserted that ``_loco_predictions`` honours the base override.
    None of that establishes that the value survives aggregation into the artifact,
    and it did not: the aggregation never read the key, so a multi-hour floor run
    would have produced every other block and silently dropped this one.

    LOCO is one of the ten rank-consensus methods, so without this the deployed
    consensus cannot be floored as a whole, which is the entire point of the run.
    """
    per_fold = [_fake_fold_with_floor_loco(f) for f in (0, 1)]
    args = argparse.Namespace(**vars(_args(_WORKTREE_ROOT / "unused")))
    summary, _nulls = mod.build_summary(per_fold, args, elapsed_min=0.1)

    assert "floor_loco_per_ct" in summary, (
        "the floored LOCO never reached the artifact; the aggregation dropped it"
    )
    block = summary["floor_loco_per_ct"]
    assert set(block) == set(mod.SHUFFLE_KINDS)
    for kind in mod.SHUFFLE_KINDS:
        assert set(block[kind]) == set(mod.LOCO_TARGETS)
        for t in mod.LOCO_TARGETS:
            vec = block[kind][t]
            assert len(vec) == _C, f"{kind}/{t} has {len(vec)} cell types, expected {_C}"
            assert all(np.isfinite(v) for v in vec)


def test_floor_loco_block_is_absent_rather_than_wrong_when_the_arms_are_missing():
    """A run whose per-fold records carry no floored arm must emit an EMPTY block.

    Fabricating a floor from the observed arm would be worse than omitting it: it
    would read as a floor that happens to equal its own arm, which is exactly the
    'the two schemes agree' restatement-of-the-seed failure.
    """
    per_fold = [_fake_fold(f, shared_roster=False) for f in (0, 1)]
    assert "floor_loco" not in per_fold[0]
    args = argparse.Namespace(**vars(_args(_WORKTREE_ROOT / "unused")))
    summary, _nulls = mod.build_summary(per_fold, args, elapsed_min=0.1)
    assert summary["floor_loco_per_ct"] == {}


def test_floor_loco_uses_its_own_canonical_not_the_observed_one():
    """A floor must differ from its arm in the SHUFFLE variable alone.

    If the reduction borrowed the observed arm's canonical predictions, the floored
    score would differ from the observed score only through the occluded term, which
    is a different (and flattering) estimand. Give the floor a deliberately different
    canonical and require the emitted score to move.
    """
    per_fold = [_fake_fold_with_floor_loco(f) for f in (0, 1)]
    args = argparse.Namespace(**vars(_args(_WORKTREE_ROOT / "unused")))
    baseline, _ = mod.build_summary(per_fold, args, elapsed_min=0.1)

    shifted = [_fake_fold_with_floor_loco(f) for f in (0, 1)]
    for rec in shifted:
        for kind in mod.SHUFFLE_KINDS:
            for t in mod.LOCO_TARGETS:
                rec["floor_loco"][kind]["canonical"][t] = (
                    np.asarray(rec["floor_loco"][kind]["canonical"][t]) + 5.0
                )
    moved, _ = mod.build_summary(shifted, args, elapsed_min=0.1)

    a = baseline["floor_loco_per_ct"][mod.SHUFFLE_KINDS[0]][mod.LOCO_TARGETS[0]]
    b = moved["floor_loco_per_ct"][mod.SHUFFLE_KINDS[0]][mod.LOCO_TARGETS[0]]
    assert not np.allclose(a, b), (
        "changing the FLOOR's own canonical left the floored score unchanged, so the "
        "reduction is not reading it"
    )
