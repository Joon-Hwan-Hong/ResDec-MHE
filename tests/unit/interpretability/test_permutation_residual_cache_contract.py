"""The permutation test builds a residual cache AT RUNTIME, and that cache must satisfy the loader.

WHY THIS FILE EXISTS, measured 2026-08-13. `load_residualized_targets` gained an opt-in `expected_axes`
check against the cache's `summary.json`, and `src/data/datamodule.py` passes the config's declared axes
on every run. `run_permutation_test_cogn_residual.py` writes a permuted cache containing only the
per-fold `.npz` files, so the guard refused it and **every permutation of the co-pathology run failed**
(exit 1, FileNotFoundError) while burning GPU on 20 doomed permutations.

**64 consumer tests were green when that shipped.** They call `load_residualized_targets` against caches
built by fixtures, and none of them constructs a cache the way this script does at runtime. A new
keyword on a producer reaches consumers that no test file mentions, which is this project's recorded
"a fake is a shared surface" failure in a new costume.

So this file pins the CONTRACT between the two, not the implementation of either: whatever the
permutation script writes must be loadable by the loader the datamodule actually calls.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.feature_loaders import load_residualized_targets

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts/resdec_mhe/cogn_residual/run_permutation_test_cogn_residual.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_permtest", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AXES = ["gpath", "tdp_st4", "dlbdx_bin", "dlbdx_bin_missing"]


def _base_cache(tmp_path: Path) -> Path:
    """A cache shaped like the one compute_residual_target.py emits."""
    cache = tmp_path / "base_cache"
    cache.mkdir()
    for f in range(5):
        np.savez(
            cache / f"residual_target_fold{f}.npz",
            fold=f,
            subject_ids=np.array(["A", "B", "C"], dtype=object),
            target=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            alpha=0.0,
            **{f"beta_{a}": -0.5 for a in AXES},
        )
    (cache / "summary.json").write_text(json.dumps({
        "variant_name": "test", "target": "cogn_global", "axes": list(AXES),
        "per_fold": [], "aggregate": {}, "n_subjects_cohort": 3,
    }))
    return cache


def test_a_permuted_cache_is_loadable_with_the_parents_declared_axes(tmp_path):
    """THE DEFECT THIS PINS: without a summary.json in the permuted cache, this raises and every
    permutation dies. The datamodule always passes expected_axes, so the permutation path must
    satisfy it exactly as the real path does."""
    mod = _load_script_module()
    base = _base_cache(tmp_path)
    perm = tmp_path / "perm_cache"
    for f in range(5):
        mod._shuffle_fold_residual_target(
            base / f"residual_target_fold{f}.npz", perm_seed=7, fold=f,
            out_npz_path=perm / f"residual_target_fold{f}.npz",
        )
    mod._write_perm_cache_summary(base, perm, 7)

    out = load_residualized_targets(
        subject_ids=["A", "B", "C"], cache_dir=perm, fold_idx=0, expected_axes=AXES,
    )
    assert set(out) == {"A", "B", "C"}


def test_the_permuted_cache_declares_the_SAME_axes_as_its_parent(tmp_path):
    """A permutation shuffles target VALUES; it does not change which variables were residualized
    out. Declaring anything else would make the guard pass on a lie."""
    mod = _load_script_module()
    base = _base_cache(tmp_path)
    perm = tmp_path / "perm_cache"
    perm.mkdir()
    mod._write_perm_cache_summary(base, perm, 3)
    got = json.loads((perm / "summary.json").read_text())
    assert got["axes"] == AXES


def test_the_permuted_cache_is_MARKED_as_a_null_so_it_cannot_be_mistaken_for_a_target(tmp_path):
    """Inheriting the parent's provenance verbatim would make a shuffled null indistinguishable
    from a real target to anything that reads summary.json."""
    mod = _load_script_module()
    base = _base_cache(tmp_path)
    perm = tmp_path / "perm_cache"
    perm.mkdir()
    mod._write_perm_cache_summary(base, perm, 11)
    got = json.loads((perm / "summary.json").read_text())
    assert got["PERMUTED"] is True
    assert got["permutation_seed"] == 11
    assert "derived_from" in got


def test_the_permutation_actually_permutes(tmp_path):
    """Sanity on the mechanism this file's other tests take for granted: a null that did not
    shuffle would make the permutation test report the observed result as its own null."""
    mod = _load_script_module()
    base = _base_cache(tmp_path)
    perm = tmp_path / "perm_cache"
    big = np.arange(200, dtype=np.float32)
    np.savez(
        base / "residual_target_fold0.npz", fold=0,
        subject_ids=np.array([f"S{i}" for i in range(200)], dtype=object),
        target=big, alpha=0.0, **{f"beta_{a}": -0.5 for a in AXES},
    )
    mod._shuffle_fold_residual_target(
        base / "residual_target_fold0.npz", perm_seed=5, fold=0,
        out_npz_path=perm / "residual_target_fold0.npz",
    )
    got = np.load(perm / "residual_target_fold0.npz", allow_pickle=True)["target"]
    assert not np.array_equal(got, big), "targets were not shuffled"
    assert sorted(got.tolist()) == sorted(big.tolist()), "shuffle must be a permutation, not a resample"
