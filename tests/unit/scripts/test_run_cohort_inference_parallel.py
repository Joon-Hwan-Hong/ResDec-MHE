"""Tests for ``run_cohort_inference_parallel.py`` (the Tier-A parallel launcher).

Covers the PURE scheduling logic (no subprocess launches against real data):

- ``build_schedule``: longest-pole-first wave packing, per-wave core budget is
  never exceeded, every requested method appears exactly once, ``min_cores``
  floors are honored, ``max_concurrency=1`` forces one method per wave.
- ``_allocate_cores``: proportional split + remainder to the longest pole;
  floor clamp when floors exceed the budget.
- ``_child_env``: PYTHONPATH pinned to the worktree root; cap_via strategy sets
  the right thread-count env vars (omp_env for causal_forest, xla_env for
  bayesian, BLAS=1 for n_jobs methods).
- ``_build_cmd``: argv carries --method / --n-jobs (= core cap) / --force.
- ``main --dry-run``: prints a schedule and launches NOTHING (subprocess.Popen
  is asserted un-called).
- Manifest concurrency precondition: ``manifest.append_record`` is lossless
  under concurrent writer PROCESSES (the launcher's safety contract).
"""
from __future__ import annotations

import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops"
    / "run_cohort_inference_parallel.py"
)


@pytest.fixture(scope="module")
def mod():
    """Import the launcher under a stable module name."""
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location(
        "run_cohort_inference_parallel", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_cohort_inference_parallel"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- build_schedule


def test_build_schedule_every_method_once(mod):
    methods = ["quantile_regression", "causal_forest", "mmd_permutation",
               "formal_mediation"]
    sched = mod.build_schedule(methods, total_cores=64, max_concurrency=4)
    names = sorted(s.name for s in sched)
    assert names == sorted(methods)
    assert len(sched) == len(methods)


def test_build_schedule_wave_core_budget_not_exceeded(mod):
    methods = list(mod.METHOD_PROFILES)
    sched = mod.build_schedule(methods, total_cores=64, max_concurrency=4)
    by_wave: dict[int, int] = {}
    for s in sched:
        by_wave[s.wave] = by_wave.get(s.wave, 0) + s.cores
    for wave, used in by_wave.items():
        assert used <= 64, f"wave {wave} uses {used} > 64 cores"


def test_build_schedule_longest_pole_anchors_first_wave(mod):
    # quantile (4h) is the longest pole; it must land in wave 0.
    methods = ["mmd_permutation", "quantile_regression", "gcm_independence"]
    sched = mod.build_schedule(methods, total_cores=64, max_concurrency=3)
    q = next(s for s in sched if s.name == "quantile_regression")
    assert q.wave == 0
    # and it gets the largest share within its wave (longest-runtime weight).
    wave0 = [s for s in sched if s.wave == 0]
    assert q.cores == max(s.cores for s in wave0)


def test_build_schedule_max_concurrency_one_is_sequential(mod):
    methods = ["quantile_regression", "causal_forest", "mmd_permutation"]
    sched = mod.build_schedule(methods, total_cores=64, max_concurrency=1)
    waves = sorted({s.wave for s in sched})
    assert waves == [0, 1, 2]  # one method per wave
    for s in sched:
        assert s.cores == 64  # each gets the full budget when alone


def test_build_schedule_honors_min_cores_floor(mod):
    # quantile_regression floor is 8; even in a crowded wave it never drops below.
    methods = list(mod.METHOD_PROFILES)
    sched = mod.build_schedule(methods, total_cores=64, max_concurrency=8)
    for s in sched:
        assert s.cores >= mod.METHOD_PROFILES[s.name].min_cores


def test_build_schedule_unknown_method_raises(mod):
    with pytest.raises(ValueError, match="unknown method"):
        mod.build_schedule(["not_a_method"], total_cores=64, max_concurrency=2)


def test_build_schedule_bad_concurrency_raises(mod):
    with pytest.raises(ValueError, match="max_concurrency"):
        mod.build_schedule(["mmd_permutation"], total_cores=64,
                           max_concurrency=0)


# --------------------------------------------------------------- _allocate_cores


def test_allocate_cores_sums_to_budget(mod):
    wave = ["quantile_regression", "mmd_permutation"]
    alloc = mod._allocate_cores(wave, total_cores=64)
    assert sum(alloc.values()) == 64
    # longest pole (quantile) gets more than the short one (mmd).
    assert alloc["quantile_regression"] > alloc["mmd_permutation"]


def test_allocate_cores_floor_clamp_when_floors_exceed_budget(mod):
    # Two methods with floors 8 + 8 = 16 but a tiny 4-core budget.
    wave = ["quantile_regression", "per_gene_cmi"]
    alloc = mod._allocate_cores(wave, total_cores=4)
    assert sum(alloc.values()) == 4
    assert all(v >= 1 for v in alloc.values())


# -------------------------------------------------------------------- _child_env


def test_child_env_pins_pythonpath_to_worktree(mod):
    s = mod.ScheduledMethod("mmd_permutation", wave=0, cores=8, cap_via="n_jobs")
    env = mod._child_env(s)
    assert env["PYTHONPATH"] == str(mod._ROOT)


def test_child_env_omp_for_causal_forest(mod):
    s = mod.ScheduledMethod("causal_forest", wave=0, cores=16, cap_via="omp_env")
    env = mod._child_env(s)
    # econml ignores --n-jobs; OMP/MKL/OPENBLAS bound the real footprint.
    assert env["OMP_NUM_THREADS"] == "16"
    assert env["MKL_NUM_THREADS"] == "16"
    assert env["OPENBLAS_NUM_THREADS"] == "16"


def test_child_env_xla_for_bayesian(mod):
    s = mod.ScheduledMethod(
        "bayesian_hierarchical", wave=0, cores=8, cap_via="xla_env",
    )
    env = mod._child_env(s)
    assert "XLA_FLAGS" in env
    assert "8" in env["XLA_FLAGS"]


def test_child_env_njobs_pins_blas_to_one(mod):
    # loky/threading helpers: BLAS pinned to 1 so each worker doesn't spawn a
    # full BLAS pool on top of the per-cell pool.
    s = mod.ScheduledMethod(
        "quantile_regression", wave=0, cores=40, cap_via="n_jobs",
    )
    env = mod._child_env(s)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"


# -------------------------------------------------------------------- _build_cmd


def test_build_cmd_carries_method_and_njobs(mod):
    s = mod.ScheduledMethod(
        "quantile_regression", wave=0, cores=40, cap_via="n_jobs",
    )
    cmd = mod._build_cmd(
        s, stability_bootstrap=0, seed=42, out_base=None, manifest_path=None,
        cohort_parquet=None, precomputed_dir=None, gene_names_npy=None,
        force=True,
    )
    assert "--method" in cmd
    assert "quantile_regression" in cmd
    # --n-jobs is the method's core cap.
    nj = cmd[cmd.index("--n-jobs") + 1]
    assert nj == "40"
    assert "--force" in cmd
    # points at the single-method driver.
    assert any(str(mod._SINGLE_DRIVER) == c for c in cmd)


# ------------------------------------------------------------------ format / dry


def test_format_schedule_mentions_methods_and_waves(mod):
    sched = mod.build_schedule(
        ["quantile_regression", "mmd_permutation"], total_cores=64,
        max_concurrency=2,
    )
    text = mod.format_schedule(sched, total_cores=64)
    assert "Wave 0" in text
    assert "quantile_regression" in text
    assert "mmd_permutation" in text


def test_main_dry_run_launches_nothing(mod, capsys):
    with patch("subprocess.Popen") as popen:
        rc = mod.main(
            [
                "--methods", "quantile_regression", "causal_forest",
                "mmd_permutation", "--total-cores", "64", "--dry-run",
            ]
        )
    assert rc == 0
    popen.assert_not_called()
    out = capsys.readouterr().out
    assert "schedule" in out.lower()
    assert "launching nothing" in out.lower()


# ---------------------------------------------- manifest concurrency precondition


def _manifest_worker(args):
    """Top-level (picklable) worker: append 15 records to a shared manifest."""
    i, manifest_str = args
    import pathlib

    from src.analysis.manifest import ManifestRecord, append_record

    for j in range(15):
        append_record(
            pathlib.Path(manifest_str),
            ManifestRecord(
                tier="cohort_inference",
                method=f"m{i}",
                file_type=f"f{j}",
                path=f"/tmp/_pp_{i}_{j}.csv",
                config_hash="h",
                produced_at="2026-06-03T00:00:00Z",
                git_sha="deadbeef",
            ),
        )
    return i


def test_manifest_append_is_concurrency_safe_across_processes(tmp_path):
    """Precondition for the parallel launcher: concurrent manifest writes from
    independent PROCESSES must not lose records (filelock + atomic replace)."""
    import json

    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    manifest = tmp_path / "manifest.json"
    n_proc = 6
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_proc) as pool:
        pool.map(_manifest_worker, [(i, str(manifest)) for i in range(n_proc)])
    data = json.loads(manifest.read_text())
    assert len(data["records"]) == n_proc * 15  # no lost updates
