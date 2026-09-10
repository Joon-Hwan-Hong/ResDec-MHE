"""The pre-registered arm-versus-floor comparison, on synthetic fold outputs.

This producer is written before either arm has run, so these tests pin its arithmetic rather than
any result. Two properties carry the reading and each has a test:

  * an arm identical to its floor produces a gap of exactly zero with an interval containing zero,
    which is what makes "unresolved" a value the producer can actually report;
  * scoring happens WITHIN fold and is averaged, because both pathology designs are refit per fold,
    and a pooled reading over a per-fold-refit target has already inverted an arm's sign in this
    project.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import WORKTREE_ROOT

PRODUCER = WORKTREE_ROOT / "scripts/audit/trajectory_floor_gap.py"
N_FOLDS = 2
PER_FOLD = 12
V = 4


def _write_arm(root: Path, rates: dict[str, float], levels: dict[str, float], folds: dict[str, int]):
    for f in range(N_FOLDS):
        ids = [s for s, v in folds.items() if v == f]
        d = root / f"fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / "val_predictions_final.npz",
            subject_ids=np.array(ids, dtype=object),
            predictions=np.array([levels[s] for s in ids], dtype=np.float32),
            rate=np.array([rates[s] for s in ids], dtype=np.float32),
            model_arm="trajectory",
        )


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"D{i:03d}" for i in range(N_FOLDS * PER_FOLD)]
    folds = {s: i // PER_FOLD for i, s in enumerate(ids)}
    lag = {s: np.linspace(0.5, 6.0, V).astype(np.float32) for s in ids}
    true_rate = {s: float(rng.normal(0, 0.15)) for s in ids}
    level = {s: float(rng.normal(0, 0.9)) for s in ids}
    target = {
        s: (level[s] - true_rate[s] * lag[s] + rng.normal(0, 0.05, V)).astype(np.float32)
        for s in ids
    }

    cache = tmp_path / "visit_cache"
    cache.mkdir()
    for f in range(N_FOLDS):
        off = np.arange(len(ids) + 1, dtype=np.int64) * V
        np.savez(
            cache / f"trajectory_target_fold{f}.npz",
            subject_ids=np.array(ids, dtype=object),
            visit_offsets=off,
            visit_lag=np.concatenate([lag[s] for s in ids]),
            visit_target=np.concatenate([target[s] for s in ids]),
            # The donor's own residual rate, which the real producer writes and the rate-correlation
            # gap reads. NaN for a couple of donors, mirroring the real cache where a donor with
            # fewer than three dated visits has no slope of their own.
            rate_target=np.array(
                [true_rate[s] if i >= 2 else np.nan for i, s in enumerate(ids)],
                dtype=np.float32,
            ),
            lags_permuted_within_donor=False,
        )
    return {"ids": ids, "folds": folds, "true_rate": true_rate, "level": level,
            "cache": cache, "tmp": tmp_path, "rng": rng}


def _run(world, arm_root, floor_root, out):
    r = subprocess.run(
        [sys.executable, str(PRODUCER), "--arm", str(arm_root), "--floor", str(floor_root),
         "--visit-cache", str(world["cache"]), "--n-folds", str(N_FOLDS),
         "--n-boot", "200", "--out-json", str(out)],
        cwd=WORKTREE_ROOT, capture_output=True, text=True,
        env={"PYTHONPATH": str(WORKTREE_ROOT), "PATH": "/usr/bin:/bin", "HOME": str(world["tmp"])},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(out.read_text())


def test_an_arm_identical_to_its_floor_gives_a_gap_of_zero_with_an_interval_covering_it(world, tmp_path):
    """Which is what lets "unresolved at this cohort size" be a value the producer reports."""
    a, b = tmp_path / "arm", tmp_path / "floor"
    _write_arm(a, world["true_rate"], world["level"], world["folds"])
    _write_arm(b, world["true_rate"], world["level"], world["folds"])
    rep = _run(world, a, b, tmp_path / "gap.json")
    assert rep["gap"]["estimate"] == pytest.approx(0.0, abs=1e-9)
    lo, hi = rep["gap"]["ci95"]
    assert lo <= 0.0 <= hi
    assert rep["gap"]["excludes_zero"] is False
    # the rate-correlation gap has the same property, which is what makes an identical pair the
    # right calibration for both readings
    rc = rep["rate_correlation_gap"]
    assert rc["gap"] == pytest.approx(0.0, abs=1e-9)
    assert rc["ci95"][0] <= 0.0 <= rc["ci95"][1]
    assert rc["excludes_zero"] is False


def test_an_arm_that_knows_the_rate_beats_a_floor_that_does_not(world, tmp_path):
    """The direction the design predicts, on data built to have a trajectory."""
    a, b = tmp_path / "arm", tmp_path / "floor"
    rng = world["rng"]
    scrambled = {s: float(rng.normal(0, 0.15)) for s in world["ids"]}
    _write_arm(a, world["true_rate"], world["level"], world["folds"])
    _write_arm(b, scrambled, world["level"], world["folds"])
    rep = _run(world, a, b, tmp_path / "gap.json")
    assert rep["gap"]["estimate"] > 0
    assert rep["arm"]["within_donor_r2_fold_mean"] > rep["floor"]["within_donor_r2_fold_mean"]
    # the reference points travel with the number
    # BOTH constants are carried, because only one of them is a bar an out-of-fold arm can be
    # read against. +0.0913 is fitted in sample on all donors and is an ORACLE (EXP-394).
    ref = rep["reference_points"]
    assert ref["cohort_constant_rate_ORACLE_fitted_in_sample_on_all_donors"] == 0.0913
    assert ref["cohort_constant_rate_fitted_OUT_OF_FOLD_the_matched_bar"] == 0.0777
    assert "no_donor_information" not in " ".join(ref), (
        "a key naming the oracle as donor-free is the claim EXP-394 disproved")
    # and the same contrast on the rate correlation, where a shared base would cancel
    rc = rep["rate_correlation_gap"]
    assert rc["arm_fisher_z"] > rc["floor_fisher_z"]
    assert rc["gap"] > 0


def test_the_reading_is_the_fold_mean_and_the_pooled_value_is_only_a_diagnostic(world, tmp_path):
    a, b = tmp_path / "arm", tmp_path / "floor"
    _write_arm(a, world["true_rate"], world["level"], world["folds"])
    _write_arm(b, {s: 0.0 for s in world["ids"]}, world["level"], world["folds"])
    rep = _run(world, a, b, tmp_path / "gap.json")
    assert "within_donor_r2_fold_mean" in rep["arm"]
    assert "pooled_diagnostic" in rep
    assert len(rep["per_fold"]) == N_FOLDS
    # a zero rate for every donor is the metric's exact zero
    assert rep["floor"]["within_donor_r2_fold_mean"] == pytest.approx(0.0, abs=1e-9)


def test_each_donor_is_scored_against_their_own_folds_target(world, tmp_path):
    """The real cache carries ALL donors in EVERY fold, with per-fold pathology coefficients.

    So "which fold's copy of a donor's target" is a choice the producer makes, and reading the
    first fold that lists a donor would score four donors in five against coefficients fitted on
    data that includes them. The fixture above cannot see that, because it writes the same target
    into every fold. This one writes each fold's copy of the OTHER folds' donors with the rate
    negated, so a producer that reads the wrong fold scores a donor whose trajectory runs backwards
    and lands far below zero, while one that reads the donor's own fold recovers an oracle arm.
    """
    ids, folds, lag = world["ids"], world["folds"], world["cache"]
    rng = np.random.default_rng(7)
    lags = {s: np.linspace(0.5, 6.0, V).astype(np.float32) for s in ids}
    rate = {s: float(rng.normal(0, 0.15)) for s in ids}
    level = {s: float(rng.normal(0, 0.9)) for s in ids}

    cache = tmp_path / "per_fold_cache"
    cache.mkdir()
    for f in range(N_FOLDS):
        sign = {s: (1.0 if folds[s] == f else -1.0) for s in ids}
        np.savez(
            cache / f"trajectory_target_fold{f}.npz",
            subject_ids=np.array(ids, dtype=object),
            visit_offsets=np.arange(len(ids) + 1, dtype=np.int64) * V,
            visit_lag=np.concatenate([lags[s] for s in ids]),
            visit_target=np.concatenate(
                [(level[s] - sign[s] * rate[s] * lags[s]).astype(np.float32) for s in ids]),
            rate_target=np.array([sign[s] * rate[s] for s in ids], dtype=np.float32),
            lags_permuted_within_donor=False,
        )
    del lag  # the shared fixture's cache is deliberately not the one under test here

    a, b = tmp_path / "arm", tmp_path / "floor"
    _write_arm(a, rate, level, folds)
    _write_arm(b, {s: 0.0 for s in ids}, level, folds)
    rep = _run({**world, "cache": cache}, a, b, tmp_path / "gap.json")

    # An arm holding each donor's own rate reproduces their own fold's trajectory exactly.
    for row in rep["per_fold"]:
        assert row["arm"] > 0.99, rep["per_fold"]
    assert rep["arm"]["within_donor_r2_fold_mean"] > 0.99
    # and the rate-correlation half, which reads rate_target out of the same per-fold file
    assert rep["rate_correlation_gap"]["arm_fisher_z"] > 0.99


def test_scoring_against_a_permuted_cache_is_refused(world, tmp_path):
    """Both arms are scored against the REAL record; the floor's own scrambled targets are not it."""
    bad = tmp_path / "bad_cache"
    bad.mkdir()
    for f in range(N_FOLDS):
        src = np.load(world["cache"] / f"trajectory_target_fold{f}.npz", allow_pickle=True)
        np.savez(bad / f"trajectory_target_fold{f}.npz",
                 **{k: src[k] for k in src.files if k != "lags_permuted_within_donor"},
                 lags_permuted_within_donor=True)
    a, b = tmp_path / "arm", tmp_path / "floor"
    _write_arm(a, world["true_rate"], world["level"], world["folds"])
    _write_arm(b, world["true_rate"], world["level"], world["folds"])
    r = subprocess.run(
        [sys.executable, str(PRODUCER), "--arm", str(a), "--floor", str(b),
         "--visit-cache", str(bad), "--n-folds", str(N_FOLDS), "--n-boot", "10"],
        cwd=WORKTREE_ROOT, capture_output=True, text=True,
        env={"PYTHONPATH": str(WORKTREE_ROOT), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert r.returncode != 0
    assert "lag-PERMUTED cache" in (r.stdout + r.stderr)
