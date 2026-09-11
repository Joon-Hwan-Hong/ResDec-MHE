"""The aggregate has to widen when the folds disagree, which the elementwise average cannot do.

WHY THIS FILE EXISTS. Both seam scorers resampled donors inside a fold and averaged the per-fold
draw arrays elementwise. When five folds each carry a tight donor-resample spread around five very
different centres, that average is as tight as one fold's spread, so the interval reports a precision
the five-fold design does not have. EXP-397 measured the consequence: two of the base seam's width
findings excluded zero under it and neither survives an interval carrying between-fold variance.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops.cluster_bootstrap import (
    cluster_aggregate,
    cluster_aggregate_paired,
    within_fold_aggregate,
)


def _folds_that_disagree(rng, centres=(-0.4, -0.1, 0.0, 0.3, 0.6), sd=0.002, b=4000):
    return [rng.normal(c, sd, b) for c in centres]


def test_the_aggregate_widens_when_the_folds_disagree():
    rng = np.random.default_rng(0)
    per_fold = _folds_that_disagree(rng)
    tight = within_fold_aggregate(per_fold)
    wide = cluster_aggregate(per_fold, np.random.default_rng(1))
    assert tight.std() < 0.002, "the elementwise average should carry only within-fold spread"
    assert wide.std() > 20 * tight.std(), (
        "resampling folds must admit the between-fold spread; an aggregate as tight as the "
        "elementwise one is the defect this guard exists for")


def test_the_width_matches_the_between_fold_standard_error():
    """Five clusters averaged with replacement have SE about sd(centres)/sqrt(5)."""
    rng = np.random.default_rng(2)
    centres = np.array([-0.4, -0.1, 0.0, 0.3, 0.6])
    per_fold = _folds_that_disagree(rng, tuple(centres))
    wide = cluster_aggregate(per_fold, np.random.default_rng(3), n_out=20000)
    expected = centres.std() / np.sqrt(len(centres))
    assert wide.std() == pytest.approx(expected, rel=0.10)
    assert wide.mean() == pytest.approx(centres.mean(), abs=0.02)


def test_folds_that_agree_leave_the_interval_near_the_within_fold_one():
    rng = np.random.default_rng(4)
    per_fold = [rng.normal(0.10, 0.05, 4000) for _ in range(5)]
    tight = within_fold_aggregate(per_fold)
    wide = cluster_aggregate(per_fold, np.random.default_rng(5), n_out=20000)
    assert wide.std() == pytest.approx(tight.std(), rel=0.35)


def test_an_unscorable_fold_is_dropped_rather_than_counted_as_zero():
    rng = np.random.default_rng(6)
    per_fold = [rng.normal(0.5, 0.01, 500), np.array([]), rng.normal(0.5, 0.01, 500)]
    wide = cluster_aggregate(per_fold, np.random.default_rng(7), n_out=2000)
    assert wide.size == 2000
    assert wide.mean() == pytest.approx(0.5, abs=0.01), (
        "an empty fold counted as a zero draw would pull the mean toward zero")


def test_no_scorable_fold_returns_an_empty_array_rather_than_a_zero_interval():
    assert cluster_aggregate([np.array([]), np.array([])], np.random.default_rng(8)).size == 0
    assert within_fold_aggregate([np.array([])]).size == 0


def test_the_paired_form_reads_every_arm_at_the_same_resample():
    """A contrast between an arm and itself must be exactly zero in every draw.

    The fused scorer differences its contrasts AFTER aggregating across folds, so a fold resample
    drawn independently per arm would leave the target's own sampling variance inside every
    contrast, which is the thing one common resample per draw exists to cancel.
    """
    rng = np.random.default_rng(9)
    per_fold = [
        {"a_z": rng.normal(0.3, 0.1, 500), "b_z": rng.normal(0.1, 0.1, 500)} for _ in range(5)
    ]
    for d in per_fold:
        d["a_copy_z"] = d["a_z"].copy()
    agg = cluster_aggregate_paired(per_fold, np.random.default_rng(10), n_out=3000)
    assert np.allclose(agg["a_z"] - agg["a_copy_z"], 0.0), (
        "the two arms carry identical draws, so their contrast is zero unless the pattern differs")
    assert agg["a_z"].size == 3000


def test_the_paired_form_widens_the_contrast_when_the_folds_disagree():
    rng = np.random.default_rng(11)
    offsets = [-0.30, -0.05, 0.02, 0.18, 0.35]
    per_fold = [
        {"a_z": rng.normal(0.2 + o, 0.002, 3000), "b_z": rng.normal(0.2, 0.002, 3000)}
        for o in offsets
    ]
    agg = cluster_aggregate_paired(per_fold, np.random.default_rng(12), n_out=8000)
    d = agg["a_z"] - agg["b_z"]
    expected = np.std(offsets) / np.sqrt(len(offsets))
    assert d.std() == pytest.approx(expected, rel=0.12)


def test_a_fold_missing_a_key_is_dropped_from_the_paired_pool():
    rng = np.random.default_rng(13)
    per_fold = [
        {"a_z": rng.normal(0.5, 0.01, 400), "b_z": rng.normal(0.5, 0.01, 400)},
        {"a_z": np.array([]), "b_z": np.array([])},
    ]
    agg = cluster_aggregate_paired(per_fold, np.random.default_rng(14), n_out=1000)
    assert agg["a_z"].size == 1000
    assert agg["a_z"].mean() == pytest.approx(0.5, abs=0.01)
