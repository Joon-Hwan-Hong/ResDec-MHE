"""Bootstrap identifiability of the per-cell-type occlusion argmax.

The point estimate alone cannot say whether a top cell type was chosen on a 1% margin
or a 50% one, and the deployed producer emitted no interval at all. These tests pin the
quantity that answers that question, ``argmax_share``, and are written against the ways
it is plausibly computed WRONG rather than omitted: a share hardcoded at the point
estimate's winner, a share read off ``observed`` instead of the replicates, or strata
accepted and then ignored.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.occlusion import (
    per_ct_argmax_identifiability,
    per_ct_importance_from_deltas,
)


def test_observed_matches_the_deployed_reduction_exactly():
    """The bootstrap must qualify the deployed estimand, not a different one.

    Pure code motion of the same reduction, so the instrument is exact equality on the
    values rather than a tolerance.
    """
    rng = np.random.default_rng(0)
    deltas = rng.normal(size=(60, 7))
    got = per_ct_argmax_identifiability(deltas, n_boot=200, seed=1)
    np.testing.assert_array_equal(got["observed"], per_ct_importance_from_deltas(deltas))


def test_a_clearly_separated_top_cell_type_is_identifiable():
    """One cell type an order of magnitude above the rest: share ~1, margin large."""
    rng = np.random.default_rng(1)
    deltas = rng.normal(scale=0.01, size=(120, 5))
    deltas[:, 3] += 5.0  # unmistakable winner
    got = per_ct_argmax_identifiability(deltas, n_boot=2000, seed=7)
    assert got["top1"] == 3
    assert got["argmax_share"][3] > 0.99
    assert got["margin"] > 0.9


def test_two_tied_cell_types_split_the_argmax_share():
    """THE discriminating case: a genuine tie must NOT report a confident winner.

    A share hardcoded to 1.0 for the point-estimate winner, or computed from `observed`
    rather than from the replicates, passes every separated-winner check and fails here.
    """
    rng = np.random.default_rng(2)
    deltas = rng.normal(scale=0.5, size=(80, 4))
    deltas[:, 0] += 3.0
    deltas[:, 1] += 3.0  # tied with column 0 by construction
    got = per_ct_argmax_identifiability(deltas, n_boot=4000, seed=11)
    top_two = sorted([got["argmax_share"][0], got["argmax_share"][1]])
    assert top_two[0] > 0.2, "a tie must leave real mass on the runner-up"
    assert max(top_two) < 0.9, "a tie must not report a confident winner"
    assert got["argmax_share"].sum() == pytest.approx(1.0)
    assert got["margin"] < 0.15


def test_strata_are_actually_used_not_merely_accepted():
    """Resampling WITHIN strata must differ from resampling freely.

    Built so the strata carry the signal: one stratum is dominated by cell type 0 and
    the other by cell type 1, with very different sizes. Free resampling lets the large
    stratum's winner take over far more often than stratified resampling, which pins the
    per-stratum counts. An implementation that accepts `strata` and ignores it returns
    the free answer for both.
    """
    n_small, n_large = 8, 92
    deltas = np.zeros((n_small + n_large, 3))
    rng = np.random.default_rng(3)
    deltas += rng.normal(scale=0.05, size=deltas.shape)
    deltas[:n_small, 0] += 4.0
    deltas[n_small:, 1] += 4.0
    strata = np.array([0] * n_small + [1] * n_large)

    free = per_ct_argmax_identifiability(deltas, n_boot=1500, seed=5)
    strat = per_ct_argmax_identifiability(deltas, n_boot=1500, seed=5, strata=strata)

    assert free["stratified"] is False
    assert strat["stratified"] is True
    # The two schemes must not coincide; if they do, strata were ignored.
    assert not np.allclose(free["ci_low"], strat["ci_low"])


def test_intervals_bracket_the_point_estimate_and_order_correctly():
    rng = np.random.default_rng(4)
    deltas = rng.normal(size=(90, 6))
    got = per_ct_argmax_identifiability(deltas, n_boot=1000, seed=13, ci=90.0)
    assert np.all(got["ci_low"] <= got["ci_high"])
    assert np.all(got["ci_low"] <= got["observed"] + 1e-9)
    assert np.all(got["observed"] <= got["ci_high"] + 1e-9)
    assert got["ci"] == 90.0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(deltas=np.zeros(5)), "2-D"),
        (dict(deltas=np.zeros((4, 3)), n_boot=0), "n_boot must be positive"),
        (dict(deltas=np.zeros((4, 3)), strata=np.zeros(3)), "strata must have shape"),
    ],
)
def test_input_validation(kwargs, match):
    deltas = kwargs.pop("deltas")
    with pytest.raises(ValueError, match=match):
        per_ct_argmax_identifiability(deltas, **kwargs)
