"""The hoisted ridge path must be the same estimator, and must never be the slower one.

WHY THIS FILE EXISTS. Fifty-three modules carried `fitpred` verbatim. The alpha-independent work,
the standardisation, the inner split, the per-fold centering and the Gram, was being redone for each
of the 29 alphas. Hoisting it is a REASSOCIATION, so the bar is the estimator: the same alpha and
the same predictions as the loop every caller used to carry.

AND THE HOIST IS NOT FREE IN BOTH DIRECTIONS. The dual it forms is faster only once a block has at
least as many features as donors. On a block with more donors than features it is 0.35x to 0.69x,
so the dispatch is load-bearing and a guard that only checks agreement would let a 3x regression in.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from scripts.connection.modalities.serum_heldout_corrected import (
    ALPHAS,
    fitpred,
    fitpred_reference,
)

WIDE = [(120, 400), (100, 1778), (80, 2000)]
TALL = [(300, 40), (250, 60)]


def _block(n, p, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p) / np.sqrt(p)
    return X, X @ beta + 0.5 * rng.standard_normal(n), rng.standard_normal((25, p))


@pytest.mark.parametrize("n,p", WIDE + TALL)
def test_the_shared_fitpred_is_the_same_estimator_as_the_loop(n, p):
    X, y, Xte = _block(n, p)
    got, a_got = fitpred(X, y, Xte)
    want, a_want = fitpred_reference(X, y, Xte)
    assert a_got == a_want, "the hoist selected a different alpha, so it is a different estimator"
    assert np.array_equal(got, want), (
        f"n={n} p={p}: predictions differ by up to {np.abs(got - want).max():.3e}; a reassociation "
        "of this loop reproduced them exactly at nine shapes when it was measured")


def test_the_alpha_grid_is_the_one_every_caller_carried():
    assert len(ALPHAS) == 29
    assert np.allclose(ALPHAS, np.logspace(-1, 6, 29))


@pytest.mark.parametrize("n,p", [(100, 4000)])
def test_the_hoist_is_taken_and_is_faster_when_features_outnumber_donors(n, p):
    X, y, Xte = _block(n, p)
    fitpred(X, y, Xte); fitpred_reference(X, y, Xte)
    t0 = time.perf_counter(); fitpred_reference(X, y, Xte); slow = time.perf_counter() - t0
    t0 = time.perf_counter(); fitpred(X, y, Xte); fast = time.perf_counter() - t0
    assert slow / fast > 2.0, (
        f"the hoist bought only {slow / fast:.2f}x on a {n}x{p} block, where it measured 4.9x to "
        "14.3x; either the dispatch stopped taking it or the loop changed")


@pytest.mark.parametrize("n,p", [(400, 40)])
def test_the_reference_is_taken_when_donors_outnumber_features(n, p):
    """The dispatch, checked by timing, because both paths return the same numbers by construction."""
    X, y, Xte = _block(n, p)
    fitpred(X, y, Xte); fitpred_reference(X, y, Xte)
    t0 = time.perf_counter(); fitpred_reference(X, y, Xte); ref = time.perf_counter() - t0
    t0 = time.perf_counter(); fitpred(X, y, Xte); got = time.perf_counter() - t0
    assert got < 1.6 * ref, (
        f"fitpred took {got / ref:.2f}x the reference on a tall block, so it is routing to the dual "
        "where the dual measured 0.35x to 0.69x")
