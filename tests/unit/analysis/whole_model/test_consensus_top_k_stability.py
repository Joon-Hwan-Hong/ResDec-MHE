"""Guards for ``consensus_top_k_stability``.

Each test names the specific wrong implementation it fails on, because a test that only
checks a plausible output cannot tell a correct estimator from a lazy one. The laziest
wrong versions here are: rank by a plain sort and read position zero (breaks ties
silently), resample each method on its own index (inflates stability), drop the fixed
votes (changes the tally's denominator), and fill non-finite scores with zero (lets an
unscored cell type win a seat).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.occlusion import consensus_top_k_stability


def _scores(n_subjects: int, means: list[float], *, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.asarray(means, dtype=np.float64)
    return base[None, :] + rng.normal(0.0, noise, size=(n_subjects, base.size))


class TestTiesAreCountedNotBroken:
    """FAILS ON: ranking by argsort and reporting position zero as the leader."""

    def test_an_exact_tie_reports_two_leaders_and_no_strict_lead(self) -> None:
        # Two methods, four cell types. Methods 0 and 1 each vote for a disjoint pair
        # at k=2, so cell types 0..3 all finish on exactly one vote: a four-way tie.
        a = _scores(200, [10.0, 9.0, 1.0, 0.5], noise=1e-9, seed=0)
        b = _scores(200, [0.5, 1.0, 9.0, 10.0], noise=1e-9, seed=1)

        res = consensus_top_k_stability(
            {"a": a, "b": b}, k=2, n_boot=200, seed=7, report_set_sizes=(1, 3)
        )

        assert res["observed_is_tied"] is True
        assert set(res["observed_leaders"].tolist()) == {0, 1, 2, 3}
        # The defect this catches: a tie-breaking implementation would hand one of the
        # four a strict lead of 1.0. Sharing the maximum is not leading.
        assert res["p_strict_lead"].max() == 0.0
        assert res["p_any_tie_at_top"] == 1.0
        # Every tied cell type is at least level in every replicate.
        assert np.allclose(res["p_at_least_tied"][[0, 1, 2, 3]], 1.0)

    def test_a_clear_winner_reports_a_strict_lead_and_no_tie(self) -> None:
        # The correction must be INERT where there is no tie, otherwise it would just be
        # trading one wrong answer for another.
        a = _scores(200, [10.0, 1.0, 0.9, 0.8], noise=1e-9, seed=2)
        b = _scores(200, [10.0, 1.0, 0.9, 0.8], noise=1e-9, seed=3)

        res = consensus_top_k_stability(
            {"a": a, "b": b}, k=1, n_boot=200, seed=7, report_set_sizes=(1, 3)
        )

        assert res["observed_is_tied"] is False
        assert res["observed_leaders"].tolist() == [0]
        assert res["p_strict_lead"][0] == 1.0
        assert res["p_any_tie_at_top"] == 0.0


class TestSubjectsAreResampledJointly:
    """FAILS ON: drawing an independent bootstrap index per method."""

    def test_duplicate_methods_do_not_stabilise_the_consensus(self) -> None:
        # Three IDENTICAL copies of one noisy method. Under a SHARED index every copy
        # votes identically in every replicate, so the consensus is exactly as stable as
        # the single method. Under independent indices the copies disagree and their
        # errors average out, which would report a materially STEADIER consensus from
        # data carrying no extra information.
        arr = _scores(60, [1.0, 0.97, 0.6, 0.5, 0.4, 0.3], noise=0.9, seed=11)

        one = consensus_top_k_stability({"a": arr}, k=1, n_boot=600, seed=5)
        three = consensus_top_k_stability(
            {"a": arr, "b": arr.copy(), "c": arr.copy()}, k=1, n_boot=600, seed=5
        )

        assert three["p_strict_lead"][0] == pytest.approx(one["p_strict_lead"][0])
        # And the tally is three votes rather than one, so this is not passing merely
        # because the copies were collapsed somewhere.
        assert three["observed_counts"].max() == 3 * one["observed_counts"].max()

    def test_a_genuinely_noisy_second_method_does_move_the_result(self) -> None:
        # Control for the test above: if ANY two distinct methods also came back equal,
        # the assertion there would pass for the wrong reason.
        a = _scores(60, [1.0, 0.97, 0.6, 0.5, 0.4, 0.3], noise=0.9, seed=11)
        b = _scores(60, [0.3, 0.4, 0.5, 0.6, 0.97, 1.0], noise=0.9, seed=12)

        one = consensus_top_k_stability({"a": a}, k=1, n_boot=600, seed=5)
        two = consensus_top_k_stability({"a": a, "b": b}, k=1, n_boot=600, seed=5)

        assert two["p_strict_lead"][0] != pytest.approx(one["p_strict_lead"][0])


class TestFixedVotesEnterTheTally:
    """FAILS ON: ignoring fixed_votes, or letting them contribute variance."""

    def test_fixed_votes_can_decide_the_leader(self) -> None:
        arr = _scores(200, [10.0, 9.0, 1.0, 0.5], noise=1e-9, seed=4)

        without = consensus_top_k_stability(
            {"a": arr}, k=1, n_boot=200, seed=7, report_set_sizes=(1, 3)
        )
        with_fixed = consensus_top_k_stability(
            {"a": arr}, k=1, fixed_votes={3: 2}, n_boot=200, seed=7,
            report_set_sizes=(1, 3),
        )

        assert without["observed_leaders"].tolist() == [0]
        # Two fixed votes outrank the single resampled vote.
        assert with_fixed["observed_leaders"].tolist() == [3]
        assert with_fixed["n_fixed_votes"] == 2
        # Fixed votes are constant, so they add no variance: cell type 3 leads outright
        # in every replicate.
        assert with_fixed["p_strict_lead"][3] == 1.0

    def test_fixed_votes_outside_the_roster_are_rejected(self) -> None:
        arr = _scores(20, [1.0, 0.5, 0.4], noise=1e-9, seed=6)
        with pytest.raises(ValueError, match="outside 0..2"):
            consensus_top_k_stability(
                {"a": arr}, k=1, fixed_votes={7: 1}, n_boot=10, report_set_sizes=(1, 2)
            )


class TestUnscoredCellTypesCannotWinASeat:
    """FAILS ON: filling non-finite scores with zero instead of -inf."""

    def test_a_nan_column_never_enters_the_top_k(self) -> None:
        # Cell type 1 is unscored by this method. Filling with 0.0 would place it ABOVE
        # the genuinely-scored negative cell types and hand it a vote it never earned.
        arr = _scores(100, [-5.0, 0.0, -1.0, -2.0], noise=1e-9, seed=8)
        arr[:, 1] = np.nan

        res = consensus_top_k_stability(
            {"a": arr}, k=2, n_boot=100, seed=7, report_set_sizes=(1, 3)
        )

        assert res["observed_counts"][1] == 0
        # The two least-negative SCORED cell types take the seats.
        assert set(np.flatnonzero(res["observed_counts"]).tolist()) == {2, 3}


class TestInputValidation:
    def test_mismatched_axes_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="share the subject and cell-type axes"):
            consensus_top_k_stability(
                {"a": np.zeros((10, 4)), "b": np.zeros((10, 5))}, k=2, n_boot=10
            )

    def test_empty_method_set_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one method"):
            consensus_top_k_stability({}, k=2, n_boot=10)

    def test_k_larger_than_the_roster_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="k must be in 1..3"):
            consensus_top_k_stability({"a": np.zeros((10, 3))}, k=4, n_boot=10)

    def test_non_2d_input_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="expected a 2-D"):
            consensus_top_k_stability({"a": np.zeros((10, 3, 2))}, k=2, n_boot=10)


class TestDeterminism:
    def test_the_same_seed_reproduces_the_reported_shares(self) -> None:
        arr = _scores(80, [1.0, 0.9, 0.8, 0.4], noise=0.5, seed=9)
        first = consensus_top_k_stability(
            {"a": arr}, k=2, n_boot=300, seed=123, report_set_sizes=(1, 3)
        )
        again = consensus_top_k_stability(
            {"a": arr}, k=2, n_boot=300, seed=123, report_set_sizes=(1, 3)
        )
        assert np.array_equal(first["p_strict_lead"], again["p_strict_lead"])
        assert first["set_exact"] == again["set_exact"]


class TestLeadingSetsAreTieFree:
    """FAILS ON: reading the top-s set off a sort, which resolves boundary ties silently."""

    def test_a_boundary_tie_makes_the_observed_set_ambiguous_and_unreproducible(
        self,
    ) -> None:
        # Four cell types, two methods voting k=1 for cell types 0 and 1. Cell types 2
        # and 3 both finish on zero votes, so "the top 3" is decided by an arbitrary
        # choice between two cell types that are exactly level.
        a = _scores(200, [10.0, 1.0, 0.5, 0.5], noise=1e-9, seed=20)
        b = _scores(200, [1.0, 10.0, 0.5, 0.5], noise=1e-9, seed=21)

        res = consensus_top_k_stability(
            {"a": a, "b": b}, k=1, n_boot=200, seed=7, report_set_sizes=(2, 3)
        )

        # Size 2 separates cleanly: both members hold a vote, both non-members hold none.
        assert res["observed_set_ambiguous"][2] is False
        assert res["set_exact"][2] == 1.0
        # Size 3 does not, and must never be reported as reproduced.
        assert res["observed_set_ambiguous"][3] is True
        assert res["set_exact"][3] == 0.0

    def test_the_statistic_is_invariant_to_cell_type_ordering(self) -> None:
        # The defect this pins: a sort-based reading depends on index order, so
        # permuting the columns would change the answer. A separation-based one cannot.
        a = _scores(120, [1.0, 0.9, 0.8, 0.4, 0.3, 0.2], noise=0.4, seed=22)
        b = _scores(120, [0.9, 1.0, 0.7, 0.5, 0.3, 0.2], noise=0.4, seed=23)
        perm = np.array([3, 0, 5, 1, 4, 2])

        base = consensus_top_k_stability(
            {"a": a, "b": b}, k=2, n_boot=400, seed=3, report_set_sizes=(1, 2, 3)
        )
        permuted = consensus_top_k_stability(
            {"a": a[:, perm], "b": b[:, perm]},
            k=2, n_boot=400, seed=3, report_set_sizes=(1, 2, 3),
        )

        assert base["set_exact"] == permuted["set_exact"]
        assert base["observed_set_ambiguous"] == permuted["observed_set_ambiguous"]
        assert base["p_any_tie_at_top"] == permuted["p_any_tie_at_top"]


    def test_a_set_size_with_no_complement_is_rejected(self) -> None:
        # FAILS ON: silently reporting a full-roster "top set", which separates against
        # nothing and is not a ranking claim.
        with pytest.raises(ValueError, match="non-empty complement"):
            consensus_top_k_stability(
                {"a": np.zeros((10, 4))}, k=2, n_boot=10, report_set_sizes=(4,)
            )
