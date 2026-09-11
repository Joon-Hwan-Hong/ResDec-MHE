"""Guards for the three-arm scorer.

The claim this producer exists to support is a difference of differences, and the two ways to get it
wrong are silent: forming the contrast from separate bootstraps instead of one common resample, and
averaging correlations raw instead of through Fisher's z. Both produce a plausible number.
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops.score_serum_fused_arms import (
    BASE_CONTRASTS,
    RETRIEVAL_CONTRASTS,
    contrasts_for,
    aggregate,
    build_parser,
    contrast_block,
    difference_of_differences,
    fold_subset_scores,
    load_arm,
    paired_draws,
)

RETRIEVAL_SET = (
    "deployed", "full_context", "retrieval_am", "retrieval_random", "retrieval_tissue",
    "retrieval_scrambled_key",
)


def _preds(n=80, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    return y, {
        "deployed": y + rng.normal(scale=1.0, size=n),
        "fused": y + rng.normal(scale=0.8, size=n),
        "shuffled": y + rng.normal(scale=0.9, size=n),
    }


def test_the_difference_of_differences_reduces_to_fused_minus_shuffled():
    y, preds = _preds()
    draws = paired_draws(y, preds, n_boot=100, seed=1)
    out = difference_of_differences(y, draws)

    assert out["equals_fused_minus_shuffled"] is True
    assert out["n_boot_used"] > 0


def test_one_resample_serves_every_arm_so_an_identical_arm_contrasts_to_exactly_zero():
    """Separate per-arm resamples would leave a nonzero spread on a contrast of a vector with itself."""
    y, preds = _preds()
    preds["shuffled"] = preds["fused"].copy()
    draws = paired_draws(y, preds, n_boot=100, seed=1)
    block = contrast_block(y, preds, draws, BASE_CONTRASTS)

    assert block["fused_minus_shuffled"]["d_r2"] == 0.0
    assert block["fused_minus_shuffled"]["dz_spearman"] == 0.0
    assert block["fused_minus_shuffled"]["dz_spearman_ci95"] == [0.0, 0.0]
    assert block["fused_minus_shuffled"]["d_r2_ci95"] == [0.0, 0.0]


def test_a_genuinely_better_arm_shows_a_positive_contrast():
    rng = np.random.default_rng(3)
    y = rng.normal(size=200)
    preds = {
        "deployed": y + rng.normal(scale=2.0, size=200),
        "fused": y + rng.normal(scale=0.3, size=200),
        "shuffled": y + rng.normal(scale=2.0, size=200),
    }
    draws = paired_draws(y, preds, n_boot=300, seed=1)
    block = contrast_block(y, preds, draws, BASE_CONTRASTS)

    assert block["fused_minus_shuffled"]["d_r2"] > 0
    assert block["fused_minus_shuffled"]["d_r2_ci95"][0] > 0
    assert block["fused_minus_deployed"]["dz_spearman"] > 0


def test_correlations_are_combined_through_fisher_z_and_not_averaged_raw():
    """tanh(mean(atanh(rho))) exceeds the raw mean whenever the per-fold rho differ."""
    per_fold = [
        {arm: {"n": 100, "spearman": rho, "r2": 0.4} for arm in ("deployed", "fused", "shuffled")}
        for rho in (0.30, 0.90)
    ]
    draws = [paired_draws(*_preds(seed=s), n_boot=40, seed=s) for s in (1, 2)]
    agg = aggregate(draws, per_fold, ("deployed", "fused", "shuffled"), BASE_CONTRASTS,
                    np.random.default_rng(0))

    combined = agg["arms"]["fused"]["spearman_fisher_z_combined"]
    assert combined == round(float(np.tanh(np.mean(np.arctanh([0.30, 0.90])))), 4)
    assert combined > np.mean([0.30, 0.90])
    # The raw mean of correlations must not appear anywhere in the aggregate.
    assert "mean_spearman" not in agg["arms"]["fused"]


def test_the_aggregate_reports_directional_consistency_per_fold():
    per_fold = [
        {"deployed": {"n": 50, "spearman": 0.40, "r2": 0.20},
         "fused": {"n": 50, "spearman": 0.45, "r2": 0.25},
         "shuffled": {"n": 50, "spearman": 0.38, "r2": 0.18}},
        {"deployed": {"n": 50, "spearman": 0.50, "r2": 0.30},
         "fused": {"n": 50, "spearman": 0.44, "r2": 0.28},
         "shuffled": {"n": 50, "spearman": 0.52, "r2": 0.33}},
    ]
    draws = [paired_draws(*_preds(seed=s), n_boot=40, seed=s) for s in (1, 2)]
    agg = aggregate(draws, per_fold, ("deployed", "fused", "shuffled"), BASE_CONTRASTS,
                    np.random.default_rng(0))

    assert agg["contrasts"]["fused_minus_deployed"]["folds_positive_d_r2"] == "1/2"
    assert agg["contrasts"]["fused_minus_deployed"]["folds_positive_dz"] == "1/2"
    assert agg["n_folds"] == 2


def test_every_contrast_is_oriented_first_minus_second():
    assert BASE_CONTRASTS == (
        ("fused", "deployed"), ("shuffled", "deployed"), ("fused", "shuffled"),
    )


def test_the_coverage_scramble_contrasts_appear_only_when_that_arm_is_scored():
    three = contrasts_for(("deployed", "fused", "shuffled"))
    four = contrasts_for(("deployed", "fused", "shuffled", "scrambled"))

    assert three == BASE_CONTRASTS
    assert four[: len(BASE_CONTRASTS)] == BASE_CONTRASTS
    assert ("scrambled", "deployed") in four and ("scrambled", "deployed") not in three
    assert all(
        "scrambled" not in pair for pair in three
    ), "a report without the scrambled arm must not name a contrast it cannot compute"


def test_a_subset_too_small_to_score_reports_null_rather_than_nan():
    y = np.array([1.0, 2.0])
    preds = {a: np.array([1.0, 2.0]) for a in ("deployed", "fused", "shuffled")}

    scores = fold_subset_scores(y, preds)
    draws = paired_draws(y, preds, n_boot=10, seed=1)

    assert scores["fused"] == {"n": 2, "spearman": None, "r2": None}
    assert draws["fused_z"].size == 0
    assert difference_of_differences(y, draws)["dod_r2_ci95"] is None


def _write_arm(path, ids, y_true, pred, fold=0):
    path.mkdir(parents=True, exist_ok=True)
    np.savez(
        path / f"tabpfn_outer_fold{fold}.npz",
        val_subject_ids=np.array(ids, dtype=object),
        y_true=np.asarray(y_true, dtype=np.float32),
        y_tabpfn=np.asarray(pred, dtype=np.float32),
        sigma_tabpfn=np.ones(len(ids), dtype=np.float32),
        train_n=10,
    )


def test_an_arm_is_gathered_by_donor_id_not_by_position(tmp_path):
    _write_arm(tmp_path, ["C", "A", "B"], [3.0, 1.0, 2.0], [30.0, 10.0, 20.0])
    pred, y = load_arm(tmp_path, 0, ["A", "B", "C"])

    np.testing.assert_allclose(y, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(pred, [10.0, 20.0, 30.0])


def test_an_arm_missing_a_scored_donor_raises(tmp_path):
    _write_arm(tmp_path, ["A", "B"], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(KeyError, match="absent from"):
        load_arm(tmp_path, 0, ["A", "B", "C"])


def _retrieval_preds(n=90, seed=5):
    """One target and one prediction per retrieval arm, all over the same donors."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    return y, {
        "deployed": y + rng.normal(scale=1.0, size=n),
        "full_context": y + rng.normal(scale=1.0, size=n),
        "retrieval_am": y + rng.normal(scale=0.9, size=n),
        "retrieval_random": y + rng.normal(scale=1.1, size=n),
        "retrieval_tissue": y + rng.normal(scale=0.95, size=n),
        "retrieval_scrambled_key": y + rng.normal(scale=1.05, size=n),
    }


def test_the_retrieval_arms_are_read_against_the_full_context_arm():
    """The one thing they change is the context set, so that is the arm they differ from by one step."""
    contrasts = contrasts_for(RETRIEVAL_SET)

    assert ("retrieval_am", "full_context") in contrasts
    assert ("retrieval_am", "retrieval_random") in contrasts, (
        "without the random control a gain is 'a smaller context fits better'"
    )
    assert ("retrieval_am", "retrieval_tissue") in contrasts
    assert ("retrieval_am", "retrieval_scrambled_key") in contrasts
    assert all(a != b for a, b in contrasts)


def test_a_retrieval_contrast_never_appears_without_both_of_its_arms():
    partial = contrasts_for(("deployed", "full_context", "retrieval_am"))

    assert ("retrieval_am", "full_context") in partial
    assert all(
        "random" not in a and "random" not in b for a, b in partial
    ), "a report must not name a contrast against an arm that was never built"


def test_adding_the_retrieval_arms_leaves_the_serum_contrasts_exactly_as_they_were():
    """Every existing arm unchanged: the same three contrasts, in the same order, first."""
    three = contrasts_for(("deployed", "fused", "shuffled"))
    both = contrasts_for(("deployed", "fused", "shuffled", "full_context", "retrieval_am"))

    assert three == BASE_CONTRASTS
    assert both[: len(BASE_CONTRASTS)] == BASE_CONTRASTS


def test_the_serum_content_difference_of_differences_is_absent_from_a_retrieval_run():
    """It is built from the design-block arms, and a context arm does not have that quantity."""
    y, preds = _retrieval_preds()
    draws = paired_draws(y, preds, n_boot=50, seed=1)

    assert difference_of_differences(y, draws) is None


def test_the_retrieval_arms_ride_one_common_resample():
    """An arm contrasted with a copy of itself has exactly zero spread only under one resample."""
    y, preds = _retrieval_preds()
    preds["retrieval_random"] = preds["retrieval_am"].copy()
    draws = paired_draws(y, preds, n_boot=100, seed=1)
    block = contrast_block(y, preds, draws, contrasts_for(RETRIEVAL_SET))

    assert block["retrieval_am_minus_retrieval_random"]["d_r2_ci95"] == [0.0, 0.0]
    assert block["retrieval_am_minus_retrieval_random"]["dz_spearman_ci95"] == [0.0, 0.0]


def test_the_aggregate_runs_on_an_arm_set_without_the_serum_arms():
    per_fold = [
        {arm: {"n": 90, "spearman": 0.40 + 0.01 * i, "r2": 0.20 + 0.01 * i}
         for i, arm in enumerate(RETRIEVAL_SET)}
        for _ in range(2)
    ]
    draws = [paired_draws(*_retrieval_preds(seed=s), n_boot=40, seed=s) for s in (1, 2)]
    agg = aggregate(draws, per_fold, RETRIEVAL_SET, contrasts_for(RETRIEVAL_SET),
                    np.random.default_rng(0))

    assert agg["n_folds"] == 2
    assert "difference_of_differences" not in agg
    assert set(agg["arms"]) == set(RETRIEVAL_SET)
    assert agg["contrasts"]["retrieval_am_minus_full_context"]["folds_positive_d_r2"] == "2/2"


def test_every_retrieval_contrast_is_oriented_first_minus_second():
    assert RETRIEVAL_CONTRASTS[0] == ("full_context", "full_context_cpu"), "the device price first"
    assert RETRIEVAL_CONTRASTS[1] == ("retrieval_am", "full_context")
    assert all(a.startswith("retrieval") for a, _ in RETRIEVAL_CONTRASTS[1:])


def test_the_scorer_defaults_still_name_the_three_serum_arms():
    """A bare run must score what it scored before this file learned about retrieval."""
    args = build_parser().parse_args([])

    assert args.fused_dir and args.shuffled_dir and args.deployed_dir
    assert args.scrambled_dir is None
    assert args.full_context_dir is None
    assert args.retrieval_am_dir is None


def test_a_scramble_contrast_never_appears_without_the_arm_it_is_read_against():
    """The coverage-scrambled arm alone must not name a contrast against a fused arm nobody built."""
    partial = contrasts_for(("deployed", "scrambled"))

    assert partial == (("scrambled", "deployed"),)
    assert all("fused" not in pair and "shuffled" not in pair for pair in partial)


def test_the_device_price_is_a_contrast_and_it_comes_first():
    """It bounds how much of every other contrast could be the machine, so it is read first."""
    contrasts = contrasts_for(RETRIEVAL_SET + ("full_context_cpu",))

    assert contrasts[0] == ("full_context", "full_context_cpu")
    assert all(
        "full_context_cpu" not in pair for pair in contrasts[1:]
    ), "the CPU arm must appear in one contrast only, or a device difference rides into a result"


def test_without_the_cpu_arm_no_contrast_crosses_devices():
    contrasts = contrasts_for(RETRIEVAL_SET)

    assert all("full_context_cpu" not in pair for pair in contrasts)
