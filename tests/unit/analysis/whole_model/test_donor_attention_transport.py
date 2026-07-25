"""Tests for the cross-run donor-attention comparator (Task B1b).

GPU-free and network-free: the comparator only reads donor-attention outputs that a
previous run already wrote, so every fixture is a miniature of the Task-B1
``donor_attention.{json,npz}`` schema on ``tmp_path``.

They pin:
  * the identical-donor-set contract (``align_scores(fill=None)`` raises on a mismatch),
  * per-donor influence concordance against a HAND-COMPUTED Spearman,
  * ``input_driven`` = observed minus the FLOOR-vs-FLOOR concordance, on a fixture where
    those two differ (an implementation that wired the floor to the observed vector fails),
  * the permutation null's draw count and add-one lower bound,
  * Mann-Whitney U, KS and rank-biserial against hand-computed values, including the
    rank-biserial sign convention in BOTH directions,
  * the region-to-region matrix's symmetry and exact unit diagonal,
  * the alpha-redundancy assertion FIRING on a doctored fixture (without this the check
    could silently be a no-op),
  * the outcome-permutation null on the PRIMARY ``Spearman(C_q, y_q)`` readout, including
    the UPPER-tail direction (a perfectly opposed pair reads p = 1, not p = 1/1001),
  * the bootstrap intervals, and the ONE place the file says which statistics carry none,
  * the fold-matched peakedness arm and its checkpoint-fingerprint refusal,
  * BH adjusting over the DISTINCT cells and fanning each p_bh back to its duplicates,
  * an END-TO-END pass through the DRIVER's own loader over an on-disk fixture in the
    deployed directory layout, which is the only test shape that can catch an arm whose
    inputs are not loadable at all. The fixture spells that layout out LITERALLY rather
    than reusing the driver's path helper, so a wrong path convention cannot cancel
    itself out between the fixture and the loader.
"""
from __future__ import annotations

import json
import pickle
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.whole_model import run_donor_attention_transport as driver
from src.analysis.whole_model.donor_attention_transport import (
    CONSUMED_ARRAY_NAMES,
    PEAKEDNESS_LAYERS,
    PEAKEDNESS_QUANTITIES,
    align_influence,
    arrays_identical,
    assert_alpha_redundancy,
    assert_fold_fingerprints,
    cell_group_key,
    consumed_array_keys,
    covariates_from_payload,
    difference,
    distribution_summary,
    expected_fold_fingerprint,
    first_difference,
    influence_concordance,
    influence_map,
    influence_maps_identical,
    influence_region_matrix,
    influence_region_matrix_null,
    last_layer_fingerprint,
    paired_difference_ci,
    peakedness_comparison,
    pooled_summary,
    rank_biserial,
    region_matrix_input_driven,
    region_matrix_input_driven_ci,
    region_matrix_pair_support,
    retrieval_array_names,
    retrieval_null,
)
from src.analysis.whole_model.transport_concordance import concordance

_DONORS = ["R0001", "R0002", "R0003", "R0004", "R0005"]


# --------------------------------------------------------------------------- #
# hand-built score maps
# --------------------------------------------------------------------------- #
def _map(values, donors=None):
    return dict(zip(donors or _DONORS, [float(v) for v in values]))


def _wide_map(values):
    """A map over as many donors as ``values``, for the resampling-based statistics."""
    return {f"R{i:04d}": float(v) for i, v in enumerate(values)}


# --------------------------------------------------------------------------- #
# (a) per-donor influence concordance
# --------------------------------------------------------------------------- #
def test_align_influence_raises_when_one_side_misses_a_donor():
    """The shared donor space is EXACT; a key-set difference is a wiring error."""
    region = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    region.pop("R0005")
    with pytest.raises(ValueError, match="identical unit sets"):
        align_influence(_map([1.0, 2.0, 3.0, 4.0, 5.0]), region)


def test_align_influence_is_by_name_not_by_insertion_order():
    ros = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    shuffled = {k: ros[k] for k in reversed(_DONORS)}
    names, vec_a, vec_b = align_influence(ros, shuffled)
    assert names == sorted(_DONORS)
    assert np.array_equal(vec_a, vec_b)


def test_influence_concordance_matches_a_hand_computed_spearman():
    # Ranks 1..5 vs 2,1,4,3,5 -> sum d^2 = 4 -> rho = 1 - 6*4/(5*24) = 0.8.
    ros = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    reg = _map([2.0, 1.0, 4.0, 3.0, 5.0])
    res = influence_concordance(
        rosmap_observed=ros,
        region_observed=reg,
        rosmap_floor=ros,
        region_floor=reg,
        n_perm=1000,
        seed=42,
    )
    assert res["spearman"] == pytest.approx(0.8)
    assert res["n_units"] == 5
    assert res["n_used"] == 5


def test_input_driven_subtracts_the_floor_vs_floor_concordance():
    """The floor term is floor-vs-floor, never the observed vector reused."""
    ros = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    reg = _map([2.0, 1.0, 4.0, 3.0, 5.0])
    # Floors are an EXACT reversal of each other -> floor concordance = -1.0, which
    # differs from the observed 0.8, so a floor wired to the observed vector fails here.
    ros_floor = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    reg_floor = _map([5.0, 4.0, 3.0, 2.0, 1.0])
    res = influence_concordance(
        rosmap_observed=ros,
        region_observed=reg,
        rosmap_floor=ros_floor,
        region_floor=reg_floor,
        n_perm=1000,
        seed=42,
    )
    assert res["floor_spearman"] == pytest.approx(-1.0)
    assert res["input_driven"] == pytest.approx(0.8 - (-1.0))
    assert res["floor_n_units"] == 5
    assert res["floor_n_used"] == 5
    assert res["support_matches_floor"] is True


def test_permutation_null_has_exactly_n_perm_draws_and_an_add_one_lower_bound():
    ros = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    res = influence_concordance(
        rosmap_observed=ros,
        region_observed=ros,
        rosmap_floor=ros,
        region_floor=ros,
        n_perm=1000,
        seed=7,
    )
    assert res["n_perm"] == 1000
    assert res["null"].shape == (1000,)
    assert res["p"] >= 1.0 / 1001.0


def test_fewer_than_the_pinned_permutation_draws_raises():
    ros = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="n_perm >= 1000"):
        influence_concordance(
            rosmap_observed=ros,
            region_observed=ros,
            rosmap_floor=ros,
            region_floor=ros,
            n_perm=100,
            seed=7,
        )


def test_influence_map_reads_the_view_and_the_floor_separately():
    payload = {
        "views": {
            "last_layer": {
                "donor_influence": {
                    d: {"influence": float(i), "n_folds_present": 4}
                    for i, d in enumerate(_DONORS)
                },
                "donor_influence_floor": {
                    d: {"influence": float(-i), "n_folds_present": 4}
                    for i, d in enumerate(_DONORS)
                },
            }
        }
    }
    assert influence_map(payload, "last_layer") == _map([0.0, 1.0, 2.0, 3.0, 4.0])
    assert influence_map(payload, "last_layer", floor=True) == _map(
        [0.0, -1.0, -2.0, -3.0, -4.0]
    )


def test_region_matrix_is_symmetric_with_an_exact_unit_diagonal():
    maps = {
        "DFC": _map([1.0, 2.0, 3.0, 4.0, 5.0]),
        "MTG": _map([2.0, 1.0, 4.0, 3.0, 5.0]),
        "MEC": _map([5.0, 4.0, 3.0, 2.0, 1.0]),
    }
    out = influence_region_matrix(maps)
    mat = np.array(out["matrix"], dtype=float)
    assert out["regions"] == ["DFC", "MTG", "MEC"]
    assert np.array_equal(np.diag(mat), np.ones(3))
    assert np.array_equal(mat, mat.T)


def test_region_matrix_raises_on_a_donor_set_mismatch():
    short = _map([1.0, 2.0, 3.0, 4.0, 5.0])
    short.pop("R0001")
    with pytest.raises(ValueError, match="identical unit sets"):
        influence_region_matrix({"DFC": _map([1.0, 2.0, 3.0, 4.0, 5.0]), "MTG": short})


def test_influence_concordance_brackets_the_observed_and_the_floor_with_intervals():
    rng = np.random.default_rng(0)
    ros = _wide_map(rng.random(30))
    reg = _wide_map(np.array(list(ros.values())) + rng.normal(0.0, 0.05, 30))
    res = influence_concordance(
        rosmap_observed=ros,
        region_observed=reg,
        rosmap_floor=_wide_map(rng.random(30)),
        region_floor=_wide_map(rng.random(30)),
        n_perm=1000,
        seed=42,
        n_boot=200,
    )
    lo, hi = res["spearman_ci"]
    assert lo <= res["spearman"] <= hi
    floor_lo, floor_hi = res["floor_spearman_ci"]
    assert floor_lo <= res["floor_spearman"] <= floor_hi


# --------------------------------------------------------------------------- #
# region-to-region null, floor and input-driven
# --------------------------------------------------------------------------- #
def _region_maps():
    return {
        "DFC": _map([1.0, 2.0, 3.0, 4.0, 5.0]),
        "MTG": _map([2.0, 1.0, 4.0, 3.0, 5.0]),
        "MEC": _map([5.0, 4.0, 3.0, 2.0, 1.0]),
    }


def test_region_matrix_null_reports_one_record_per_unordered_pair():
    block, draws = influence_region_matrix_null(
        _region_maps(), n_perm=1000, seed=0, n_boot=100
    )
    assert block["regions"] == ["DFC", "MTG", "MEC"]
    assert set(block["pairs"]) == {"DFC__MTG", "DFC__MEC", "MTG__MEC"}
    assert set(draws) == set(block["pairs"])
    for key, record in block["pairs"].items():
        assert draws[key].shape == (1000,)
        assert record["n_perm"] == 1000
        assert record["p"] >= 1.0 / 1001.0
        assert len(record["spearman_ci"]) == 2
    # The observed statistic in the pair record IS the matrix cell it explains.
    matrix = influence_region_matrix(_region_maps())["matrix"]
    assert block["pairs"]["DFC__MTG"]["spearman"] == pytest.approx(matrix[0][1])


def _flat_floor_maps(last=5.0):
    return {r: _map([1.0, 2.0, 3.0, 4.0, last]) for r in ("DFC", "MTG", "MEC")}


def _input_driven(observed_maps, floor_maps):
    return region_matrix_input_driven(
        influence_region_matrix(observed_maps),
        influence_region_matrix(floor_maps),
        observed_support=region_matrix_pair_support(observed_maps),
        floor_support=region_matrix_pair_support(floor_maps),
        intervals=region_matrix_input_driven_ci(
            observed_maps, floor_maps, n_boot=50, seed=0
        ),
    )


def test_region_matrix_input_driven_carries_a_paired_interval_per_pair():
    out = _input_driven(_region_maps(), _flat_floor_maps())
    assert len(out["pairs"]["DFC__MTG"]["input_driven_ci"]) == 2


def test_region_matrix_input_driven_subtracts_the_floor_matrix_elementwise():
    observed = influence_region_matrix(_region_maps())
    floor = influence_region_matrix(_flat_floor_maps())
    out = _input_driven(_region_maps(), _flat_floor_maps())
    assert out["regions"] == observed["regions"]
    assert np.allclose(np.diag(np.array(out["matrix"], dtype=float)), 0.0)
    assert out["matrix"][0][1] == pytest.approx(
        observed["matrix"][0][1] - floor["matrix"][0][1]
    )


def test_region_matrix_input_driven_reports_its_like_for_like_support():
    out = _input_driven(_region_maps(), _flat_floor_maps())
    assert out["support_matches_floor"] is True
    pair = out["pairs"]["DFC__MTG"]
    assert (pair["n_units"], pair["n_used"]) == (5, 5)
    assert (pair["floor_n_units"], pair["floor_n_used"]) == (5, 5)
    assert pair["support_matches_floor"] is True


def test_region_matrix_input_driven_flags_a_floor_computed_on_fewer_donors():
    """The difference is only like-for-like when both terms used the same donors."""
    out = _input_driven(_region_maps(), _flat_floor_maps(last=float("nan")))
    assert out["support_matches_floor"] is False
    pair = out["pairs"]["DFC__MTG"]
    assert pair["n_used"] == 5
    assert pair["floor_n_used"] == 4
    assert pair["support_matches_floor"] is False


def test_region_matrix_pair_support_reports_one_entry_per_unordered_pair():
    support = region_matrix_pair_support(_region_maps())
    assert set(support) == {"DFC__MTG", "DFC__MEC", "MTG__MEC"}
    assert support["DFC__MTG"] == {"n_units": 5, "n_used": 5}


def test_region_matrix_input_driven_raises_when_the_two_matrices_disagree_on_order():
    reordered = {r: _map([1.0, 2.0, 3.0, 4.0, 5.0]) for r in ("MTG", "DFC", "MEC")}
    with pytest.raises(ValueError, match="region order"):
        _input_driven(_region_maps(), reordered)


# --------------------------------------------------------------------------- #
# permutation null on the PRIMARY Spearman(C_q, y_q) readout
# --------------------------------------------------------------------------- #
def test_retrieval_null_reports_the_readout_and_the_pinned_draw_count():
    # Ranks 1..5 vs 2,1,4,3,5 -> rho = 0.8 (the same hand-computed pair as above).
    res = retrieval_null(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([2.0, 1.0, 4.0, 3.0, 5.0]),
        n_perm=1000,
        seed=42,
        n_boot=200,
    )
    assert res["spearman_c_q_vs_y"] == pytest.approx(0.8)
    assert res["n_units"] == 5
    assert res["n_used"] == 5
    assert res["n_perm"] == 1000
    assert res["null"].shape == (1000,)
    assert res["p"] >= 1.0 / 1001.0


def test_retrieval_null_is_upper_tail_so_an_opposed_readout_does_not_reach_the_tail():
    c_q = np.arange(10.0)
    concordant = retrieval_null(c_q, c_q.copy(), n_perm=1000, seed=1, n_boot=100)
    opposed = retrieval_null(c_q, c_q[::-1].copy(), n_perm=1000, seed=1, n_boot=100)
    assert concordant["p"] == pytest.approx(1.0 / 1001.0)
    assert opposed["p"] == pytest.approx(1.0)


def test_retrieval_null_rejects_fewer_than_the_pinned_draws():
    with pytest.raises(ValueError, match="n_perm >= 1000"):
        retrieval_null(np.arange(5.0), np.arange(5.0), n_perm=100)


def test_retrieval_null_brackets_the_readout_with_a_bootstrap_interval():
    rng = np.random.default_rng(0)
    c_q = rng.random(40)
    res = retrieval_null(
        c_q, c_q + rng.normal(0.0, 0.1, 40), n_perm=1000, seed=3, n_boot=500
    )
    lo, hi = res["spearman_ci"]
    assert lo <= res["spearman_c_q_vs_y"] <= hi


def test_retrieval_array_names_span_the_covariates_and_both_layers():
    assert retrieval_array_names(["cogn_global"]) == ("c_q_cogn_global", "c_q_cogn_global_floor")


# --------------------------------------------------------------------------- #
# pooled across regions, and the negative-control contrast
# --------------------------------------------------------------------------- #
def test_pooled_summary_reports_the_spread_and_keeps_every_per_unit_value():
    pooled = pooled_summary({"DFC": 0.1, "MTG": 0.3, "MEC": 0.5}, unit="SEA-AD region")
    assert pooled["unit"] == "SEA-AD region"
    assert pooled["n"] == 3
    assert pooled["n_used"] == 3
    assert pooled["median"] == pytest.approx(0.3)
    assert pooled["min"] == pytest.approx(0.1)
    assert pooled["max"] == pytest.approx(0.5)
    assert pooled["per_unit"] == {"DFC": 0.1, "MTG": 0.3, "MEC": 0.5}


def test_pooled_summary_keeps_an_undefined_value_visible_rather_than_dropping_it():
    pooled = pooled_summary({"DFC": 0.2, "MTG": None}, unit="SEA-AD region")
    assert pooled["n"] == 2
    assert pooled["n_used"] == 1
    assert pooled["median"] == pytest.approx(0.2)
    assert pooled["per_unit"] == {"DFC": 0.2, "MTG": None}


def test_pooled_summary_of_nothing_reports_an_empty_support():
    pooled = pooled_summary({}, unit="SEA-AD region")
    assert pooled["n"] == 0
    assert pooled["n_used"] == 0
    assert pooled["median"] is None
    assert pooled["per_unit"] == {}


def test_arrays_identical_reads_matching_nan_as_a_match():
    a = np.array([1.0, np.nan, 3.0])
    assert arrays_identical(a, a.copy()) is True
    assert arrays_identical(a, np.array([1.0, np.nan, 4.0])) is False
    assert arrays_identical(a, np.array([1.0, 2.0, 3.0])) is False
    assert arrays_identical(a, np.array([1.0, np.nan])) is False


def test_arrays_identical_handles_a_non_float_array():
    """equal_nan is undefined for object dtype; the id rosters must not hit it."""
    ids = np.array(["R0001", "R0002"], dtype=object)
    assert arrays_identical(ids, ids.copy()) is True
    assert arrays_identical(ids, np.array(["R0001", "R0003"], dtype=object)) is False


def test_influence_maps_identical_reads_matching_nan_as_a_match():
    """Dict == compares values with ==, which reads NaN != NaN."""
    a = {"R1": 1.0, "R2": float("nan")}
    assert influence_maps_identical(a, {"R1": 1.0, "R2": float("nan")}) is True
    assert influence_maps_identical(a, {"R1": 1.0, "R2": 2.0}) is False
    assert influence_maps_identical(a, {"R1": 1.0}) is False


def test_alpha_redundancy_passes_on_maps_that_share_an_unlabelled_donor():
    cells = {a: _fingerprint() for a in (0.0, 0.5, 1.0)}
    for alpha in cells:
        # Distinct NaN objects, as two separately built maps would carry.
        cells[alpha]["influence"]["donor_influence"]["R0003"] = float("nan")
    assert assert_alpha_redundancy(cells, label="rosmap/column_target")


def test_first_difference_names_the_position_and_both_values():
    detail = first_difference(np.array([1.0, 2.0, 3.0]), np.array([1.0, 9.0, 3.0]))
    assert "index 1" in detail
    assert "2.0" in detail and "9.0" in detail
    assert first_difference(
        np.array([1.0, np.nan]), np.array([1.0, np.nan])
    ) == "no difference"
    assert "shapes differ" in first_difference(np.zeros(2), np.zeros(3))


def test_paired_difference_ci_brackets_the_contrast_it_estimates():
    rng = np.random.default_rng(0)
    x = rng.random(60)
    y = x + rng.normal(0.0, 0.05, 60)   # a strongly concordant pair
    u = rng.random(60)
    v = rng.random(60)                  # an unrelated pair
    lo, hi = paired_difference_ci((x, y), (u, v), n_boot=400, seed=1)
    observed = concordance(x, y) - concordance(u, v)
    assert lo <= observed <= hi


def test_paired_difference_ci_applies_ONE_index_vector_to_all_four_vectors():
    """The pairing is the whole method: an unpaired resample estimates something else.

    On four vectors where pair 1 and pair 2 are IDENTICAL, every paired resample gives a
    difference of exactly zero, so the interval collapses. Four independent resamples
    could not produce that.
    """
    rng = np.random.default_rng(2)
    x, y = rng.random(40), rng.random(40)
    lo, hi = paired_difference_ci((x, y), (x.copy(), y.copy()), n_boot=200, seed=3)
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(0.0)


def test_paired_difference_ci_requires_one_shared_index():
    with pytest.raises(ValueError, match="aligned unit index"):
        paired_difference_ci(
            (np.arange(5.0), np.arange(5.0)), (np.arange(4.0), np.arange(4.0))
        )


def test_paired_difference_ci_resamples_the_full_index_rather_than_complete_cases():
    """The one deliberate divergence from bootstrap_ci, which drops non-finite pairs FIRST.

    Dropping first would remove a unit from one pair and not the other and break the
    pairing, so the full index is resampled and each Spearman deletes pairwise inside the
    draw. With the non-finite entries at DIFFERENT positions in the two pairs, a
    complete-case implementation resamples a different (and smaller) unit set, so the two
    intervals must not coincide.
    """
    rng = np.random.default_rng(5)
    x, y = rng.random(30), rng.random(30)
    u, v = rng.random(30), rng.random(30)
    x[3] = np.nan          # pair 1 undefined at unit 3
    u[7] = np.nan          # pair 2 undefined at unit 7
    full = paired_difference_ci((x, y), (u, v), n_boot=400, seed=11)
    assert all(np.isfinite(full))
    complete = np.setdiff1d(np.arange(30), [3, 7])
    complete_case = paired_difference_ci(
        (x[complete], y[complete]), (u[complete], v[complete]), n_boot=400, seed=11
    )
    assert full != complete_case


def test_paired_difference_ci_refuses_two_pairs_on_different_unit_orders():
    a = np.arange(5.0)
    with pytest.raises(ValueError, match="SAME unit order"):
        paired_difference_ci(
            (a, a), (a, a), names=(["p", "q", "r"], ["p", "r", "q"])
        )


def test_paired_difference_ci_is_undefined_below_two_units():
    assert all(np.isnan(paired_difference_ci(
        (np.zeros(1), np.zeros(1)), (np.zeros(1), np.zeros(1))
    )))


def test_difference_propagates_an_undefined_term_rather_than_reading_it_as_zero():
    assert difference(0.7, 0.2) == pytest.approx(0.5)
    assert difference(None, 0.2) is None
    assert difference(0.7, None) is None


# --------------------------------------------------------------------------- #
# the observed/floor axis has ONE source of truth
# --------------------------------------------------------------------------- #
def test_the_observed_floor_layer_axis_has_one_source_of_truth():
    assert driver.PEAKEDNESS_LAYERS is PEAKEDNESS_LAYERS
    assert set(CONSUMED_ARRAY_NAMES) == {
        f"{quantity}{suffix}"
        for quantity in PEAKEDNESS_QUANTITIES
        for suffix in PEAKEDNESS_LAYERS.values()
    }


def test_the_cell_group_key_collapses_alpha_only_on_the_last_layer_view():
    last_layer = {
        cell_group_key("target", "renormalize", a, driver.LAST_LAYER)
        for a in driver.ROLLOUT_ALPHAS
    }
    rollout = {
        cell_group_key("target", "renormalize", a, "rollout")
        for a in driver.ROLLOUT_ALPHAS
    }
    assert len(last_layer) == 1
    assert len(rollout) == len(driver.ROLLOUT_ALPHAS)
    assert cell_group_key("target", "renormalize", 1.0, driver.LAST_LAYER) != cell_group_key(
        "mean", "renormalize", 1.0, driver.LAST_LAYER
    )


# --------------------------------------------------------------------------- #
# (b) peakedness distribution comparison
# --------------------------------------------------------------------------- #
def test_rank_biserial_spans_minus_one_to_plus_one():
    # scipy returns U for the FIRST sample: U = n1*n2 when every first-sample value
    # exceeds every second-sample value.
    assert rank_biserial(9.0, 3, 3) == pytest.approx(1.0)
    assert rank_biserial(0.0, 3, 3) == pytest.approx(-1.0)
    assert rank_biserial(4.5, 3, 3) == pytest.approx(0.0)


def test_peakedness_comparison_matches_hand_computed_values():
    low = np.array([1.0, 2.0, 3.0])
    high = np.array([4.0, 5.0, 6.0])
    res = peakedness_comparison(low, high)
    # U for the FIRST sample is 0 (no low value exceeds any high value); the exact
    # two-sided p for 3 vs 3 fully separated samples is 2/20 = 0.1.
    assert res["mannwhitneyu"]["u_rosmap"] == pytest.approx(0.0)
    assert res["mannwhitneyu"]["p"] == pytest.approx(0.1)
    assert res["rank_biserial"] == pytest.approx(-1.0)
    assert res["ks_2samp"]["statistic"] == pytest.approx(1.0)
    assert res["ks_2samp"]["p"] == pytest.approx(0.1)


def test_rank_biserial_sign_flips_with_the_argument_order():
    low = np.array([1.0, 2.0, 3.0])
    high = np.array([4.0, 5.0, 6.0])
    assert peakedness_comparison(low, high)["rank_biserial"] == pytest.approx(-1.0)
    assert peakedness_comparison(high, low)["rank_biserial"] == pytest.approx(1.0)


def test_identical_samples_give_a_zero_rank_biserial():
    same = np.array([1.0, 2.0, 3.0, 4.0])
    res = peakedness_comparison(same, same.copy())
    assert res["rank_biserial"] == pytest.approx(0.0)
    assert res["mannwhitneyu"]["p"] == pytest.approx(1.0)
    assert res["ks_2samp"]["statistic"] == pytest.approx(0.0)


def test_peakedness_comparison_reports_both_cohorts_supports():
    ros = np.array([1.0, 2.0, np.nan, 4.0])
    reg = np.array([5.0, 6.0, 7.0])
    res = peakedness_comparison(ros, reg)
    assert res["rosmap"]["n"] == 4
    assert res["rosmap"]["n_used"] == 3
    assert res["region"]["n"] == 3
    assert res["region"]["n_used"] == 3
    assert res["status"] == "ok"


def test_peakedness_comparison_names_the_reason_when_a_sample_is_empty():
    res = peakedness_comparison(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))
    assert res["mannwhitneyu"]["p"] is None
    assert res["ks_2samp"]["p"] is None
    assert res["rank_biserial"] is None
    assert "no finite" in res["status"]


def test_distribution_summary_reports_the_pinned_fields():
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    summary = distribution_summary(values)
    assert summary["n"] == 5
    assert summary["n_used"] == 4
    assert summary["mean"] == pytest.approx(2.5)
    assert summary["median"] == pytest.approx(2.5)
    assert summary["sd"] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
    assert summary["min"] == pytest.approx(1.0)
    assert summary["q1"] == pytest.approx(1.75)
    assert summary["q3"] == pytest.approx(3.25)
    assert summary["max"] == pytest.approx(4.0)


# --------------------------------------------------------------------------- #
# alpha redundancy
# --------------------------------------------------------------------------- #
def _fingerprint(scale=1.0):
    return {
        "arrays": {
            "last_layer__entropy": np.array([1.0, 2.0, 3.0]) * scale,
            "last_layer__effective_n_donors": np.array([2.0, 4.0, 8.0]) * scale,
            "last_layer__entropy_floor": np.array([0.5, 0.6, 0.7]) * scale,
            "last_layer__effective_n_donors_floor": np.array([1.5, 1.6, 1.7]) * scale,
        },
        "influence": {
            "donor_influence": _map([1.0, 2.0, 3.0, 4.0, 5.0]),
            "donor_influence_floor": _map([5.0, 4.0, 3.0, 2.0, 1.0]),
        },
    }


def test_alpha_redundancy_passes_on_bit_identical_last_layer_cells():
    compared = assert_alpha_redundancy(
        {a: _fingerprint() for a in (0.0, 0.5, 1.0)}, label="rosmap/column_target"
    )
    assert "last_layer__entropy" in compared
    assert "donor_influence" in compared


def test_alpha_redundancy_fires_when_a_doctored_cell_differs():
    cells = {a: _fingerprint() for a in (0.0, 0.5, 1.0)}
    # A single perturbed entry, far below any tolerance a "close enough" check would use.
    cells[0.5]["arrays"]["last_layer__entropy"] = np.array([1.0, 2.0, 3.0 + 1e-9])
    with pytest.raises(ValueError, match="alpha-invariant"):
        assert_alpha_redundancy(cells, label="rosmap/column_target")


def test_alpha_redundancy_fires_on_a_differing_donor_influence_map():
    cells = {a: _fingerprint() for a in (0.0, 0.5, 1.0)}
    cells[1.0]["influence"]["donor_influence"]["R0003"] = 99.0
    with pytest.raises(ValueError, match="alpha-invariant"):
        assert_alpha_redundancy(cells, label="rosmap/column_target")


def test_last_layer_fingerprint_reads_the_consumed_material_only():
    payload, arrays = _cell_content("target", "renormalize", 1.0, None, n_queries=4)
    fingerprint = last_layer_fingerprint(payload, arrays)
    assert set(fingerprint["arrays"]) == {
        f"last_layer__{name}" for name in _CONSUMED_ARRAY_NAMES
    }
    assert set(fingerprint["influence"]) == {"donor_influence", "donor_influence_floor"}


def test_every_last_layer_array_the_comparator_reads_is_also_fingerprinted():
    """A quantity added to the consumed set must reach the alpha-invariance check too."""
    payload, arrays = _cell_content("target", "renormalize", 1.0, None, n_queries=4)
    fingerprint = last_layer_fingerprint(payload, arrays)
    assert set(fingerprint["arrays"]) == {
        key for key in consumed_array_keys() if key.startswith(f"{driver.LAST_LAYER}__")
    }


def test_last_layer_fingerprint_accepts_a_view_and_a_name_override():
    payload, arrays = _cell_content("target", "renormalize", 1.0, None, n_queries=4)
    fingerprint = last_layer_fingerprint(
        payload, arrays, view="rollout", names=("entropy",)
    )
    assert set(fingerprint["arrays"]) == {"rollout__entropy"}


# --------------------------------------------------------------------------- #
# per-fold checkpoint fingerprints
# --------------------------------------------------------------------------- #
def test_expected_fold_fingerprint_is_rebuilt_from_the_published_payload():
    payload, _arrays = _cell_content("target", "renormalize", 1.0, "DFC", n_queries=4)
    expected = expected_fold_fingerprint(payload)
    assert expected["cohort"] == "seaad"
    assert expected["region"] == "DFC"
    assert expected["n_folds"] == _FIXTURE_N_FOLDS
    assert expected["git_commit"] == _FIXTURE_COMMIT
    assert expected["context_covariates"] == list(_FIXTURE_COVARIATES)


def test_fold_fingerprints_must_agree_with_each_other():
    stored = {"cohort": "rosmap", "seed": 42, "negative_control": False}
    doctored = dict(stored, seed=7)
    with pytest.raises(ValueError, match="seed"):
        assert_fold_fingerprints({0: stored, 1: doctored}, {"cohort": "rosmap"}, label="x")


def test_fold_fingerprints_must_agree_with_the_payload_they_are_read_beside():
    stored = {"cohort": "rosmap", "git_commit": "aaaa"}
    with pytest.raises(ValueError, match="git_commit"):
        assert_fold_fingerprints(
            {0: stored}, {"cohort": "rosmap", "git_commit": "bbbb"}, label="x"
        )


def test_fold_fingerprints_ignore_fields_the_published_payload_cannot_reconstruct():
    stored = {"cohort": "rosmap", "negative_control": False}
    assert assert_fold_fingerprints(
        {0: stored, 1: dict(stored)}, {"cohort": "rosmap"}, label="x"
    ) == ["cohort"]


# --------------------------------------------------------------------------- #
# on-disk fixture in the DEPLOYED layout
# --------------------------------------------------------------------------- #
_FIXTURE_DONORS = ["R0001", "R0002", "R0003", "R0004", "R0005", "R0006"]
_FIXTURE_REGIONS = ("DFC", "MTG")
_FIXTURE_COVARIATES = ("cogn_global", "gpath")
_FIXTURE_N_FOLDS = 3
_CONSUMED_ARRAY_NAMES = (
    "entropy",
    "entropy_floor",
    "effective_n_donors",
    "effective_n_donors_floor",
)
_FIXTURE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _rng(*parts) -> np.random.Generator:
    """Process-independent seeded generator (hash() is salted per process)."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def _fixture_influence(*parts) -> dict:
    values = _rng(*parts).random(len(_FIXTURE_DONORS))
    return {
        donor: {"influence": float(v), "n_folds_present": 4}
        for donor, v in zip(_FIXTURE_DONORS, values)
    }


def _fixture_provenance(cohort: str) -> dict:
    """The Task-B1 provenance fields the checkpoint fingerprint is rebuilt from."""
    return {
        "git_commit": _FIXTURE_COMMIT,
        "seed": 42,
        "top_k": 2000,
        "column_chunk": 32,
        "splits_path": "/fixture/splits.json",
        "metadata_path": "/fixture/metadata_ROSMAP",
        "precomputed_dir": "/fixture/precomputed",
        "top_k_dir": "/fixture/canonical",
        "seaad_outcome": "harmonized_composite" if cohort == "seaad" else None,
    }


def _fixture_y_q(cohort, region, n_queries):
    """The query outcome, with the SEA-AD roster carrying an UNLABELLED donor.

    Every deployed SEA-AD region has donors with no cognitive value, and a control run
    reproduces the same ones, so a comparator that reads NaN != NaN drops the whole SEA-AD
    control contrast. ROSMAP's roster is fully labelled, which is why a fixture without
    this could not see that.
    """
    y_q = _rng(cohort, str(region), "y_q").random(n_queries)
    if cohort == "seaad":
        y_q[1] = np.nan
    return y_q


def _view_parts(cohort, region, column_reduction, donor_mass, rollout_alpha, view):
    """Seed components for one (arm, view); alpha is EXCLUDED from the last-layer view.

    That mirrors the deployed invariance the comparator asserts, so the fixture's
    last-layer cells are bit-identical across alpha exactly as the real ones are.
    """
    parts = [cohort, str(region), column_reduction, donor_mass, view]
    if view != driver.LAST_LAYER:
        parts.append(str(rollout_alpha))
    return parts


def _cell_content(
    column_reduction, donor_mass, rollout_alpha, region, *, n_queries,
    negative_control=False, base_bracket="raw",
):
    """One arm's ``(json payload, npz arrays)`` in the Task-B1 output schema.

    ``negative_control`` mirrors the producer's control run: an independent draw under
    the same schema, stamped so a control payload cannot be read as an observed one.
    """
    cohort = "rosmap" if region is None else "seaad"
    y_q = _fixture_y_q(cohort, region, n_queries)
    control_part = "control" if negative_control else "observed"
    views: dict = {}
    arrays: dict = {}
    for view in driver.ATTENTION_VIEWS:
        parts = _view_parts(
            cohort, region, column_reduction, donor_mass, rollout_alpha, view
        ) + [control_part, base_bracket]
        for suffix in PEAKEDNESS_LAYERS.values():
            entropy = _rng(*parts, "entropy", suffix).random(n_queries) * 2.0 + 1.0
            arrays[f"{view}__entropy{suffix}"] = entropy
            arrays[f"{view}__effective_n_donors{suffix}"] = np.exp(entropy)
            for covariate in _FIXTURE_COVARIATES:
                arrays[f"{view}__c_q_{covariate}{suffix}"] = _rng(
                    *parts, "c_q", covariate, suffix
                ).random(n_queries)
        views[view] = {
            "donor_influence": _fixture_influence(*parts, "obs"),
            "donor_influence_floor": _fixture_influence(*parts, "floor"),
            # The producer's own readout, which the comparator recomputes from the npz
            # and refuses to attach a p to unless the two agree.
            "primary_retrieval": {
                covariate: {
                    "spearman_c_q_vs_y": concordance(
                        arrays[f"{view}__c_q_{covariate}"], y_q
                    ),
                    "floor_spearman_c_q_vs_y": concordance(
                        arrays[f"{view}__c_q_{covariate}_floor"], y_q
                    ),
                }
                for covariate in _FIXTURE_COVARIATES
            },
        }
    payload = {
        "cohort": cohort,
        "region": region,
        "base_bracket": base_bracket,
        "negative_control": negative_control,
        "context_covariates": list(_FIXTURE_COVARIATES),
        "n_folds": _FIXTURE_N_FOLDS,
        "arm": {
            "column_reduction": column_reduction,
            "donor_mass": donor_mass,
            "rollout_alpha": rollout_alpha,
        },
        "views": views,
        "provenance": _fixture_provenance(cohort),
    }
    arrays["subject_ids"] = np.array(_fixture_subject_ids(cohort, n_queries), dtype=object)
    arrays["y_q"] = y_q
    arrays["cohort"] = np.array(cohort)
    arrays["region"] = np.array(region if region is not None else "", dtype=object)
    arrays["negative_control"] = np.array(negative_control)
    arrays["column_reduction"] = np.array(column_reduction)
    arrays["donor_mass"] = np.array(donor_mass)
    arrays["rollout_alpha"] = np.array(float(rollout_alpha))
    return payload, arrays


def _fixture_subject_ids(cohort: str, n_queries: int) -> list[str]:
    return [f"{cohort}_{i}" for i in range(n_queries)]


def _fold_query_ids(cohort: str, n_queries: int, fold: int) -> list[str]:
    """ROSMAP folds PARTITION the roster; every SEA-AD fold scores all of it."""
    ids = _fixture_subject_ids(cohort, n_queries)
    return ids if cohort == "seaad" else ids[fold::_FIXTURE_N_FOLDS]


def _fold_record(cohort, region, fold, n_queries) -> dict:
    query_ids = _fold_query_ids(cohort, n_queries, fold)
    arms: dict = {}
    for column_reduction in driver.COLUMN_REDUCTIONS:
        for donor_mass in driver.DONOR_MASS_MODES:
            for alpha in driver.ROLLOUT_ALPHAS:
                arm_views = {}
                for view in driver.ATTENTION_VIEWS:
                    parts = _view_parts(
                        cohort, region, column_reduction, donor_mass, alpha, view
                    ) + [f"fold{fold}"]
                    metrics = {}
                    for suffix in PEAKEDNESS_LAYERS.values():
                        entropy = (
                            _rng(*parts, "entropy", suffix).random(len(query_ids)) * 2.0
                            + 1.0
                        )
                        metrics[f"entropy{suffix}"] = entropy
                        metrics[f"effective_n_donors{suffix}"] = np.exp(entropy)
                    arm_views[view] = {"metrics": metrics}
                arms[(column_reduction, donor_mass, alpha)] = arm_views
    return {"fold": fold, "query_ids": query_ids, "arms": arms}


def _write_fold_checkpoints(run_dir: Path, region, *, n_queries):
    """The producer's ``_fold_checkpoints/fold<f>.pkl``, at the RUN root.

    The stored fingerprint carries two fields the published payload cannot reconstruct
    (``arms``, ``negative_control``), so the fixture also exercises the rule that those
    are checked fold-to-fold but never against the payload.
    """
    cohort = "rosmap" if region is None else "seaad"
    fingerprint = {
        "cohort": cohort,
        "region": region,
        "base_bracket": "raw",
        "context_covariates": list(_FIXTURE_COVARIATES),
        "n_folds": _FIXTURE_N_FOLDS,
        "negative_control": False,
        "arms": [
            [cr, dm, str(a)]
            for cr in driver.COLUMN_REDUCTIONS
            for dm in driver.DONOR_MASS_MODES
            for a in driver.ROLLOUT_ALPHAS
        ],
        **_fixture_provenance(cohort),
    }
    out_dir = run_dir / "_fold_checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(_FIXTURE_N_FOLDS):
        (out_dir / f"fold{fold}.pkl").write_bytes(
            pickle.dumps(
                {
                    "fingerprint": fingerprint,
                    "record": _fold_record(cohort, region, fold, n_queries),
                }
            )
        )


def _deployed_cell_dir(
    root, column_reduction, donor_mass, rollout_alpha, region, negative_control=False
):
    """The Task-B1 arm directory, spelled out LITERALLY rather than via the driver.

    Building the fixture from ``driver.cell_dir`` would let a wrong path convention cancel
    itself out (the fixture and the loader would agree with each other and disagree with
    the deployed layout), which is precisely the class of failure the end-to-end test
    exists to catch. ``test_cell_dir_matches_the_deployed_layout`` pins the two together.
    """
    parts = [] if region is None else [region]
    if negative_control:
        parts.append("negative_control")
    parts += [
        f"column_{column_reduction}",
        f"donor_mass_{donor_mass}",
        f"alpha_{rollout_alpha}",
    ]
    return root.joinpath(*parts)


def test_covariates_come_from_the_producer_payload():
    payload, _arrays = _cell_content("target", "renormalize", 1.0, None, n_queries=4)
    assert covariates_from_payload(payload) == list(_FIXTURE_COVARIATES)


def test_cell_dir_matches_the_deployed_layout():
    root = Path("/root")
    assert driver.cell_dir(root, "target", "renormalize", 1.0) == Path(
        "/root/column_target/donor_mass_renormalize/alpha_1.0"
    )
    assert driver.cell_dir(root, "mean", "raw", 0.0, "DFC") == Path(
        "/root/DFC/column_mean/donor_mass_raw/alpha_0.0"
    )


def test_cell_dir_places_the_control_segment_between_the_region_and_the_arm():
    root = Path("/root")
    assert driver.cell_dir(
        root, "target", "renormalize", 1.0, negative_control=True
    ) == Path("/root/negative_control/column_target/donor_mass_renormalize/alpha_1.0")
    assert driver.cell_dir(
        root, "target", "renormalize", 1.0, "DFC", negative_control=True
    ) == Path("/root/DFC/negative_control/column_target/donor_mass_renormalize/alpha_1.0")


def _write_cell(
    root, column_reduction, donor_mass, rollout_alpha, region, *, n_queries,
    negative_control=False, base_bracket="raw",
):
    out_dir = _deployed_cell_dir(
        root, column_reduction, donor_mass, rollout_alpha, region, negative_control
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    payload, arrays = _cell_content(
        column_reduction, donor_mass, rollout_alpha, region, n_queries=n_queries,
        negative_control=negative_control, base_bracket=base_bracket,
    )
    (out_dir / "donor_attention.json").write_text(json.dumps(payload, indent=2))
    np.savez(out_dir / "donor_attention.npz", **arrays)
    return out_dir


def _region_n_queries(region) -> int:
    return 9 if region is None else 7 + _FIXTURE_REGIONS.index(region)


def _build_bracket(tmp_path, bracket, *, with_control):
    """One base bracket's ROSMAP + SEA-AD trees, control tree included on request."""
    rosmap_root = tmp_path / f"rosmap_{bracket}"
    seaad_root = tmp_path / f"seaad_{bracket}"
    for column_reduction in driver.COLUMN_REDUCTIONS:
        for donor_mass in driver.DONOR_MASS_MODES:
            for alpha in driver.ROLLOUT_ALPHAS:
                for control in (False, True) if with_control else (False,):
                    _write_cell(
                        rosmap_root, column_reduction, donor_mass, alpha, None,
                        n_queries=_region_n_queries(None), negative_control=control,
                        base_bracket=bracket,
                    )
                    for region in _FIXTURE_REGIONS:
                        _write_cell(
                            seaad_root, column_reduction, donor_mass, alpha, region,
                            n_queries=_region_n_queries(region),
                            negative_control=control, base_bracket=bracket,
                        )
    return rosmap_root, seaad_root


def _build_inputs(tmp_path, *, with_control=True, with_secondary=True):
    """The deployed tree, its sibling negative-control tree, and the second bracket.

    ``with_control=False`` was the state the deployed outputs were in before Task B1-NC's
    GPU run landed, and ``with_secondary=False`` is a single-bracket invocation; the
    driver must handle both without crashing.
    """
    rosmap_root, seaad_root = _build_bracket(tmp_path, "raw", with_control=with_control)
    _write_fold_checkpoints(rosmap_root, None, n_queries=_region_n_queries(None))
    for region in _FIXTURE_REGIONS:
        _write_fold_checkpoints(
            seaad_root / region, region, n_queries=_region_n_queries(region)
        )
    if with_secondary:
        _build_bracket(tmp_path, "light", with_control=False)
    return rosmap_root, seaad_root


def _args(tmp_path, **overrides):
    rosmap_root, seaad_root = overrides.pop("roots", (None, None))
    if rosmap_root is None:
        rosmap_root, seaad_root = _build_inputs(tmp_path)
    secondary = overrides.pop(
        "secondary", (tmp_path / "rosmap_light", tmp_path / "seaad_light")
    )
    argv = [
        "--rosmap-root", str(rosmap_root),
        "--seaad-root", str(seaad_root),
        "--out-dir", str(tmp_path / "out"),
        "--regions", *_FIXTURE_REGIONS,
        "--n-perm", "1000",
        # The bootstrap draw count is the only knob that meaningfully costs wall time in
        # this fixture; the deployed default is 2000.
        "--n-boot", "100",
        "--seed", "42",
    ]
    if secondary != (None, None):
        argv += [
            "--secondary-rosmap-root", str(secondary[0]),
            "--secondary-seaad-root", str(secondary[1]),
        ]
    for flag, values in overrides.items():
        argv += [f"--{flag.replace('_', '-')}", *[str(v) for v in values]]
    return driver.build_parser().parse_args(argv)


@pytest.fixture(scope="module")
def _end_to_end(tmp_path_factory):
    """One driver run over the on-disk fixture, reused by every end-to-end assertion.

    Module-scoped because the run pays 1000 permutation draws per comparison and the
    assertions below are read-only.
    """
    tmp_path = tmp_path_factory.mktemp("donor_attention_transport")
    args = _args(tmp_path)
    assert driver.main(args) == 0
    out_dir = tmp_path / "out"
    summary = json.loads((out_dir / "donor_attention_transport.json").read_text())
    nulls = np.load(out_dir / "donor_attention_transport_nulls.npz")
    return summary, nulls, out_dir


def test_end_to_end_writes_every_arm_and_view(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    expected = {
        driver.arm_key(cr, dm, a)
        for cr in driver.COLUMN_REDUCTIONS
        for dm in driver.DONOR_MASS_MODES
        for a in driver.ROLLOUT_ALPHAS
    }
    assert set(summary["results"]) == expected
    for arm_block in summary["results"].values():
        assert set(arm_block) == set(driver.ATTENTION_VIEWS)
    assert summary["missing_inputs"] == []
    assert summary["corrupt_inputs"] == []


def test_end_to_end_reports_the_floor_beside_every_observed_concordance(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            records = view_block["influence_concordance"]["rosmap_vs_region"]
            assert set(records) == set(_FIXTURE_REGIONS)
            for record in records.values():
                for field in (
                    "spearman", "floor_spearman", "input_driven", "n_units", "n_used",
                    "floor_n_units", "floor_n_used", "p", "p_bh", "n_perm",
                ):
                    assert field in record
                assert record["input_driven"] == pytest.approx(
                    record["spearman"] - record["floor_spearman"]
                )
                assert record["n_units"] == len(_FIXTURE_DONORS)


def test_end_to_end_reports_peakedness_observed_and_floor_side_by_side(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            peak = view_block["peakedness"]
            assert set(peak) == set(PEAKEDNESS_QUANTITIES)
            for quantity_block in peak.values():
                assert set(quantity_block) == {"observed", "floor"}
                for layer_block in quantity_block.values():
                    assert set(layer_block) == set(_FIXTURE_REGIONS)
                    for record in layer_block.values():
                        assert record["rosmap"]["n_used"] == 9
                        assert record["region"]["n_used"] in (7, 8)
                        assert record["mannwhitneyu"]["p"] is not None
                        assert record["ks_2samp"]["p"] is not None
                        assert record["rank_biserial"] is not None


def test_end_to_end_persists_every_permutation_null(_end_to_end):
    summary, nulls, _out_dir = _end_to_end
    n_records = 0
    for arm, arm_block in summary["results"].items():
        for view, view_block in arm_block.items():
            influence = view_block["influence_concordance"]
            for region in influence["rosmap_vs_region"]:
                assert nulls[f"{arm}__{view}__{region}"].shape == (1000,)
                n_records += 1
            for pair in influence["region_matrix_null"]["pairs"]:
                assert nulls[f"{arm}__{view}__region_matrix__{pair}"].shape == (1000,)
                n_records += 1
            for holder, holder_block in view_block["primary_retrieval_null"].items():
                for covariate, covariate_block in holder_block.items():
                    for layer in covariate_block:
                        key = f"{arm}__{view}__retrieval__{holder}__{covariate}__{layer}"
                        assert nulls[key].shape == (1000,)
                        n_records += 1
            for region in view_block["bracket_contrast"]["secondary"]:
                key = f"{arm}__{view}__bracket_secondary__{region}"
                assert nulls[key].shape == (1000,)
                n_records += 1
    assert n_records == len(nulls.files)


def test_end_to_end_states_the_bh_families(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    families = summary["multiplicity"]["families"]
    assert set(families) == {
        "primary_retrieval_null",
        "influence_concordance",
        "influence_region_matrix",
        "peakedness_mannwhitneyu",
        "peakedness_ks_2samp",
        "peakedness_fold_matched_mannwhitneyu",
        "peakedness_fold_matched_ks_2samp",
        "bracket_contrast_secondary",
    }
    for family in families.values():
        assert family["n_comparisons"] > 0
        assert family["method"] == "benjamini_hochberg"
        assert family["members"]


def test_end_to_end_adjusts_over_distinct_cells_and_fans_out_to_the_duplicates(
    _end_to_end,
):
    summary, _nulls, _out_dir = _end_to_end
    family = summary["multiplicity"]["families"]["influence_concordance"]
    n_arms = len(driver.COLUMN_REDUCTIONS) * len(driver.DONOR_MASS_MODES) * len(
        driver.ROLLOUT_ALPHAS
    )
    reported = n_arms * len(driver.ATTENTION_VIEWS) * len(_FIXTURE_REGIONS)
    # The last-layer view collapses each (column_reduction, donor_mass) triple of alphas
    # to ONE cell, so two of every three last-layer rows are duplicates.
    duplicates = (
        len(driver.COLUMN_REDUCTIONS)
        * len(driver.DONOR_MASS_MODES)
        * (len(driver.ROLLOUT_ALPHAS) - 1)
        * len(_FIXTURE_REGIONS)
    )
    assert family["n_members_reported"] == reported
    assert family["n_comparisons"] == reported - duplicates
    assert str(reported) in family["definition"]
    assert str(reported - duplicates) in family["definition"]

    adjusted = {
        summary["results"][driver.arm_key("target", "renormalize", alpha)][
            driver.LAST_LAYER
        ]["influence_concordance"]["rosmap_vs_region"]["DFC"]["p_bh"]
        for alpha in driver.ROLLOUT_ALPHAS
    }
    assert len(adjusted) == 1


def test_end_to_end_reports_the_retrieval_null_for_every_cohort_covariate_and_layer(
    _end_to_end,
):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            block = view_block["primary_retrieval_null"]
            assert set(block) == {"rosmap", *_FIXTURE_REGIONS}
            for holder_block in block.values():
                assert set(holder_block) == set(_FIXTURE_COVARIATES)
                for covariate_block in holder_block.values():
                    assert set(covariate_block) == set(PEAKEDNESS_LAYERS)
                    for record in covariate_block.values():
                        assert record["n_perm"] == 1000
                        assert record["p"] >= 1.0 / 1001.0
                        assert record["p_bh"] is not None
                        # The interval's coverage property is pinned at unit level, on a
                        # support the bootstrap can actually resolve; here it must exist.
                        assert len(record["spearman_ci"]) == 2


def test_end_to_end_reports_a_null_a_floor_and_an_input_driven_region_matrix(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            block = view_block["influence_concordance"]
            observed = np.array(block["region_matrix"]["matrix"], dtype=float)
            floor = np.array(block["region_matrix_floor"]["matrix"], dtype=float)
            driven = np.array(block["region_matrix_input_driven"]["matrix"], dtype=float)
            assert np.allclose(driven, observed - floor)
            pairs = block["region_matrix_null"]["pairs"]
            assert set(pairs) == {"DFC__MTG"}
            record = pairs["DFC__MTG"]
            assert record["p_bh"] is not None
            assert len(record["spearman_ci"]) == 2


def test_end_to_end_reports_the_fold_matched_arm_beside_the_pooled_one(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            block = view_block["peakedness_fold_matched"]
            assert block["status"] == "ok"
            assert block["folds"] == list(range(_FIXTURE_N_FOLDS))
            assert set(block["comparisons"]) == set(PEAKEDNESS_QUANTITIES)
            for quantity_block in block["comparisons"].values():
                assert set(quantity_block) == set(PEAKEDNESS_LAYERS)
                for layer_block in quantity_block.values():
                    assert set(layer_block) == set(_FIXTURE_REGIONS)
                    for records in layer_block.values():
                        assert [r["fold"] for r in records] == list(
                            range(_FIXTURE_N_FOLDS)
                        )
                        for record in records:
                            assert record["mannwhitneyu"]["p_bh"] is not None
                            assert record["ks_2samp"]["p_bh"] is not None
                            # ROSMAP folds PARTITION its roster; SEA-AD repeats it.
                            assert record["rosmap"]["n"] == 3
                            assert record["region"]["n"] in (7, 8)


def test_the_aggregation_asymmetry_is_stated_exactly_once(_end_to_end):
    """The reason the fold-matched arm exists belongs in one place, not in every cell."""
    summary, _nulls, _out_dir = _end_to_end
    assert json.dumps(summary).count("variance-shrunk by construction") == 1


def test_end_to_end_separates_the_two_interval_schemes(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    intervals = summary["intervals"]
    assert intervals["n_boot"] == 100
    assert intervals["single_pair"]["method"] == "percentile_bootstrap"
    assert intervals["donor_paired"]["method"] == "donor_paired_percentile_bootstrap"
    assert intervals["single_pair"]["helper"] != intervals["donor_paired"]["helper"]
    # A two-sample statistic compares independent samples of unequal length, so it has no
    # shared index for either scheme to resample over.
    assert set(intervals["without_interval"]) == {
        "mannwhitneyu", "ks_2samp", "rank_biserial", "pooled_across_regions"
    }


def test_end_to_end_carries_a_paired_interval_on_every_contrast(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            influence = view_block["influence_concordance"]
            for record in influence["rosmap_vs_region"].values():
                assert len(record["input_driven_ci"]) == 2
            for record in influence["region_matrix_input_driven"]["pairs"].values():
                assert len(record["input_driven_ci"]) == 2
            contrast = view_block["negative_control_contrast"]
            for holder_block in contrast["primary_retrieval"].values():
                for record in holder_block.values():
                    assert len(record["observed_minus_control_ci"]) == 2
            for record in contrast["influence_concordance"].values():
                assert len(record["observed_minus_control_ci"]) == 2
            # The two-sample contrast has no shared index to pair over, so it stays bare.
            for quantity_block in contrast["peakedness"].values():
                for record in quantity_block.values():
                    assert "observed_minus_control_ci" not in record


# --------------------------------------------------------------------------- #
# second base bracket
# --------------------------------------------------------------------------- #
def test_end_to_end_recomputes_readout_a_under_the_secondary_bracket(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    assert summary["brackets"] == {"primary": "raw", "secondary": "light"}
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            bracket = view_block["bracket_contrast"]
            assert bracket["status"] == "ok"
            assert set(bracket["secondary"]) == set(_FIXTURE_REGIONS)
            for region, record in bracket["secondary"].items():
                for field in ("spearman", "floor_spearman", "input_driven", "p", "p_bh"):
                    assert field in record
                assert record["n_perm"] == 1000
                delta = bracket["primary_minus_secondary"][region]
                assert delta["spearman"] == pytest.approx(
                    view_block["influence_concordance"]["rosmap_vs_region"][region][
                        "spearman"
                    ]
                    - record["spearman"]
                )
                # The file calls the bracket contrast interpretable, so it carries one.
                assert len(delta["spearman_ci"]) == 2
            # The direct bracket-to-bracket agreement of the influence vector itself.
            assert set(bracket["influence_vector_agreement"]) == {
                "rosmap", *_FIXTURE_REGIONS
            }
            for record in bracket["influence_vector_agreement"].values():
                assert record["n_units"] == len(_FIXTURE_DONORS)
                assert len(record["spearman_ci"]) == 2


def test_the_secondary_bracket_has_its_own_family_so_the_primary_keeps_its_size(
    _end_to_end,
):
    summary, _nulls, _out_dir = _end_to_end
    families = summary["multiplicity"]["families"]
    primary = families["influence_concordance"]
    secondary = families["bracket_contrast_secondary"]
    assert secondary["n_members_reported"] == primary["n_members_reported"]
    assert secondary["n_comparisons"] == primary["n_comparisons"]


def test_the_bracket_arm_is_absent_without_the_secondary_roots(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path, with_secondary=False)
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root), secondary=(None, None))
    )
    assert summary["brackets"] == {"primary": "raw", "secondary": None}
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            bracket = view_block["bracket_contrast"]
            assert bracket["status"].startswith("unavailable")
            assert bracket["secondary"] == {}
            assert "bracket_contrast" not in view_block["pooled_across_regions"]
    assert summary["multiplicity"]["families"]["bracket_contrast_secondary"][
        "n_comparisons"
    ] == 0


def test_driver_asserts_alpha_invariance_on_the_secondary_tree_too(tmp_path):
    """Every tree whose cells reach the output has its collapse asserted, not just the primary.

    The BH fan-out folds three last-layer rows of the secondary tree into one distinct
    cell, so a secondary tree that is NOT alpha-invariant would have two of its three
    reported adjusted p belong to a different test.
    """
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    doctored = _deployed_cell_dir(
        tmp_path / "rosmap_light", "target", "renormalize", 0.5, None
    )
    arrays = dict(np.load(doctored / "donor_attention.npz", allow_pickle=True))
    arrays["last_layer__entropy"] = arrays["last_layer__entropy"] + 1e-9
    np.savez(doctored / "donor_attention.npz", **arrays)
    with pytest.raises(ValueError, match="alpha-invariant"):
        driver.build_summary(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_the_verified_items_cover_all_three_trees(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    assert summary["redundant_arms"]["verified_items"]


def test_driver_refuses_a_secondary_root_holding_the_same_bracket(tmp_path):
    """Two roots on one bracket would report a bracket contrast against itself."""
    rosmap_root, seaad_root = _build_inputs(tmp_path, with_secondary=False)
    with pytest.raises(ValueError, match="same base_bracket"):
        driver.build_summary(
            _args(
                tmp_path,
                roots=(rosmap_root, seaad_root),
                secondary=(rosmap_root, seaad_root),
            )
        )


def test_driver_requires_both_secondary_roots_together(tmp_path):
    args = _args(tmp_path, secondary=(tmp_path / "rosmap_light", None))
    args.secondary_seaad_root = None
    with pytest.raises(ValueError, match="must be given together"):
        driver.main(args)


# --------------------------------------------------------------------------- #
# pooled across regions
# --------------------------------------------------------------------------- #
def test_end_to_end_reports_the_pooled_readout_beside_the_per_region_values(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            pooled = view_block["pooled_across_regions"]
            influence = pooled["influence_concordance"]["input_driven"]
            assert influence["unit"] == "SEA-AD region"
            assert influence["n"] == len(_FIXTURE_REGIONS)
            assert set(influence["per_unit"]) == set(_FIXTURE_REGIONS)
            per_region = view_block["influence_concordance"]["rosmap_vs_region"]
            assert influence["per_unit"] == {
                region: record["input_driven"] for region, record in per_region.items()
            }
            assert influence["median"] == pytest.approx(
                float(np.median([r["input_driven"] for r in per_region.values()]))
            )
            # The region matrix pools over PAIRS, and says so rather than over regions.
            assert pooled["region_matrix"]["spearman"]["unit"] == "unordered region pair"
            for covariate in _FIXTURE_COVARIATES:
                for layer in PEAKEDNESS_LAYERS:
                    entry = pooled["primary_retrieval_null"][covariate][layer][
                        "spearman_c_q_vs_y"
                    ]
                    assert set(entry["per_unit"]) == set(_FIXTURE_REGIONS)
            for quantity in PEAKEDNESS_QUANTITIES:
                for layer in PEAKEDNESS_LAYERS:
                    assert (
                        set(pooled["peakedness"][quantity][layer]["rank_biserial"][
                            "per_unit"
                        ])
                        == set(_FIXTURE_REGIONS)
                    )
                    folds = pooled["peakedness_fold_matched"][quantity][layer]
                    assert set(folds) == {
                        f"fold{f}" for f in range(_FIXTURE_N_FOLDS)
                    }


def test_the_floor_at_ceiling_caveat_is_stated_exactly_once(_end_to_end):
    """Readout (a)'s floor is a near-ceiling, which belongs in one place."""
    summary, _nulls, _out_dir = _end_to_end
    assert json.dumps(summary).count("near-CEILING") == 1


def test_the_pooled_dependence_is_stated_exactly_once(_end_to_end):
    """84 donors under 10 rosters is the reason the pooled value has no interval."""
    summary, _nulls, _out_dir = _end_to_end
    assert json.dumps(summary).count("84 distinct donors") == 1


# --------------------------------------------------------------------------- #
# negative-control contrast
# --------------------------------------------------------------------------- #
def test_end_to_end_contrasts_every_readout_against_the_negative_control(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            contrast = view_block["negative_control_contrast"]
            assert contrast["status"] == "ok"
            retrieval = contrast["primary_retrieval"]
            assert set(retrieval) == {"rosmap", *_FIXTURE_REGIONS}
            for holder_block in retrieval.values():
                assert set(holder_block) == set(_FIXTURE_COVARIATES)
                for record in holder_block.values():
                    assert record["observed_minus_control"] == pytest.approx(
                        record["observed"] - record["control"]
                    )
            assert set(contrast["influence_concordance"]) == set(_FIXTURE_REGIONS)
            for record in contrast["influence_concordance"].values():
                assert record["observed_minus_control"] == pytest.approx(
                    record["observed"] - record["control"]
                )
            assert set(contrast["peakedness"]) == set(PEAKEDNESS_QUANTITIES)
            for quantity_block in contrast["peakedness"].values():
                assert set(quantity_block) == set(_FIXTURE_REGIONS)
                for record in quantity_block.values():
                    assert record["observed_minus_control"] == pytest.approx(
                        record["observed"] - record["control"]
                    )


def test_the_control_contrast_reads_the_observed_side_from_the_reported_readouts(
    _end_to_end,
):
    """The contrast must subtract from the number the file already reports, not a re-derivation."""
    summary, _nulls, _out_dir = _end_to_end
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            contrast = view_block["negative_control_contrast"]
            for region, record in contrast["influence_concordance"].items():
                assert record["observed"] == pytest.approx(
                    view_block["influence_concordance"]["rosmap_vs_region"][region][
                        "spearman"
                    ]
                )
            for region, record in contrast["peakedness"]["entropy"].items():
                assert record["observed"] == pytest.approx(
                    view_block["peakedness"]["entropy"]["observed"][region][
                        "rank_biserial"
                    ]
                )


def test_the_control_expectation_is_stated_exactly_once(_end_to_end):
    """A non-zero control is expected, and that belongs in one place."""
    summary, _nulls, _out_dir = _end_to_end
    assert json.dumps(summary).count("NON-ZERO control is EXPECTED") == 1


def test_an_absent_control_tree_is_recorded_and_never_silently_omitted(tmp_path):
    """The state the deployed outputs are in until Task B1-NC's GPU run lands."""
    rosmap_root, seaad_root = _build_inputs(tmp_path, with_control=False)
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    assert any("negative_control" in path for path in summary["missing_inputs"])
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            contrast = view_block["negative_control_contrast"]
            assert contrast["status"].startswith("unavailable")
            assert contrast["primary_retrieval"] == {}
            assert contrast["influence_concordance"] == {}
            assert contrast["peakedness"] == {}
            # The pooled block omits a contrast that was never formed; its sibling's
            # status is what says why.
            assert "negative_control_contrast" not in view_block[
                "pooled_across_regions"
            ]


def test_driver_refuses_a_control_payload_sitting_in_the_observed_tree(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(rosmap_root, "target", "renormalize", 1.0, None)
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["negative_control"] = True
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="negative_control"):
        driver.build_summary(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_a_payload_predating_the_control_flag_is_read_as_observed(tmp_path):
    """The deployed observed outputs were written before Task B1-NC added the flag."""
    rosmap_root, seaad_root = _build_inputs(tmp_path, with_control=False)
    for region in (None, *_FIXTURE_REGIONS):
        root = rosmap_root if region is None else seaad_root
        for cr in driver.COLUMN_REDUCTIONS:
            for dm in driver.DONOR_MASS_MODES:
                for alpha in driver.ROLLOUT_ALPHAS:
                    path = (
                        _deployed_cell_dir(root, cr, dm, alpha, region)
                        / "donor_attention.json"
                    )
                    payload = json.loads(path.read_text())
                    del payload["negative_control"]
                    path.write_text(json.dumps(payload))
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    assert summary["n_arms_reported"] == 12


def test_end_to_end_emits_the_redundant_arm_block(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    block = summary["redundant_arms"]
    # 12 arms x 2 views = 24 reported cells; the last-layer view collapses each
    # (column_reduction, donor_mass) triple of alphas to one, so 24 - 8 = 16 are distinct.
    assert block["n_cells_reported"] == 24
    assert block["n_distinct_cells"] == 16
    assert len(block["collapsed"]) == 4
    for group in block["collapsed"]:
        assert group["view"] == driver.LAST_LAYER
        assert group["rollout_alphas"] == list(driver.ROLLOUT_ALPHAS)
        assert len(group["cells"]) == len(driver.ROLLOUT_ALPHAS)
    assert "donor_mass" in block["not_collapsible"]


def test_end_to_end_records_provenance_including_the_input_commit(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    provenance = summary["provenance"]
    assert provenance["n_perm"] == 1000
    assert provenance["seed"] == 42
    assert provenance["input_git_commits"] == [_FIXTURE_COMMIT]
    assert provenance["input_arm_dirs"]["rosmap"]
    assert set(provenance["input_arm_dirs"]["seaad"]) == set(_FIXTURE_REGIONS)


def test_end_to_end_leaves_no_unexplained_nonfinite_cell(_end_to_end):
    summary, _nulls, _out_dir = _end_to_end
    assert summary["nonfinite"] == []


def test_driver_raises_when_a_last_layer_arm_differs_across_alpha(tmp_path):
    """The alpha-redundancy check must fire on the data the DRIVER actually loads."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    doctored = _deployed_cell_dir(rosmap_root, "target", "renormalize", 0.5, None)
    arrays = dict(np.load(doctored / "donor_attention.npz", allow_pickle=True))
    arrays["last_layer__entropy"] = arrays["last_layer__entropy"] + 1e-9
    np.savez(doctored / "donor_attention.npz", **arrays)
    with pytest.raises(ValueError, match="alpha-invariant"):
        driver.main(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_driver_refuses_a_mispathed_input(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC")
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["region"] = "MTG"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="self-identifies"):
        driver.main(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_driver_refuses_an_arm_whose_payload_disagrees_with_its_path(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(rosmap_root, "target", "renormalize", 1.0, None)
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["arm"]["donor_mass"] = "raw"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="arm"):
        driver.main(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_driver_records_a_missing_region_instead_of_dropping_it(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    for alpha in driver.ROLLOUT_ALPHAS:
        cell = _deployed_cell_dir(seaad_root, "target", "renormalize", alpha, "MTG")
        (cell / "donor_attention.json").unlink()
        (cell / "donor_attention.npz").unlink()
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    summary, _nulls = driver.build_summary(args)
    assert any("MTG" in path for path in summary["missing_inputs"])
    records = summary["results"][driver.arm_key("target", "renormalize", 1.0)][
        driver.LAST_LAYER
    ]["influence_concordance"]["rosmap_vs_region"]
    assert set(records) == {"DFC"}


def test_driver_rejects_an_under_powered_permutation_count(tmp_path):
    args = _args(tmp_path, n_perm=[100])
    with pytest.raises(ValueError, match="1000"):
        driver.main(args)


def _peakedness_stub(p=0.5, status="ok"):
    return {
        "status": status,
        "mannwhitneyu": {"p": p},
        "ks_2samp": {"p": p},
        "rank_biserial": 0.0 if p is not None else None,
    }


def _minimal_results(*, retrieval=None, peakedness=None):
    """One (arm, view) cell carrying only the blocks the audit and BH walkers read."""
    return {
        "arm": {
            "last_layer": {
                "primary_retrieval_null": {
                    "rosmap": {
                        "cogn_global": {
                            "observed": retrieval
                            or {
                                "spearman_c_q_vs_y": 0.4,
                                "p": 0.2,
                                "n_units": 4,
                                "n_used": 4,
                            }
                        }
                    }
                },
                "influence_concordance": {
                    "rosmap_vs_region": {},
                    "region_matrix_null": {"pairs": {}},
                },
                "peakedness": {
                    "entropy": {
                        "observed": peakedness or {"DFC": _peakedness_stub()}
                    }
                },
                "peakedness_fold_matched": {"comparisons": {}},
                "negative_control_contrast": {
                    "primary_retrieval": {},
                    "influence_concordance": {},
                    "peakedness": {},
                },
                "bracket_contrast": {
                    "secondary": {},
                    "primary_minus_secondary": {},
                    "influence_vector_agreement": {},
                },
            }
        }
    }


_MINIMAL_COMPONENTS = {"arm": ("target", "renormalize", 1.0)}


def test_the_bh_denominator_excludes_an_undefined_p():
    """bh_fdr scales by the FINITE p count, so n_comparisons alone overstates it."""
    results = _minimal_results(
        peakedness={
            "DFC": _peakedness_stub(0.5),
            "MTG": _peakedness_stub(None, status="undefined: no finite value in region"),
        }
    )
    family = driver.attach_bh(results, _MINIMAL_COMPONENTS)["families"][
        "peakedness_mannwhitneyu"
    ]
    assert family["n_members_reported"] == 2
    assert family["n_comparisons"] == 2
    assert family["n_undefined_p"] == 1
    assert family["n_adjusted"] == 1
    assert "n_adjusted" in family["definition"]
    # The behaviour the counts describe: adjusting over 1 test leaves p unchanged, where
    # counting the undefined one would have doubled it.
    peakedness = results["arm"]["last_layer"]["peakedness"]["entropy"]["observed"]
    assert peakedness["DFC"]["mannwhitneyu"]["p_bh"] == pytest.approx(0.5)
    assert peakedness["MTG"]["mannwhitneyu"]["p_bh"] is None


def test_the_multiplicity_note_records_why_the_extra_families_exist():
    results = _minimal_results()
    note = driver.attach_bh(results, _MINIMAL_COMPONENTS)["note"]
    for pinned in ("influence_concordance", "peakedness_mannwhitneyu", "peakedness_ks_2samp"):
        assert pinned in note
    assert "240" in note and "160" in note
    assert "960" in note and "640" in note
    # Derived from _P_FAMILIES, so adding a family cannot leave the count stale.
    assert f"{len(driver._P_FAMILIES) - 3} families beyond" in note


def test_bh_refuses_two_different_raw_p_under_one_collapsed_cell():
    """Rows sharing a cell key are ONE test; two p under one key breaks that premise."""
    entries = [
        ("a.last_layer.x", "cell", {"p": 0.01}),
        ("b.last_layer.x", "cell", {"p": 0.90}),
    ]
    with pytest.raises(ValueError, match="different raw p"):
        driver._bh_over_distinct_cells(entries)


def test_bh_accepts_duplicate_rows_that_agree_including_on_an_undefined_p():
    shared = [
        ("a.last_layer.x", "cell", {"p": 0.02}),
        ("b.last_layer.x", "cell", {"p": 0.02}),
        ("c.last_layer.y", "other", {"p": None}),
        ("d.last_layer.y", "other", {"p": None}),
    ]
    assert driver._bh_over_distinct_cells(shared) == (2, 1)
    assert shared[0][2]["p_bh"] == shared[1][2]["p_bh"]
    assert shared[2][2]["p_bh"] is None


def test_nonfinite_audit_covers_every_reported_block_and_names_its_reason():
    """A NaN in any readout must surface with a reason drawn from its OWN support."""
    results = _minimal_results(
        retrieval={
            "spearman_c_q_vs_y": float("nan"),
            "p": float("nan"),
            "p_bh": None,
            "n_units": 4,
            "n_used": 4,
        }
    )
    bad = driver.nonfinite_result_paths(results)
    paths = {entry["path"] for entry in bad}
    assert paths == {
        "arm.last_layer.primary_retrieval_null.rosmap.cogn_global.observed."
        + field
        for field in ("spearman_c_q_vs_y", "p", "p_bh")
    }
    # 4 units survive, so the applicable clause is the constant-vector one, and the
    # floor support of a record that carries none must not be invented.
    reason = bad[0]["reason"]
    assert "constant vector" in reason
    assert "floor_n_used" not in reason


def test_fold_checkpoint_path_matches_the_deployed_layout():
    assert driver.fold_checkpoint_path(Path("/run"), 3) == Path(
        "/run/_fold_checkpoints/fold3.pkl"
    )


def test_driver_refuses_a_fold_checkpoint_from_another_run(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = driver.fold_checkpoint_path(rosmap_root, 1)
    payload = pickle.loads(path.read_bytes())
    payload["fingerprint"]["top_k"] = 500
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError, match="top_k"):
        driver.build_summary(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_driver_refuses_a_payload_whose_own_readout_it_cannot_reproduce(tmp_path):
    """The retrieval null must attach to the number Task B1 published, not another one."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(rosmap_root, "target", "renormalize", 1.0, None)
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["views"][driver.LAST_LAYER]["primary_retrieval"]["cogn_global"][
        "spearman_c_q_vs_y"
    ] = 0.99
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="primary_retrieval"):
        driver.build_summary(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_driver_refuses_inputs_that_declare_different_context_covariates(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC")
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["context_covariates"] = ["cogn_global"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="context_covariates"):
        driver.build_summary(_args(tmp_path, roots=(rosmap_root, seaad_root)))


def test_a_truncated_npz_is_recorded_as_corrupt_rather_than_raising(tmp_path):
    """A half-written npz is the likeliest partial-write artifact under this layout."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC")
        / "donor_attention.npz"
    )
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) // 2])
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    assert any(str(path) in entry for entry in summary["corrupt_inputs"])
    records = summary["results"][driver.arm_key("target", "renormalize", 1.0)][
        driver.LAST_LAYER
    ]["influence_concordance"]["rosmap_vs_region"]
    assert set(records) == {"MTG"}


def test_a_control_reproducing_the_same_unlabelled_donors_is_usable(tmp_path):
    """NaN in the same positions is what a CORRECT control looks like, not a mismatch.

    The control permutes CONTEXT labels and cannot change a query's outcome, so a donor
    with no cognitive value stays unlabelled in both runs. A NaN-naive comparison reads
    that as a difference and drops every SEA-AD control cell.
    """
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    cells = driver.load_all_cells(args, [], [])
    control_cells = driver.load_all_control_cells(args, [], [])
    seaad_key = ("DFC", "target", "renormalize", 1.0)
    assert np.isnan(cells[seaad_key]["arrays"]["y_q"]).any()
    assert np.array_equal(
        cells[seaad_key]["arrays"]["y_q"], control_cells[seaad_key]["arrays"]["y_q"]
    ) is False   # the NaN-naive comparison this guard must NOT use
    missing: list[str] = []
    usable = driver.usable_control_cells(
        control_cells, cells, list(_FIXTURE_COVARIATES), missing
    )
    assert seaad_key in usable
    assert usable.keys() == control_cells.keys()
    assert missing == []


def test_a_control_whose_query_outcome_really_moved_is_dropped_with_a_readable_reason(
    tmp_path,
):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC", True)
        / "donor_attention.npz"
    )
    arrays = dict(np.load(path, allow_pickle=True))
    arrays["y_q"] = arrays["y_q"].copy()
    arrays["y_q"][0] = 0.5
    np.savez(path, **arrays)
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    missing: list[str] = []
    usable = driver.usable_control_cells(
        driver.load_all_control_cells(args, [], []),
        driver.load_all_cells(args, [], []),
        list(_FIXTURE_COVARIATES),
        missing,
    )
    assert ("DFC", "target", "renormalize", 1.0) not in usable
    assert len(missing) == 1
    # Self-diagnosing: the position and both values, not a bare "differs".
    assert "y_q differs" in missing[0]
    assert "index 0" in missing[0]
    assert "0.5" in missing[0]


def test_a_control_on_a_different_context_donor_set_is_dropped(tmp_path):
    """The paired interval needs one shared donor index, so a moved context is fatal to it."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC", True)
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    influence = payload["views"]["rollout"]["donor_influence"]
    influence["R9999"] = influence.pop(_FIXTURE_DONORS[0])
    path.write_text(json.dumps(payload))
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    missing: list[str] = []
    usable = driver.usable_control_cells(
        driver.load_all_control_cells(args, [], []),
        driver.load_all_cells(args, [], []),
        list(_FIXTURE_COVARIATES),
        missing,
    )
    assert ("DFC", "target", "renormalize", 1.0) not in usable
    assert "rollout context-donor set" in missing[0]


def test_a_control_arm_with_no_observed_twin_is_dropped(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    cell = _deployed_cell_dir(seaad_root, "target", "renormalize", 1.0, "DFC")
    (cell / "donor_attention.json").unlink()
    (cell / "donor_attention.npz").unlink()
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    missing: list[str] = []
    usable = driver.usable_control_cells(
        driver.load_all_control_cells(args, [], []),
        driver.load_all_cells(args, [], []),
        list(_FIXTURE_COVARIATES),
        missing,
    )
    assert ("DFC", "target", "renormalize", 1.0) not in usable
    assert any("no observed arm" in entry for entry in missing)


def test_a_control_tree_scored_on_other_covariates_is_dropped_not_fatal(tmp_path):
    """The control is a later-landing rider; a mismatched one must not fail the run."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    path = (
        _deployed_cell_dir(rosmap_root, "target", "renormalize", 1.0, None, True)
        / "donor_attention.json"
    )
    payload = json.loads(path.read_text())
    payload["context_covariates"] = ["cogn_global"]
    path.write_text(json.dumps(payload))
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    assert summary["n_arms_reported"] == 12
    assert summary["context_covariates"] == list(_FIXTURE_COVARIATES)
    assert any("context_covariates" in entry for entry in summary["missing_inputs"])
    contrast = summary["results"][driver.arm_key("target", "renormalize", 1.0)][
        driver.LAST_LAYER
    ]["negative_control_contrast"]
    assert contrast["status"].startswith("unavailable")


def test_a_region_missing_fold_checkpoints_is_named_in_the_fold_matched_block(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    shutil.rmtree(seaad_root / "MTG" / "_fold_checkpoints")
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            block = view_block["peakedness_fold_matched"]
            assert block["status"] == "ok"
            assert block["regions_unavailable"] == ["MTG"]
            for quantity_block in block["comparisons"].values():
                for layer_block in quantity_block.values():
                    assert set(layer_block) == {"DFC"}


def test_driver_records_missing_fold_checkpoints_instead_of_raising(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    shutil.rmtree(rosmap_root / "_fold_checkpoints")
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    assert any("_fold_checkpoints" in path for path in summary["missing_inputs"])
    for arm_block in summary["results"].values():
        for view_block in arm_block.values():
            block = view_block["peakedness_fold_matched"]
            assert block["status"].startswith("unavailable")
            assert block["comparisons"] == {}
            assert block["regions_unavailable"] == list(_FIXTURE_REGIONS)


def test_redundancy_block_counts_the_cells_actually_reported(tmp_path):
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    for root, region in ((rosmap_root, None), *((seaad_root, r) for r in _FIXTURE_REGIONS)):
        cell = _deployed_cell_dir(root, "target", "renormalize", 0.5, region)
        (cell / "donor_attention.json").unlink()
        (cell / "donor_attention.npz").unlink()
    summary, _nulls = driver.build_summary(
        _args(tmp_path, roots=(rosmap_root, seaad_root))
    )
    block = summary["redundant_arms"]
    assert summary["n_arms_reported"] == 11
    assert block["n_cells_reported"] == 11 * len(driver.ATTENTION_VIEWS)
    groups = {(g["column_reduction"], g["donor_mass"]): g for g in block["collapsed"]}
    assert groups[("target", "renormalize")]["rollout_alphas"] == [0.0, 1.0]
    assert block["n_distinct_cells"] == block["n_cells_reported"] - sum(
        g["n_cells_reported"] - 1 for g in block["collapsed"]
    )


def test_each_region_record_owns_its_pooling_block(tmp_path):
    """A shared dict would make one region's edit rewrite every other region's record."""
    rosmap_root, seaad_root = _build_inputs(tmp_path)
    args = _args(tmp_path, roots=(rosmap_root, seaad_root))
    cells = driver.load_all_cells(args, [], [])
    arm = ("target", "renormalize", 1.0)
    block, _nulls = driver.influence_block(
        cells[("rosmap", *arm)],
        {region: cells[(region, *arm)] for region in _FIXTURE_REGIONS},
        driver.LAST_LAYER,
        n_perm=1000,
        seed=42,
        n_boot=50,
    )
    records = block["rosmap_vs_region"]
    assert (
        records["DFC"]["rosmap_pooling"] is not records["MTG"]["rosmap_pooling"]
    )
