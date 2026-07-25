import re

import numpy as np
import pytest

from src.analysis.whole_model.fold_ensemble import (
    ABSFIRST_ESTIMAND,
    INPUT_SHUFFLE_NONE,
    PRIMARY_ESTIMAND,
    average_over_folds,
    average_rows_over_folds,
    collapse_or_concat,
    stamp_fold_ensemble,
    stamp_provenance,
)


def test_averages_each_donor_across_folds():
    per_fold = {
        0: {"D1": np.array([1.0, 3.0]), "D2": np.array([2.0, 4.0])},
        1: {"D1": np.array([3.0, 5.0]), "D2": np.array([4.0, 6.0])},
    }
    out = average_over_folds(per_fold)
    np.testing.assert_allclose(out["D1"], [2.0, 4.0])
    np.testing.assert_allclose(out["D2"], [3.0, 5.0])


def test_donor_missing_from_one_fold_raises():
    """A partial roster means the SEA-AD forward did not run full-roster; that is a
    wiring error, not something to silently average over a smaller denominator."""
    per_fold = {0: {"D1": np.array([1.0])}, 1: {}}
    with pytest.raises(ValueError, match=r"fold 1 is missing 1 donor\(s\).*'D1'"):
        average_over_folds(per_fold)


def test_nan_in_any_fold_propagates_not_silently_dropped():
    """np.nanmean would hide a degenerate fold behind the folds that survived it, so
    the reported mean would rest on a smaller denominator than the one claimed."""
    per_fold = {0: {"D1": np.array([1.0])}, 1: {"D1": np.array([np.nan])}}
    out = average_over_folds(per_fold)
    assert np.isnan(out["D1"]).all()


def test_shape_mismatch_across_folds_raises():
    per_fold = {0: {"D1": np.array([1.0, 2.0])}, 1: {"D1": np.array([1.0])}}
    with pytest.raises(ValueError, match=r"donor D1 .*shape"):
        average_over_folds(per_fold)


def test_single_fold_is_identity():
    per_fold = {0: {"D1": np.array([1.5, 2.5])}}
    np.testing.assert_allclose(average_over_folds(per_fold)["D1"], [1.5, 2.5])


def test_empty_input_raises():
    with pytest.raises(ValueError, match="per_fold is empty"):
        average_over_folds({})


def test_folds_carrying_no_donors_raise():
    """Folds that exist but hold no donors are an empty input too: the missing-donor
    guard cannot fire on an empty roster, so the call would otherwise return {}."""
    with pytest.raises(ValueError, match="no donors"):
        average_over_folds({0: {}})


def test_donor_present_in_only_one_fold_raises_rather_than_intersecting():
    per_fold = {
        0: {"D1": np.array([1.0]), "D2": np.array([2.0])},
        1: {"D1": np.array([3.0])},
    }
    with pytest.raises(ValueError, match="D2"):
        average_over_folds(per_fold)


def test_missing_donor_list_is_capped_in_the_message():
    donors = {f"D{i:02d}": np.array([1.0]) for i in range(15)}
    with pytest.raises(ValueError, match="and 5 more"):
        average_over_folds({0: donors, 1: {}})


def test_output_donor_order_is_sorted_not_insertion_order():
    per_fold = {
        0: {"D3": np.array([3.0]), "D1": np.array([1.0]), "D2": np.array([2.0])},
        1: {"D2": np.array([2.0]), "D3": np.array([3.0]), "D1": np.array([1.0])},
    }
    out = average_over_folds(per_fold)
    assert list(out) == sorted(out)
    assert list(out) == ["D1", "D2", "D3"]


def test_five_folds_are_taken_in_sorted_order():
    """Fold order must come from sorting, not from how the driver happened to pack the
    folds, so the ensemble and its error messages are reproducible."""
    per_fold = {
        2: {"D1": np.array([3.0])},
        0: {"D1": np.array([1.0])},
        4: {"D1": np.array([5.0])},
        1: {"D1": np.array([2.0])},
        3: {"D1": np.array([4.0])},
    }
    np.testing.assert_allclose(average_over_folds(per_fold)["D1"], [3.0])

    ragged = dict(per_fold)
    ragged[2] = {"D1": np.array([3.0, 3.0])}
    with pytest.raises(ValueError, match=re.escape("[0, 1, 2, 3, 4]")):
        average_over_folds(ragged)


def test_zero_d_score_raises_naming_the_donor():
    """A scalar or None coerces to a 0-d array, silently standing in for a whole score
    vector and reading exactly like a legitimately NaN one."""
    expected = re.escape("donor D1 has a 0-d score in fold(s) [1]")

    scalar = {0: {"D1": np.array([1.0])}, 1: {"D1": 2.0}}
    with pytest.raises(ValueError, match=expected):
        average_over_folds(scalar)

    none_score = {0: {"D1": np.array([1.0])}, 1: {"D1": None}}
    with pytest.raises(ValueError, match=expected):
        average_over_folds(none_score)


def test_shape_mismatch_across_donors_raises_naming_the_outlier():
    """A producer that drops a cell type for one donor is named here, rather than
    surfacing as an anonymous stack error in the caller after GPU-hours."""
    per_fold = {
        0: {
            "D1": np.array([1.0, 2.0]),
            "D2": np.array([1.0, 2.0]),
            "D3": np.array([1.0]),
        },
        1: {
            "D1": np.array([1.0, 2.0]),
            "D2": np.array([1.0, 2.0]),
            "D3": np.array([1.0]),
        },
    }
    with pytest.raises(ValueError, match="D3"):
        average_over_folds(per_fold)


def test_float32_input_returns_float64():
    """The coercion pins the RETURN dtype whatever the producer emits."""
    per_fold = {
        0: {"D1": np.array([1.0, 3.0], dtype=np.float32)},
        1: {"D1": np.array([3.0, 5.0], dtype=np.float32)},
    }
    out = average_over_folds(per_fold)
    assert out["D1"].dtype == np.float64
    np.testing.assert_allclose(out["D1"], [2.0, 4.0])


def test_inputs_are_not_mutated_and_output_is_not_a_view():
    fold_0 = np.array([1.0, 3.0])
    fold_1 = np.array([3.0, 5.0])
    out = average_over_folds({0: {"D1": fold_0}, 1: {"D1": fold_1}})
    out["D1"][0] = 999.0
    np.testing.assert_allclose(fold_0, [1.0, 3.0])
    np.testing.assert_allclose(fold_1, [3.0, 5.0])
    assert out["D1"].base is None


def test_expected_n_folds_matching_is_a_no_op():
    per_fold = {
        0: {"D1": np.array([1.0, 3.0])},
        1: {"D1": np.array([3.0, 5.0])},
    }
    np.testing.assert_allclose(
        average_over_folds(per_fold, expected_n_folds=2)["D1"],
        average_over_folds(per_fold)["D1"],
    )


def test_expected_n_folds_mismatch_raises_naming_both_counts():
    """A wholly absent fold is otherwise undetectable: 4 of 5 folds yields a clean,
    plausible mean, so a crashed or resumed run looks canonical in the outputs."""
    per_fold = {f: {"D1": np.array([float(f)])} for f in range(4)}
    with pytest.raises(ValueError, match=r"expected 5 fold.*got 4"):
        average_over_folds(per_fold, expected_n_folds=5)


def test_expected_n_folds_omitted_accepts_any_fold_count():
    for n_folds in (1, 3, 5):
        per_fold = {f: {"D1": np.array([1.0])} for f in range(n_folds)}
        np.testing.assert_allclose(average_over_folds(per_fold)["D1"], [1.0])


# --------------------------------------------------------------------------- #
# average_rows_over_folds — the ROW-KEYED adapter used by the gradient trio
# --------------------------------------------------------------------------- #
# Deliberately UNSORTED, so a reduction that preserved arrival order instead of
# sorting by donor id is caught.
_ROSTER = ["dB", "dA", "dC"]
_N_CT, _N_GENES = 2, 3


def _rows(fold: int, keys=("attributions",), dtype=np.float32, roster=None):
    """One fold's dense block dict, shaped as the attribution drivers emit it."""
    roster = list(roster if roster is not None else _ROSTER)
    n = len(roster)
    ramp = 0.1 * np.arange(_N_CT * _N_GENES).reshape(_N_CT, _N_GENES)
    out = {
        "subject_ids": np.array(roster, dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        "predictions_residual": np.array(
            [roster.index(d) + 1 + fold for d in roster], dtype=dtype
        ),
    }
    for key in keys:
        block = np.empty((n, _N_CT, _N_GENES), dtype=dtype)
        for i, donor in enumerate(roster):
            block[i] = roster.index(donor) + 1 + fold + ramp
        out[key] = block
    return out


def test_rows_adapter_averages_and_sorts():
    per_fold = {f: _rows(f) for f in range(2)}
    out = average_rows_over_folds(
        per_fold, ("attributions", "predictions_residual"), expected_n_folds=2,
    )
    assert list(out["subject_ids"]) == sorted(_ROSTER)
    ramp = 0.1 * np.arange(_N_CT * _N_GENES).reshape(_N_CT, _N_GENES)
    for i, donor in enumerate(sorted(_ROSTER)):
        np.testing.assert_allclose(
            out["attributions"][i], _ROSTER.index(donor) + 1 + 0.5 + ramp, rtol=1e-6,
        )
    # One scalar per donor per fold must survive the 0-d guard and come back 1-D.
    assert out["predictions_residual"].ndim == 1
    np.testing.assert_array_equal(out["fold"], np.full(len(_ROSTER), -1))
    assert int(out["n_folds_ensembled"]) == 2
    np.testing.assert_array_equal(out["folds_ensembled"], [0, 1])
    assert out["folds_ensembled"].dtype == np.int32


def test_rows_adapter_subject_ids_are_ids_not_row_positions():
    """The collapsed roster must be donor ids; row indices would silently 'work'."""
    per_fold = {f: _rows(f) for f in range(2)}
    out = average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)
    assert [str(s) for s in out["subject_ids"]] == ["dA", "dB", "dC"]
    assert all(isinstance(s, str) for s in out["subject_ids"])


def test_rows_adapter_preserves_input_dtype():
    per_fold = {f: _rows(f, dtype=np.float32) for f in range(2)}
    out = average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)
    assert out["attributions"].dtype == np.float32


def test_rows_adapter_rejects_dtype_disagreement_across_folds():
    """float32 + float64 would promote silently and defeat the write-back cast."""
    per_fold = {0: _rows(0, dtype=np.float32), 1: _rows(1, dtype=np.float64)}
    with pytest.raises(ValueError, match="different dtype in different folds"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_rejects_integer_scores():
    """Writing a float64 mean back to int would floor every row, up to 0.5 off."""
    per_fold = {f: _rows(f, dtype=np.int32) for f in range(2)}
    with pytest.raises(ValueError, match="non-floating dtype"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_rejects_wrong_fold_count():
    per_fold = {f: _rows(f) for f in range(2)}
    with pytest.raises(ValueError, match=r"expected 5 fold\(s\) to ensemble"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=5)


def test_rows_adapter_rejects_duplicate_donor():
    per_fold = {f: _rows(f) for f in range(2)}
    per_fold[1]["subject_ids"] = np.array(["dA", "dA", "dC"], dtype=object)
    with pytest.raises(ValueError, match="more than once"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_rejects_empty_array_keys():
    per_fold = {f: _rows(f) for f in range(2)}
    with pytest.raises(ValueError, match="array_keys is empty"):
        average_rows_over_folds(per_fold, (), expected_n_folds=2)


def test_rows_adapter_rejects_duplicate_array_key():
    per_fold = {f: _rows(f) for f in range(2)}
    with pytest.raises(ValueError, match="array_keys repeats"):
        average_rows_over_folds(
            per_fold, ("attributions", "attributions"), expected_n_folds=2,
        )


def test_rows_adapter_rejects_reserved_array_key():
    """A reserved key would be collapsed correctly and then silently overwritten."""
    per_fold = {f: _rows(f, keys=("attributions",)) for f in range(2)}
    with pytest.raises(ValueError, match="reserved output key"):
        average_rows_over_folds(per_fold, ("fold",), expected_n_folds=2)


def test_rows_adapter_rejects_row_count_mismatch():
    per_fold = {f: _rows(f) for f in range(2)}
    per_fold[1]["attributions"] = per_fold[1]["attributions"][:2]
    with pytest.raises(ValueError, match=r"row\(s\) but"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_rejects_zero_d_value_naming_the_key():
    """A 0-d value must not surface as a bare IndexError from the row-count check."""
    per_fold = {f: _rows(f) for f in range(2)}
    per_fold[1]["attributions"] = np.float32(1.0)
    with pytest.raises(ValueError, match="is 0-d in fold"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_rank_mismatch_names_the_offending_fold():
    per_fold = {f: _rows(f) for f in range(2)}
    per_fold[1]["attributions"] = np.zeros(len(_ROSTER), dtype=np.float32)
    with pytest.raises(ValueError, match=r"rank by fold \{0: 3, 1: 1\}"):
        average_rows_over_folds(per_fold, ("attributions",), expected_n_folds=2)


def test_rows_adapter_errors_carry_the_caller_context():
    per_fold = {f: _rows(f) for f in range(2)}
    with pytest.raises(ValueError, match=r"\[cohort=seaad region=MTG\]"):
        average_rows_over_folds(
            per_fold, ("attributions",), expected_n_folds=5,
            context="cohort=seaad region=MTG",
        )


def test_per_fold_transform_gives_abs_first_not_abs_of_mean():
    """Opposite-sign folds: mean(|a|,|b|) survives, |mean(a,b)| cancels to zero."""
    signed = {
        0: {"subject_ids": np.array(["dA"], dtype=object),
            "fold": np.zeros(1, dtype=np.int32),
            "attributions": np.array([[[2.0, -4.0]]], dtype=np.float32)},
        1: {"subject_ids": np.array(["dA"], dtype=object),
            "fold": np.ones(1, dtype=np.int32),
            "attributions": np.array([[[-2.0, -6.0]]], dtype=np.float32)},
    }
    primary = average_rows_over_folds(
        signed, ("attributions",), expected_n_folds=2,
    )["attributions"]
    abs_first = average_rows_over_folds(
        signed, ("attributions",), expected_n_folds=2, per_fold_transform=np.abs,
    )["attributions"]
    np.testing.assert_allclose(primary[0], [[0.0, -5.0]], rtol=1e-6)
    np.testing.assert_allclose(abs_first[0], [[2.0, 5.0]], rtol=1e-6)
    # The estimands genuinely differ where the folds disagree in sign.
    assert not np.allclose(np.abs(primary), abs_first)


# --------------------------------------------------------------------------- #
# collapse_or_concat + stamp_fold_ensemble
# --------------------------------------------------------------------------- #
def test_collapse_or_concat_concatenates_in_the_given_fold_order():
    """Rows follow the CALLER'S fold sequence, not sorted fold or donor order.

    ``folds`` here is deliberately NOT ascending, and the donor ids descend as
    the fold index ascends. With an ascending ``folds`` the contract is
    unfalsifiable: iterating ``sorted(per_fold)`` instead would give the same
    answer, so the assertion could not see the difference.
    """
    per_fold = {f: _rows(f, roster=[f"d{4 - f}a"]) for f in range(5)}
    given = [3, 1, 0, 4, 2]
    assert given != sorted(given)
    rows = collapse_or_concat(
        per_fold, given, ("attributions",), ensemble=False,
    )
    expected = ["d1a", "d3a", "d4a", "d0a", "d2a"]
    assert expected != sorted(expected)
    assert [str(s) for s in rows.arrays["subject_ids"]] == expected
    # The fold column follows the same sequence, so a consumer can still map a
    # row back to the fold that produced it.
    np.testing.assert_array_equal(rows.arrays["fold"], given)
    assert rows.n_folds_ensembled is None
    assert rows.folds_ensembled is None


def test_collapse_or_concat_collapses_when_ensembling():
    per_fold = {f: _rows(f) for f in range(2)}
    rows = collapse_or_concat(
        per_fold, [0, 1], ("attributions",), ensemble=True,
    )
    assert [str(s) for s in rows.arrays["subject_ids"]] == sorted(_ROSTER)
    np.testing.assert_array_equal(rows.arrays["fold"], np.full(len(_ROSTER), -1))
    n_folds, fold_ids = rows.require_stamps()
    assert int(n_folds) == 2
    np.testing.assert_array_equal(fold_ids, [0, 1])
    # The stamps must NOT leak into the arrays a caller writes as scores.
    assert set(rows.arrays) == {"subject_ids", "attributions", "fold"}


def test_stamp_fold_ensemble_refuses_concatenated_rows():
    per_fold = {f: _rows(f, roster=[f"d{f}a"]) for f in range(2)}
    rows = collapse_or_concat(
        per_fold, [0, 1], ("attributions",), ensemble=False,
    )
    with pytest.raises(ValueError, match="were concatenated, not fold-ensembled"):
        stamp_fold_ensemble({}, rows)


def test_stamp_fold_ensemble_records_count_and_ids():
    """SEA-AD-only keys. Run mode and cohort belong to stamp_provenance."""
    per_fold = {0: _rows(0)}
    rows = collapse_or_concat(per_fold, [0], ("attributions",), ensemble=True)
    summary: dict = {}
    stamp_fold_ensemble(summary, rows)
    assert summary == {
        "fold_ensembled": True,
        "n_folds_ensembled": 1,
        "folds_ensembled": [0],
    }


def test_stamp_provenance_seaad_keeps_region():
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="MTG", smoke=False,
                     estimand=PRIMARY_ESTIMAND)
    assert summary == {
        "cohort": "seaad",
        "region": "MTG",
        "input_shuffle": "none",
        "shuffle_seed_rule": None,
        "smoke": False,
        "estimand": "signed_mean_then_abs",
    }


def test_stamp_provenance_nulls_region_off_seaad():
    """--region is accepted but documented as ignored on rosmap, so a stray flag
    must not stamp a region onto an artifact that has none."""
    summary: dict = {}
    stamp_provenance(summary, cohort="rosmap", region="MTG", smoke=True,
                     estimand=ABSFIRST_ESTIMAND)
    assert summary["region"] is None
    assert summary["cohort"] == "rosmap"
    assert summary["smoke"] is True
    assert summary["estimand"] == "abs_first"


def test_stamp_provenance_writes_shuffle_keys_on_an_observed_arm():
    """The floor keys exist BEFORE any shuffle arm does, so the shuffle task
    changes a value rather than introducing a key a consumer must tolerate."""
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="DFC", smoke=False,
                     estimand=PRIMARY_ESTIMAND)
    assert summary["input_shuffle"] == INPUT_SHUFFLE_NONE == "none"
    assert summary["shuffle_seed_rule"] is None
