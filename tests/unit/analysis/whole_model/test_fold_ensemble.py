import re

import numpy as np
import pytest

from src.analysis.whole_model.fold_ensemble import average_over_folds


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
