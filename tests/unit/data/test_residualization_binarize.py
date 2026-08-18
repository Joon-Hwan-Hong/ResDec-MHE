"""Guards for present/absent binarisation and missingness indicators.

Sparse pathology axes enter the co-pathology resilience target as PRESENT/ABSENT rather than as
continuous burden: fitting a slope through a variable that is zero for 92% of subjects (hippocampal
sclerosis) estimates a stage effect from almost no staged cases.

The missing-value policy is REQUIRED and has no default, because the two policies bias in opposite
directions and the operator's ruling is binding: **"unmeasured is not the same as absent."** Evidenced
on this cohort, subjects whose ``dlbdx`` was never measured have median cognition -1.656 against -0.474
for those genuinely staged zero (n = 19 against 402, Mann-Whitney p = 0.000), so coding them absent is
not neutral in either direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.residualization import (
    apply_residual,
    binarize_axes,
    fit_pathology_residual,
    missingness_indicators,
)


# ---------------------------------------------------------------------------
# binarize_axes
# ---------------------------------------------------------------------------

def test_binarize_maps_any_positive_stage_to_one() -> None:
    """A 0-3 ordinal becomes present/absent. Stage 1 and stage 3 are BOTH present."""
    df = pd.DataFrame({"dlbdx": [0.0, 1.0, 2.0, 3.0]})
    out = binarize_axes(df, ["dlbdx"], missing="nan")
    assert out["dlbdx_bin"].tolist() == [0.0, 1.0, 1.0, 1.0]


def test_binarize_requires_an_explicit_missing_policy() -> None:
    """No default. Silently choosing absent-vs-nan is the bias this guards against."""
    df = pd.DataFrame({"dlbdx": [0.0, np.nan]})
    with pytest.raises(TypeError):
        binarize_axes(df, ["dlbdx"])  # type: ignore[call-arg]


def test_binarize_nan_policy_keeps_nan_so_the_subject_is_not_assumed_unaffected() -> None:
    df = pd.DataFrame({"dlbdx": [0.0, np.nan, 2.0]})
    out = binarize_axes(df, ["dlbdx"], missing="nan")["dlbdx_bin"].tolist()
    assert out[0] == 0.0
    assert np.isnan(out[1])
    assert out[2] == 1.0


def test_binarize_absent_policy_exists_but_must_be_asked_for() -> None:
    df = pd.DataFrame({"dlbdx": [np.nan]})
    assert binarize_axes(df, ["dlbdx"], missing="absent")["dlbdx_bin"].tolist() == [0.0]


def test_binarize_refuses_an_unknown_missing_policy() -> None:
    with pytest.raises(ValueError, match="missing"):
        binarize_axes(pd.DataFrame({"dlbdx": [0.0]}), ["dlbdx"], missing="zero")


def test_binarize_refuses_an_absent_column_rather_than_inventing_one() -> None:
    with pytest.raises(KeyError, match="not_a_column"):
        binarize_axes(pd.DataFrame({"dlbdx": [0.0]}), ["not_a_column"], missing="nan")


def test_binarize_does_not_mutate_the_input_frame() -> None:
    df = pd.DataFrame({"dlbdx": [0.0, 2.0]})
    before = df.copy()
    binarize_axes(df, ["dlbdx"], missing="nan")
    pd.testing.assert_frame_equal(df, before)


def test_binarize_treats_negative_codes_as_absent_not_present() -> None:
    """A negative sentinel must not become 'present' via a truthiness check."""
    df = pd.DataFrame({"dlbdx": [-1.0, 0.0, 1.0]})
    assert binarize_axes(df, ["dlbdx"], missing="nan")["dlbdx_bin"].tolist() == [0.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# missingness_indicators
# ---------------------------------------------------------------------------

def test_indicator_is_one_exactly_where_the_axis_is_unrecorded() -> None:
    df = pd.DataFrame({"tdp_st4": [0.0, np.nan, 3.0]})
    out = missingness_indicators(df, ["tdp_st4"], fill=0.0)
    assert out["tdp_st4_missing"].tolist() == [0.0, 1.0, 0.0]


def test_indicator_is_emitted_only_for_axes_that_actually_have_missing() -> None:
    """An all-observed axis must not get a constant-zero column: it is collinear with the
    intercept and adds a rank-deficient column to the residualisation design."""
    df = pd.DataFrame({"a": [0.0, 1.0], "b": [0.0, np.nan]})
    out = missingness_indicators(df, ["a", "b"], fill=0.0)
    assert "a_missing" not in out.columns
    assert "b_missing" in out.columns


def test_indicator_names_are_returned_so_the_caller_can_build_the_axis_list() -> None:
    df = pd.DataFrame({"a": [0.0, np.nan], "b": [1.0, 2.0]})
    out, names = missingness_indicators(df, ["a", "b"], fill=0.0, return_names=True)
    assert names == ["a_missing"]
    assert "a_missing" in out.columns


def test_indicator_does_not_mutate_the_input_frame() -> None:
    df = pd.DataFrame({"a": [0.0, np.nan]})
    before = df.copy()
    missingness_indicators(df, ["a"], fill=0.0)
    pd.testing.assert_frame_equal(df, before)


def test_indicator_refuses_an_absent_column() -> None:
    with pytest.raises(KeyError, match="nope"):
        missingness_indicators(pd.DataFrame({"a": [0.0]}), ["nope"], fill=0.0)


# ---------------------------------------------------------------------------
# The FILL, which is what makes the indicator method actually keep the subjects
# ---------------------------------------------------------------------------

def test_the_axis_has_no_missing_left_after_the_indicator_is_added() -> None:
    """The defect this exists for, MEASURED on the real 516 before the fill was added: an
    indicator alone left the axis NaN, ``fit_pathology_residual`` dropna'd those rows, and the
    construction that advertises n = 516 delivered n = 468. The indicators were then constant
    zero within the fit sample, so the design also carried six degenerate columns. An indicator
    without a fill is complete-case analysis wearing an indicator's label."""
    df = pd.DataFrame({"a": [0.0, np.nan, 2.0]})
    out = missingness_indicators(df, ["a"], fill=0.0)
    assert not out["a"].isna().any()
    assert out["a"].tolist() == [0.0, 0.0, 2.0]


def test_fill_is_required_and_has_no_default() -> None:
    """Same discipline as the missing policy: a value that enters the design matrix is named by
    the caller, never assumed."""
    df = pd.DataFrame({"a": [0.0, np.nan]})
    with pytest.raises(TypeError):
        missingness_indicators(df, ["a"])  # type: ignore[call-arg]


def test_every_subject_survives_the_fit_which_is_the_whole_point() -> None:
    rng = np.random.default_rng(0)
    n = 200
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    y = 0.7 * a - 0.4 * b + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"a": a, "b": b, "cogn": y})
    df.loc[:19, "a"] = np.nan  # 20 unmeasured on axis a

    out, names = missingness_indicators(df, ["a", "b"], fill=0.0, return_names=True)
    fit = fit_pathology_residual(out, target="cogn", axes=["a", "b"] + names)
    assert fit["n_train"] == n, "indicator-only must keep every subject, not drop the unmeasured"
    resid = apply_residual(out, target="cogn", fit=fit)
    assert not np.isnan(resid).any()


def test_the_fill_VALUE_is_absorbed_by_the_indicator_and_changes_nothing_real() -> None:
    """This is why filling is not 'coding unmeasured as absent'.

    Changing the fill from c to c' shifts the axis column by (c' - c) times the indicator, which
    is itself a column of the design, so the fill is an invertible reparameterisation: the fitted
    values, every residual, and the coefficient on the axis are unchanged, and only the
    indicator's own coefficient moves to absorb the offset. The unmeasured subjects are therefore
    predicted by their own level, exactly as the operator's ruling requires.

    Tolerance rather than equality because the two designs are numerically different matrices
    through the same least-squares solve, so this is a reassociation, not pure code motion.
    """
    rng = np.random.default_rng(1)
    n = 300
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    y = 0.7 * a - 0.4 * b + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"a": a, "b": b, "cogn": y})
    df.loc[:29, "a"] = np.nan

    fits, resids = {}, {}
    for c in (0.0, 99.0):
        out, names = missingness_indicators(df, ["a", "b"], fill=c, return_names=True)
        fits[c] = fit_pathology_residual(out, target="cogn", axes=["a", "b"] + names)
        resids[c] = apply_residual(out, target="cogn", fit=fits[c])

    np.testing.assert_allclose(resids[0.0], resids[99.0], atol=1e-8,
                               err_msg="the fill must not change any subject's residual")
    for axis in ("a", "b"):
        assert abs(fits[0.0]["beta"][axis] - fits[99.0]["beta"][axis]) < 1e-8, \
            f"the fill must not change the coefficient on {axis}"
    # And the absorption is visible: the indicator's own coefficient is what moved.
    assert abs(fits[0.0]["beta"]["a_missing"] - fits[99.0]["beta"]["a_missing"]) > 1.0
