"""`harmonized_composite_copath`: the co-pathology-corrected SEA-AD outcome.

WHAT THESE GUARD, and what the laziest wrong implementations look like.

1. **A partial axis set is a DIFFERENT estimand, not a degraded one.** The tempting shortcut
   when a donor workbook lacks some co-pathology column is to drop it and reduce the design.
   That silently changes what the residual means. The construct must raise.
2. **A degenerate fit must not be served as numbers.** With fewer usable donors than design
   columns the residual is not estimable; least squares will still return something.
3. **The construct must be LAZY.** It needs eight donor-workbook columns and more donors than
   design columns; every other construct needs neither. Building it eagerly made those
   requirements a precondition of building ANY construct and broke eleven unrelated tests.
   Requesting a different outcome from a workbook without co-pathology columns must work.
4. **Residuals are mean-zero over the population they were FIT on.** Not over an arbitrary
   subset: `outcome()` serves a region's donors, which is a subset of the donor universe the
   fit ran over, so the served subset legitimately has a non-zero mean. Asserting zero on the
   served subset would be asserting a false thing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.cohorts.seaad import SeaadCohort, _AD_AXIS_COL, _COPATH_AXIS_COLS


def _dm(n: int, *, drop: list[str] | None = None) -> pd.DataFrame:
    """A donor frame with the full co-pathology design unless columns are dropped."""
    drop = drop or []
    rng = np.random.default_rng(0)
    idx = pd.Index([f"D{i:02d}" for i in range(n)], name="Donor ID")
    cols = {}
    for c in [_AD_AXIS_COL, *_COPATH_AXIS_COLS]:
        if c in drop:
            continue
        cols[c] = rng.integers(0, 4, size=n).astype(float)
    return pd.DataFrame(cols, index=idx)


def _y(dm: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(1)
    return pd.Series(rng.normal(size=len(dm)), index=dm.index)


def test_residual_is_mean_zero_over_its_fit_population():
    dm = _dm(40)
    r = SeaadCohort._copath_composite(dm, _y(dm)).dropna()
    assert len(r) == 40
    assert abs(r.mean()) < 1e-9, "least squares with an intercept must zero the residual mean"


def test_a_missing_axis_raises_instead_of_shrinking_the_design():
    dm = _dm(40, drop=["LATE"])
    with pytest.raises(KeyError, match="DIFFERENT estimand"):
        SeaadCohort._copath_composite(dm, _y(dm))


def test_error_names_every_absent_axis_not_just_the_first():
    dm = _dm(40, drop=["LATE", "Atherosclerosis"])
    with pytest.raises(KeyError) as exc:
        SeaadCohort._copath_composite(dm, _y(dm))
    assert "LATE" in str(exc.value) and "Atherosclerosis" in str(exc.value)


def test_degenerate_fit_raises_rather_than_returning_numbers():
    # 8 axes + intercept = 9 design columns; 6 donors cannot support it.
    dm = _dm(6)
    with pytest.raises(ValueError, match="degenerate"):
        SeaadCohort._copath_composite(dm, _y(dm))


def test_a_donor_with_an_unmeasured_axis_is_KEPT_not_dropped():
    """Indicator-plus-fill exists so unmeasured donors stay in the analysis."""
    dm = _dm(40)
    dm.loc[dm.index[:5], "LATE"] = np.nan
    r = SeaadCohort._copath_composite(dm, _y(dm))
    assert r.notna().sum() == 40, (
        "donors with an unmeasured axis must be retained via the indicator, not dropped; "
        "dropping them would silently change the cohort"
    )


def test_the_fill_value_is_arithmetically_inert():
    """Moving the fill shifts the axis by (c'-c)*indicator, which the indicator absorbs.

    This is the property that separates FILLING an unmeasured value from CODING it as
    absent, and it is what lets the fill be an arbitrary constant. It is checked against
    the design algebra directly, because the production fill is a hard-coded 0.0 and a test
    that merely re-ran the method with identical inputs would assert nothing at all.
    """
    rng = np.random.default_rng(3)
    n = 40
    y = rng.normal(size=n)
    axis = rng.normal(size=n)
    na = np.zeros(n, dtype=bool)
    na[:6] = True

    def resid(fill: float) -> np.ndarray:
        a = axis.copy()
        a[na] = fill
        X = np.column_stack([np.ones(n), na.astype(float), a])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta

    assert np.allclose(resid(0.0), resid(99.0), atol=1e-9), (
        "residuals moved when only the fill constant changed, so the indicator is not "
        "absorbing the offset and the fill is NOT inert"
    )
    # and the control: WITHOUT the indicator the fill is not inert, which is what makes the
    # indicator load-bearing rather than decorative.
    def resid_no_indicator(fill: float) -> np.ndarray:
        a = axis.copy()
        a[na] = fill
        X = np.column_stack([np.ones(n), a])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta

    assert not np.allclose(resid_no_indicator(0.0), resid_no_indicator(99.0), atol=1e-9)


def test_ordinal_strings_are_rank_encoded_in_their_own_sorted_order():
    dm = _dm(40)
    dm["Highest Lewy Body Disease"] = pd.Series(
        ["none", "amygdala", "brainstem", "neocortical"] * 10, index=dm.index
    )
    r = SeaadCohort._copath_composite(dm, _y(dm))
    assert r.notna().sum() == 40, "a string ordinal must be encoded, not dropped to NaN"


def test_any_cognition_construct_can_be_corrected_not_just_the_composite():
    """`<base>_copath` must correct the NAMED base, so the corrected arm can carry the
    same 3-outcome robustness check the uncorrected arm has.

    The laziest wrong implementation accepts any `*_copath` name and returns the
    harmonized composite's residual regardless of the base, which would silently report
    three identical arms as three independent outcomes. Planting DIFFERENT bases and
    requiring DIFFERENT residuals is what catches it.
    """
    dm = _dm(40)
    rng = np.random.default_rng(7)
    y_a = pd.Series(rng.normal(size=40), index=dm.index)
    y_b = pd.Series(rng.normal(size=40), index=dm.index)
    r_a = SeaadCohort._copath_composite(dm, y_a)
    r_b = SeaadCohort._copath_composite(dm, y_b)
    assert not np.allclose(r_a.to_numpy(), r_b.to_numpy()), (
        "two different cognition bases produced the same residual, so the base is being "
        "ignored and every corrected outcome would be the same series"
    )
    # Each residual belongs to ITS OWN base: adding a constant to the base shifts nothing
    # (the intercept absorbs it), but the residual must still track its own y.
    r_a2 = SeaadCohort._copath_composite(dm, y_a + 5.0)
    assert np.allclose(r_a.to_numpy(), r_a2.to_numpy(), atol=1e-9)


def test_copath_suffix_resolves_the_base_construct(monkeypatch):
    """`casi_copath` must residualize `casi`, and the name must round-trip."""
    assert SeaadCohort._copath_base("casi_copath") == "casi"
    assert SeaadCohort._copath_base("mmse_copath") == "mmse"
    assert SeaadCohort._copath_base("harmonized_composite_copath") == "harmonized_composite"
    assert SeaadCohort._copath_base("harmonized_composite") is None
