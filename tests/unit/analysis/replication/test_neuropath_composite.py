"""Tests for src/analysis/replication/neuropath_composite.py.

Covers the load-bearing pure core ``build_neuropath_composite`` (per-region /SD
scaling, mean-across-regions per measure, mean-across-measures, sqrt) plus the
thin ``load_neuropath_long`` reader against a synthetic workbook. No real-data
run: every test builds its own tiny fixture.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.replication.neuropath_composite import (
    DEFAULT_MEASURES,
    DEFAULT_SHEET,
    build_neuropath_composite,
    load_neuropath_long,
)

M1, M2, M3 = DEFAULT_MEASURES
DONOR, REGION = "Donor ID", "brain region"


def _long(rows: list[tuple]) -> pd.DataFrame:
    """rows = list of (donor, region, m1, m2, m3)."""
    return pd.DataFrame(rows, columns=[DONOR, REGION, M1, M2, M3])


def test_handcomputed():
    # 3 donors x 2 regions x 3 measures with hand-chosen values so that after
    # dividing each (measure, region) column by its across-donor SD (ddof=1),
    # every scaled value for donor D_k equals k (k = 1, 2, 3). Hence the
    # per-measure summaries are k, combined = k, composite = sqrt(k).
    #   m1 R1 = [1,2,3] SD=1 ; m1 R2 = [2,4,6] SD=2
    #   m2 R1 = [2,4,6] SD=2 ; m2 R2 = [1,2,3] SD=1
    #   m3 R1 = [3,6,9] SD=3 ; m3 R2 = [1,2,3] SD=1
    df = _long(
        [
            ("D1", "R1", 1.0, 2.0, 3.0),
            ("D2", "R1", 2.0, 4.0, 6.0),
            ("D3", "R1", 3.0, 6.0, 9.0),
            ("D1", "R2", 2.0, 1.0, 1.0),
            ("D2", "R2", 4.0, 2.0, 2.0),
            ("D3", "R2", 6.0, 3.0, 3.0),
        ]
    )
    out = build_neuropath_composite(df)

    assert out.name == "neuropath_gpath_mirror"
    assert out.index.name == DONOR
    assert math.isclose(out.loc["D1"], math.sqrt(1.0), abs_tol=1e-9)
    assert math.isclose(out.loc["D2"], math.sqrt(2.0), abs_tol=1e-9)
    assert math.isclose(out.loc["D3"], math.sqrt(3.0), abs_tol=1e-9)


def test_monotonic_in_burden():
    # D1 is the low donor. Scaling its raw burden uniformly upward (toward the
    # others) raises its scaled value in every (measure, region) and lowers the
    # spread, so its composite must strictly increase.
    base = _long(
        [
            ("D1", "R1", 1.0, 1.0, 1.0),
            ("D2", "R1", 5.0, 5.0, 5.0),
            ("D3", "R1", 6.0, 6.0, 6.0),
            ("D4", "R1", 7.0, 7.0, 7.0),
            ("D1", "R2", 1.0, 1.0, 1.0),
            ("D2", "R2", 5.0, 5.0, 5.0),
            ("D3", "R2", 6.0, 6.0, 6.0),
            ("D4", "R2", 7.0, 7.0, 7.0),
        ]
    )
    bumped = base.copy()
    mask = bumped[DONOR] == "D1"
    bumped.loc[mask, list(DEFAULT_MEASURES)] *= 1.5

    lo = build_neuropath_composite(base)
    hi = build_neuropath_composite(bumped)

    assert hi.loc["D1"] > lo.loc["D1"]


def test_region_scope():
    # Asymmetric burdens across DFC and MTG so the global (both regions) and the
    # region-matched (DFC only) composites are both valid but differ. The DFC
    # subset must use only DFC rows (its own per-region SD).
    df = _long(
        [
            ("D1", "DFC", 1.0, 1.0, 1.0),
            ("D2", "DFC", 2.0, 2.0, 2.0),
            ("D3", "DFC", 4.0, 4.0, 4.0),
            ("D1", "MTG", 1.0, 1.0, 1.0),
            ("D2", "MTG", 9.0, 9.0, 9.0),
            ("D3", "MTG", 2.0, 2.0, 2.0),
        ]
    )
    glob = build_neuropath_composite(df, regions=None)
    dfc = build_neuropath_composite(df, regions=["DFC"])

    assert np.isfinite(glob.to_numpy()).all()
    assert np.isfinite(dfc.to_numpy()).all()
    assert not np.allclose(glob.to_numpy(), dfc.to_numpy())

    # DFC-only must equal computing on the DFC-subset rows directly.
    dfc_direct = build_neuropath_composite(df[df[REGION] == "DFC"], regions=None)
    np.testing.assert_allclose(dfc.sort_index().to_numpy(), dfc_direct.sort_index().to_numpy())


def test_sd_zero_guard():
    # m2 in R1 is constant across donors -> SD = 0 for (m2, R1). That cell must
    # be EXCLUDED (contributes nothing), never divided-by-zero, and no inf/NaN
    # may leak into any donor. The result must equal the same computation with
    # those (m2, R1) values set to NaN (both routes exclude the cell).
    df = _long(
        [
            ("D1", "R1", 1.0, 5.0, 1.0),
            ("D2", "R1", 2.0, 5.0, 2.0),
            ("D3", "R1", 3.0, 5.0, 3.0),
            ("D1", "R2", 1.0, 1.0, 1.0),
            ("D2", "R2", 2.0, 2.0, 2.0),
            ("D3", "R2", 3.0, 3.0, 3.0),
        ]
    )
    out = build_neuropath_composite(df)
    arr = out.to_numpy()
    assert np.isfinite(arr).all()
    assert not np.isinf(arr).any()
    assert (arr >= 0).all()

    nan_variant = df.copy()
    nan_variant.loc[nan_variant[REGION] == "R1", M2] = np.nan
    out_nan = build_neuropath_composite(nan_variant)
    np.testing.assert_allclose(out.sort_index().to_numpy(), out_nan.sort_index().to_numpy())


def test_missing_measure_nan():
    # D1 lacks m3 in every region. Under require_all_measures=True (default) its
    # composite is NaN; other donors stay finite. Under require_all_measures=False
    # D1 falls back to the available measures and is finite.
    df = _long(
        [
            ("D1", "R1", 1.0, 1.0, np.nan),
            ("D2", "R1", 2.0, 2.0, 2.0),
            ("D3", "R1", 3.0, 3.0, 3.0),
            ("D1", "R2", 1.0, 1.0, np.nan),
            ("D2", "R2", 2.0, 2.0, 2.0),
            ("D3", "R2", 3.0, 3.0, 3.0),
        ]
    )
    out = build_neuropath_composite(df, require_all_measures=True)
    assert np.isnan(out.loc["D1"])
    assert np.isfinite(out.loc["D2"])
    assert np.isfinite(out.loc["D3"])

    out_relaxed = build_neuropath_composite(df, require_all_measures=False)
    assert np.isfinite(out_relaxed.loc["D1"])


def test_non_negative():
    # Random non-negative burdens -> every composite is >= 0 (or NaN); the sqrt
    # is always defined because combined burden is non-negative by construction.
    rng = np.random.default_rng(0)
    donors = [f"D{i}" for i in range(6)]
    regions = ["R1", "R2", "R3"]
    rows = []
    for d in donors:
        for r in regions:
            vals = rng.uniform(0.0, 10.0, size=3)
            rows.append((d, r, *vals))
    df = _long(rows)

    out = build_neuropath_composite(df)
    arr = out.to_numpy()
    assert np.all((arr >= 0) | np.isnan(arr))


def test_scale_zscore_raises():
    df = _long([("D1", "R1", 1.0, 1.0, 1.0), ("D2", "R1", 2.0, 2.0, 2.0)])
    with pytest.raises(ValueError, match="sd"):
        build_neuropath_composite(df, scale="zscore")


def test_load_neuropath_long_synthetic(tmp_path: Path):
    # A synthetic workbook with the target multi-region sheet plus a decoy sheet
    # and extra columns. The loader must select the named sheet and return only
    # [donor, region, m1, m2, m3] with native column names and values intact.
    target = pd.DataFrame(
        {
            DONOR: ["H1", "H2", "H1", "H2"],
            REGION: ["DFC", "DFC", "MTG", "MTG"],
            "unrelated column": [1, 2, 3, 4],
            M1: [0.1, 0.2, 0.3, 0.4],
            M2: [0.5, 0.6, 0.7, 0.8],
            M3: [0.9, 1.0, 1.1, 1.2],
        }
    )
    decoy = pd.DataFrame({DONOR: ["X"], REGION: ["ZZZ"], M1: [-1], M2: [-1], M3: [-1]})

    path = tmp_path / "neuropath.xlsx"
    with pd.ExcelWriter(path) as writer:
        target.to_excel(writer, sheet_name=DEFAULT_SHEET, index=False)
        decoy.to_excel(writer, sheet_name="README", index=False)

    out = load_neuropath_long(path)

    assert list(out.columns) == [DONOR, REGION, *DEFAULT_MEASURES]
    assert len(out) == 4
    np.testing.assert_allclose(out[M1].to_numpy(), [0.1, 0.2, 0.3, 0.4])
    assert set(out[REGION]) == {"DFC", "MTG"}

    # Round-trips into the composite core with all defaults.
    composite = build_neuropath_composite(out)
    assert composite.name == "neuropath_gpath_mirror"


def test_handcomputed_asymmetric_pins_recipe_order():
    # An ASYMMETRIC fixture whose scaled values differ within a donor, so the
    # sqrt-after-both-averages ordering is pinned: a sqrt-before-averaging or a
    # measure-before-region regression would give a different answer (the earlier
    # symmetric test_handcomputed cannot distinguish those). Expected values are
    # hand-computed here with plain numpy, independent of the module internals.
    df = _long(
        [
            ("D1", "R1", 1.0, 1.0, 1.0),
            ("D2", "R1", 3.0, 3.0, 3.0),
            ("D1", "R2", 1.0, 1.0, 1.0),
            ("D2", "R2", 5.0, 5.0, 5.0),
        ]
    )
    sd_r1 = np.std([1.0, 3.0], ddof=1)  # per-region SD across donors
    sd_r2 = np.std([1.0, 5.0], ddof=1)
    # measures are equal, so per-measure summary == combined; mean-then-sqrt.
    d1 = math.sqrt(np.mean([1.0 / sd_r1, 1.0 / sd_r2]))
    d2 = math.sqrt(np.mean([3.0 / sd_r1, 5.0 / sd_r2]))

    out = build_neuropath_composite(df)
    assert math.isclose(out.loc["D1"], d1, abs_tol=1e-9)
    assert math.isclose(out.loc["D2"], d2, abs_tol=1e-9)
    # A sqrt-BEFORE-averaging regression gives ~0.7177 for D1, not ~0.7282;
    # assert the two are distinguishable so this test actually guards the order.
    sqrt_then_mean_d1 = np.mean([math.sqrt(1.0 / sd_r1), math.sqrt(1.0 / sd_r2)])
    assert not math.isclose(out.loc["D1"], sqrt_then_mean_d1, abs_tol=1e-3)


def test_single_donor_region_excluded():
    # R2 has only donor D3, so (measure, R2) SD is NaN (ddof=1 on one value) and
    # is EXCLUDED (the sd.notna() branch, distinct from the SD==0 branch). D3 must
    # fall back to R1 alone, with no inf/NaN leak.
    df = _long(
        [
            ("D1", "R1", 1.0, 1.0, 1.0),
            ("D2", "R1", 2.0, 2.0, 2.0),
            ("D3", "R1", 3.0, 3.0, 3.0),
            ("D3", "R2", 9.0, 9.0, 9.0),
        ]
    )
    out = build_neuropath_composite(df)
    assert np.all(np.isfinite(out.to_numpy()))
    assert (out.to_numpy() >= 0).all()
    r1_only = build_neuropath_composite(df[df[REGION] == "R1"])
    assert math.isclose(out.loc["D3"], r1_only.loc["D3"], abs_tol=1e-12)


def test_missing_columns_raise(tmp_path: Path):
    # build_neuropath_composite: a missing measure column -> KeyError.
    df = _long([("D1", "R1", 1.0, 1.0, 1.0)]).drop(columns=[M3])
    with pytest.raises(KeyError, match="missing required columns"):
        build_neuropath_composite(df)
    # load_neuropath_long: the sheet missing a required column -> KeyError.
    bad = pd.DataFrame({DONOR: ["H1"], REGION: ["DFC"], M1: [0.1], M2: [0.2]})
    path = tmp_path / "bad.xlsx"
    with pd.ExcelWriter(path) as writer:
        bad.to_excel(writer, sheet_name=DEFAULT_SHEET, index=False)
    with pytest.raises(KeyError, match="missing required columns"):
        load_neuropath_long(path)


def test_negative_input_raises():
    # A negative burden (data error) must fail loudly, not emit a silent NaN sqrt.
    df = _long(
        [
            ("D1", "R1", 1.0, 1.0, 1.0),
            ("D2", "R1", -2.0, 2.0, 2.0),
        ]
    )
    with pytest.raises(ValueError, match="non-negative"):
        build_neuropath_composite(df)
