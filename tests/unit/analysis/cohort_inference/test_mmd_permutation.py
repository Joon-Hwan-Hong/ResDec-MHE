"""Tests for src/analysis/cohort_inference/mmd_permutation.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kstest

from src.analysis.cohort_inference.mmd_permutation import (
    _gaussian_gram,
    _median_heuristic_bandwidth,
    _mmd2_unbiased,
    fit_mmd_permutation,
)


def _make_cohort_df(cogn: np.ndarray, gpath: np.ndarray) -> pd.DataFrame:
    """Build a minimal cohort_df with the columns required by the contract."""
    return pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(len(cogn))],
            "cogn_global": cogn,
            "gpath": gpath,
        }
    )


def _quartile_cohort(n_per_group: int, n_gene: int, *, shift: float, seed: int) -> tuple[
    np.ndarray, pd.DataFrame
]:
    """Build a (pseudobulk, cohort_df) pair with explicit top/bottom-quartile split.

    The returned cohort has 4*n_per_group subjects: ``n_per_group`` resilient
    (top quartile of cogn_global), ``n_per_group`` vulnerable (bottom quartile),
    and ``2*n_per_group`` middle subjects. The resilient block has its
    pseudobulk shifted by ``shift`` along every gene; vulnerable / middle
    have zero shift. cogn_global is set so the splitter quartiles align with
    the constructed groups.
    """
    rng = np.random.default_rng(seed)
    n_total = 4 * n_per_group
    pseudobulk = rng.standard_normal((n_total, 1, n_gene)).astype(np.float64)
    # Indices [:n_per_group] = vulnerable (lowest cogn), [3*n_per_group:] = resilient (highest cogn).
    pseudobulk[3 * n_per_group :] += shift
    # Construct cogn_global so that top quartile == resilient indices, bottom == vulnerable.
    cogn = np.empty(n_total, dtype=np.float64)
    cogn[:n_per_group] = -2.0 + rng.standard_normal(n_per_group) * 0.05
    cogn[n_per_group : 3 * n_per_group] = rng.standard_normal(2 * n_per_group) * 0.05
    cogn[3 * n_per_group :] = 2.0 + rng.standard_normal(n_per_group) * 0.05
    gpath = rng.standard_normal(n_total) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    return pseudobulk, cohort_df


def test_median_heuristic_bandwidth():
    """Median heuristic σ matches hand-computed median of pairwise L2 distances."""
    # Five 2D points; pairwise L2 distances computable by hand.
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Pairwise distances (i<j): 10 entries
    # (0,1)=1, (0,2)=1, (0,3)=sqrt(2), (0,4)=2,
    # (1,2)=sqrt(2), (1,3)=1, (1,4)=1,
    # (2,3)=1, (2,4)=sqrt(5),
    # (3,4)=sqrt(2)
    expected_distances = np.array(
        [
            1.0,
            1.0,
            np.sqrt(2),
            2.0,
            np.sqrt(2),
            1.0,
            1.0,
            1.0,
            np.sqrt(5),
            np.sqrt(2),
        ],
        dtype=np.float64,
    )
    expected = float(np.median(expected_distances))
    sigma = _median_heuristic_bandwidth(X)
    assert abs(sigma - expected) < 1e-12, (
        f"_median_heuristic_bandwidth returned {sigma}; expected {expected}"
    )


def test_mmd2_unbiased_zero_under_null_in_expectation():
    """Under the null (X, Y from same distribution), the unbiased U-statistic
    has expectation 0.

    Note: a single realization with identical samples is NOT zero — the
    U-statistic excludes self-pairs from within-group sums but keeps them
    in the cross-group sum, so identical-sample MMD² is biased negative
    by ``-1/n + 1/(n-1)`` magnitude per sample (Gretton et al. 2012). What
    IS zero is the EXPECTATION over independent draws from the same
    distribution. Average over many independent (X, Y) pairs from the
    same Gaussian and check the mean approaches 0.
    """
    rng = np.random.default_rng(0)
    n = 20
    d = 4
    n_trials = 200
    vals = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        X = rng.standard_normal((n, d))
        Y = rng.standard_normal((n, d))
        sigma = _median_heuristic_bandwidth(np.vstack([X, Y]))
        K_xx = _gaussian_gram(X, X, sigma=sigma)
        K_yy = _gaussian_gram(Y, Y, sigma=sigma)
        K_xy = _gaussian_gram(X, Y, sigma=sigma)
        vals[t] = _mmd2_unbiased(K_xx, K_yy, K_xy)
    mean_val = float(np.mean(vals))
    # Standard error ~ stddev/sqrt(n_trials); 4*SE is the rejection threshold
    # for a 0.0001-level z-test. Generous because the U-statistic finite-sample
    # standard error at n=20 is tiny relative to magnitudes seen with shifted
    # distributions (~0.1+).
    se = float(np.std(vals, ddof=1)) / np.sqrt(n_trials)
    assert abs(mean_val) < 4 * se + 1e-6, (
        f"expected mean MMD² ≈ 0 under null; got {mean_val} (SE={se})"
    )


def test_mmd2_unbiased_negative_with_identical_arrays():
    """X == Y exactly ⇒ U-statistic includes the n self-pairs in the cross
    term but excludes them from within-group sums, so the estimator is
    biased negative by ``-1/n + 1/(n-1)`` ≈ 1/n^2 per identical pair —
    documented property of the U-statistic, not a bug.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 4))
    Y = X.copy()
    K_xx = _gaussian_gram(X, X, sigma=1.0)
    K_yy = _gaussian_gram(Y, Y, sigma=1.0)
    K_xy = _gaussian_gram(X, Y, sigma=1.0)
    val = _mmd2_unbiased(K_xx, K_yy, K_xy)
    # Must be finite (well-defined U-statistic) and negative-leaning by
    # construction; any positive value here would indicate the diagonal
    # is being double-counted in the within-group sums.
    assert np.isfinite(val)
    assert val <= 0.0 + 1e-12, (
        f"identical-array U-statistic should be <= 0 by construction, got {val}"
    )


def test_mmd_recovers_distributional_shift():
    """Top / bottom-quartile split with mean-shifted resilient ⇒ MMD² > 0, p < 0.05."""
    pseudobulk, cohort_df = _quartile_cohort(
        n_per_group=20, n_gene=8, shift=2.0, seed=1
    )
    df = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        n_perm=300,
        seed=42,
        n_jobs=1,
    )
    assert len(df) == 1
    assert df["mmd_squared"].iloc[0] > 0
    assert df["p_perm"].iloc[0] < 0.05, (
        f"expected p < 0.05 under shifted distribution, got {df['p_perm'].iloc[0]}"
    )
    assert df["effect_sign"].iloc[0] == 1.0
    # effect_size == mmd_squared (non-negative MMD² => positive scalar effect)
    assert (
        df["effect_size"].iloc[0] == df["mmd_squared"].iloc[0]
    )


def test_mmd_null_uniform_p():
    """No distributional shift between groups ⇒ p approximately uniform under KS."""
    p_values: list[float] = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n_per_group = 12
        n_total = 4 * n_per_group
        n_gene = 4
        # Same generative distribution for every subject ⇒ resilient/vulnerable
        # quartile split has no real distributional difference.
        pseudobulk = rng.standard_normal((n_total, 1, n_gene)).astype(np.float64)
        cogn = rng.standard_normal(n_total)
        gpath = rng.standard_normal(n_total) * 0.5
        cohort_df = _make_cohort_df(cogn, gpath)
        df = fit_mmd_permutation(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            n_perm=200,
            seed=100 + seed,
            n_jobs=1,
        )
        p_values.append(float(df["p_perm"].iloc[0]))
    _, ks_p = kstest(p_values, "uniform")
    # Loose threshold (0.01) accounts for the discrete (n_perm + 1) p-grid
    # and KS at n=60 having moderate type-I rate; mirrors test_gcm_independence.
    assert ks_p > 0.01, f"MMD null p-values not uniform; KS p={ks_p}"


def test_perm_p_add_one_floor():
    """Even when 0 permutation MMD² >= observed, p > 0 due to add-one floor.

    Construct a cohort with a HUGE distributional shift so essentially no
    permutation can match it. The empirical p must equal 1 / (n_perm + 1)
    at minimum (add-one numerator+denominator floor).
    """
    pseudobulk, cohort_df = _quartile_cohort(
        n_per_group=15, n_gene=6, shift=20.0, seed=7
    )
    n_perm = 100
    df = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        n_perm=n_perm,
        seed=42,
        n_jobs=1,
    )
    p = float(df["p_perm"].iloc[0])
    assert p >= 1.0 / (n_perm + 1) - 1e-12, f"add-one floor violated: p={p}"
    assert p > 0.0


def test_mmd_output_schema():
    """Output DataFrame has all required columns and types."""
    pseudobulk, cohort_df = _quartile_cohort(
        n_per_group=10, n_gene=3, shift=0.5, seed=3
    )
    df = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        n_perm=50,
        seed=42,
        n_jobs=1,
    )
    expected_cols = [
        "cell_type",
        "mmd_squared",
        "p_perm",
        "effect_size",
        "effect_sign",
        "p",
        "q_storey",
        "q_per_ct_bh",
        "n_resilient",
        "n_vulnerable",
    ]
    assert list(df.columns) == expected_cols
    assert df["effect_sign"].iloc[0] == 1.0
    assert df["effect_size"].iloc[0] == df["mmd_squared"].iloc[0]
    assert df["p"].iloc[0] == df["p_perm"].iloc[0]
    # Per-CT BH on a single row equals Storey on a single row equals the p itself
    # capped at 1.
    assert df["n_resilient"].iloc[0] == 10
    assert df["n_vulnerable"].iloc[0] == 10


def test_mmd_multi_ct_independent():
    """Multiple CTs computed independently; only the shifted CT shows low p."""
    rng = np.random.default_rng(11)
    n_per_group = 15
    n_total = 4 * n_per_group
    n_gene = 4
    n_ct = 3
    pseudobulk = rng.standard_normal((n_total, n_ct, n_gene)).astype(np.float64)
    # Shift CT 1 only on resilient subjects.
    pseudobulk[3 * n_per_group :, 1, :] += 3.0
    cogn = np.empty(n_total, dtype=np.float64)
    cogn[:n_per_group] = -2.0 + rng.standard_normal(n_per_group) * 0.05
    cogn[n_per_group : 3 * n_per_group] = rng.standard_normal(2 * n_per_group) * 0.05
    cogn[3 * n_per_group :] = 2.0 + rng.standard_normal(n_per_group) * 0.05
    gpath = rng.standard_normal(n_total) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1", "CT2"],
        n_perm=200,
        seed=42,
        n_jobs=1,
    )
    assert len(df) == n_ct
    p_ct1 = float(df.loc[df["cell_type"] == "CT1", "p_perm"].iloc[0])
    p_ct0 = float(df.loc[df["cell_type"] == "CT0", "p_perm"].iloc[0])
    p_ct2 = float(df.loc[df["cell_type"] == "CT2", "p_perm"].iloc[0])
    assert p_ct1 < 0.05, f"shifted CT1 should reject; got p={p_ct1}"
    assert p_ct1 < p_ct0
    assert p_ct1 < p_ct2


def test_mmd_joblib_parallel_matches_serial():
    """Threaded joblib (n_jobs=2) over multiple CTs matches n_jobs=1."""
    rng = np.random.default_rng(5)
    n_per_group = 10
    n_total = 4 * n_per_group
    n_gene = 5
    n_ct = 3
    pseudobulk = rng.standard_normal((n_total, n_ct, n_gene)).astype(np.float64)
    pseudobulk[3 * n_per_group :, 0, :] += 1.5
    cogn = np.empty(n_total, dtype=np.float64)
    cogn[:n_per_group] = -2.0 + rng.standard_normal(n_per_group) * 0.05
    cogn[n_per_group : 3 * n_per_group] = rng.standard_normal(2 * n_per_group) * 0.05
    cogn[3 * n_per_group :] = 2.0 + rng.standard_normal(n_per_group) * 0.05
    gpath = rng.standard_normal(n_total) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    out_serial = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        n_perm=80,
        seed=42,
        n_jobs=1,
    )
    out_parallel = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=[f"CT{i}" for i in range(n_ct)],
        n_perm=80,
        seed=42,
        n_jobs=2,
    )
    numeric_cols = [
        "mmd_squared",
        "p_perm",
        "effect_size",
        "effect_sign",
        "p",
        "q_storey",
        "q_per_ct_bh",
    ]
    assert (
        out_serial["cell_type"].to_numpy() == out_parallel["cell_type"].to_numpy()
    ).all()
    for col in numeric_cols:
        np.testing.assert_allclose(
            out_serial[col].to_numpy(),
            out_parallel[col].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"column {col} differs between serial and threaded n_jobs=2",
        )


def test_mmd_missing_cogn_global_raises():
    """cohort_df missing cogn_global ⇒ ValueError."""
    rng = np.random.default_rng(0)
    n = 20
    pseudobulk = rng.standard_normal((n, 1, 3))
    cohort_df = pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(n)],
            "gpath": rng.standard_normal(n),
        }
    )
    try:
        fit_mmd_permutation(pseudobulk, cohort_df, cell_type_names=["CT0"])
    except ValueError as e:
        assert "cogn_global" in str(e)
    else:
        raise AssertionError("expected ValueError for missing cogn_global")


def test_mmd_length_mismatch_raises():
    """len(cohort_df) != n_subj ⇒ ValueError."""
    rng = np.random.default_rng(0)
    pseudobulk = rng.standard_normal((20, 1, 3))
    cohort_df = _make_cohort_df(rng.standard_normal(15), rng.standard_normal(15))
    try:
        fit_mmd_permutation(pseudobulk, cohort_df, cell_type_names=["CT0"])
    except ValueError as e:
        assert "n_subj" in str(e)
    else:
        raise AssertionError("expected ValueError for length mismatch")


def test_mmd_quartile_split_default():
    """Default splitter_quartile=0.25 selects top/bottom 25% by cogn_global."""
    rng = np.random.default_rng(13)
    n = 100
    n_gene = 4
    pseudobulk = rng.standard_normal((n, 1, n_gene)).astype(np.float64)
    cogn = rng.standard_normal(n)
    gpath = rng.standard_normal(n) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_mmd_permutation(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        n_perm=20,
        seed=42,
        n_jobs=1,
    )
    # 25% quartile of n=100 ⇒ exactly 25 in each tail (np.quantile default behavior may
    # land on a single subject; the helper documents using strict-inequality cutoffs at
    # the q-th and (1-q)-th percentiles, which matches np.quantile semantics).
    assert df["n_resilient"].iloc[0] == 25
    assert df["n_vulnerable"].iloc[0] == 25
