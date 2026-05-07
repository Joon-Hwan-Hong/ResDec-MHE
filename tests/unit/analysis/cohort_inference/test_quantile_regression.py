"""Tests for src/analysis/cohort_inference/quantile_regression.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.quantile_regression import (
    fit_quantile_regression,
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


def test_recovers_known_quantile_dependence():
    """Stronger interaction at high cogn quantile.

    Task 15 spec estimand is the tau-difference of the (gpath*gene) interaction
    coefficient delta_tau. The plan's proposed DGP ``cogn = gene + (1+gene)*eps``
    has no gpath*gene interaction term; recovery of
    ``delta_0.9 - delta_0.5 != 0`` requires a DGP where the interaction itself
    is heteroskedastic. Koenker & Bassett 1978 location-scale form
    ``sigma = exp(c * gpath * gene)`` is the textbook fit.

    Location-scale DGP: ``cogn = mu(x) + sigma(x) * eps`` with
    ``sigma(x) = exp(0.6 * gpath * gene)``. Under this model the
    tau-conditional slope on ``(gpath * gene)`` is monotone increasing in tau
    (textbook quantile-regression heteroskedasticity result), so the
    interaction coefficient is detectable more strongly at tau=0.9 than at
    tau=0.5. Assert delta_beta > 0 and p_diff < 0.05.
    """
    rng = np.random.default_rng(0)
    n = 200
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    # Multiplicative-noise DGP: standard Koenker-Bassett location-scale form.
    # exp ensures positive scale; coefficient 0.6 yields a theoretical
    # delta_beta around 0.6 * (z_0.9 - z_0.5) ≈ 0.77 modulated by the
    # exp-of-product distribution.
    sigma = np.exp(0.6 * gpath * gene)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        + sigma * rng.standard_normal(n)
    )
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        n_bootstrap=200,
        seed=0,
    )
    assert len(df) == 1
    delta = df["delta_beta"].iloc[0]
    p_diff = df["p_diff"].iloc[0]
    assert delta > 0, f"expected delta_beta > 0 under heteroskedastic DGP, got {delta}"
    assert p_diff < 0.05, f"expected p_diff < 0.05, got {p_diff}"


def test_no_quantile_difference_under_homoskedastic_dgp():
    """Homoskedastic DGP: interaction coefficient is the same at every quantile.

    Constant noise variance ⇒ no heteroskedastic variation in beta_tau across
    quantiles. delta_beta should be small (< 0.1) and p_diff should not reject.
    """
    rng = np.random.default_rng(1)
    n = 400
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        + 0.5 * gpath * gene
        + rng.standard_normal(n) * 0.5  # constant variance
    )
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        n_bootstrap=300,
        seed=1,
    )
    assert len(df) == 1
    delta = df["delta_beta"].iloc[0]
    p_diff = df["p_diff"].iloc[0]
    assert abs(delta) < 0.1, f"expected |delta_beta| < 0.1 under homoskedastic DGP, got {delta}"
    assert p_diff > 0.1, f"expected p_diff > 0.1, got {p_diff}"


def test_drops_nan_subjects():
    """NaN in cogn or gpath drops the subject; n_used reflects this."""
    rng = np.random.default_rng(2)
    n = 60
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        + 0.4 * gpath * gene
        + rng.standard_normal(n) * 0.4
    )
    cogn[3] = np.nan
    cogn[7] = np.nan
    gpath[15] = np.nan
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        n_bootstrap=50,
        seed=2,
    )
    assert df["n_used"].iloc[0] == n - 3


def test_effect_size_and_sign_set():
    """effect_size = |delta_beta|; effect_sign = sign(delta_beta); p == p_diff."""
    rng = np.random.default_rng(3)
    n = 200
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    # Heteroskedastic + negative interaction ⇒ delta_beta likely negative.
    noise_scale = 0.3 + 0.8 * np.abs(gpath)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        - 0.5 * gpath * gene
        + rng.standard_normal(n) * noise_scale
    )
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        n_bootstrap=200,
        seed=3,
    )
    delta = df["delta_beta"].iloc[0]
    assert df["effect_size"].iloc[0] >= 0
    assert abs(df["effect_size"].iloc[0] - abs(delta)) < 1e-9
    expected_sign = np.sign(delta) if delta != 0 else 1.0
    assert df["effect_sign"].iloc[0] == expected_sign
    pd.testing.assert_series_equal(
        df["p"], df["p_diff"], check_names=False
    )


def test_joblib_parallel_matches_serial():
    """Threaded joblib (n_jobs=2) over multiple (CT, gene) pairs matches n_jobs=1."""
    rng = np.random.default_rng(5)
    n_subj, n_ct, n_gene = 50, 2, 3
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * gpath
        + 0.2 * pseudobulk[:, 0, 0]
        + 0.4 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    cohort_df = _make_cohort_df(cogn, gpath)

    out_serial = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        n_bootstrap=100,
        seed=0,
        n_jobs=1,
    )
    out_parallel = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        n_bootstrap=100,
        seed=0,
        n_jobs=2,
    )
    assert len(out_serial) == n_ct * n_gene
    assert len(out_parallel) == n_ct * n_gene
    assert (
        out_serial["cell_type"].to_numpy() == out_parallel["cell_type"].to_numpy()
    ).all()
    assert (
        out_serial["gene"].to_numpy() == out_parallel["gene"].to_numpy()
    ).all()

    numeric_cols = [
        "delta_tau09",
        "delta_tau05",
        "delta_beta",
        "delta_beta_ci_lo_95",
        "delta_beta_ci_hi_95",
        "p_diff",
        "effect_size",
        "effect_sign",
        "p",
        "q_storey",
        "q_per_ct_bh",
    ]
    for col in numeric_cols:
        np.testing.assert_allclose(
            out_serial[col].to_numpy(),
            out_parallel[col].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"column {col} differs between serial and threaded n_jobs=2",
        )

    assert (
        out_serial["n_used"].to_numpy() == out_parallel["n_used"].to_numpy()
    ).all()


def test_rank_deficient_returns_nan():
    """Perfect collinearity (gene == gpath) ⇒ singular design ⇒ NaN row.

    QuantReg may not raise on singular designs (silently returning junk
    coefficients), so the helper must do an explicit matrix-rank check
    before fitting.
    """
    rng = np.random.default_rng(4)
    n = 50
    gpath = rng.standard_normal(n)
    gene = gpath  # perfect collinearity
    cogn = 0.5 * gpath + rng.standard_normal(n) * 0.5
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        n_bootstrap=50,
        seed=4,
    )
    assert len(df) == 1
    for col in (
        "delta_tau09",
        "delta_tau05",
        "delta_beta",
        "delta_beta_ci_lo_95",
        "delta_beta_ci_hi_95",
        "p_diff",
        "effect_size",
        "effect_sign",
        "p",
    ):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"
