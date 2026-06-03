"""Tests for src/analysis/cohort_inference/quantile_regression.py."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.analysis.cohort_inference import quantile_regression as qr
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


def _run_pairs_with_backend(pair_args, *, backend):
    """Run _process_one_pair over a list of arg dicts with a forced joblib
    backend; returns a DataFrame (helper for the cross-backend determinism
    test)."""
    rows = Parallel(n_jobs=2, backend=backend)(
        delayed(qr._process_one_pair)(**a) for a in pair_args
    )
    return pd.DataFrame(rows)


def test_backend_determinism_loky_vs_threading():
    """loky and threading produce BITWISE-identical per-pair output.

    The production helper uses the process-based ``loky`` backend (statsmodels
    QuantReg IRLS holds the GIL, so threading serializes onto ~1 core). Because
    the per-pair seed is deterministic (``seed + ct_idx*7919 + g_idx``), the
    backend choice must NOT change any number — switching threading->loky is a
    pure performance change, not a methodology change. This asserts that
    directly at the per-pair level across a small synthetic grid.
    """
    rng = np.random.default_rng(7)
    n_subj, n_ct, n_gene = 60, 3, 4
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * gpath
        + 0.2 * pseudobulk[:, 0, 0]
        + 0.4 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    seed = 11
    pair_args = []
    for ct_idx in range(n_ct):
        for g_idx in range(n_gene):
            pair_args.append(
                {
                    "ct_name": f"CT{ct_idx}",
                    "gene_name": f"G{g_idx}",
                    "cogn": cogn,
                    "path": gpath,
                    "gene_vec": pseudobulk[:, ct_idx, g_idx],
                    "n_bootstrap": 80,
                    "seed": seed + ct_idx * 7919 + g_idx,
                }
            )

    df_threading = _run_pairs_with_backend(pair_args, backend="threading")
    df_loky = _run_pairs_with_backend(pair_args, backend="loky")

    assert len(df_threading) == n_ct * n_gene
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
        "n_boot_used",
        "n_used",
    ):
        np.testing.assert_array_equal(
            df_threading[col].to_numpy(),
            df_loky[col].to_numpy(),
            err_msg=f"column {col} differs between threading and loky backends",
        )


def test_max_iter_param_is_honored():
    """``max_iter`` is plumbed through to QuantReg.fit.

    A tiny ``max_iter`` (1 iteration) escalates the statsmodels
    ``IterationLimitWarning`` to an error inside ``_fit_delta``, which returns
    ``None`` => NaN row. With the default large ``max_iter`` the same data
    fits cleanly (finite delta_beta). This proves the parameter actually
    reaches the solver rather than being ignored.
    """
    rng = np.random.default_rng(8)
    n = 200
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.6 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)

    df_default = fit_quantile_regression(
        pseudobulk, cohort_df, cell_type_names=["CT0"], gene_names=["G0"],
        n_bootstrap=10, seed=8, max_iter=5000,
    )
    df_tiny = fit_quantile_regression(
        pseudobulk, cohort_df, cell_type_names=["CT0"], gene_names=["G0"],
        n_bootstrap=10, seed=8, max_iter=1,
    )
    # Default converges -> finite; max_iter=1 hits the iteration limit -> NaN.
    assert np.isfinite(df_default["delta_beta"].iloc[0])
    assert np.isnan(df_tiny["delta_beta"].iloc[0]), (
        "max_iter=1 must hit the IRLS iteration limit and NaN the row; "
        "if it does not, max_iter is not reaching QuantReg.fit"
    )


def test_max_iter_default_is_5000():
    """Regression guard: the default max_iter is 5000 (changing it would alter
    which cells NaN out — a methodology change)."""
    import inspect

    sig = inspect.signature(fit_quantile_regression)
    assert sig.parameters["max_iter"].default == 5000


def test_progress_logging_emits_completion_line(caplog):
    """The helper logs a start-of-run config line + a final progress line so a
    long run is observable via ``tail``."""
    rng = np.random.default_rng(9)
    n_subj, n_ct, n_gene = 40, 2, 2
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = 0.3 * gpath + rng.standard_normal(n_subj) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    with caplog.at_level(logging.INFO, logger="src.analysis.cohort_inference.quantile_regression"):
        fit_quantile_regression(
            pseudobulk, cohort_df, n_bootstrap=10, seed=9, n_jobs=2,
        )
    msgs = "\n".join(rec.message for rec in caplog.records)
    # Start-of-run config line includes the inner bootstrap + backend.
    assert "inner_bootstrap=10" in msgs
    assert "backend=loky" in msgs
    # Final progress line "(100%)".
    assert "cells (100%)" in msgs


def test_progress_logging_serial_path(caplog):
    """The serial (n_jobs=1) path also emits the progress completion line."""
    rng = np.random.default_rng(10)
    n_subj, n_ct, n_gene = 30, 2, 2
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = 0.3 * gpath + rng.standard_normal(n_subj) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    with caplog.at_level(logging.INFO, logger="src.analysis.cohort_inference.quantile_regression"):
        fit_quantile_regression(
            pseudobulk, cohort_df, n_bootstrap=10, seed=10, n_jobs=1,
        )
    msgs = "\n".join(rec.message for rec in caplog.records)
    assert "n_jobs=1" in msgs
    assert "cells (100%)" in msgs


def test_consensus_contract_columns_and_sign_convention():
    """Lock the consensus-aggregator column contract + the +1 sign default.

    The cross-method consensus audit reads ``p``, ``effect_size``,
    ``effect_sign``, ``q_storey``, ``q_per_ct_bh`` from this helper's output.
    This test guards (1) those columns are all present, and (2) ``effect_sign``
    is never 0 for a finite-delta row — it is coerced to +1 for an exact-0
    delta so that the downstream ``signed_normal_quantile`` z = sign *
    Phi^-1(1 - p/2) is well-defined. We additionally verify the property the
    sign-default comment describes: at p ~= 1 the consensus z ~= 0 regardless
    of the (+1) sign choice, so the default is immaterial under H0.
    """
    from src.analysis.cohort_inference.p_to_z import signed_normal_quantile

    rng = np.random.default_rng(13)
    n_subj, n_ct, n_gene = 80, 2, 3
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * gpath
        + 0.2 * pseudobulk[:, 0, 0]
        + 0.4 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk, cohort_df, n_bootstrap=100, seed=13, n_jobs=1,
    )
    for col in ("p", "effect_size", "effect_sign", "q_storey", "q_per_ct_bh"):
        assert col in df.columns, f"consensus contract column {col!r} missing"

    finite = df["delta_beta"].notna().to_numpy()
    signs = df.loc[finite, "effect_sign"].to_numpy()
    assert np.isin(signs, (-1.0, 1.0)).all(), (
        f"effect_sign must be +/-1 (never 0) for finite-delta rows; got {signs}"
    )

    # The sign default is immaterial under H0: at p ~= 1, z ~= 0 either way.
    z_pos = signed_normal_quantile(np.array([1.0]), np.array([1.0]))[0]
    z_neg = signed_normal_quantile(np.array([1.0]), np.array([-1.0]))[0]
    assert abs(z_pos) < 1e-9 and abs(z_neg) < 1e-9
