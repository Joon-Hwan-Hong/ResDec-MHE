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
    """Stronger interaction at high cogn quantile (bootstrap SE path).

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

    Pinned to ``se_method="bootstrap"`` so this remains a regression test of the
    (now non-default) bootstrap inference path.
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
        se_method="bootstrap",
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
    Pinned to ``se_method="bootstrap"`` (regression coverage of the bootstrap
    null behavior); an analytic null is covered separately below.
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
        se_method="bootstrap",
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


def test_near_constant_gene_ill_conditioned_returns_nan():
    """A gene that is *nearly* (not exactly) constant within the CT yields a
    full-rank but near-singular design ⇒ the ill-conditioning guard NaNs the
    row, preventing the diverged-delta artifact (|delta| up to 398k on real
    data). The pre-existing matrix_rank check (== 4) would let this through;
    only the condition-number guard catches it."""
    n = 200
    rng = np.random.default_rng(741)
    gpath = rng.standard_normal(n)
    cogn = 0.3 * gpath + rng.standard_normal(n) * 0.5
    # Near-constant gene: variance ~1e-12, the real diverged-coefficient case.
    gene = 5.0 + 1e-6 * rng.standard_normal(n)
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        se_method="analytic",
        n_jobs=1,
    )
    assert len(df) == 1
    # All subjects present (NOT a coverage problem) — the guard fires on
    # conditioning, not on n_used.
    assert df["n_used"].iloc[0] == n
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


def test_well_conditioned_gene_still_returns_finite_sane_coefficient():
    """Regression: the guard does NOT touch a well-conditioned design. An
    independent gene with real variance under a heteroskedastic-interaction DGP
    still yields a finite, O(1) delta_beta (positive, as the interaction
    strengthens at the high quantile)."""
    rng = np.random.default_rng(100)
    n = 516
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.6 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        se_method="analytic",
        n_jobs=1,
    )
    delta = df["delta_beta"].iloc[0]
    assert np.isfinite(delta)
    # Sane O(1) coefficient — the kept cells look like this, not |delta| = 398k.
    assert abs(delta) < 10.0
    assert delta > 0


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
    long run is observable via ``tail``.

    Under the default analytic SE path the bootstrap is not run, so the config
    line reports ``se_method=analytic`` + ``inner_bootstrap=0`` (the literal
    n_bootstrap default is still echoed in parentheses)."""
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
    # Start-of-run config line includes the se_method + (effective) inner
    # bootstrap + backend.
    assert "se_method=analytic" in msgs
    assert "inner_bootstrap=0" in msgs
    assert "backend=loky" in msgs
    # Final progress line "(100%)".
    assert "cells (100%)" in msgs


def test_progress_logging_reports_bootstrap_inner_count(caplog):
    """Under ``se_method="bootstrap"`` the config line reports the effective
    inner bootstrap count (==n_bootstrap), not 0."""
    rng = np.random.default_rng(91)
    n_subj, n_ct, n_gene = 40, 2, 2
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = 0.3 * gpath + rng.standard_normal(n_subj) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    with caplog.at_level(logging.INFO, logger="src.analysis.cohort_inference.quantile_regression"):
        fit_quantile_regression(
            pseudobulk, cohort_df, se_method="bootstrap", n_bootstrap=10,
            seed=91, n_jobs=2,
        )
    msgs = "\n".join(rec.message for rec in caplog.records)
    assert "se_method=bootstrap" in msgs
    assert "inner_bootstrap=10" in msgs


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


# ---------------------------------------------------------------------------
# Analytic inter-quantile SE (Koenker 2005) — default path
# ---------------------------------------------------------------------------


def test_analytic_default_se_method():
    """The default se_method is 'analytic' (regression guard for the default
    change away from the floor-limited bootstrap)."""
    import inspect

    sig = inspect.signature(fit_quantile_regression)
    assert sig.parameters["se_method"].default == "analytic"


def test_invalid_se_method_raises():
    """An unknown se_method raises ValueError before any fitting."""
    import pytest

    rng = np.random.default_rng(20)
    n = 30
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    cogn = 0.3 * gpath + rng.standard_normal(n) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    with pytest.raises(ValueError, match="se_method"):
        fit_quantile_regression(
            gene.reshape(n, 1, 1), cohort_df,
            cell_type_names=["CT0"], gene_names=["G0"],
            se_method="jackknife",
        )


def test_analytic_recovers_known_quantile_dependence():
    """Analytic SE: heteroskedastic interaction DGP => positive delta + tiny p.

    Same Koenker-Bassett location-scale DGP as the bootstrap recovery test
    (``sigma = exp(0.6 * gpath * gene)``), now at n=516 (production cohort
    size). The analytic z should be large and the two-sided analytic p tiny,
    well below any bootstrap floor."""
    rng = np.random.default_rng(100)
    n = 516
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.6 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        gene.reshape(n, 1, 1), cohort_df,
        cell_type_names=["CT0"], gene_names=["G0"],
        se_method="analytic", n_jobs=1,
    )
    assert len(df) == 1
    assert df["delta_beta"].iloc[0] > 0
    assert df["p"].iloc[0] < 1e-3, (
        f"expected tiny analytic p under real effect, got {df['p'].iloc[0]}"
    )
    # Bootstrap path was not run => no bootstrap draws consumed.
    assert df["n_boot_used"].iloc[0] == 0
    # CI excludes 0 for a real positive effect.
    assert df["delta_beta_ci_lo_95"].iloc[0] > 0


def test_analytic_null_p_is_roughly_uniform():
    """Analytic SE under the null: p is ~Uniform => calibrated, NOT all-tiny.

    Many independent cells with genes uncorrelated with cogn and constant-
    variance noise have delta_0.9 == delta_0.5 in expectation. The analytic p
    should be roughly uniform: the fraction below 0.05 should be near the
    nominal 0.05 (a loose band guards against a mis-scaled variance that would
    drive every p to 0 or every p to 1)."""
    rng = np.random.default_rng(101)
    n, n_cells = 300, 300
    gpath = rng.standard_normal(n)
    pseudobulk = rng.standard_normal((n, 1, n_cells))
    cogn = 0.3 * gpath + rng.standard_normal(n) * 0.5
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        pseudobulk, cohort_df,
        cell_type_names=["CT0"], gene_names=[f"G{i}" for i in range(n_cells)],
        se_method="analytic", n_jobs=-1,
    )
    p = df["p"].dropna().to_numpy()
    assert len(p) > 250
    frac_below = float((p < 0.05).mean())
    # Loose calibration band: a correctly scaled variance gives ~0.05; a
    # variance inflated by ~n would push frac_below ~0, a variance deflated by
    # ~n would push it ~1.
    assert 0.0 < frac_below < 0.20, (
        f"null frac(p<0.05)={frac_below} outside calibration band; analytic "
        "variance is likely mis-scaled"
    )
    assert 0.3 < p.mean() < 0.7, f"null mean p={p.mean()} not ~0.5"


def test_analytic_p_can_drop_below_bootstrap_floor():
    """Analytic p has NO 2/(B+1) floor: a strong effect yields p far below the
    bootstrap floor 2/301 = 0.006645 (the whole point of the change)."""
    rng = np.random.default_rng(102)
    n = 516
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.7 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        gene.reshape(n, 1, 1), cohort_df,
        cell_type_names=["CT0"], gene_names=["G0"],
        se_method="analytic", n_jobs=1,
    )
    boot_floor = 2.0 / 301.0
    assert df["p"].iloc[0] < boot_floor, (
        f"analytic p={df['p'].iloc[0]} should be below the bootstrap floor "
        f"{boot_floor}; floor removal is the motivation for this method"
    )


def test_analytic_vs_bootstrap_differ_but_agree_in_direction():
    """se_method is honored: analytic and bootstrap produce DIFFERENT p columns
    (different inference) but the SAME point estimate delta_beta, and both flag
    the same heteroskedastic effect as significant."""
    rng = np.random.default_rng(103)
    n = 400
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.6 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    cohort_df = _make_cohort_df(cogn, gpath)
    kw = dict(cell_type_names=["CT0"], gene_names=["G0"], n_jobs=1)
    df_a = fit_quantile_regression(
        gene.reshape(n, 1, 1), cohort_df, se_method="analytic", **kw
    )
    df_b = fit_quantile_regression(
        gene.reshape(n, 1, 1), cohort_df, se_method="bootstrap",
        n_bootstrap=300, seed=7, **kw
    )
    # Point estimate is fit-only, identical across SE methods.
    np.testing.assert_allclose(
        df_a["delta_beta"].iloc[0], df_b["delta_beta"].iloc[0], rtol=0, atol=0
    )
    # The p columns come from different machinery => not identical.
    assert df_a["p"].iloc[0] != df_b["p"].iloc[0]
    # n_boot_used distinguishes the paths.
    assert df_a["n_boot_used"].iloc[0] == 0
    assert df_b["n_boot_used"].iloc[0] > 0
    # Both reject for this real effect.
    assert df_a["p"].iloc[0] < 0.05 and df_b["p"].iloc[0] < 0.05


def test_analytic_var_matches_statsmodels_iid_closed_form():
    """The hand-assembled analytic difference variance equals the closed-form
    iid combination of statsmodels' per-fit sparsities and (X^T X)^{-1}.

    This locks the cross-block assembly to the formula in the module docstring:
        Var = [s_hi^2*(hi-hi^2) + s_lo^2*(lo-lo^2)
               - 2*s_hi*s_lo*(min(hi,lo)-hi*lo)] * (X^T X)^{-1}_{3,3}
    where s_tau and the diagonal cov_params come from QuantReg(vcov='iid'),
    and the diagonal block matches statsmodels cov_params to machine precision.
    """
    from statsmodels.regression.quantile_regression import QuantReg

    rng = np.random.default_rng(104)
    n = 516
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.5 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    X = np.column_stack([np.ones(n), gpath, gene, gpath * gene])

    fit = qr._fit_delta(cogn, X, max_iter=5000)
    assert fit is not None
    var = qr._analytic_var_delta_diff(X, fit["sparsity_hi"], fit["sparsity_lo"])
    assert var is not None and var > 0

    hi, lo = qr._TAU_HI, qr._TAU_LO
    s_hi, s_lo = fit["sparsity_hi"], fit["sparsity_lo"]
    gram_inv_33 = float(np.linalg.inv(X.T @ X)[3, 3])
    scalar = (
        s_hi**2 * (hi - hi**2)
        + s_lo**2 * (lo - lo**2)
        - 2.0 * s_hi * s_lo * (min(hi, lo) - hi * lo)
    )
    expected_var = scalar * gram_inv_33
    np.testing.assert_allclose(var, expected_var, rtol=1e-12, atol=0)

    # Diagonal V(tau, tau) block matches statsmodels cov_params (vcov='iid') to
    # machine precision — confirms the units convention used in the cross block.
    m = QuantReg(cogn, X)
    res_hi = m.fit(q=hi, vcov="iid", max_iter=5000)
    sm_var_hi_33 = float(np.asarray(res_hi.cov_params())[3, 3])
    hand_var_hi_33 = s_hi**2 * (hi - hi**2) * gram_inv_33
    np.testing.assert_allclose(hand_var_hi_33, sm_var_hi_33, rtol=1e-9, atol=1e-15)


def test_bootstrap_with_se_matches_plain_bootstrap_draws():
    """Single-pass bootstrap returns the SAME Delta_delta draws as
    ``_bootstrap_delta_diff`` (same seed => same resamples) plus a per-draw
    analytic SE, so a caller needing both CIs pays one refit set, not two."""
    from src.analysis.cohort_inference.quantile_regression import (
        _bootstrap_delta_diff,
        _bootstrap_delta_diff_with_se,
    )
    rng = np.random.default_rng(4)
    n = 120
    path = rng.normal(size=n); gene = rng.normal(size=n)
    cogn = 0.3 * path + 0.2 * gene + 0.4 * (path * gene) + rng.normal(size=n)
    plain = _bootstrap_delta_diff(cogn, path, gene, n_bootstrap=200, seed=42)
    deltas, ses = _bootstrap_delta_diff_with_se(
        cogn, path, gene, n_bootstrap=200, seed=42
    )
    assert deltas.shape == ses.shape
    np.testing.assert_array_equal(deltas, plain)   # identical draws, no double refit
    fin = np.isfinite(ses)
    assert int(fin.sum()) > 100                    # most draws have a finite analytic SE
    assert np.all(ses[fin] > 0)


def test_analytic_ci_is_wald_band():
    """Analytic CI is the symmetric Wald band delta +/- z_0.975 * se, where
    se is recoverable from the two-sided analytic p."""
    from scipy.stats import norm

    rng = np.random.default_rng(105)
    n = 516
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    sigma = np.exp(0.5 * gpath * gene)
    cogn = 0.3 * gpath + 0.2 * gene + sigma * rng.standard_normal(n)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_quantile_regression(
        gene.reshape(n, 1, 1), cohort_df,
        cell_type_names=["CT0"], gene_names=["G0"],
        se_method="analytic", n_jobs=1,
    )
    delta = df["delta_beta"].iloc[0]
    lo = df["delta_beta_ci_lo_95"].iloc[0]
    hi = df["delta_beta_ci_hi_95"].iloc[0]
    p = df["p"].iloc[0]
    # Symmetric about the point estimate.
    np.testing.assert_allclose((lo + hi) / 2.0, delta, rtol=0, atol=1e-9)
    # Half-width => se; reconstruct |z| from se and confirm it reproduces p.
    half = (hi - lo) / 2.0
    se = half / norm.ppf(0.975)
    z = delta / se
    p_recon = 2.0 * norm.sf(abs(z))
    np.testing.assert_allclose(p_recon, p, rtol=1e-9, atol=0)
