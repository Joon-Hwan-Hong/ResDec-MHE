"""Tests for src/analysis/cohort_inference/interaction_term_de.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest

from src.analysis.cohort_inference.interaction_term_de import (
    _bh_fdr,
    _storey_q_value,
    fit_interaction_term_de,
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


def test_fit_interaction_recovers_known_signal():
    """beta_3 = 0.5 should be recovered with |beta_hat - 0.5| < 0.1 at n=200."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 200, 1, 1
    gpath = rng.standard_normal(n_subj)
    gene = rng.standard_normal(n_subj)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        + 0.5 * gpath * gene
        + rng.standard_normal(n_subj) * 0.5
    )
    pseudobulk = gene.reshape(n_subj, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    beta = df["beta_interaction"].iloc[0]
    assert abs(beta - 0.5) < 0.1
    assert df["p"].iloc[0] < 0.01
    # Tier-D consensus contract: effect_size = |beta|, effect_sign = sign(beta).
    assert df["effect_size"].iloc[0] == abs(beta)
    assert df["effect_sign"].iloc[0] == np.sign(beta)


def test_fit_interaction_null_p_uniform():
    """Under no interaction, p-values should be approximately uniform."""
    p_values = []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        n = 100
        gpath = rng.standard_normal(n)
        gene = rng.standard_normal(n)
        cogn = 0.3 * gpath + 0.2 * gene + rng.standard_normal(n) * 0.5  # NO interaction
        pseudobulk = gene.reshape(n, 1, 1)
        cohort_df = _make_cohort_df(cogn, gpath)
        df = fit_interaction_term_de(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            gene_names=["G0"],
        )
        p_values.append(df["p"].iloc[0])
    _, ks_p = kstest(p_values, "uniform")
    # Loose threshold (0.01 not 0.05) accounts for KS at n=50 having
    # moderate type-I rate.
    assert ks_p > 0.01


def test_fit_interaction_drops_nan_subjects():
    """NaN in any input column drops the subject; n_used reflects this."""
    n = 20
    pseudobulk = np.zeros((n, 1, 1), dtype=float)
    cogn = np.arange(n, dtype=float)
    cogn[3] = np.nan
    cogn[7] = np.nan
    gpath = np.linspace(0, 1, n)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert df["n_used"].iloc[0] == n - 2


def test_zero_variance_gene_returns_nan():
    """Zero-variance gene column → singular design → all 4 fit columns NaN."""
    n = 50
    rng = np.random.default_rng(123)
    gpath = rng.standard_normal(n)
    cogn = rng.standard_normal(n)
    # gene is identically zero ⇒ design columns 2 (gene) and 3 (gpath*gene)
    # are both zero ⇒ rank-deficient design.
    pseudobulk = np.zeros((n, 1, 1), dtype=float)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    for col in ("beta_interaction", "se_interaction", "t_stat", "p"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"
    # effect_size / effect_sign should also be NaN since fit failed.
    assert np.isnan(df["effect_size"].iloc[0])
    assert np.isnan(df["effect_sign"].iloc[0])


def test_n_used_below_threshold_returns_nan_row():
    """When finite_count < 5 (parameter count + 1), row appended with NaN
    fields and correct n_used."""
    n = 10
    rng = np.random.default_rng(7)
    gpath = rng.standard_normal(n)
    cogn = rng.standard_normal(n)
    # Make all but 4 subjects NaN in cogn ⇒ finite count = 4 < 5.
    cogn[4:] = np.nan
    pseudobulk = rng.standard_normal((n, 1, 1))
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    assert df["n_used"].iloc[0] == 4
    for col in ("beta_interaction", "se_interaction", "t_stat", "p"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"
    assert np.isnan(df["effect_size"].iloc[0])
    assert np.isnan(df["effect_sign"].iloc[0])


def test_near_constant_gene_ill_conditioned_returns_nan():
    """A gene that is *nearly* (not exactly) constant within the CT yields a
    full-rank but near-singular design ⇒ the ill-conditioning guard NaNs the
    row, preventing the diverged-coefficient artifact (|beta| up to 580k on
    real data). The pre-existing rank check (matrix_rank == 4) would let this
    through; only the condition-number guard catches it."""
    n = 200
    rng = np.random.default_rng(321)
    gpath = rng.standard_normal(n)
    cogn = rng.standard_normal(n)
    # Gene ~ constant with a tiny ripple: variance ~1e-12 (near-constant), the
    # exact pathology that diverged the real interaction coefficients.
    gene = 5.0 + 1e-6 * rng.standard_normal(n)
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    # All subjects present (NOT a coverage problem) — the guard fires on
    # conditioning, not on n_used.
    assert df["n_used"].iloc[0] == n
    for col in ("beta_interaction", "se_interaction", "t_stat", "p"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"
    assert np.isnan(df["effect_size"].iloc[0])
    assert np.isnan(df["effect_sign"].iloc[0])


def test_collinear_gene_proportional_to_gpath_returns_nan():
    """gene = scalar * gpath ⇒ collinear design ⇒ NaN row. This is the explicit
    collinearity case (gene has full variance, so it is caught by the
    condition-number arm of the guard, not the variance floor)."""
    n = 200
    rng = np.random.default_rng(654)
    gpath = rng.standard_normal(n)
    cogn = 0.5 * gpath + rng.standard_normal(n) * 0.5
    gene = 3.0 * gpath  # exact collinearity with gpath
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    for col in ("beta_interaction", "se_interaction", "t_stat", "p"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"


def test_well_conditioned_gene_still_returns_finite_sane_coefficient():
    """Regression: the guard does NOT touch a well-conditioned design. An
    independent gene with real variance still yields a finite, O(1) interaction
    coefficient (here the true beta_3 = 0.5 is recovered)."""
    rng = np.random.default_rng(0)
    n = 200
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    cogn = (
        0.3 * gpath
        + 0.2 * gene
        + 0.5 * gpath * gene
        + rng.standard_normal(n) * 0.5
    )
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    beta = df["beta_interaction"].iloc[0]
    assert np.isfinite(beta)
    # Sane O(1) coefficient — the whole point of the guard is that the kept
    # cells look like this, not like |beta| = 580k.
    assert abs(beta) < 10.0
    assert abs(beta - 0.5) < 0.1


def test_storey_q_positive_under_1_over_n_clamp():
    """When all p < lambda (pi_0 = 1/n floor active), q values are strictly
    positive (the 1/n clamp prevents zero) and bounded above by 1."""
    p = np.linspace(0.001, 0.4, 100)  # all below lambda=0.5
    q = _storey_q_value(p, lambda_=0.5)
    assert q.min() > 0
    assert (q <= 1.0).all()


def test_storey_q_monotone_in_p_rank():
    """Storey q is monotone non-decreasing when sorted by p ascending — but
    may fall below p (Storey 2002, unlike BH-adjusted p)."""
    p = np.linspace(0.001, 0.4, 100)
    q = _storey_q_value(p, lambda_=0.5)
    sort_idx = np.argsort(p)
    q_sorted = q[sort_idx]
    assert np.all(np.diff(q_sorted) >= -1e-12), (
        "Storey q must be monotone non-decreasing in p-rank"
    )


def test_storey_q_uniform_null_pi_zero_near_one():
    """Under p ~ Uniform(0, 1) (n=1000), pi_0_hat ≈ 1, so Storey q should be
    nearly identical to BH-adjusted-p:
      (i) Storey q correlates with BH-adjusted-p > 0.99
      (ii) max q ≈ max p (since BH at the max-p rank gives raw_q = p_max)
    """
    rng = np.random.default_rng(2024)
    p = rng.uniform(0.0, 1.0, size=1000)
    q_storey = _storey_q_value(p, lambda_=0.5)
    q_bh = _bh_fdr(p)

    # (i) Strong correlation between Storey q and BH-adjusted p under the null.
    corr = float(np.corrcoef(q_storey, q_bh)[0, 1])
    assert corr > 0.99, f"corr(Storey q, BH q) = {corr:.4f}, expected > 0.99"

    # (ii) max q ≈ max p (BH at largest-p rank gives raw_q = p_max; Storey
    # scales by pi_0 ≤ 1, so max q ≤ max p; under uniform null pi_0 ≈ 1).
    assert abs(q_storey.max() - p.max()) < 0.05


def test_n_jobs_is_accepted_and_respected():
    """``n_jobs`` is wrapper-passed by ``with_stability`` and must not crash;
    pass ``n_jobs=2`` and assert the helper returns the same beta as the
    serial path (``n_jobs=1``) for byte-for-byte deterministic dispatch.
    """
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 60, 2, 3
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * gpath
        + 0.4 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    cohort_df = _make_cohort_df(cogn, gpath)

    df_serial = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_jobs=1,
    )
    df_parallel = fit_interaction_term_de(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_jobs=2,
    )
    assert len(df_parallel) == n_ct * n_gene
    # Joblib threading dispatches the same callable on the same args; the
    # result must be exactly equal to the serial path.
    np.testing.assert_array_equal(
        df_parallel["cell_type"].to_numpy(),
        df_serial["cell_type"].to_numpy(),
    )
    np.testing.assert_array_equal(
        df_parallel["gene"].to_numpy(),
        df_serial["gene"].to_numpy(),
    )
    np.testing.assert_allclose(
        df_parallel["beta_interaction"].to_numpy(),
        df_serial["beta_interaction"].to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        df_parallel["p"].to_numpy(),
        df_serial["p"].to_numpy(),
        equal_nan=True,
    )


def test_unknown_kwarg_raises_typeerror():
    """Strict-at-the-leaf contract: passing a kwarg the helper does not
    declare must raise :class:`TypeError`.

    The driver (``run_cohort_inference._run_one_method``) filters its
    helper kwargs through :func:`inspect.signature` so unexpected kwargs
    are never forwarded; this test pins the leaf contract so future
    refactors that drop or rename a parameter cannot silently swallow the
    typo.
    """
    rng = np.random.default_rng(1)
    n = 30
    gpath = rng.standard_normal(n)
    cogn = rng.standard_normal(n)
    pseudobulk = rng.standard_normal((n, 1, 1))
    cohort_df = _make_cohort_df(cogn, gpath)
    with pytest.raises(TypeError):
        fit_interaction_term_de(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            gene_names=["G0"],
            foo_bar=42,
        )


def test_interaction_ci_is_z_based_and_brackets_beta():
    rng = np.random.default_rng(2)
    n = 200
    pb = rng.normal(size=(n, 1, 1))
    df = pd.DataFrame({"cogn_global": rng.normal(size=n), "gpath": rng.normal(size=n)})
    out = fit_interaction_term_de(pb, df, n_jobs=1)
    r = out.iloc[0]
    assert {"beta_interaction_ci_lo_95", "beta_interaction_ci_hi_95"} <= set(out.columns)
    z = 1.959963984540054
    assert abs(r["beta_interaction_ci_lo_95"] - (r["beta_interaction"] - z * r["se_interaction"])) < 1e-6
    assert abs(r["beta_interaction_ci_hi_95"] - (r["beta_interaction"] + z * r["se_interaction"])) < 1e-6


def test_interaction_ci_nan_on_constant_gene():
    n = 50
    pb = np.zeros((n, 1, 1))   # constant gene => ill-conditioned guard => NaN row
    df = pd.DataFrame({"cogn_global": np.arange(n) * 1.0, "gpath": np.arange(n) * 0.5})
    out = fit_interaction_term_de(pb, df, n_jobs=1)
    assert np.isnan(out["beta_interaction_ci_lo_95"].iloc[0])


def test_outcome_pathology_col_rename_reproduces_default():
    """Passing ``outcome_col``/``pathology_col`` with renamed columns reproduces
    the EXACT output of the default ``cogn_global``/``gpath`` contract.

    Backward-compat contract for the cohort abstraction: the estimand is
    decoupled from the column NAMES, not the column ROLES. A cohort adapter that
    supplies its outcome under a different name must recover the identical fit
    (byte-for-byte frame equality) as the deployed ROSMAP path.
    """
    rng = np.random.default_rng(11)
    n_subj, n_ct, n_gene = 80, 2, 3
    gpath = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * gpath
        + 0.5 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    df_default = fit_interaction_term_de(
        pseudobulk,
        pd.DataFrame({"cogn_global": cogn, "gpath": gpath}),
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_jobs=1,
    )
    df_renamed = fit_interaction_term_de(
        pseudobulk,
        pd.DataFrame({"y2": cogn, "p2": gpath}),
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        outcome_col="y2",
        pathology_col="p2",
        n_jobs=1,
    )
    pd.testing.assert_frame_equal(df_default, df_renamed)


def test_missing_custom_outcome_col_raises_with_that_name():
    """The required-column guard uses the CONFIGURED name: a df lacking the
    named ``outcome_col`` raises ``ValueError`` naming that column, not the
    hardcoded ``cogn_global``."""
    n = 20
    pb = np.zeros((n, 1, 1))
    # Has default cogn_global/gpath but NOT the requested 'casi'.
    df = pd.DataFrame({"cogn_global": np.arange(n) * 1.0, "gpath": np.arange(n) * 0.5})
    with pytest.raises(ValueError, match="casi"):
        fit_interaction_term_de(pb, df, outcome_col="casi", n_jobs=1)
