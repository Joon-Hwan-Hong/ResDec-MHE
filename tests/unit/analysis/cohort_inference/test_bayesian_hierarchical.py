"""Tests for src/analysis/cohort_inference/bayesian_hierarchical.py.

Synthetic-recovery + R-hat convergence + NaN-handling + effect-size/sign
contract tests. Uses small synthetic data (n_subj=30, n_ct=2, n_gene=3) to
keep test runtime manageable; the Bayesian helper is the slowest cohort_inference
method and tests need to fit within reasonable CI budget.

JAX/NumPyro is forced onto the CPU backend for these tests to avoid GPU
OOM contention with the 8-way xdist test runner. The synthetic problems
here are tiny (≤80 subjects, ≤10 (CT, gene) pairs) so CPU is already faster
than GPU once compile-time overhead is amortised across xdist workers.
"""
from __future__ import annotations

import os

# Force JAX onto the CPU backend BEFORE importing jax/numpyro. The 8-way
# xdist test runner causes GPU OOM contention if every worker spawns its
# own JAX-on-CUDA process; CPU-mode keeps each worker self-contained.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.analysis.cohort_inference.bayesian_hierarchical import (  # noqa: E402
    fit_bayesian_hierarchical,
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


def _generate_synthetic_hierarchical(
    *,
    n_subj: int,
    n_ct: int,
    n_gene: int,
    mu_ct_true: np.ndarray,
    sigma_ct_true: np.ndarray,
    obs_sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate from the hierarchical generative model used by the helper.

    For each (ct, gene), draw beta_{ct, gene} ~ Normal(mu_ct, sigma_ct).
    Then per (subject, ct, gene): observe gene expression as standard normal,
    pathology as standard normal. The cognition outcome is the sum over (ct, gene)
    of beta_{ct, gene} * pathology * gene_expr, plus i.i.d. observation noise.

    Returns (pseudobulk, gpath, cogn, beta_matrix).
    """
    rng = np.random.default_rng(seed)
    # True per-(CT, gene) interaction betas
    beta = np.empty((n_ct, n_gene), dtype=np.float64)
    for c in range(n_ct):
        beta[c] = rng.normal(mu_ct_true[c], sigma_ct_true[c], size=n_gene)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    gpath = rng.standard_normal(n_subj)
    # Cognition outcome: sum over (ct, gene) of beta * gpath * gene_expr + noise.
    interaction_signal = (
        gpath[:, None, None] * pseudobulk * beta[None, :, :]
    ).sum(axis=(1, 2))
    cogn = interaction_signal + rng.normal(0.0, obs_sigma, size=n_subj)
    return pseudobulk, gpath, cogn, beta


def test_recovers_known_hyperparam():
    """Synthetic data with KNOWN per-CT mu and sigma; posterior mean of mu_ct
    should be close to the true generating values.

    With n_subj=80 + n_gene=5 per CT, the posterior should recover mu_ct
    within ~0.4 absolute (loose threshold for short-chain test runtime).
    """
    n_subj, n_ct, n_gene = 80, 2, 5
    mu_ct_true = np.array([0.5, -0.3])
    sigma_ct_true = np.array([0.2, 0.2])
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=mu_ct_true,
        sigma_ct_true=sigma_ct_true,
        obs_sigma=0.5,
        seed=0,
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_bayesian_hierarchical(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_chains=2,
        n_samples=400,
        n_warmup=400,
        seed=0,
    )
    # Per-CT mean of posterior mean(beta) should track the true mu_ct.
    for c, ct_name in enumerate(["CT0", "CT1"]):
        mask = df["cell_type"] == ct_name
        mu_recovered = df.loc[mask, "posterior_mean_interaction"].mean()
        assert abs(mu_recovered - mu_ct_true[c]) < 0.4, (
            f"CT={ct_name}: recovered mu={mu_recovered:.3f}, "
            f"true={mu_ct_true[c]:.3f}"
        )


def test_rhat_below_threshold_on_synthetic():
    """With 4 chains × 2000 draws (warmup=1000) the helper's convergence summary
    should report ``rhat_max_hyperparams < 1.05``.

    Tracks ONLY the hyperparameters (mu_ct + sigma_ct + tau), NOT the
    per-(CT, gene) betas — per the design doc, beta R-hat across 148K params
    is dominated by chance variation and would always exceed 1.05.

    This test uses a SMALL hierarchical fit (n_subj=30, n_ct=2, n_gene=3 ⇒
    6 betas + 4 hyperparams + 1 obs_sigma = 11 monitored params on the
    hyperparam side) so the 4 × 2000 fit completes within test budget.
    """
    n_subj, n_ct, n_gene = 30, 2, 3
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=np.array([0.4, -0.2]),
        sigma_ct_true=np.array([0.2, 0.2]),
        obs_sigma=0.4,
        seed=1,
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_bayesian_hierarchical(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_chains=4,
        n_samples=2000,
        n_warmup=1000,
        seed=2,
        rhat_threshold=1.05,
    )
    assert df.attrs.get("rhat_max_hyperparams") is not None, (
        "df.attrs must include rhat_max_hyperparams for provenance.json"
    )
    rhat_max = float(df.attrs["rhat_max_hyperparams"])
    assert rhat_max < 1.05, (
        f"rhat_max_hyperparams={rhat_max:.4f} >= 1.05; chains failed to converge"
    )


@pytest.mark.filterwarnings("ignore:.*may not have converged.*:RuntimeWarning")
def test_drops_nan_subjects():
    """NaN in cogn or gpath drops the subject globally; n_used reflects this.

    The short 2-chain x 200-draw fit here does not converge; the helper's
    R-hat diagnostic is expected and irrelevant to the NaN-drop assertion, so
    it is scoped out at the test level rather than globally.
    """
    n_subj, n_ct, n_gene = 30, 2, 3
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=np.array([0.3, -0.2]),
        sigma_ct_true=np.array([0.15, 0.15]),
        obs_sigma=0.4,
        seed=3,
    )
    # Inject 4 NaN subjects (2 in cogn, 2 in gpath).
    cogn[3] = np.nan
    cogn[7] = np.nan
    gpath[15] = np.nan
    gpath[20] = np.nan
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_bayesian_hierarchical(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_chains=2,
        n_samples=200,
        n_warmup=200,
        seed=4,
    )
    # Each row's n_used should equal the global retained-subject count
    # (NaN drop is global per the contract — partial pooling needs a single
    # subject vector across all (CT, gene)).
    assert (df["n_used"] == n_subj - 4).all()


def test_effect_size_and_sign_contract():
    """Output schema contract:
    - effect_size = |posterior_mean_interaction|
    - effect_sign = sign(posterior_mean_interaction) (+1 for exact 0)
    - p = 2 * (1 - prob_direction)
    - prob_direction in [0.5, 1] (P(beta>0) if posterior_mean > 0 else P(beta<0))
    """
    n_subj, n_ct, n_gene = 40, 2, 3
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=np.array([0.5, -0.3]),
        sigma_ct_true=np.array([0.2, 0.2]),
        obs_sigma=0.4,
        seed=5,
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_bayesian_hierarchical(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1", "G2"],
        n_chains=2,
        n_samples=400,
        n_warmup=400,
        seed=6,
    )
    assert len(df) == n_ct * n_gene
    # Required output columns.
    required_cols = {
        "cell_type",
        "gene",
        "posterior_mean_interaction",
        "ci_lo_95",
        "ci_hi_95",
        "prob_direction",
        "effect_size",
        "effect_sign",
        "p",
        "q_storey",
        "q_per_ct_bh",
        "n_used",
    }
    assert required_cols.issubset(set(df.columns)), (
        f"missing columns: {required_cols - set(df.columns)}"
    )

    # effect_size = |posterior_mean_interaction|.
    np.testing.assert_allclose(
        df["effect_size"].to_numpy(),
        np.abs(df["posterior_mean_interaction"].to_numpy()),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
    # effect_sign matches sign of posterior_mean_interaction (+1 for exact 0).
    expected_sign = np.where(
        df["posterior_mean_interaction"] >= 0,
        np.sign(df["posterior_mean_interaction"]),
        np.sign(df["posterior_mean_interaction"]),
    )
    expected_sign = np.where(expected_sign == 0.0, 1.0, expected_sign)
    np.testing.assert_array_equal(
        df["effect_sign"].to_numpy(), expected_sign
    )
    # prob_direction in [0.5, 1].
    pd_vals = df["prob_direction"].to_numpy()
    assert (pd_vals >= 0.5 - 1e-12).all()
    assert (pd_vals <= 1.0 + 1e-12).all()
    # p = 2 * (1 - prob_direction); range [0, 1]. Exact 0 is allowed and
    # occurs when prob_direction = 1.0 (all posterior draws on one side).
    p_vals = df["p"].to_numpy()
    np.testing.assert_allclose(
        p_vals, 2.0 * (1.0 - pd_vals), rtol=1e-9, atol=1e-9
    )
    assert (p_vals >= 0).all()
    assert (p_vals <= 1.0 + 1e-12).all()
    # 95% CI must envelope posterior_mean_interaction.
    means = df["posterior_mean_interaction"].to_numpy()
    los = df["ci_lo_95"].to_numpy()
    his = df["ci_hi_95"].to_numpy()
    assert (los <= means).all()
    assert (means <= his).all()


def test_validation_errors():
    """Required-column validation: missing cogn_global / gpath / mismatched length."""
    n_subj, n_ct, n_gene = 20, 2, 2
    pseudobulk = np.zeros((n_subj, n_ct, n_gene), dtype=np.float64)
    cogn = np.zeros(n_subj)
    gpath = np.zeros(n_subj)
    cohort_df = _make_cohort_df(cogn, gpath)

    # Missing cogn_global.
    bad_df = cohort_df.drop(columns=["cogn_global"])
    with pytest.raises(ValueError, match="cogn_global"):
        fit_bayesian_hierarchical(
            pseudobulk, bad_df, n_chains=1, n_samples=10, n_warmup=10, seed=0
        )

    # Missing gpath.
    bad_df = cohort_df.drop(columns=["gpath"])
    with pytest.raises(ValueError, match="gpath"):
        fit_bayesian_hierarchical(
            pseudobulk, bad_df, n_chains=1, n_samples=10, n_warmup=10, seed=0
        )

    # Length mismatch.
    bad_df = cohort_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="n_subj"):
        fit_bayesian_hierarchical(
            pseudobulk, bad_df, n_chains=1, n_samples=10, n_warmup=10, seed=0
        )


def test_n_jobs_kwarg_raises_typeerror():
    """Strict-at-the-leaf contract: ``fit_bayesian_hierarchical`` does NOT
    declare ``n_jobs`` (it fits one global NumPyro NUTS with internal chain
    parallelism), so passing it directly must raise :class:`TypeError`.

    The driver (``run_cohort_inference._run_one_method``) filters
    ``n_jobs`` out via :func:`inspect.signature` before forwarding to this
    helper; this test pins the leaf contract so future refactors that drop
    or rename a parameter cannot silently swallow the typo.
    """
    n_subj, n_ct, n_gene = 20, 1, 2
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=np.array([0.3]),
        sigma_ct_true=np.array([0.15]),
        obs_sigma=0.4,
        seed=10,
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    with pytest.raises(TypeError):
        fit_bayesian_hierarchical(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            gene_names=["G0", "G1"],
            n_chains=1,
            n_samples=50,
            n_warmup=50,
            seed=11,
            n_jobs=4,
        )


def test_unknown_kwarg_raises_typeerror():
    """Strict-at-the-leaf contract: passing a kwarg the helper does not
    declare must raise :class:`TypeError`.
    """
    n_subj, n_ct, n_gene = 20, 1, 2
    pseudobulk, gpath, cogn, _ = _generate_synthetic_hierarchical(
        n_subj=n_subj,
        n_ct=n_ct,
        n_gene=n_gene,
        mu_ct_true=np.array([0.3]),
        sigma_ct_true=np.array([0.15]),
        obs_sigma=0.4,
        seed=12,
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    with pytest.raises(TypeError):
        fit_bayesian_hierarchical(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            gene_names=["G0", "G1"],
            n_chains=1,
            n_samples=50,
            n_warmup=50,
            seed=13,
            foo_bar=42,
        )
