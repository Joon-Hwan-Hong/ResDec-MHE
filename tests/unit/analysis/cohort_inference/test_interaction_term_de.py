"""Tests for src/analysis/cohort_inference/interaction_term_de.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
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
