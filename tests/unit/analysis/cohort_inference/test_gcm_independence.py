"""Tests for src/analysis/cohort_inference/gcm_independence.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kstest

from src.analysis.cohort_inference.gcm_independence import fit_gcm


def _make_cohort_df(cogn: np.ndarray, gpath: np.ndarray) -> pd.DataFrame:
    """Build a minimal cohort_df with the columns required by the contract."""
    return pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(len(cogn))],
            "cogn_global": cogn,
            "gpath": gpath,
        }
    )


def test_gcm_recovers_dependence():
    """Direct gene -> cogn arrow with pathology held constant ⇒ residuals
    are correlated and GCM rejects.

    DGP: ``gene = 0.5 * pathology + e_gene``, then ``cogn = 0.5 * gene + e_cogn``
    where ``e_gene``, ``e_cogn`` are independent. After regressing each on
    pathology, the residuals satisfy ``r_gene = e_gene`` and
    ``r_cogn = 0.5 * e_gene + e_cogn``, so ``cov(r_cogn, r_gene) > 0``. GCM
    should reject conditional independence.
    """
    rng = np.random.default_rng(0)
    n = 300
    pathology = rng.standard_normal(n)
    e_gene = rng.standard_normal(n) * 0.5
    e_cogn = rng.standard_normal(n) * 0.5
    gene = 0.5 * pathology + e_gene
    cogn = 0.5 * gene + e_cogn
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, pathology)
    df = fit_gcm(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    assert df["p"].iloc[0] < 0.05, (
        f"expected GCM to reject under direct gene->cogn arrow, got p={df['p'].iloc[0]}"
    )


def test_gcm_null_independence_uniform_p():
    """gene ⊥ cogn | pathology by construction ⇒ p-values approximately uniform.

    DGP: gene and cogn each depend on pathology with INDEPENDENT noise terms,
    so the residuals after partialing out pathology are independent and the
    GCM null holds. Over many trials the p-values should be uniform on [0, 1]
    (KS-test on uniform should not reject at p_ks > 0.01).
    """
    p_values = []
    for seed in range(80):
        rng = np.random.default_rng(seed)
        n = 200
        pathology = rng.standard_normal(n)
        gene = pathology + rng.standard_normal(n) * 0.5
        cogn = pathology + rng.standard_normal(n) * 0.5  # independent of e_gene
        pseudobulk = gene.reshape(n, 1, 1)
        cohort_df = _make_cohort_df(cogn, pathology)
        df = fit_gcm(
            pseudobulk,
            cohort_df,
            cell_type_names=["CT0"],
            gene_names=["G0"],
        )
        p_values.append(df["p"].iloc[0])
    _, ks_p = kstest(p_values, "uniform")
    # Loose threshold (0.01) accounts for KS at n=80 having moderate type-I rate;
    # mirrors test_interaction_term_de.test_fit_interaction_null_p_uniform.
    assert ks_p > 0.01, f"GCM null p-values not uniform; KS p={ks_p}"


def test_gcm_drops_nan_subjects():
    """NaN in cogn / gpath / gene_vec drops the subject; n_used reflects this."""
    rng = np.random.default_rng(2)
    n = 60
    pathology = rng.standard_normal(n)
    gene = pathology + rng.standard_normal(n) * 0.4
    cogn = pathology + rng.standard_normal(n) * 0.4
    cogn[3] = np.nan
    cogn[7] = np.nan
    pathology[15] = np.nan
    gene[20] = np.nan
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, pathology)
    df = fit_gcm(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    # 4 distinct NaN-rows expected after the union mask.
    assert df["n_used"].iloc[0] == n - 4


def test_gcm_effect_size_and_sign():
    """effect_size = |T_stat| / sqrt(n_used); effect_sign = sign(T_stat); p set."""
    rng = np.random.default_rng(3)
    n = 250
    pathology = rng.standard_normal(n)
    e_gene = rng.standard_normal(n) * 0.5
    e_cogn = rng.standard_normal(n) * 0.5
    # Negative gene -> cogn arrow ⇒ negative residual covariance ⇒ T_stat < 0.
    gene = 0.5 * pathology + e_gene
    cogn = -0.5 * gene + e_cogn
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, pathology)
    df = fit_gcm(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    t = float(df["T_stat"].iloc[0])
    n_used = int(df["n_used"].iloc[0])
    assert df["effect_size"].iloc[0] >= 0
    assert abs(df["effect_size"].iloc[0] - abs(t) / np.sqrt(n_used)) < 1e-12
    expected_sign = np.sign(t) if t != 0.0 else 1.0
    assert df["effect_sign"].iloc[0] == expected_sign
    # Negative DGP: confirm effect_sign actually picked up the negative branch.
    assert df["effect_sign"].iloc[0] == -1.0
    assert np.isfinite(df["p"].iloc[0])


def test_gcm_rank_deficient_returns_nan():
    """Gene perfectly correlated with pathology ⇒ zero residual variance for
    r_gene ⇒ T_stat denominator = 0 ⇒ NaN row."""
    rng = np.random.default_rng(4)
    n = 50
    pathology = rng.standard_normal(n)
    gene = pathology  # perfect correlation ⇒ r_gene == 0 after OLS
    cogn = 0.5 * pathology + rng.standard_normal(n) * 0.5
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, pathology)
    df = fit_gcm(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    for col in ("T_stat", "p", "effect_size", "effect_sign", "q_storey", "q_per_ct_bh"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"


def test_gcm_joblib_parallel_matches_serial():
    """Threaded joblib (n_jobs=2) over multiple (CT, gene) pairs matches n_jobs=1."""
    rng = np.random.default_rng(5)
    n_subj, n_ct, n_gene = 50, 2, 3
    pathology = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * pathology
        + 0.2 * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    cohort_df = _make_cohort_df(cogn, pathology)

    out_serial = fit_gcm(pseudobulk, cohort_df, n_jobs=1)
    out_parallel = fit_gcm(pseudobulk, cohort_df, n_jobs=2)
    assert len(out_serial) == n_ct * n_gene
    assert len(out_parallel) == n_ct * n_gene
    assert (
        out_serial["cell_type"].to_numpy() == out_parallel["cell_type"].to_numpy()
    ).all()
    assert (
        out_serial["gene"].to_numpy() == out_parallel["gene"].to_numpy()
    ).all()

    numeric_cols = [
        "T_stat",
        "p",
        "effect_size",
        "effect_sign",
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


def test_gcm_n_used_below_threshold_returns_nan_row():
    """When finite_count < 4 (need >=2 OLS df_residual on each of two fits),
    row appended with NaN fields and correct n_used."""
    n = 10
    rng = np.random.default_rng(7)
    pathology = rng.standard_normal(n)
    cogn = rng.standard_normal(n)
    # Make all but 3 subjects NaN in cogn ⇒ finite count = 3.
    cogn[3:] = np.nan
    pseudobulk = rng.standard_normal((n, 1, 1))
    cohort_df = _make_cohort_df(cogn, pathology)
    df = fit_gcm(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    assert df["n_used"].iloc[0] == 3
    for col in ("T_stat", "p", "effect_size", "effect_sign", "q_storey", "q_per_ct_bh"):
        assert np.isnan(df[col].iloc[0]), f"expected NaN for column {col}"
