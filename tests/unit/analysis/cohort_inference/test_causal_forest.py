"""Tests for src/analysis/cohort_inference/causal_forest.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.causal_forest import fit_causal_forest


def _make_cohort_df(cogn: np.ndarray, gpath: np.ndarray) -> pd.DataFrame:
    """Build a minimal cohort_df with the columns required by the contract."""
    return pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(len(cogn))],
            "cogn_global": cogn,
            "gpath": gpath,
        }
    )


def test_recovers_known_treatment_effect():
    """Constant ATE = 0.5: T -> Y with no heterogeneity; recover ATE within 0.1, p < 0.05."""
    rng = np.random.default_rng(0)
    n_subj, n_ct, n_gene = 250, 1, 5
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    # Y = 0.5 * (standardized gpath) + small modifier-driven noise + epsilon.
    # Standardize T inside fit; here construct cogn so that the marginal regression
    # on standardized T has slope 0.5.
    t_std = (gpath - gpath.mean()) / gpath.std()
    cogn = (
        0.5 * t_std
        + 0.1 * pseudobulk[:, 0, 0]
        + 0.3 * rng.standard_normal(n_subj)
    )
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=200,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
    )
    assert len(df) == 1
    ate = float(df["ate"].iloc[0])
    p = float(df["p"].iloc[0])
    assert abs(ate - 0.5) < 0.1, f"expected ATE near 0.5, got {ate}"
    assert p < 0.05, f"expected p < 0.05 under nonzero ATE, got {p}"


def test_no_effect_under_null():
    """T independent of Y: |ATE| small and p > 0.05."""
    rng = np.random.default_rng(1)
    n_subj, n_ct, n_gene = 250, 1, 5
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    # Cogn is independent of gpath.
    cogn = rng.standard_normal(n_subj)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=200,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
    )
    assert len(df) == 1
    ate = float(df["ate"].iloc[0])
    p = float(df["p"].iloc[0])
    assert abs(ate) < 0.2, f"expected |ATE| small under null, got {ate}"
    assert p > 0.05, f"expected p > 0.05 under null, got {p}"


def test_top_k_genes_present():
    """top_k=3 -> 3 comma-separated gene names in output."""
    rng = np.random.default_rng(2)
    n_subj, n_ct, n_gene = 100, 1, 6
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    cogn = 0.4 * gpath + 0.2 * pseudobulk[:, 0, 0] + 0.3 * rng.standard_normal(n_subj)
    cohort_df = _make_cohort_df(cogn, gpath)
    gene_names = [f"GENE_{i}" for i in range(n_gene)]
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=gene_names,
        n_estimators=100,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
        top_k_genes=3,
    )
    top_str = str(df["top_k_effect_modifier_genes"].iloc[0])
    parts = [s.strip() for s in top_str.split(",")]
    assert len(parts) == 3, f"expected 3 comma-separated genes, got {parts}"
    for g in parts:
        assert g in gene_names, f"unexpected gene name {g!r} not in input list"


def test_drops_nan_subjects():
    """NaN in cogn/gpath -> drop; n_used reflects."""
    rng = np.random.default_rng(3)
    n_subj, n_ct, n_gene = 120, 1, 4
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    cogn = 0.3 * gpath + 0.3 * rng.standard_normal(n_subj)
    # Introduce 5 NaN in cogn and 7 NaN in gpath, including 2 overlapping subjects.
    nan_cogn_idx = np.array([3, 17, 41, 88, 105])
    nan_gpath_idx = np.array([3, 17, 22, 33, 60, 77, 99])  # 3, 17 overlap
    cogn[nan_cogn_idx] = np.nan
    gpath[nan_gpath_idx] = np.nan
    expected_drop = np.unique(np.concatenate([nan_cogn_idx, nan_gpath_idx])).size
    expected_n_used = n_subj - expected_drop
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=100,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
    )
    n_used = int(df["n_used"].iloc[0])
    assert n_used == expected_n_used, (
        f"expected n_used={expected_n_used} after NaN drop, got {n_used}"
    )


def test_effect_size_and_sign():
    """effect_size = |ate|; effect_sign = sign(ate); p column matches z-score derivation."""
    from scipy.stats import norm as _norm

    rng = np.random.default_rng(4)
    n_subj, n_ct, n_gene = 200, 1, 4
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    t_std = (gpath - gpath.mean()) / gpath.std()
    cogn = -0.4 * t_std + 0.3 * rng.standard_normal(n_subj)  # negative effect
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=200,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
    )
    ate = float(df["ate"].iloc[0])
    ate_se = float(df["ate_se"].iloc[0])
    z = float(df["z_stat"].iloc[0])
    p = float(df["p"].iloc[0])
    eff_size = float(df["effect_size"].iloc[0])
    eff_sign = float(df["effect_sign"].iloc[0])
    assert eff_size == abs(ate)
    # Negative ATE expected here.
    assert eff_sign == np.sign(ate)
    assert eff_sign != 0.0  # non-degenerate
    # z = ate / ate_se
    assert abs(z - ate / ate_se) < 1e-9
    # p = 2 * (1 - Phi(|z|))
    expected_p = 2.0 * (1.0 - _norm.cdf(abs(z)))
    assert abs(p - expected_p) < 1e-9


def test_handles_low_variance_gene_columns():
    """Zero-variance gene columns should not crash CausalForestDML."""
    rng = np.random.default_rng(5)
    n_subj, n_ct, n_gene = 150, 1, 5
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    # Force genes 0 and 2 to be zero-variance (constant).
    pseudobulk[:, 0, 0] = 1.0
    pseudobulk[:, 0, 2] = -2.5
    gpath = rng.standard_normal(n_subj)
    cogn = 0.3 * gpath + 0.2 * pseudobulk[:, 0, 1] + 0.3 * rng.standard_normal(n_subj)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=100,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
    )
    assert len(df) == 1
    # No NaN in core stats — fit must have succeeded.
    assert np.isfinite(float(df["ate"].iloc[0]))
    assert np.isfinite(float(df["ate_se"].iloc[0]))
    assert np.isfinite(float(df["p"].iloc[0]))


def test_output_schema():
    """Output DataFrame has the contract columns in the documented order."""
    rng = np.random.default_rng(6)
    n_subj, n_ct, n_gene = 100, 2, 4
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene)).astype(np.float64)
    gpath = rng.standard_normal(n_subj)
    cogn = 0.3 * gpath + 0.2 * rng.standard_normal(n_subj)
    cohort_df = _make_cohort_df(cogn, gpath)
    df = fit_causal_forest(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT_A", "CT_B"],
        gene_names=[f"G{i}" for i in range(n_gene)],
        n_estimators=80,
        min_samples_leaf=10,
        seed=42,
        n_jobs=1,
        top_k_genes=2,
    )
    expected_cols = [
        "cell_type",
        "ate",
        "ate_se",
        "ate_ci_lo_95",
        "ate_ci_hi_95",
        "z_stat",
        "p",
        "effect_size",
        "effect_sign",
        "top_k_effect_modifier_genes",
        "cate_mean",
        "cate_std",
        "q_storey",
        "q_per_ct_bh",
        "n_used",
    ]
    assert list(df.columns) == expected_cols
    # Per-CT only: one row per CT.
    assert list(df["cell_type"]) == ["CT_A", "CT_B"]


def test_causal_forest_ci_matches_z_and_present():
    rng = np.random.default_rng(3)
    n = 220
    pb = rng.normal(size=(n, 1, 8))
    df = pd.DataFrame({"cogn_global": rng.normal(size=n), "gpath": rng.normal(size=n)})
    out = fit_causal_forest(pb, df, n_estimators=80, min_samples_leaf=10, n_jobs=1, seed=0)
    r = out.iloc[0]
    assert {"ate_ci_lo_95", "ate_ci_hi_95"} <= set(out.columns)
    if np.isfinite(r["ate"]):
        z = 1.959963984540054
        assert abs(r["ate_ci_lo_95"] - (r["ate"] - z * r["ate_se"])) < 1e-6
        assert abs(r["ate_ci_hi_95"] - (r["ate"] + z * r["ate_se"])) < 1e-6


def test_broadcast_carries_ate_ci_columns():
    from scripts.resdec_mhe.resilience_ops.run_cohort_inference import _broadcast_per_ct_to_per_ct_gene
    df_per_ct = pd.DataFrame({
        "cell_type": ["A"], "ate": [0.2], "ate_se": [0.1],
        "ate_ci_lo_95": [0.004], "ate_ci_hi_95": [0.396],
        "p": [0.05], "effect_size": [0.2], "effect_sign": [1.0],
    })
    out = _broadcast_per_ct_to_per_ct_gene(df_per_ct, gene_names=["g0", "g1"])
    assert {"ate_ci_lo_95", "ate_ci_hi_95"} <= set(out.columns)
    assert (out["ate_ci_lo_95"] == 0.004).all()


def test_missing_cogn_global_raises():
    """cohort_df missing cogn_global -> ValueError."""
    rng = np.random.default_rng(7)
    n_subj, n_ct, n_gene = 30, 1, 3
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
            "gpath": rng.standard_normal(n_subj),
        }
    )
    try:
        fit_causal_forest(pseudobulk, cohort_df, cell_type_names=["CT0"])
    except ValueError as e:
        assert "cogn_global" in str(e)
    else:
        raise AssertionError("expected ValueError for missing cogn_global")


def test_missing_gpath_raises():
    """cohort_df missing gpath -> ValueError."""
    rng = np.random.default_rng(8)
    n_subj, n_ct, n_gene = 30, 1, 3
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cohort_df = pd.DataFrame(
        {
            "ROSMAP_IndividualID": [f"S{i}" for i in range(n_subj)],
            "cogn_global": rng.standard_normal(n_subj),
        }
    )
    try:
        fit_causal_forest(pseudobulk, cohort_df, cell_type_names=["CT0"])
    except ValueError as e:
        assert "gpath" in str(e)
    else:
        raise AssertionError("expected ValueError for missing gpath")


def test_length_mismatch_raises():
    """len(cohort_df) != n_subj -> ValueError."""
    rng = np.random.default_rng(9)
    pseudobulk = rng.standard_normal((30, 1, 3))
    cohort_df = _make_cohort_df(rng.standard_normal(20), rng.standard_normal(20))
    try:
        fit_causal_forest(pseudobulk, cohort_df, cell_type_names=["CT0"])
    except ValueError as e:
        assert "n_subj" in str(e)
    else:
        raise AssertionError("expected ValueError for length mismatch")
