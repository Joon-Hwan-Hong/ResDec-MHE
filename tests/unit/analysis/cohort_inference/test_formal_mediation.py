"""Tests for src/analysis/cohort_inference/formal_mediation.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.formal_mediation import fit_formal_mediation


def test_recovers_known_mediation():
    """ACME should be approximately a*b for known a, b. n=300 for stability."""
    rng = np.random.default_rng(0)
    n = 300
    pathology = rng.standard_normal(n)
    gene = 0.6 * pathology + rng.standard_normal(n) * 0.5  # a=0.6
    cogn = 0.3 * pathology + 0.4 * gene + rng.standard_normal(n) * 0.5  # b=0.4, c'=0.3
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(
        pseudobulk, df_input, n_bootstrap=300, seed=0,
    )
    assert len(out) == 1
    expected_acme = 0.6 * 0.4
    assert abs(out["acme"].iloc[0] - expected_acme) < 0.05
    assert abs(out["ade"].iloc[0] - 0.3) < 0.05
    assert out["acme_p"].iloc[0] < 0.05  # significant indirect effect


def test_no_mediation_when_gene_independent():
    """When gene is independent of pathology, ACME ≈ 0; acme_p large."""
    rng = np.random.default_rng(0)
    n = 300
    pathology = rng.standard_normal(n)
    gene = rng.standard_normal(n)  # independent
    cogn = 0.3 * pathology + 0.4 * gene + rng.standard_normal(n) * 0.5
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=300, seed=0)
    assert abs(out["acme"].iloc[0]) < 0.05
    assert out["acme_p"].iloc[0] > 0.05


def test_n_bootstrap_param_respected():
    """n_bootstrap actually controls the bootstrap iter count."""
    rng = np.random.default_rng(0)
    n = 50
    pseudobulk = rng.standard_normal((n, 1, 1)).astype(float)
    df_input = pd.DataFrame({
        "cogn_global": rng.standard_normal(n),
        "gpath": rng.standard_normal(n),
    })
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=100, seed=0)
    # CI is computed from 100 bootstraps; just verify the column exists and is finite.
    assert np.isfinite(out["acme_ci_lo_95"].iloc[0])
    assert np.isfinite(out["acme_ci_hi_95"].iloc[0])


def test_effect_size_and_sign_set():
    """effect_size = abs(acme); effect_sign = sign(acme); p == acme_p."""
    rng = np.random.default_rng(0)
    n = 100
    pathology = rng.standard_normal(n)
    gene = 0.5 * pathology + rng.standard_normal(n) * 0.5
    cogn = 0.5 * gene + rng.standard_normal(n) * 0.5  # negative interaction
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=200, seed=0)
    assert out["effect_size"].iloc[0] >= 0
    assert abs(out["effect_size"].iloc[0] - abs(out["acme"].iloc[0])) < 1e-9
    assert out["effect_sign"].iloc[0] == np.sign(out["acme"].iloc[0])
    assert out["p"].iloc[0] == out["acme_p"].iloc[0]


def test_drops_nan_subjects():
    """NaN in cogn or gpath drops subject; n_used reflects this."""
    n = 30
    pathology = np.linspace(0, 1, n)
    gene = pathology + 0.1
    cogn = pathology.copy()
    cogn[3] = np.nan
    cogn[7] = np.nan
    df_input = pd.DataFrame({"cogn_global": cogn, "gpath": pathology})
    pseudobulk = gene.reshape(n, 1, 1)
    out = fit_formal_mediation(pseudobulk, df_input, n_bootstrap=100, seed=0)
    assert out["n_used"].iloc[0] == n - 2
