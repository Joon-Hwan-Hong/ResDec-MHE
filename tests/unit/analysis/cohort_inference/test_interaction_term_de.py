"""Tests for src/analysis/cohort_inference/interaction_term_de.py."""
from __future__ import annotations

import numpy as np

from src.analysis.cohort_inference.interaction_term_de import (
    _storey_q_value,
    fit_interaction_term_de,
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
    df = fit_interaction_term_de(
        pseudobulk,
        cogn=cogn,
        pathology=gpath,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert len(df) == 1
    assert abs(df["beta_interaction"].iloc[0] - 0.5) < 0.1
    assert df["p"].iloc[0] < 0.01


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
        df = fit_interaction_term_de(
            pseudobulk,
            cogn=cogn,
            pathology=gpath,
            cell_type_names=["CT0"],
            gene_names=["G0"],
        )
        p_values.append(df["p"].iloc[0])
    from scipy.stats import kstest

    _, ks_p = kstest(p_values, "uniform")
    assert ks_p > 0.01  # not too far from uniform


def test_fit_interaction_drops_nan_subjects():
    """NaN in any input column drops the subject; n_used reflects this."""
    n = 20
    pseudobulk = np.zeros((n, 1, 1), dtype=float)
    cogn = np.arange(n, dtype=float)
    cogn[3] = np.nan
    cogn[7] = np.nan
    gpath = np.linspace(0, 1, n)
    df = fit_interaction_term_de(
        pseudobulk,
        cogn=cogn,
        pathology=gpath,
        cell_type_names=["CT0"],
        gene_names=["G0"],
    )
    assert df["n_used"].iloc[0] == n - 2


def test_storey_q_clamped_to_1_over_n():
    """When all p < lambda (pi_0 = 1/n floor active), q values are positive
    and monotone non-decreasing in rank — but may fall below p (Storey 2002,
    unlike BH-adjusted p)."""
    p = np.linspace(0.001, 0.4, 100)  # all below lambda=0.5
    q = _storey_q_value(p, lambda_=0.5)
    # All q values strictly positive (1/n clamp prevents zero).
    assert q.min() > 0
    # Bounded above by 1.
    assert (q <= 1.0).all()
    # Storey monotonicity: q is non-decreasing when sorted by p ascending.
    sort_idx = np.argsort(p)
    q_sorted = q[sort_idx]
    assert np.all(np.diff(q_sorted) >= -1e-12), (
        "Storey q must be monotone non-decreasing in p-rank"
    )
