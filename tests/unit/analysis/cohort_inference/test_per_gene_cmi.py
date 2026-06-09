"""Tests for src/analysis/cohort_inference/per_gene_cmi.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.per_gene_cmi import (
    _frenzel_pompe_cmi,
    fit_per_gene_cmi,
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


def test_recovers_known_cmi():
    """Known dependence (X, Y) given Z ⇒ CMI > 0 and permutation p < 0.05.

    DGP: Z = noise, gene = Z + e_gene, cogn = Z + 0.8 * gene + e_cogn (direct
    gene → cogn arrow). After conditioning on Z, gene and cogn remain
    dependent (residual correlation 0.8), so I(gene; cogn | Z) > 0 and the
    null permutation (which destroys the gene-cogn dependence by shuffling
    cogn) should rarely produce a CMI as large as observed.
    """
    rng = np.random.default_rng(0)
    n = 250
    z = rng.standard_normal(n)
    e_gene = rng.standard_normal(n) * 0.3
    e_cogn = rng.standard_normal(n) * 0.3
    gene = z + e_gene
    cogn = z + 0.8 * gene + e_cogn
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, z)
    df = fit_per_gene_cmi(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        k=3,
        n_perm=200,
        seed=0,
    )
    assert len(df) == 1
    cmi = df["cmi"].iloc[0]
    p = df["p"].iloc[0]
    assert cmi > 0.05, f"expected positive CMI under direct gene->cogn arrow, got {cmi}"
    assert p < 0.05, f"expected permutation p < 0.05, got {p}"


def test_zero_cmi_under_independence():
    """X ⊥ Y | Z by construction ⇒ CMI estimate small (around 0) and p > 0.05.

    DGP: gene = Z + e_gene, cogn = Z + e_cogn with INDEPENDENT noise. After
    conditioning on Z, gene and cogn are independent.
    """
    rng = np.random.default_rng(1)
    n = 300
    z = rng.standard_normal(n)
    gene = z + rng.standard_normal(n) * 0.4
    cogn = z + rng.standard_normal(n) * 0.4
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, z)
    df = fit_per_gene_cmi(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        k=3,
        n_perm=200,
        seed=1,
    )
    assert len(df) == 1
    cmi = df["cmi"].iloc[0]
    p = df["p"].iloc[0]
    # Frenzel-Pompe CMI estimator can return small negative values when the
    # true CMI is zero (finite-sample bias of the digamma approximation).
    # Both branches are consistent with H_0; the contract is "small magnitude".
    assert abs(cmi) < 0.1, f"expected near-zero CMI under independence, got {cmi}"
    assert p > 0.05, f"expected permutation p > 0.05 under independence, got {p}"


def test_drops_nan_subjects():
    """NaN in cogn / gpath / gene drops the subject; n_used reflects this."""
    rng = np.random.default_rng(2)
    n = 80
    z = rng.standard_normal(n)
    gene = z + rng.standard_normal(n) * 0.5
    cogn = z + 0.5 * gene + rng.standard_normal(n) * 0.3
    cogn[3] = np.nan
    cogn[7] = np.nan
    z[15] = np.nan
    gene[20] = np.nan
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, z)
    df = fit_per_gene_cmi(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        k=3,
        n_perm=20,
        seed=2,
    )
    # 4 distinct rows are NaN across cogn / gpath / gene ⇒ union mask drops 4.
    assert df["n_used"].iloc[0] == n - 4


def test_effect_size_and_sign():
    """effect_size = cmi; effect_sign = +1 if delta>=0 else -1; p set."""
    rng = np.random.default_rng(3)
    n = 200
    z = rng.standard_normal(n)
    gene = z + rng.standard_normal(n) * 0.4
    cogn = z + 0.5 * gene + rng.standard_normal(n) * 0.3
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, z)
    df = fit_per_gene_cmi(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        k=3,
        n_perm=100,
        seed=3,
    )
    cmi = df["cmi"].iloc[0]
    delta = df["delta"].iloc[0]
    # effect_size always equals cmi (kept as estimand magnitude per contract).
    assert df["effect_size"].iloc[0] == cmi
    expected_sign = 1.0 if delta >= 0 else -1.0
    assert df["effect_sign"].iloc[0] == expected_sign
    assert np.isfinite(df["p"].iloc[0])


def test_perm_p_add_one_floor():
    """p > 0 even when no permutation exceeds observed (add-one floor convention).

    With a strong signal, ge_count is likely zero in n_perm=10 draws; the
    add-one-floored p = 1 / (n_perm + 1) must be > 0.
    """
    rng = np.random.default_rng(4)
    n = 200
    z = rng.standard_normal(n)
    gene = z + rng.standard_normal(n) * 0.2
    # Very strong gene -> cogn arrow ⇒ permutation null almost never matches obs.
    cogn = z + 2.0 * gene + rng.standard_normal(n) * 0.1
    pseudobulk = gene.reshape(n, 1, 1)
    cohort_df = _make_cohort_df(cogn, z)
    df = fit_per_gene_cmi(
        pseudobulk,
        cohort_df,
        cell_type_names=["CT0"],
        gene_names=["G0"],
        k=3,
        n_perm=10,
        seed=4,
    )
    p = df["p"].iloc[0]
    # Add-one floor convention: minimum possible p with n_perm=10 is 1/11.
    assert p > 0.0, f"expected p > 0, got {p}"
    assert p >= 1.0 / 11.0 - 1e-12, (
        f"expected p >= 1/(n_perm+1)=1/11, got {p}"
    )


def test_joblib_parallel_matches_serial():
    """Threaded joblib (n_jobs=2) over multiple (CT, gene) pairs matches n_jobs=1."""
    rng = np.random.default_rng(5)
    n_subj, n_ct, n_gene = 80, 2, 3
    z = rng.standard_normal(n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        0.3 * z
        + 0.4 * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    cohort_df = _make_cohort_df(cogn, z)

    out_serial = fit_per_gene_cmi(
        pseudobulk, cohort_df, k=3, n_perm=30, seed=0, n_jobs=1,
    )
    out_parallel = fit_per_gene_cmi(
        pseudobulk, cohort_df, k=3, n_perm=30, seed=0, n_jobs=2,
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
        "cmi",
        "cmi_unconditional",
        "delta",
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


def test_frenzel_pompe_estimator_independence_near_zero():
    """Direct call to ``_frenzel_pompe_cmi`` on independent (X, Y, Z) ⇒ near zero.

    Smoke test on the kernel routine: Frenzel & Pompe 2007 estimator should
    return values close to 0 (within finite-sample noise) when X ⊥ Y given Z.
    """
    rng = np.random.default_rng(7)
    n = 400
    z = rng.standard_normal(n)
    x = z + rng.standard_normal(n) * 0.5
    y = z + rng.standard_normal(n) * 0.5
    cmi = _frenzel_pompe_cmi(x, y, z, k=3)
    assert abs(cmi) < 0.1, f"expected |CMI| < 0.1 under independence, got {cmi}"


def test_frenzel_pompe_estimator_dependence_positive():
    """Direct call to ``_frenzel_pompe_cmi`` on dependent (X, Y) | Z ⇒ positive."""
    rng = np.random.default_rng(8)
    n = 400
    z = rng.standard_normal(n)
    e_x = rng.standard_normal(n) * 0.3
    e_y = rng.standard_normal(n) * 0.3
    x = z + e_x
    y = z + 0.9 * x + e_y
    cmi = _frenzel_pompe_cmi(x, y, z, k=3)
    assert cmi > 0.1, f"expected positive CMI under dependence, got {cmi}"
