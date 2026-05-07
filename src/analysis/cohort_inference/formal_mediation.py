"""Imai-Tingley nonparametric mediation per (CT, gene).

Tests whether the (pathology -> gene -> cogn) indirect path is significant
above the direct (pathology -> cogn) path. Per (CT, gene), fits two OLS
regressions (Imai et al. 2010 *Psychological Methods*):

    M = a_0 + a * pathology + epsilon_M    (gene on pathology)
    Y = c_0 + c_prime * pathology + b * M + epsilon_Y   (cogn on pathology + gene)

Coefficients of interest:
    a        = pathology coefficient in the M-model
    b        = mediator (M) coefficient in the Y-model
    c_prime  = pathology coefficient in the Y-model

Estimands per Imai-Tingley:
    ACME            = a * b      (avg causal mediation / indirect effect)
    ADE             = c_prime    (avg direct effect)
    Total Effect    = ACME + ADE
    Prop Mediated   = ACME / Total

Bootstrap N=1000 over subjects (resample with replacement, refit both regressions
per iter) gives 95% CI as the empirical 2.5/97.5 percentiles. Empirical p-value
is the doubled minimum tail probability of the bootstrap ACME distribution
crossing zero.

Pingouin cross-check: `pingouin.mediation_analysis` is invoked per (CT, gene)
and a parametric Sobel z-test is computed from its OLS coefficients and SEs
(Sobel 1982): z = a*b / sqrt(a^2 * SE_b^2 + b^2 * SE_a^2). Reported as
``acme_p_pingouin_sobel`` for sensitivity comparison.

FDR adjustments: Storey 2002 q-values (across all (CT, gene) pairs) and
per-CT BH-FDR (within each CT's gene-level p-values) reuse the helpers
from ``interaction_term_de``.
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.stats import norm

from src.analysis.cohort_inference.interaction_term_de import (
    _bh_fdr,
    _storey_q_value,
)


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    acme: float
    acme_ci_lo_95: float
    acme_ci_hi_95: float
    acme_p: float
    acme_p_pingouin_sobel: float
    ade: float
    total_effect: float
    prop_mediated: float
    effect_size: float
    effect_sign: float
    p: float
    n_used: int


def _fit_one_pair(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
) -> tuple[float, float, float] | None:
    """Fit the two OLS regressions and return (a, b, c_prime).

    Returns ``None`` if either fit fails (singular design, etc.).

    The M-model is ``M = a_0 + a * path``; the Y-model is
    ``Y = c_0 + c_prime * path + b * M``. ``statsmodels`` with constant column
    is used so OLS standard errors are available; the bootstrap loop calls
    this same function on resampled rows.
    """
    n = cogn.size
    X_m = np.column_stack([np.ones(n), path])
    X_y = np.column_stack([np.ones(n), path, gene])
    try:
        m_fit = sm.OLS(gene, X_m).fit()
        y_fit = sm.OLS(cogn, X_y).fit()
    except (np.linalg.LinAlgError, ValueError):
        return None
    a = float(m_fit.params[1])
    c_prime = float(y_fit.params[1])
    b = float(y_fit.params[2])
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c_prime)):
        return None
    return a, b, c_prime


def _bootstrap_acme(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
    n_bootstrap: int,
    seed: int,
) -> NDArray:
    """Subject-level bootstrap of ACME = a*b. Returns finite ACME draws."""
    rng = np.random.default_rng(seed)
    n = cogn.size
    out = np.empty(n_bootstrap, dtype=np.float64)
    out.fill(np.nan)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        fit = _fit_one_pair(cogn[idx], path[idx], gene[idx])
        if fit is None:
            continue
        a_b, b_b, _ = fit
        out[i] = a_b * b_b
    return out[np.isfinite(out)]


def _pingouin_sobel_p(cogn: NDArray, path: NDArray, gene: NDArray) -> float:
    """Two-sided Sobel z-test p computed from pingouin's OLS coef/SE outputs.

    Pingouin's ``mediation_analysis`` returns OLS-based coef and SE for the
    ``M ~ X`` and ``Y ~ m`` rows (the latter from the multivariate Y-model
    that adjusts for X). Sobel 1982: ``z = a*b / sqrt(a^2*SE_b^2 + b^2*SE_a^2)``,
    two-sided p = ``2 * (1 - Phi(|z|))``. Returns NaN on any failure.
    """
    df_pg = pd.DataFrame(
        {"pathology": path, "gene": gene, "cogn": cogn}
    )
    try:
        # n_boot=500 per spec; only the OLS regression rows are used here.
        out = pg.mediation_analysis(
            data=df_pg, x="pathology", m="gene", y="cogn", n_boot=500
        )
    except Exception:
        return float("nan")
    try:
        m_row = out.loc[out["path"] == "gene ~ X"].iloc[0]
        y_row = out.loc[out["path"] == "Y ~ gene"].iloc[0]
        a = float(m_row["coef"])
        se_a = float(m_row["se"])
        b = float(y_row["coef"])
        se_b = float(y_row["se"])
    except (KeyError, IndexError):
        return float("nan")
    denom_sq = (a * a) * (se_b * se_b) + (b * b) * (se_a * se_a)
    if not np.isfinite(denom_sq) or denom_sq <= 0:
        return float("nan")
    z = (a * b) / np.sqrt(denom_sq)
    if not np.isfinite(z):
        return float("nan")
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def _empirical_p_two_sided(boot_acme: NDArray) -> float:
    """Doubled minimum tail probability around zero.

    p = 2 * min(P(boot_acme < 0), P(boot_acme > 0)), bounded above by 1.0.
    NaN if no finite bootstrap draws.
    """
    n = boot_acme.size
    if n == 0:
        return float("nan")
    p_lo = float((boot_acme < 0).mean())
    p_hi = float((boot_acme > 0).mean())
    return min(2.0 * min(p_lo, p_hi), 1.0)


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    n_bootstrap: int,
    seed: int,
) -> _RowDict:
    """Compute Imai-Tingley ACME/ADE + bootstrap CI + Sobel cross-check for
    one (CT, gene) pair after NaN drop."""
    valid = np.isfinite(cogn) & np.isfinite(path) & np.isfinite(gene_vec)
    n_used = int(valid.sum())
    nan = float("nan")
    row: _RowDict = {
        "cell_type": ct_name,
        "gene": gene_name,
        "acme": nan,
        "acme_ci_lo_95": nan,
        "acme_ci_hi_95": nan,
        "acme_p": nan,
        "acme_p_pingouin_sobel": nan,
        "ade": nan,
        "total_effect": nan,
        "prop_mediated": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "p": nan,
        "n_used": n_used,
    }
    # Y-model has 3 parameters (intercept, path, gene); need >= 4 finite obs
    # for df_residual >= 1.
    if n_used < 4:
        return row

    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]

    fit = _fit_one_pair(cogn_v, path_v, gene_v)
    if fit is None:
        return row
    a, b, c_prime = fit
    acme = a * b
    ade = c_prime
    total = acme + ade
    prop = acme / total if np.isfinite(total) and total != 0.0 else float("nan")

    boot_acme = _bootstrap_acme(cogn_v, path_v, gene_v, n_bootstrap, seed)
    if boot_acme.size > 0:
        ci_lo = float(np.percentile(boot_acme, 2.5))
        ci_hi = float(np.percentile(boot_acme, 97.5))
        acme_p = _empirical_p_two_sided(boot_acme)
    else:
        ci_lo = ci_hi = acme_p = float("nan")

    sobel_p = _pingouin_sobel_p(cogn_v, path_v, gene_v)

    sign = float(np.sign(acme))
    # np.sign returns 0 for exact 0; coerce to +1 to keep the sign column
    # non-zero for the Tier-D consensus contract.
    if sign == 0.0:
        sign = 1.0

    row.update(
        acme=acme,
        acme_ci_lo_95=ci_lo,
        acme_ci_hi_95=ci_hi,
        acme_p=acme_p,
        acme_p_pingouin_sobel=sobel_p,
        ade=ade,
        total_effect=total,
        prop_mediated=prop,
        effect_size=abs(acme),
        effect_sign=sign,
        p=acme_p,
    )
    return row


def fit_formal_mediation(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Per-(CT, gene) Imai-Tingley nonparametric mediation analysis.

    Tests whether ``pathology -> gene -> cogn`` is a significant indirect
    pathway above the direct ``pathology -> cogn`` effect. Per (CT, gene):

    1. Fit ``M = a_0 + a * gpath + epsilon_M`` (mediator on pathology).
    2. Fit ``Y = c_0 + c_prime * gpath + b * M + epsilon_Y`` (cogn on
       pathology + gene).
    3. ACME = a * b (indirect effect); ADE = c_prime (direct effect).
    4. Subject-level bootstrap of ACME for 95% CI and two-sided empirical p.
    5. Pingouin-based parametric Sobel z-test cross-check.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with required columns ``cogn_global`` and
        ``gpath``. Length must equal ``n_subj`` (row order aligns to
        ``pseudobulk`` axis 0).
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    gene_names
        Length-``n_gene`` list of gene names. Defaults to
        ``[f"G{i}" for i in range(n_gene)]`` if ``None``.
    n_bootstrap
        Number of subject-level bootstrap iterations for CI / empirical p.
    seed
        Master RNG seed; per-pair seed = ``seed + (ct_idx * n_gene + g_idx)``
        for reproducibility across joblib workers.
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs. The bootstrap
        inner loop is fast NumPy, so the OUTER loop is parallelized.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``acme`` (float, point estimate of a*b)
        - ``acme_ci_lo_95`` (float, 2.5-percentile of bootstrap)
        - ``acme_ci_hi_95`` (float, 97.5-percentile of bootstrap)
        - ``acme_p`` (float, two-sided empirical p from bootstrap)
        - ``acme_p_pingouin_sobel`` (float, parametric Sobel p from pingouin)
        - ``ade`` (float, c_prime point estimate)
        - ``total_effect`` (float, ``acme + ade``)
        - ``prop_mediated`` (float, ``acme / total_effect``)
        - ``effect_size`` (float, ``abs(acme)``; Tier-D contract)
        - ``effect_sign`` (float, ``np.sign(acme)``; Tier-D contract; +1 for 0)
        - ``p`` (float, alias for ``acme_p``; Tier-D contract)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if "cogn_global" not in cohort_df.columns:
        raise ValueError("cohort_df missing required column 'cogn_global'")
    if "gpath" not in cohort_df.columns:
        raise ValueError("cohort_df missing required column 'gpath'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    cogn_arr = cohort_df["cogn_global"].to_numpy(dtype=np.float64)
    path_arr = cohort_df["gpath"].to_numpy(dtype=np.float64)

    if cell_type_names is None:
        cell_type_names = [f"CT{i}" for i in range(n_ct)]
    if gene_names is None:
        gene_names = [f"G{i}" for i in range(n_gene)]

    if len(cell_type_names) != n_ct:
        raise ValueError(
            f"len(cell_type_names)={len(cell_type_names)} != n_ct={n_ct}"
        )
    if len(gene_names) != n_gene:
        raise ValueError(
            f"len(gene_names)={len(gene_names)} != n_gene={n_gene}"
        )

    pair_args = []
    for ct_idx, ct_name in enumerate(cell_type_names):
        for g_idx, gene_name in enumerate(gene_names):
            pair_args.append(
                {
                    "ct_name": ct_name,
                    "gene_name": gene_name,
                    "cogn": cogn_arr,
                    "path": path_arr,
                    "gene_vec": pseudobulk_arr[:, ct_idx, g_idx],
                    "n_bootstrap": n_bootstrap,
                    "seed": seed + ct_idx * n_gene + g_idx,
                }
            )

    if n_jobs == 1 or len(pair_args) == 1:
        rows = [_process_one_pair(**args) for args in pair_args]
    else:
        rows = Parallel(n_jobs=n_jobs)(
            delayed(_process_one_pair)(**args) for args in pair_args
        )

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = _storey_q_value(p_vec, lambda_=0.5)

    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = _bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    return df[
        [
            "cell_type",
            "gene",
            "acme",
            "acme_ci_lo_95",
            "acme_ci_hi_95",
            "acme_p",
            "acme_p_pingouin_sobel",
            "ade",
            "total_effect",
            "prop_mediated",
            "effect_size",
            "effect_sign",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
