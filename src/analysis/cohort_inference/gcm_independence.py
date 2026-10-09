"""Per-(CT, gene) Generalised Covariance Measure (GCM) test of
``gene ⊥ cogn | pathology``.

The GCM test (Shah & Peters 2020) reduces conditional independence to a
covariance test on residuals: regress each of cogn and gene_expr on
pathology, then test whether the residual products have zero mean. Per
(CT, gene) the helper:

1. Fits ``cogn = alpha_y + beta_y * gpath + e_cogn`` by OLS with HC3 robust
   SEs and extracts the residuals ``r_cogn``.
2. Fits ``gene_expr = alpha_x + beta_x * gpath + e_gene`` by OLS with HC3
   robust SEs and extracts the residuals ``r_gene``.
3. Computes ``R = r_cogn * r_gene`` and the test statistic

       T = sqrt(n) * mean(R) / sqrt(mean(R^2) - mean(R)^2)

   exactly mirroring the univariate branch of the R reference
   ``GeneralisedCovarianceMeasure::gcm.test`` (population variance with
   ``ddof=0``; the Shah-Peters asymptotic argument absorbs the bias into
   the lower-order CLT remainder).
4. Two-sided p-value ``p = 2 * (1 - Phi(|T|))`` from the asymptotic null
   ``T ~ N(0, 1)`` under H_0: ``gene ⊥ cogn | pathology``.

HC3 robust SEs are not directly used in the test statistic but are kept
for downstream contract consistency with the sibling helpers
(:func:`src.analysis.cohort_inference.interaction_term_de.fit_interaction_term_de`,
:func:`src.analysis.cohort_inference.formal_mediation.fit_formal_mediation`,
:func:`src.analysis.cohort_inference.quantile_regression.fit_quantile_regression`).
HC3 only affects standard errors; the OLS point estimates -- and thus the
residuals used by GCM -- are identical to default OLS.

NO method substitutions. Partial-correlation tests are NOT used as a stand-in:
they assume joint Gaussianity of ``(gene, cogn, pathology)``, while GCM is
distribution-free under the Shah-Peters CLT regularity conditions.

Multiple-testing adjustments: Storey 2002 q-values across all (CT, gene) p,
and per-CT BH-FDR within each CT's gene-level p.

Reference: Shah & Peters (2020) The hardness of conditional independence
testing and the generalised covariance measure, Annals of Statistics
48(3): 1514-1538, DOI 10.1214/19-AOS1857.
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.stats import norm

from src.analysis.cohort_inference._helpers import consensus_sign, covariate_blocks
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_gcm"]


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    T_stat: float
    p: float
    effect_size: float
    effect_sign: float
    n_used: int


def _ols_residuals(
    y: NDArray, path: NDArray, covariates: NDArray | None = None,
) -> NDArray | None:
    """OLS residuals of ``y`` on ``[1, path]`` (or ``[1, path, Z]``) with HC3 robust SEs.

    ``covariates`` (``Z``, shape ``(n, k)``) enter as added main effects, so
    both cognition and expression are residualized on pathology plus ``Z``.
    ``None`` builds exactly the unadjusted ``[1, path]`` design.

    HC3 cov_type only changes the reported standard errors; the OLS point
    estimates and hence the residuals are identical to default OLS. HC3 is
    used for parity with sibling helpers in this package (interaction_term_de,
    formal_mediation, quantile_regression) where SEs feed into downstream
    quantities.

    Returns ``None`` on a singular design, non-finite fit, or degenerate
    residuals. Degeneracy is detected when ``std(resid) / std(y) < 1e-12``,
    which catches the perfect-collinearity case (``y`` exactly an affine
    function of ``path`` ⇒ residuals are all machine-epsilon ~1e-16). The
    guard is necessary because ``[1, path]`` is full-rank even when ``y``
    is a perfect linear function of ``path``: the rank check passes, OLS
    produces all-zero residuals, and the GCM ratio explodes from
    floating-point noise. Mirrors the rank-deficiency guards in
    ``formal_mediation._fit_one_pair`` and
    ``quantile_regression._process_one_pair``.
    """
    if covariates is None:
        X = sm.add_constant(path, has_constant="add")
    else:
        X = sm.add_constant(np.column_stack([path, covariates]), has_constant="add")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    try:
        res = sm.OLS(y, X).fit()
    except (np.linalg.LinAlgError, ValueError):
        return None
    resid = np.asarray(res.resid, dtype=np.float64)
    if not np.all(np.isfinite(resid)):
        return None
    y_std = float(np.std(y))
    if y_std == 0.0:
        # Constant ``y`` ⇒ OLS regresses constant on path ⇒ zero residuals
        # ⇒ degenerate test. Constant ``cogn`` or ``gene`` is biologically
        # uninteresting; a NaN row is the right contract.
        return None
    if float(np.std(resid)) / y_std < 1e-12:
        return None
    return resid


def _gcm_test_stat(r_cogn: NDArray, r_gene: NDArray) -> float:
    """Univariate GCM statistic ``T = sqrt(n) * mean(R) / sqrt(mean(R^2) - mean(R)^2)``.

    Matches the ``test.statistic`` line in the GCM R reference
    (``rdrr.io/cran/GeneralisedCovarianceMeasure/src/R/gcm.R``):

        meanR <- mean(R)
        test.statistic <- sqrt(nn) * meanR / sqrt(mean(R.sq) - meanR^2)

    Uses population variance (``ddof=0``) per the reference; the
    Shah-Peters asymptotic CLT absorbs the O(1/n) bias.

    Returns ``nan`` if the denominator is non-positive (degenerate residuals,
    e.g., one fit was rank-deficient and silently returned all zeros, or the
    residual products are constant).
    """
    R = r_cogn * r_gene
    n = R.size
    mean_R = float(np.mean(R))
    mean_R_sq = float(np.mean(R * R))
    var_R = mean_R_sq - mean_R * mean_R
    if not np.isfinite(var_R) or var_R <= 0:
        return float("nan")
    sd_R = float(np.sqrt(var_R))
    t = float(np.sqrt(n)) * mean_R / sd_R
    if not np.isfinite(t):
        return float("nan")
    return t


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    covariates: NDArray | None = None,
) -> _RowDict:
    """Compute GCM T-statistic + asymptotic p for one (CT, gene) pair after
    NaN drop. ``covariates`` (``(n_subj, k)`` or ``None``) are added to both
    residualizations; a donor with a non-finite covariate is dropped."""
    valid = np.isfinite(cogn) & np.isfinite(path) & np.isfinite(gene_vec)
    n_cov = 0
    if covariates is not None:
        valid &= np.all(np.isfinite(covariates), axis=1)
        n_cov = int(covariates.shape[1])
    n_used = int(valid.sum())
    nan = float("nan")
    row: _RowDict = {
        "cell_type": ct_name,
        "gene": gene_name,
        "T_stat": nan,
        "p": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "n_used": n_used,
    }
    # OLS has 2 parameters per residualization; need n_used >= 4 so that
    # df_residual >= 2 on both fits AND the variance of R is well-defined
    # (variance with n=1 is meaningless even when df_residual=0 case is
    # bypassed). Stricter than statsmodels' minimum to keep T well-defined.
    # Each covariate adds one parameter to both fits, so the floor moves with k.
    if n_used < 4 + n_cov:
        return row
    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]
    cov_v = covariates[valid] if covariates is not None else None

    r_cogn = _ols_residuals(cogn_v, path_v, cov_v)
    if r_cogn is None:
        return row
    r_gene = _ols_residuals(gene_v, path_v, cov_v)
    if r_gene is None:
        return row

    t = _gcm_test_stat(r_cogn, r_gene)
    if not np.isfinite(t):
        return row

    p = float(2.0 * (1.0 - norm.cdf(abs(t))))
    if not np.isfinite(p):
        return row

    sign = consensus_sign(t)

    row.update(
        T_stat=t,
        p=p,
        effect_size=abs(t) / float(np.sqrt(n_used)),
        effect_sign=sign,
    )
    return row


def fit_gcm(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_jobs: int = -1,
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Per-(CT, gene) Generalised Covariance Measure (GCM) test of
    ``gene ⊥ cogn | pathology`` (Shah & Peters 2020).

    Per (CT, gene):

    1. Fit ``cogn = alpha_y + beta_y * gpath + e_cogn`` by OLS (HC3 robust SEs;
       HC3 affects SE reporting only — point estimates and residuals match
       default OLS) and extract residuals ``r_cogn``.
    2. Fit ``gene_expr = alpha_x + beta_x * gpath + e_gene`` by OLS (HC3) and
       extract residuals ``r_gene``.
    3. ``R = r_cogn * r_gene``;
       ``T = sqrt(n) * mean(R) / sqrt(mean(R^2) - mean(R)^2)``.
       Population variance (``ddof=0``) per the R reference
       ``GeneralisedCovarianceMeasure::gcm.test`` univariate branch.
    4. Two-sided p ``= 2 * (1 - Phi(|T|))`` from the asymptotic null
       ``T ~ N(0, 1)``.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk array. Shape ``(n_subj, n_ct, n_gene)``.
    cohort_df
        Per-subject covariate table with the outcome + pathology columns named
        by ``outcome_col`` / ``pathology_col`` (defaults ``cogn_global`` /
        ``gpath``). Length must equal ``n_subj`` (row order aligns to
        ``pseudobulk`` axis 0).
    cell_type_names
        Length-``n_ct`` list of CT names. Defaults to
        ``[f"CT{i}" for i in range(n_ct)]`` if ``None``.
    gene_names
        Length-``n_gene`` list of gene names. Defaults to
        ``[f"G{i}" for i in range(n_gene)]`` if ``None``.
    outcome_col
        Name of the outcome column in ``cohort_df``. Defaults to
        ``"cogn_global"``, the deployed ROSMAP outcome measured once at death.
        Naming a different column keeps the estimand and changes only which
        quantity pathology is being moderated against: a decline-resilience run
        names each donor's own rate of cognitive change, and a cohort adapter
        names its own harmonized composite.
    pathology_col
        Name of the pathology column in ``cohort_df``. Defaults to ``"gpath"``,
        the deployed ROSMAP global pathology burden. Cohort adapters name their
        own pathology (a gpath-mirroring neuropath composite, or CPS).
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs, using the
        ``threading`` backend. Unlike the HC3 sibling helpers
        (interaction_term_de / formal_mediation), GCM uses DEFAULT
        ``sm.OLS(y, X).fit()`` (no ``cov_type``); the default OLS fit is a
        single BLAS lstsq-style solve that GENUINELY releases the GIL, so
        threading parallelizes effectively and avoids loky's per-cell
        pickling/process overhead. A 2000-cell micro-benchmark measured
        threading at ~12x FASTER than loky here (ratio 0.08x) — DO NOT switch
        this helper to loky by analogy with the IRLS/HC3 helpers. The
        cohort-level cogn / pathology arrays are closure-bound; only the
        per-pair gene_vec slice crosses the worker boundary.
    covariate_cols
        Donor-level columns of ``cohort_df`` added as main effects to BOTH
        residualizations (cognition on ``[1, path, Z]`` and expression on
        ``[1, path, Z]``). Used as given; standardize before passing. Default
        empty, which reproduces the unadjusted test exactly.
    ct_covariate_cols
        ``{cell_type_name: [columns]}`` appended after ``covariate_cols`` for
        that cell type only (a property of the population's expression
        profile, such as its nucleus count per donor).

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``T_stat`` (float, GCM test statistic)
        - ``p`` (float, two-sided asymptotic-normal p-value)
        - ``effect_size`` (float, ``abs(T_stat) / sqrt(n_used)``;
          consensus-aggregator contract: downstream multiplies by sign and
          treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(T_stat)``; consensus-aggregator
          contract: +1 for exact 0)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if outcome_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{outcome_col}'")
    if pathology_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{pathology_col}'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

    cogn_arr = cohort_df[outcome_col].to_numpy(dtype=np.float64)
    path_arr = cohort_df[pathology_col].to_numpy(dtype=np.float64)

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

    cov_by_ct = covariate_blocks(
        cohort_df, cell_type_names,
        covariate_cols=covariate_cols, ct_covariate_cols=ct_covariate_cols,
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
                    "covariates": cov_by_ct[ct_idx],
                }
            )

    # Drop inner pool to n_jobs=1 when nested inside the stability wrapper's
    # outer loky pool (avoid threading-inside-loky thread oversubscription).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(pair_args) == 1:
        rows = [_process_one_pair(**args) for args in pair_args]
    else:
        # Threading: default OLS solve releases the GIL (measured threading
        # ~12x faster than loky here — see the n_jobs docstring).
        rows = Parallel(n_jobs=inner_n_jobs, backend="threading")(
            delayed(_process_one_pair)(**args) for args in pair_args
        )

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = storey_q_value(p_vec, lambda_=0.5)

    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    return df[
        [
            "cell_type",
            "gene",
            "T_stat",
            "p",
            "effect_size",
            "effect_sign",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
