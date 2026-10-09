"""Interaction-term differential expression: per-(CT, gene) parametric test of
whether the gene-by-pathology interaction term predicts cognition above the
additive effect.

Per (CT, gene), fits OLS with HC3 robust standard errors:

    cogn_i = beta_0 + beta_1 * gpath_i + beta_2 * gene_i
             + beta_3 * (gpath_i * gene_i) + epsilon_i

Reports the test of beta_3 != 0. Multiple-testing adjustments: Storey 2002
q-values (across all (CT, gene) pairs) and per-CT BH-FDR (within each CT's
gene-level p-values).
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from numpy.typing import NDArray

from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference._helpers import consensus_sign, covariate_blocks
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import (
    _bh_style_adjust,
    bh_fdr,
    storey_q_value,
)

# Backward-compat aliases: pre-existing tests import the underscored names.
_storey_q_value = storey_q_value
_bh_fdr = bh_fdr

__all__ = [
    "_bh_fdr",
    "_bh_style_adjust",
    "_storey_q_value",
    "bh_fdr",
    "fit_interaction_term_de",
    "storey_q_value",
]


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    beta_interaction: float
    se_interaction: float
    beta_interaction_ci_lo_95: float
    beta_interaction_ci_hi_95: float
    t_stat: float
    p: float
    n_used: int
    effect_size: float
    effect_sign: float


def _fit_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    covariates: NDArray | None = None,
) -> _RowDict:
    """Fit OLS-HC3 interaction model for a single (CT, gene) pair.

    Per (CT, gene), fits ``cogn = b0 + b1*gpath + b2*gene + b3*(gpath*gene)``
    via ``statsmodels.api.OLS`` with ``fit(cov_type='HC3')`` and returns a
    row dict matching the helper's output schema. Hoisted out of
    ``fit_interaction_term_de`` so the per-pair work can be dispatched via
    ``joblib.Parallel``.

    ``covariates`` (``Z``, shape ``(n_subj, k)``) are appended as main effects
    after the four named columns, so the interaction stays at index 3; the
    conditioning guard sees the design that is actually fit. ``None`` builds
    exactly the unadjusted four-column design.
    """
    valid = (
        np.isfinite(cogn) & np.isfinite(path) & np.isfinite(gene_vec)
    )
    n_cov = 0
    if covariates is not None:
        valid &= np.all(np.isfinite(covariates), axis=1)
        n_cov = int(covariates.shape[1])
    n_used = int(valid.sum())
    row: _RowDict = {
        "cell_type": ct_name,
        "gene": gene_name,
        "beta_interaction": float("nan"),
        "se_interaction": float("nan"),
        "beta_interaction_ci_lo_95": float("nan"),
        "beta_interaction_ci_hi_95": float("nan"),
        "t_stat": float("nan"),
        "p": float("nan"),
        "n_used": n_used,
        "effect_size": float("nan"),
        "effect_sign": float("nan"),
    }
    # OLS has 4 parameters; df_residual = n - 4. Need n >= 5 so that
    # df_residual >= 1, otherwise the t-distribution and HC3 SE are
    # undefined. Each covariate adds one parameter.
    if n_used < 5 + n_cov:
        return row
    cogn_i = cogn[valid]
    path_i = path[valid]
    gene_i = gene_vec[valid]
    interaction = path_i * gene_i
    if covariates is None:
        X = np.column_stack([np.ones(n_used), path_i, gene_i, interaction])
    else:
        X = np.column_stack(
            [np.ones(n_used), path_i, gene_i, interaction, covariates[valid]]
        )
    # Ill-conditioning guard (shared with quantile_regression): a gene that is
    # near-constant within this CT makes the `gene` column near-parallel to the
    # intercept ⇒ technically full-rank but near-singular design ⇒ diverged
    # interaction coefficient (|beta| up to 580k on real data). statsmodels does
    # NOT raise on such a design (it returns a finite but meaningless estimate),
    # so guard explicitly and emit the NaN row — identical handling to an
    # exactly-singular design. See src/.../_design.py for the threshold
    # rationale + empirical validation.
    if is_ill_conditioned(X):
        return row
    try:
        model = sm.OLS(cogn_i, X)
        res = model.fit(cov_type="HC3")
        beta = float(res.params[3])
        se = float(res.bse[3])
        t = float(res.tvalues[3])
        p = float(res.pvalues[3])
    except (np.linalg.LinAlgError, ValueError):
        # Singular design (e.g., gene_i constant) — leave as NaN.
        return row
    # statsmodels can silently return 0.0 for params/bse on rank-deficient
    # designs without raising. Detect via NaN p or t and overwrite all four
    # fit columns with NaN to avoid shipping misleading 0.0 estimates.
    if not np.isfinite(p) or not np.isfinite(t):
        return row
    row["beta_interaction"] = beta
    row["se_interaction"] = se
    ci = np.asarray(res.conf_int(alpha=0.05))   # z-based under HC3 (use_t=False); matches t_stat/p
    row["beta_interaction_ci_lo_95"] = float(ci[3, 0])
    row["beta_interaction_ci_hi_95"] = float(ci[3, 1])
    row["t_stat"] = t
    row["p"] = p
    row["effect_size"] = abs(beta)
    row["effect_sign"] = consensus_sign(beta)
    return row


def fit_interaction_term_de(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_jobs: int = -1,
    seed: int = 42,  # noqa: ARG001 -- accepted for wrapper-passed kwarg parity (helper is deterministic)
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Per-(CT, gene) OLS interaction-term test with HC3 robust SEs.

    Fits ``cogn = b0 + b1*gpath + b2*gene + b3*(gpath*gene) + eps`` per
    (CT, gene) pair via ``statsmodels.api.OLS`` with
    ``fit(cov_type='HC3')``. Returns a long-format DataFrame.

    HC3 (MacKinnon-White) is a heteroskedasticity-robust SE estimator. It
    is used here in place of default OLS SEs because pseudobulk values
    have known variance heterogeneity across subjects (varying
    per-(subject, CT) cell counts drive sampling-noise variance), violating
    the homoskedasticity assumption of default OLS SEs.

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
        Name of the cognition-outcome column in ``cohort_df``. Defaults to
        ``"cogn_global"`` (the deployed ROSMAP outcome). Cohort adapters pass
        their own outcome name (e.g. a harmonized composite) here; the estimand
        is otherwise identical, so the swap changes only which column is read.
    pathology_col
        Name of the pathology column in ``cohort_df``. Defaults to ``"gpath"``
        (the deployed ROSMAP pathology). Cohort adapters pass their own
        pathology name (e.g. a gpath-mirroring neuropath composite or CPS).
    n_jobs
        ``joblib.Parallel`` worker count across (CT, gene) pairs, using the
        process-based ``loky`` backend. The statsmodels ``OLS.fit(cov_type=
        "HC3")`` robust-covariance computation is pure-Python NumPy that HOLDS
        the GIL (only the underlying OLS point-estimate solve hits BLAS), so a
        threading backend serializes the cohort onto ~1 effective core — a
        150-cell micro-benchmark measured ~6.2x speedup for loky over
        threading on 8 cores. Default ``-1`` (all cores). At n_ct=31,
        n_gene=4785 this is ~148 K HC3 fits per call, so parallelism is
        essential at production scale. When this helper runs inside the
        stability wrapper's outer loky pool, the inner per-cell loop is
        downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription.
    seed
        Master RNG seed; accepted for parity with the driver-managed kwarg
        set (the driver passes ``seed`` along with ``n_jobs`` after filtering
        through :func:`inspect.signature`). The OLS-HC3 fit is deterministic
        given inputs, so ``seed`` is unused here.
    covariate_cols
        Donor-level columns of ``cohort_df`` added as main effects:
        ``cogn ~ [1, gpath, gene, gpath*gene, Z]``. Used as given; standardize
        before passing. Default empty, which reproduces the unadjusted fit
        exactly.
    ct_covariate_cols
        ``{cell_type_name: [columns]}`` appended after ``covariate_cols`` for
        that cell type only.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``effect_size`` (float, ``abs(beta_interaction)``; consensus-aggregator
          contract: downstream multiplies by sign and treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(beta_interaction)`` with +1 for
          exact 0; consensus-aggregator contract: downstream multiplies by sign
          and treats 0 as missing)
        - ``beta_interaction`` (float, OLS estimate of b3)
        - ``se_interaction`` (float, HC3 standard error of b3)
        - ``beta_interaction_ci_lo_95`` (float, lower bound of the 95% CI for
          b3 from ``res.conf_int(alpha=0.05)``; z-based under HC3 since
          statsmodels sets ``use_t=False``, so internally consistent with
          ``t_stat``/``p``)
        - ``beta_interaction_ci_hi_95`` (float, upper bound of the 95% CI for
          b3; z-based, as above)
        - ``t_stat`` (float, OLS t-statistic for b3 under HC3 robust SE,
          equal to ``b3 / HC3-bse[3]``)
        - ``p`` (float, two-sided p-value for b3 != 0)
        - ``q_storey`` (float, Storey 2002 q-value across all (CT, gene) p)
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
    pair_args: list[dict] = []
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
    # outer loky pool (loky-inside-loky oversubscribes the box).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(pair_args) == 1:
        rows: list[_RowDict] = [_fit_one_pair(**args) for args in pair_args]
    else:
        # Process-based loky: HC3 robust-covariance compute holds the GIL, so
        # threading serializes onto ~1 core (~6.2x slower than loky measured).
        rows = Parallel(n_jobs=inner_n_jobs, backend="loky")(
            delayed(_fit_one_pair)(**args) for args in pair_args
        )

    df = pd.DataFrame(rows)
    p_vec = df["p"].to_numpy(dtype=np.float64)
    df["q_storey"] = storey_q_value(p_vec, lambda_=0.5)

    # Per-CT BH on the gene-level p column.
    q_per_ct = np.full(len(df), np.nan, dtype=np.float64)
    for ct_name in cell_type_names:
        mask = (df["cell_type"] == ct_name).to_numpy()
        q_per_ct[mask] = bh_fdr(p_vec[mask])
    df["q_per_ct_bh"] = q_per_ct

    return df[
        [
            "cell_type",
            "gene",
            "effect_size",
            "effect_sign",
            "beta_interaction",
            "se_interaction",
            "beta_interaction_ci_lo_95",
            "beta_interaction_ci_hi_95",
            "t_stat",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_used",
        ]
    ]
