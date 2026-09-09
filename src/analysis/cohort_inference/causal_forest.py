"""Per-CT heterogeneous treatment-effect estimation via Causal Forest DML.

Per CT, fits a non-parametric estimator of the causal effect of standardized
pathology (``gpath``) on cognition (``cogn_global``), using the per-(subject, CT)
pseudobulk gene matrix as the heterogeneity covariate set ``X``:

- Treatment ``T``: standardized gpath (``(gpath - mean) / std``).
- Outcome ``Y``: cogn_global.
- Heterogeneity covariates ``X``: per-CT pseudobulk matrix
  ``(n_subj, n_genes)``.

Fits ``econml.dml.CausalForestDML(n_estimators, min_samples_leaf,
random_state).fit(Y, T, X=X)`` per CT and reports:

- ``ate`` — average treatment effect from ``est.ate(X)``.
- ``ate_se`` — population-level SE from ``est.ate_inference(X).stderr_mean``.
- ``z_stat = ate / ate_se``.
- ``p = 2 * (1 - Phi(|z|))`` two-sided p-value.
- ``cate_mean``, ``cate_std`` — summary stats of per-subject CATE estimates
  ``est.effect(X)``.
- ``top_k_effect_modifier_genes`` — top-K gene names ranked by
  ``est.feature_importances_`` (heterogeneity importance).

This is non-parametric (random forest with honest splitting + DML residualization)
and produces DIFFERENT inference from a parametric interaction-term DE
(``fit_interaction_term_de``). The two methods are complementary, not
substitutes.

Multiple-testing adjustments: Storey 2002 q-values across the n_ct CT-level
p-values; per-CT BH is identical at this granularity (one row per CT) but
kept for schema consistency with sibling helpers in this package.

Per-CT only — no per-(CT, gene) breakdown. The per-gene heterogeneity signal is
summarized via ``top_k_effect_modifier_genes`` (forest feature importance).

Reference: Athey, Tibshirani, Wager (2019) Generalized Random Forests, Annals
of Statistics 47(2): 1148-1178; econml.dml.CausalForestDML implementation.
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.stats import norm

from src.analysis.cohort_inference._helpers import consensus_sign
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_causal_forest"]


class _RowDict(TypedDict):
    cell_type: str
    ate: float
    ate_se: float
    ate_ci_lo_95: float
    ate_ci_hi_95: float
    z_stat: float
    p: float
    effect_size: float
    effect_sign: float
    top_k_effect_modifier_genes: str
    cate_mean: float
    cate_std: float
    n_used: int


def _process_one_ct(
    *,
    ct_name: str,
    pb_ct: NDArray,
    cogn: NDArray,
    gpath: NDArray,
    gene_names: list[str],
    n_estimators: int,
    min_samples_leaf: int,
    seed: int,
    top_k_genes: int,
) -> _RowDict:
    """Fit one CausalForestDML on (Y=cogn, T=standardized gpath, X=pseudobulk).

    NaN rows (in cogn, gpath, or any gene) are dropped before fitting.
    Returns a row dict with all schema fields.
    """
    nan = float("nan")
    row: _RowDict = {
        "cell_type": ct_name,
        "ate": nan,
        "ate_se": nan,
        "ate_ci_lo_95": nan,
        "ate_ci_hi_95": nan,
        "z_stat": nan,
        "p": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "top_k_effect_modifier_genes": "",
        "cate_mean": nan,
        "cate_std": nan,
        "n_used": 0,
    }

    valid = (
        np.isfinite(cogn)
        & np.isfinite(gpath)
        & np.all(np.isfinite(pb_ct), axis=1)
    )
    n_used = int(valid.sum())
    row["n_used"] = n_used
    # CausalForestDML requires enough samples for honest splitting + DML cv (default cv=2).
    # min_samples_leaf bounds the per-leaf size; require at least 4 * min_samples_leaf
    # subjects to give the forest something to work with.
    if n_used < max(20, 4 * min_samples_leaf):
        return row

    cogn_v = cogn[valid]
    gpath_v = gpath[valid]
    X = pb_ct[valid]

    # Standardize the treatment vector. Guard against zero variance which would
    # make the standardization degenerate.
    t_mean = float(gpath_v.mean())
    t_std = float(gpath_v.std())
    if t_std == 0.0 or not np.isfinite(t_std):
        return row
    T = (gpath_v - t_mean) / t_std

    # Local import: econml is a heavy optional dependency, keep import lazy
    # so test collection of unrelated modules doesn't pay the import cost.
    from econml.dml import CausalForestDML

    try:
        est = CausalForestDML(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            n_jobs=1,
            discrete_treatment=False,
        )
        est.fit(cogn_v, T, X=X)
    except (ValueError, np.linalg.LinAlgError):
        return row

    try:
        ate = float(est.ate(X))
        ate_inf = est.ate_inference(X)
        ate_se = float(ate_inf.stderr_mean)
        cate_vec = np.asarray(est.effect(X), dtype=np.float64)
        importances = np.asarray(est.feature_importances_, dtype=np.float64)
    except (ValueError, AttributeError):
        return row

    if not (np.isfinite(ate) and np.isfinite(ate_se)) or ate_se <= 0.0:
        return row

    ci_lo, ci_hi = ate_inf.conf_int_mean(alpha=0.05)   # econml normal CI = ate +- 1.959964*ate_se

    z = ate / ate_se
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    sign = consensus_sign(ate)

    # Rank effect-modifier genes by feature importance, descending.
    if importances.ndim != 1 or importances.size != len(gene_names):
        # Defensive: feature_importances_ shape mismatch ⇒ skip top-K but keep ATE row.
        top_genes_str = ""
    else:
        k = max(0, min(int(top_k_genes), importances.size))
        if k == 0:
            top_genes_str = ""
        else:
            order = np.argsort(-importances, kind="stable")
            top_idx = order[:k]
            top_genes_str = ",".join(gene_names[i] for i in top_idx)

    cate_mean = float(np.nanmean(cate_vec)) if cate_vec.size else nan
    cate_std = float(np.nanstd(cate_vec, ddof=0)) if cate_vec.size else nan

    row.update(
        ate=ate,
        ate_se=ate_se,
        ate_ci_lo_95=float(np.ravel(ci_lo)[0]),
        ate_ci_hi_95=float(np.ravel(ci_hi)[0]),
        z_stat=float(z),
        p=p,
        effect_size=abs(ate),
        effect_sign=sign,
        top_k_effect_modifier_genes=top_genes_str,
        cate_mean=cate_mean,
        cate_std=cate_std,
    )
    return row


def fit_causal_forest(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_estimators: int = 200,
    min_samples_leaf: int = 10,
    seed: int = 42,
    n_jobs: int = -1,
    top_k_genes: int = 5,
) -> pd.DataFrame:
    """Per-CT Causal Forest DML for treatment effect of pathology on cognition.

    For each CT, fits ``econml.dml.CausalForestDML`` with treatment
    = standardized ``pathology_col``, outcome = ``outcome_col``, and effect-modifier
    covariates ``X`` = per-CT pseudobulk (``n_subj`` x ``n_genes``). Reports the
    population ATE with its SE, the implied two-sided z-test p-value, summary
    statistics of the per-subject CATE estimates, and the top-K
    heterogeneity-driving genes from the forest's feature importances.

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
    n_estimators
        Number of trees in each CausalForestDML. Default 200.
    min_samples_leaf
        Minimum leaf size in the forest. Default 10.
    seed
        Master RNG seed; per-CT seed = ``seed + ct_idx * 7919`` (prime stride
        avoids collisions when ``n_ct`` is small) — mirrors sibling helpers
        ``mmd_permutation`` / ``quantile_regression``.
    n_jobs
        ``joblib`` parallel workers across CTs (``threading`` backend, kept
        deliberately — see below). The inner CausalForestDML is forced to
        ``n_jobs=1`` to avoid nested-pool oversubscription; outer parallelism
        happens at the CT granularity. A 31-CT micro-benchmark measured the
        threading outer pool FASTER than a loky outer pool (65s vs 82s),
        because econml's CausalForestDML already spawns sklearn-internal
        process/thread parallelism (see the DOCUMENTED LIMITATION below) and a
        loky outer pool stacks a second process pool on top of it,
        oversubscribing the box. DO NOT switch this helper to loky.

        DOCUMENTED LIMITATION: econml's :class:`CausalForestDML` uses ALL
        available cores via the sklearn joblib backend internally (the
        random-forest residualization stages and the HonestForest
        ``feature_importances_`` aggregation both call sklearn's
        ``Parallel`` without honoring the ``n_jobs=1`` we pass at the
        CausalForestDML constructor level). Set ``OMP_NUM_THREADS`` /
        ``MKL_NUM_THREADS`` / ``threadpoolctl.threadpool_limits`` /
        ``sklearn.utils.parallel_backend`` at the call site if process
        isolation or per-job CPU pinning is required. The driver's
        ``n_jobs`` arg therefore controls only the OUTER per-CT pool size,
        not the actual CPU footprint.
    top_k_genes
        Number of top effect-modifier genes (by feature importance) reported
        per CT. Default 5.

    Returns
    -------
    pd.DataFrame
        One row per CT. Columns:

        - ``cell_type`` (str)
        - ``ate`` (float, average treatment effect)
        - ``ate_se`` (float, population-mean SE from
          ``ate_inference(X).stderr_mean``)
        - ``ate_ci_lo_95`` (float, lower bound of the 95% Wald CI from
          ``ate_inference(X).conf_int_mean(alpha=0.05)``; equals
          ``ate - 1.959964 * ate_se``)
        - ``ate_ci_hi_95`` (float, upper bound of the 95% Wald CI from
          ``ate_inference(X).conf_int_mean(alpha=0.05)``; equals
          ``ate + 1.959964 * ate_se``)
        - ``z_stat`` (float, ``ate / ate_se``)
        - ``p`` (float, two-sided p-value
          ``2 * (1 - Phi(|z_stat|))``)
        - ``effect_size`` (float, ``abs(ate)``; consensus-aggregator contract)
        - ``effect_sign`` (float, ``np.sign(ate)`` with +1 for exact 0;
          consensus-aggregator contract)
        - ``top_k_effect_modifier_genes`` (str, comma-separated top-K gene
          names ranked by ``est.feature_importances_`` descending)
        - ``cate_mean`` (float, mean of per-subject CATE estimates from
          ``est.effect(X)``)
        - ``cate_std`` (float, std of per-subject CATE estimates,
          ``ddof=0``)
        - ``q_storey`` (float, Storey 2002 q across CT-level p-values)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's single p — equals
          the row's own p capped at 1; kept for schema consistency with
          sibling helpers)
        - ``n_used`` (int, sample size after dropping rows with NaN in
          ``outcome_col``, ``pathology_col``, or any gene column)
    """
    pseudobulk_arr = np.asarray(pseudobulk, dtype=np.float64)
    if pseudobulk_arr.ndim != 3:
        raise ValueError(
            f"pseudobulk must be (n_subj, n_ct, n_gene); got shape {pseudobulk_arr.shape}"
        )
    n_subj, n_ct, n_gene = pseudobulk_arr.shape

    if outcome_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{outcome_col}'")
    if pathology_col not in cohort_df.columns:
        raise ValueError(f"cohort_df missing required column '{pathology_col}'")
    if len(cohort_df) != n_subj:
        raise ValueError(
            f"len(cohort_df)={len(cohort_df)} != n_subj={n_subj}"
        )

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
    if top_k_genes < 0:
        raise ValueError(f"top_k_genes must be non-negative; got {top_k_genes}")

    cogn_arr = cohort_df[outcome_col].to_numpy(dtype=np.float64)
    path_arr = cohort_df[pathology_col].to_numpy(dtype=np.float64)

    ct_args = [
        {
            "ct_name": ct_name,
            "pb_ct": pseudobulk_arr[:, ct_idx, :],
            "cogn": cogn_arr,
            "gpath": path_arr,
            "gene_names": gene_names,
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "seed": seed + ct_idx * 7919,
            "top_k_genes": top_k_genes,
        }
        for ct_idx, ct_name in enumerate(cell_type_names)
    ]

    # Drop inner pool to n_jobs=1 when nested inside the stability wrapper's
    # outer loky pool (the per-CT CausalForestDML already spawns sklearn-
    # internal parallelism; an outer pool on top would oversubscribe further).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(ct_args) == 1:
        rows = [_process_one_ct(**args) for args in ct_args]
    else:
        # Threading outer pool (kept — see n_jobs docstring; loky outer measured
        # slower because econml already parallelizes internally).
        rows = Parallel(n_jobs=inner_n_jobs, backend="threading")(
            delayed(_process_one_ct)(**args) for args in ct_args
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
    ]
