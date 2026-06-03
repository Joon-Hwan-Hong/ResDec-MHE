"""Per-(CT, gene) quantile-regression test of interaction strengthening at the
resilient frontier.

Per (CT, gene), fits two quantile regressions via
``statsmodels.regression.quantile_regression.QuantReg``:

    cogn = alpha + beta * gpath + gamma * gene + delta_tau * (gpath * gene)

at tau = 0.9 (resilient frontier) and tau = 0.5 (median). Note: QuantReg fits
all four coefficients per tau; we test only the interaction coefficient
``delta_tau`` (hence the ``_tau`` subscript on delta only -- the constant,
gpath, and gene main-effect coefficients also vary with tau but are
nuisance terms here). Reports ``Delta_delta = delta_0.9 - delta_0.5``, the
"interaction-strengthening at the resilient frontier" estimand (column
``delta_beta`` in the output for backward-compat). ``p_diff`` is computed by
subject-level bootstrap resampling: for each iteration, resample subjects
with replacement, refit BOTH QuantReg models, and recompute Delta_delta. The
two-sided empirical p is
``2 * min(P(Delta_boot < 0), P(Delta_boot > 0))`` with the standard add-one
floor used in permutation/bootstrap testing.

Multiple-testing adjustments: Storey 2002 q-values across all (CT, gene) p,
and per-CT BH-FDR within each CT's gene-level p.

Reference: Koenker & Bassett (1978), Econometrica 46(1): 33-50,
DOI 10.2307/1913643.
"""
from __future__ import annotations

import logging
import warnings
from typing import TypedDict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import IterationLimitWarning

from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_quantile_regression"]

logger = logging.getLogger(__name__)

# Emit a progress log line every this many (CT, gene) cells completed so a
# long run is observable via ``tail`` (a prior 26-day run wrote nothing until
# the end). 10_000 cells ≈ one line per ~7% of the 148_335-cell production grid.
_PROGRESS_EVERY = 10_000


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    delta_tau09: float
    delta_tau05: float
    delta_beta: float
    delta_beta_ci_lo_95: float
    delta_beta_ci_hi_95: float
    p_diff: float
    effect_size: float
    effect_sign: float
    p: float
    n_boot_used: int
    n_used: int


def _design_matrix(path: NDArray, gene: NDArray) -> NDArray:
    """Build the (n, 4) design [1, gpath, gene, gpath*gene]."""
    n = path.size
    return np.column_stack(
        [np.ones(n, dtype=np.float64), path, gene, path * gene]
    )


def _fit_delta(
    cogn: NDArray, X: NDArray, *, max_iter: int = 5000
) -> tuple[float, float, float] | None:
    """Fit two QuantReg models at tau in {0.9, 0.5} and return
    ``(delta_09, delta_05, delta_diff)`` or ``None`` on failure.

    QuantReg can silently produce junk on rank-deficient designs, so the caller
    is responsible for an explicit ``matrix_rank`` check before calling this.

    Non-convergence is treated as failure: an ``IterationLimitWarning`` from
    ``QuantReg.fit`` is escalated to an exception via ``warnings.catch_warnings``,
    which falls into the existing except-clause and returns ``None`` (NaN row).
    Otherwise, statsmodels would silently return un-converged params.

    ``max_iter`` is the IRLS iteration cap passed to ``QuantReg.fit``. It is
    plumbed through (rather than hardcoded) so the value is auditable from the
    run log, but the default 5000 is unchanged: lowering it would change which
    cells hit the iteration limit and NaN out, a methodology change.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IterationLimitWarning)
            m = QuantReg(cogn, X)
            res_09 = m.fit(q=0.9, max_iter=max_iter)
            res_05 = m.fit(q=0.5, max_iter=max_iter)
    except (np.linalg.LinAlgError, ValueError, IterationLimitWarning):
        return None
    delta_09 = float(res_09.params[3])
    delta_05 = float(res_05.params[3])
    if not (np.isfinite(delta_09) and np.isfinite(delta_05)):
        return None
    return delta_09, delta_05, delta_09 - delta_05


def _bootstrap_delta_diff(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
    n_bootstrap: int,
    seed: int,
    *,
    max_iter: int = 5000,
) -> NDArray:
    """Subject-level bootstrap of ``Delta_delta = delta_0.9 - delta_0.5``.

    Refits BOTH QuantReg models at each iteration on a with-replacement subject
    resample. Returns finite Delta_delta draws. ``max_iter`` is forwarded to
    each per-draw ``_fit_delta`` so the bootstrap fits share the IRLS cap of
    the point estimate.
    """
    rng = np.random.default_rng(seed)
    n = cogn.size
    out = np.empty(n_bootstrap, dtype=np.float64)
    out.fill(np.nan)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        path_b = path[idx]
        gene_b = gene[idx]
        X_b = _design_matrix(path_b, gene_b)
        # Per-bootstrap rank check: with-replacement resampling can occasionally
        # produce a rank-deficient design even when the original was full-rank.
        if np.linalg.matrix_rank(X_b) < X_b.shape[1]:
            continue
        fit = _fit_delta(cogn[idx], X_b, max_iter=max_iter)
        if fit is None:
            continue
        out[i] = fit[2]
    return out[np.isfinite(out)]


def _empirical_p_two_sided(boot_delta: NDArray) -> float:
    """Doubled minimum tail probability around zero with add-one floor.

    p = ``min(2 * (min(p_lo_count, p_hi_count) + 1) / (n + 1), 1.0)``, where
    ``p_lo_count = sum(boot_delta < 0)`` and ``p_hi_count = sum(boot_delta > 0)``.
    The add-one floor in numerator and denominator prevents an exact zero
    p-value when no bootstrap draws fall on the smaller-tail side, matching
    the standard permutation-test convention. NaN if no finite bootstrap
    draws.
    """
    n = boot_delta.size
    if n == 0:
        return float("nan")
    p_lo_count = int((boot_delta < 0).sum())
    p_hi_count = int((boot_delta > 0).sum())
    return float(
        min(2.0 * (min(p_lo_count, p_hi_count) + 1) / (n + 1), 1.0)
    )


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    n_bootstrap: int,
    seed: int,
    max_iter: int = 5000,
) -> _RowDict:
    """Compute QuantReg(tau=0.9) - QuantReg(tau=0.5) interaction-coefficient
    contrast for one (CT, gene) pair after NaN drop."""
    valid = np.isfinite(cogn) & np.isfinite(path) & np.isfinite(gene_vec)
    n_used = int(valid.sum())
    nan = float("nan")
    row: _RowDict = {
        "cell_type": ct_name,
        "gene": gene_name,
        "delta_tau09": nan,
        "delta_tau05": nan,
        "delta_beta": nan,
        "delta_beta_ci_lo_95": nan,
        "delta_beta_ci_hi_95": nan,
        "p_diff": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "p": nan,
        "n_boot_used": 0,
        "n_used": n_used,
    }
    # Design has 4 parameters; need n_used >= 5 for df_residual >= 1.
    if n_used < 5:
        return row

    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]

    X = _design_matrix(path_v, gene_v)
    # QuantReg may silently return junk on rank-deficient designs (e.g.,
    # gene == gpath ⇒ collinearity between cols 1,2 and 3 = (col1*col2)).
    # Explicit rank guard mirrors formal_mediation._fit_one_pair.
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return row

    fit = _fit_delta(cogn_v, X, max_iter=max_iter)
    if fit is None:
        return row
    delta_09, delta_05, delta = fit

    boot = _bootstrap_delta_diff(
        cogn_v, path_v, gene_v, n_bootstrap, seed, max_iter=max_iter
    )
    n_boot_used = int(boot.size)
    if boot.size > 0:
        ci_lo = float(np.percentile(boot, 2.5))
        ci_hi = float(np.percentile(boot, 97.5))
        p_diff = _empirical_p_two_sided(boot)
    else:
        ci_lo = ci_hi = p_diff = nan

    sign = float(np.sign(delta))
    # np.sign returns 0 for exact 0; coerce to +1 to keep the sign column
    # non-zero for the consensus-aggregator contract: downstream multiplies by
    # sign and treats 0 as missing.
    # The +1 default is immaterial under H0: the consensus z is
    # z = sign * Phi^-1(1 - p/2) (see p_to_z.signed_normal_quantile), and at
    # an exact-0 effect p ~= 1 so 1 - p/2 ~= 0.5 and Phi^-1(0.5) = 0 => z ~= 0
    # regardless of which sign is chosen.
    if sign == 0.0:
        sign = 1.0

    row.update(
        delta_tau09=delta_09,
        delta_tau05=delta_05,
        delta_beta=delta,
        delta_beta_ci_lo_95=ci_lo,
        delta_beta_ci_hi_95=ci_hi,
        p_diff=p_diff,
        effect_size=abs(delta),
        effect_sign=sign,
        p=p_diff,
        n_boot_used=n_boot_used,
    )
    return row


def fit_quantile_regression(
    pseudobulk: NDArray,
    cohort_df: pd.DataFrame,
    *,
    cell_type_names: list[str] | None = None,
    gene_names: list[str] | None = None,
    n_bootstrap: int = 300,
    seed: int = 42,
    n_jobs: int = -1,
    max_iter: int = 5000,
) -> pd.DataFrame:
    """Per-(CT, gene) quantile-regression interaction-coefficient contrast.

    Tests whether the gene-by-pathology interaction strengthens at the
    resilient frontier (tau=0.9) relative to the median (tau=0.5). Per (CT, gene):

    1. Fit ``cogn = alpha + beta * gpath + gamma * gene + delta_tau * (gpath*gene)``
       at tau=0.9 and tau=0.5 via ``statsmodels.regression.quantile_regression.QuantReg``.
    2. Compute ``Delta_delta = delta_0.9 - delta_0.5`` (column ``delta_beta`` in
       the output, kept for backward-compat with consensus aggregator).
    3. Subject-level bootstrap of ``Delta_delta`` (default ``n_bootstrap=300``):
       resample subjects with replacement, refit BOTH QuantReg models, recompute
       ``Delta_delta`` per iteration. Return 95% percentile CI and a two-sided
       empirical p with the add-one floor convention.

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
        Number of subject-level INNER bootstrap iterations for the
        ``Delta_delta`` CI / two-sided empirical p. This is the ONLY source of
        quant's p-value and CI (QuantReg has no analytic p for the
        tau-difference), so it is load-bearing and must stay >= ~200 for a
        valid p<0.05 (add-one floor 2/(B+1)) and a usable percentile CI.
        Default 300. NOTE: this is distinct from the OUTER subject-bootstrap
        of the stability wrapper
        (``scripts/resdec_mhe/resilience_ops/run_cohort_inference.py``
        ``--stability-bootstrap``), which only produces the cosmetic
        ``selection_freq`` column and does NOT override this inner value. The
        driver surfaces this inner default into provenance + the start-of-run
        log so it is auditable rather than invisibly hardcoded.
    seed
        Master RNG seed; per-pair seed = ``seed + ct_idx * 7919 + g_idx``
        for reproducibility across joblib workers. The 7919 prime stride avoids
        seed collisions when ``n_gene`` is small. Per-pair determinism makes
        the result independent of the joblib backend, so the loky and threading
        backends produce bitwise-identical output (verified by micro-benchmark
        + ``test_backend_determinism_loky_vs_threading``).
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs, using the
        process-based ``loky`` backend. ``statsmodels`` ``QuantReg.fit`` is a
        pure-Python IRLS solver that HOLDS the GIL, so a threading backend
        serializes the cohort onto ~1 effective core regardless of thread
        count (a prior production run measured 1.6 effective cores on 186
        threads). Process-based ``loky`` is the only way to actually use all
        cores here; a 150-cell micro-benchmark measured ~8.2x speedup over
        threading on 8 cores with bitwise-identical numbers. When this helper
        runs INSIDE the stability wrapper's outer loky pool, the inner per-cell
        loop is automatically downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription.
    max_iter
        IRLS iteration cap forwarded to every ``QuantReg.fit`` (point estimate
        and each bootstrap refit). Default 5000 — exposed for auditability;
        lowering it would change which cells hit the limit and NaN out, a
        methodology change, so it is logged but unchanged by default.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``delta_tau09`` (float, interaction coefficient delta at tau=0.9)
        - ``delta_tau05`` (float, interaction coefficient delta at tau=0.5)
        - ``delta_beta`` (float, ``delta_tau09 - delta_tau05``)
        - ``delta_beta_ci_lo_95`` (float, 2.5-percentile of bootstrap)
        - ``delta_beta_ci_hi_95`` (float, 97.5-percentile of bootstrap)
        - ``p_diff`` (float, two-sided empirical p; add-one-floored)
        - ``effect_size`` (float, ``abs(delta_beta)``; consensus-aggregator
          contract: downstream multiplies by sign and treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(delta_beta)``; consensus-aggregator
          contract: +1 for exact 0)
        - ``p`` (float, alias for ``p_diff``; consensus-aggregator contract)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_boot_used`` (int, count of finite bootstrap draws used for CI / p)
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
                    "seed": seed + ct_idx * 7919 + g_idx,
                    "max_iter": max_iter,
                }
            )

    n_cells = len(pair_args)
    # Drop the inner per-cell pool to n_jobs=1 when this helper runs inside the
    # stability wrapper's outer loky pool (loky-inside-loky oversubscribes).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    logger.info(
        "quantile_regression: %d (CT, gene) cells | inner_bootstrap=%d "
        "max_iter=%d backend=loky n_jobs=%d (requested=%d)",
        n_cells, n_bootstrap, max_iter, inner_n_jobs, n_jobs,
    )

    if inner_n_jobs == 1 or n_cells == 1:
        # Serial path: count + log progress directly.
        rows = []
        for done, args in enumerate(pair_args, start=1):
            rows.append(_process_one_pair(**args))
            if done % _PROGRESS_EVERY == 0 or done == n_cells:
                logger.info(
                    "quantile_regression: %d/%d cells (%.0f%%)",
                    done, n_cells, 100.0 * done / n_cells,
                )
    else:
        # Process-based loky backend (QuantReg IRLS holds the GIL — threading
        # would serialize onto ~1 core). ``return_as="generator"`` streams
        # results back to the parent as workers finish so we can log progress
        # every ``_PROGRESS_EVERY`` completed cells; a prior 26-day run wrote
        # nothing until the end, so observability matters here.
        results_gen = Parallel(
            n_jobs=inner_n_jobs, backend="loky", return_as="generator",
        )(delayed(_process_one_pair)(**args) for args in pair_args)
        rows = []
        for done, row in enumerate(results_gen, start=1):
            rows.append(row)
            if done % _PROGRESS_EVERY == 0 or done == n_cells:
                logger.info(
                    "quantile_regression: %d/%d cells (%.0f%%)",
                    done, n_cells, 100.0 * done / n_cells,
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
            "delta_tau09",
            "delta_tau05",
            "delta_beta",
            "delta_beta_ci_lo_95",
            "delta_beta_ci_hi_95",
            "p_diff",
            "effect_size",
            "effect_sign",
            "p",
            "q_storey",
            "q_per_ct_bh",
            "n_boot_used",
            "n_used",
        ]
    ]
