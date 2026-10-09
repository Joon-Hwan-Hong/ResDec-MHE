"""Imai-Tingley nonparametric mediation per (CT, gene) of pathology -> gene -> cogn.

Per (CT, gene) the helper fits two OLS regressions with HC3 robust standard
errors and reports the indirect (ACME), direct (ADE), total, and proportion-
mediated effects with a subject-level bootstrap CI plus a parametric Sobel
z-test cross-check (see :func:`fit_formal_mediation` for full details).

References:

- Imai, Keele, Tingley (2010), *Psychological Methods* 15(4), 309-334
  (PMID 20954780; DOI 10.1037/a0020761).
- Sobel (1982), *Sociological Methodology* 13, 290-321
  (DOI 10.2307/270723).
"""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.stats import norm

from src.analysis.cohort_inference._bootstrap import empirical_two_sided_p
from src.analysis.cohort_inference._helpers import consensus_sign, covariate_blocks
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value


class _RowDict(TypedDict):
    cell_type: str
    gene: str
    acme: float
    acme_ci_lo_95: float
    acme_ci_hi_95: float
    acme_ci_pct_lo_95: float
    acme_ci_pct_hi_95: float
    acme_p: float
    acme_p_sobel: float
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
    covariates: NDArray | None = None,
) -> tuple[float, float, float, float, float] | None:
    """Fit the two OLS regressions and return ``(a, b, c_prime, se_a, se_b)``.

    Returns ``None`` if either fit fails (singular design, non-finite SEs, etc.).

    The M-model is ``M = a_0 + a * path``; the Y-model is
    ``Y = c_0 + c_prime * path + b * M``. Both fits use ``cov_type='HC3'``
    so the standard errors are heteroskedasticity-consistent (MacKinnon-White)
    in line with the rest of the cohort-inference helpers.

    ``covariates`` (``Z``, shape ``(n, k)``) enter BOTH models as added main
    effects, after the named terms: ``M ~ [1, path, Z]`` and
    ``Y ~ [1, path, M, Z]``, so ``a``, ``c_prime`` and ``b`` keep their column
    indices. ``None`` builds exactly the unadjusted designs.
    """
    if covariates is None:
        X_m = sm.add_constant(path, has_constant="add")
        X_y = sm.add_constant(np.column_stack([path, gene]), has_constant="add")
    else:
        X_m = sm.add_constant(np.column_stack([path, covariates]), has_constant="add")
        X_y = sm.add_constant(
            np.column_stack([path, gene, covariates]), has_constant="add"
        )
    # Rank check up-front: statsmodels does not raise on rank-deficient
    # designs (it silently splits collinear coefficients and reports finite
    # SEs), so we guard against it explicitly here.
    if (
        np.linalg.matrix_rank(X_m) < X_m.shape[1]
        or np.linalg.matrix_rank(X_y) < X_y.shape[1]
    ):
        return None
    try:
        m_fit = sm.OLS(gene, X_m).fit(cov_type="HC3")
        y_fit = sm.OLS(cogn, X_y).fit(cov_type="HC3")
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not (np.all(np.isfinite(m_fit.bse)) and np.all(np.isfinite(y_fit.bse))):
        return None
    a = float(m_fit.params[1])
    se_a = float(m_fit.bse[1])
    c_prime = float(y_fit.params[1])
    b = float(y_fit.params[2])
    se_b = float(y_fit.bse[2])
    if not (
        np.isfinite(a)
        and np.isfinite(b)
        and np.isfinite(c_prime)
        and np.isfinite(se_a)
        and np.isfinite(se_b)
    ):
        return None
    return a, b, c_prime, se_a, se_b


def _bootstrap_acme(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
    n_bootstrap: int,
    seed: int,
    covariates: NDArray | None = None,
) -> NDArray:
    """Subject-level bootstrap of ACME = a*b. Returns finite ACME draws.

    Covariate rows are resampled with the same donor indices; the RNG draws are
    the same with or without covariates, so the resamples match.
    """
    rng = np.random.default_rng(seed)
    n = cogn.size
    out = np.empty(n_bootstrap, dtype=np.float64)
    out.fill(np.nan)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        fit = _fit_one_pair(
            cogn[idx], path[idx], gene[idx],
            None if covariates is None else covariates[idx],
        )
        if fit is None:
            continue
        a_b, b_b, _, _, _ = fit
        out[i] = a_b * b_b
    return out[np.isfinite(out)]


def _batched_ols_hc3(X: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
    """statsmodels' ``OLS(y, X).fit(cov_type="HC3")`` over a stack of designs.

    ``X`` is ``(B, n, k)`` and ``y`` is ``(B, n)``. Returns ``(params, ok)`` where
    ``ok`` is the per-replicate acceptance rule of :func:`_fit_one_pair`: full
    column rank at ``np.linalg.matrix_rank``'s tolerance, and finite params and
    HC3 SEs. The arithmetic follows statsmodels 0.14 (``pinv_extended`` at rcond
    1e-15, leverage ``diag(X ncov X')``, scale ``(resid / (1 - h))**2``) as
    stacked LAPACK/BLAS calls, so values agree to rounding, not bit for bit.
    """
    n, k = X.shape[1:]
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    # np.linalg.matrix_rank's tolerance, applied to the same singular values.
    s_max = s.max(axis=1, keepdims=True)
    ok = (s > s_max * max(n, k) * np.finfo(X.dtype).eps).sum(axis=1) == k
    cutoff = 1e-15 * s_max
    s_inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    pinv = np.matmul(np.swapaxes(vt, 1, 2), s_inv[:, :, None] * np.swapaxes(u, 1, 2))
    params = np.einsum("bkn,bn->bk", pinv, y)
    ncov = np.matmul(pinv, np.swapaxes(pinv, 1, 2))
    h = np.einsum("bij,bij->bi", np.matmul(X, ncov), X)
    # Where a donor's leverage is near 1, whether statsmodels' 1 - h is exactly
    # zero (replicate dropped) depends on summation order, so those replicates
    # take statsmodels' own _abat_diagonal expression.
    for b in np.flatnonzero(np.any(np.abs(1.0 - h) < 1e-6, axis=1)):
        h[b] = np.einsum("ij,ik,kj->i", X[b], X[b], ncov[b])
    resid = y - np.einsum("bnk,bk->bn", X, params)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scale = (resid / (1.0 - h)) ** 2
        var = np.einsum("bkn,bn->bk", pinv * pinv, scale)
        se = np.sqrt(var)
    ok &= np.all(np.isfinite(se), axis=1) & np.all(np.isfinite(params), axis=1)
    return params, ok


def _bootstrap_acme_batched(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
    n_bootstrap: int,
    seed: int,
    covariates: NDArray | None = None,
    chunk: int = 8,
) -> NDArray:
    """:func:`_bootstrap_acme` with the replicates fitted as stacked arrays.

    The resample indices are the same stream (``Generator.integers`` yields the
    same values drawn row by row or as one ``(B, n)`` block) and a replicate is
    kept under the same rule, so the returned draws match the reference to
    floating-point rounding. A chunk whose stacked SVD fails falls back to the
    reference refits for that chunk.
    """
    rng = np.random.default_rng(seed)
    n = cogn.size
    idx_all = rng.integers(0, n, size=(n_bootstrap, n))
    cov = np.empty((n, 0)) if covariates is None else covariates
    X_m_full = np.column_stack([np.ones(n), path, cov])
    X_y_full = np.column_stack([np.ones(n), path, gene, cov])
    out = np.full(n_bootstrap, np.nan)
    for lo in range(0, n_bootstrap, chunk):
        idx = idx_all[lo:lo + chunk]
        try:
            pm, ok_m = _batched_ols_hc3(X_m_full[idx], gene[idx])
            py, ok_y = _batched_ols_hc3(X_y_full[idx], cogn[idx])
        except np.linalg.LinAlgError:
            for j, row in enumerate(idx):
                fit = _fit_one_pair(cogn[row], path[row], gene[row],
                                    None if covariates is None else covariates[row])
                if fit is not None:
                    out[lo + j] = fit[0] * fit[1]
            continue
        keep = ok_m & ok_y & np.isfinite(py[:, 1])
        ab = pm[:, 1] * py[:, 2]
        out[lo:lo + len(idx)] = np.where(keep, ab, np.nan)
    return out[np.isfinite(out)]


def _sobel_p(a: float, b: float, se_a: float, se_b: float) -> float:
    """Two-sided Sobel z-test p from OLS coefficient estimates and HC3 SEs.

    Sobel 1982 delta-method: ``z = a*b / sqrt(a^2 * SE_b^2 + b^2 * SE_a^2)``,
    two-sided p = ``2 * (1 - Phi(|z|))``. Returns NaN on degenerate input.
    """
    denom_sq = (a * a) * (se_b * se_b) + (b * b) * (se_a * se_a)
    if not np.isfinite(denom_sq) or denom_sq <= 0:
        return float("nan")
    z = (a * b) / np.sqrt(denom_sq)
    if not np.isfinite(z):
        return float("nan")
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def _bca_interval(
    boot: NDArray,
    *,
    theta_hat: float,
    jack: NDArray,
    alpha: float = 0.025,
) -> tuple[float, float]:
    """BCa 95% interval (Efron 1987, JASA 82:171-185).

    ``boot`` = finite bootstrap replicates of theta; ``theta_hat`` = observed
    statistic on the full sample; ``jack`` = finite leave-one-out jackknife
    replicates of theta; ``alpha`` = per-tail mass (0.025 => 95% two-sided).

    Bias-correction ``z0 = Phi^-1(#{boot < theta_hat}/B)``; acceleration
    ``a = sum(u_i^3) / (6 (sum(u_i^2))^1.5)`` with ``u_i = jack_mean - jack_i``
    (Efron & Tibshirani 1993 eq. 14.15); adjusted percentiles
    ``alpha_j = Phi(z0 + (z0 + z_j)/(1 - a (z0 + z_j)))``.

    Returns ``(nan, nan)`` when BCa is undefined: empty boot, fewer than two
    jackknife replicates, ``prop in {0, 1}`` (z0 = +-inf), zero/non-finite
    jackknife dispersion, a non-finite acceleration / adjusted endpoint, or an
    inverted (lo > hi) interval.
    """
    if boot.size == 0 or jack.size < 2:
        return (float("nan"), float("nan"))
    prop = float(np.mean(boot < theta_hat))
    if prop <= 0.0 or prop >= 1.0:
        return (float("nan"), float("nan"))
    z0 = float(norm.ppf(prop))
    diffs = float(jack.mean()) - jack
    num = float(np.sum(diffs ** 3))
    den = float(6.0 * (np.sum(diffs ** 2)) ** 1.5)
    if den == 0.0 or not np.isfinite(den):
        return (float("nan"), float("nan"))
    accel = num / den
    if not np.isfinite(accel):
        return (float("nan"), float("nan"))

    def _adj_pct(z: float) -> float:
        denom = 1.0 - accel * (z0 + z)
        if denom == 0.0:
            return float("nan")
        return float(norm.cdf(z0 + (z0 + z) / denom))

    a1 = _adj_pct(float(norm.ppf(alpha)))
    a2 = _adj_pct(float(norm.ppf(1.0 - alpha)))
    if not (np.isfinite(a1) and np.isfinite(a2)):
        return (float("nan"), float("nan"))
    lo = float(np.percentile(boot, 100.0 * a1))
    hi = float(np.percentile(boot, 100.0 * a2))
    # Guard a backwards interval: an extreme z0 (theta_hat at a bootstrap tail)
    # can in principle flip the sign of 1 - a(z0+z) between the two tails and
    # invert the endpoints. |accel| is bounded ~1/6 by the jackknife skewness and
    # |z0| by the bootstrap count, so this is not expected in practice, but NaN
    # the cell rather than ship lo > hi.
    if lo > hi:
        return (float("nan"), float("nan"))
    return (lo, hi)


def _jackknife_acme(
    cogn: NDArray, path: NDArray, gene: NDArray,
    covariates: NDArray | None = None,
) -> NDArray:
    """Leave-one-subject-out jackknife of ACME = a*b. Returns finite replicates.

    One refit per held-out subject via :func:`_fit_one_pair` (same estimator as
    the point estimate). Failed refits (singular / non-finite) are dropped; the
    caller's :func:`_bca_interval` requires >= 2 survivors.
    """
    n = cogn.size
    out = np.empty(n, dtype=np.float64)
    out.fill(np.nan)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        keep[i] = False
        fit = _fit_one_pair(
            cogn[keep], path[keep], gene[keep],
            None if covariates is None else covariates[keep],
        )
        keep[i] = True
        if fit is None:
            continue
        a_i, b_i, _, _, _ = fit
        out[i] = a_i * b_i
    return out[np.isfinite(out)]


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    n_bootstrap: int,
    seed: int,
    covariates: NDArray | None = None,
    bca_ci: bool = True,
    batched_bootstrap: bool = False,
) -> _RowDict:
    """Compute Imai-Tingley ACME/ADE + bootstrap CI + Sobel cross-check for
    one (CT, gene) pair after NaN drop. ``covariates`` (``(n_subj, k)`` or
    ``None``) enter the mediator and outcome models; a donor with a non-finite
    covariate is dropped. ``bca_ci=False`` skips the jackknife and leaves the BCa
    endpoints NaN; every other field, ``p`` included, is unchanged.
    ``batched_bootstrap=True`` fits the bootstrap with
    :func:`_bootstrap_acme_batched`."""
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
        "acme": nan,
        "acme_ci_lo_95": nan,
        "acme_ci_hi_95": nan,
        "acme_ci_pct_lo_95": nan,
        "acme_ci_pct_hi_95": nan,
        "acme_p": nan,
        "acme_p_sobel": nan,
        "ade": nan,
        "total_effect": nan,
        "prop_mediated": nan,
        "effect_size": nan,
        "effect_sign": nan,
        "p": nan,
        "n_used": n_used,
    }
    # Y-model has 3 parameters (intercept, path, gene); need >= 4 finite obs
    # for df_residual >= 1. Each covariate adds one parameter.
    if n_used < 4 + n_cov:
        return row

    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]
    cov_v = covariates[valid] if covariates is not None else None

    fit = _fit_one_pair(cogn_v, path_v, gene_v, cov_v)
    if fit is None:
        return row
    a, b, c_prime, se_a, se_b = fit
    acme = a * b
    ade = c_prime
    total = acme + ade
    prop = acme / total if np.isfinite(total) and total != 0.0 else float("nan")

    bootstrap = _bootstrap_acme_batched if batched_bootstrap else _bootstrap_acme
    boot_acme = bootstrap(cogn_v, path_v, gene_v, n_bootstrap, seed, cov_v)
    if boot_acme.size > 0:
        ci_pct_lo = float(np.percentile(boot_acme, 2.5))
        ci_pct_hi = float(np.percentile(boot_acme, 97.5))
        if bca_ci:
            jack = _jackknife_acme(cogn_v, path_v, gene_v, cov_v)
            ci_lo, ci_hi = _bca_interval(boot_acme, theta_hat=acme, jack=jack)
        else:
            ci_lo = ci_hi = float("nan")
        acme_p = empirical_two_sided_p(boot_acme)
    else:
        ci_lo = ci_hi = ci_pct_lo = ci_pct_hi = acme_p = float("nan")

    sobel_p = _sobel_p(a, b, se_a, se_b)

    sign = consensus_sign(acme)

    row.update(
        acme=acme,
        acme_ci_lo_95=ci_lo,
        acme_ci_hi_95=ci_hi,
        acme_ci_pct_lo_95=ci_pct_lo,
        acme_ci_pct_hi_95=ci_pct_hi,
        acme_p=acme_p,
        acme_p_sobel=sobel_p,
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
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    n_bootstrap: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
    bca_ci: bool = True,
    batched_bootstrap: bool = False,
) -> pd.DataFrame:
    """Per-(CT, gene) Imai-Tingley nonparametric mediation analysis.

    Tests whether ``pathology -> gene -> cogn`` is a significant indirect
    pathway above the direct ``pathology -> cogn`` effect. Per (CT, gene):

    1. Fit ``M = a_0 + a * gpath + epsilon_M`` (mediator on pathology) by OLS
       with HC3 robust SEs.
    2. Fit ``Y = c_0 + c_prime * gpath + b * M + epsilon_Y`` (cogn on
       pathology + gene) by OLS with HC3 robust SEs.
    3. ACME = ``a * b`` (indirect effect); ADE = ``c_prime`` (direct effect);
       Total = ACME + ADE; Prop. Mediated = ACME / Total.
    4. Subject-level bootstrap of ACME (default ``n_bootstrap=1000``) for a
       95% CI and an add-one-floored two-sided empirical p-value. The primary
       CI is BCa (Efron 1987, bias-correction + leave-one-subject-out jackknife
       acceleration); the percentile CI (2.5/97.5) is retained as a secondary
       ``acme_ci_pct_*`` pair. The CI and ``acme_p`` are computed separately
       (the p-value is the doubled-min-tail empirical p, not a CI inversion),
       so "CI excludes 0" is NOT equivalent to "p < 0.05".
    5. Parametric Sobel z-test cross-check computed directly from the HC3
       coefficients and SEs (Sobel 1982 delta method). Reported as
       ``acme_p_sobel``.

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
        quantity the indirect pathway ends in: a decline-resilience run names
        each donor's own rate of cognitive change, and a cohort adapter names
        its own harmonized composite.
    pathology_col
        Name of the pathology column in ``cohort_df``. Defaults to ``"gpath"``,
        the deployed ROSMAP global pathology burden. Cohort adapters name their
        own pathology (a gpath-mirroring neuropath composite, or CPS).
    n_bootstrap
        Number of subject-level bootstrap iterations for CI / empirical p.
    seed
        Master RNG seed; per-pair seed = ``seed + ct_idx * 7919 + g_idx``
        for reproducibility across joblib workers. The 7919 prime stride
        avoids seed collisions when ``n_gene`` is small.
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs, using the
        process-based ``loky`` backend. The per-pair work is two
        ``statsmodels`` OLS fits with ``cov_type="HC3"`` plus an
        ``n_bootstrap``-iteration subject bootstrap; the HC3 robust-covariance
        computation is pure-Python NumPy that HOLDS the GIL, so a threading
        backend serializes the cohort onto ~1 effective core. A 150-cell
        micro-benchmark measured ~11.7x speedup for loky over threading on 8
        cores. When this helper runs inside the stability wrapper's outer loky
        pool, the inner per-cell loop is downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription. Per-pair deterministic
        seeds make the result backend-independent.
    covariate_cols
        Donor-level columns of ``cohort_df`` added as main effects to BOTH the
        mediator model ``M ~ [1, path, Z]`` and the outcome model
        ``Y ~ [1, path, M, Z]``, and carried through every bootstrap and
        jackknife refit. Used as given; standardize before passing. Default
        empty, which reproduces the unadjusted analysis exactly.
    ct_covariate_cols
        ``{cell_type_name: [columns]}`` appended after ``covariate_cols`` for
        that cell type only.
    bca_ci
        ``False`` skips the leave-one-out jackknife, which feeds only the BCa
        endpoints (then NaN). ``p``, ``effect_sign`` and the percentile CI are
        unchanged, so a caller that reads only those can save its cost.
    batched_bootstrap
        ``True`` fits the bootstrap replicates as stacked arrays
        (:func:`_bootstrap_acme_batched`): the same resamples and acceptance
        rule, equal to the reference to floating-point rounding.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``acme`` (float, point estimate of a*b)
        - ``acme_ci_lo_95`` (float, BCa lower endpoint; Efron 1987,
          JASA 82:171-185)
        - ``acme_ci_hi_95`` (float, BCa upper endpoint; Efron 1987)
        - ``acme_ci_pct_lo_95`` (float, 2.5-percentile of bootstrap;
          secondary percentile CI)
        - ``acme_ci_pct_hi_95`` (float, 97.5-percentile of bootstrap;
          secondary percentile CI)
        - ``acme_p`` (float, two-sided empirical p from bootstrap;
          add-one-floored). Computed separately from the CI (doubled-min-tail
          empirical p, not a CI inversion), so "CI excludes 0" is NOT
          equivalent to "p < 0.05".
        - ``acme_p_sobel`` (float, parametric Sobel p from HC3 SEs)
        - ``ade`` (float, c_prime point estimate)
        - ``total_effect`` (float, ``acme + ade``)
        - ``prop_mediated`` (float, ``acme / total_effect``)
        - ``effect_size`` (float, ``abs(acme)``; consensus-aggregator contract:
          downstream multiplies by sign and treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(acme)``; consensus-aggregator
          contract: +1 for exact 0)
        - ``p`` (float, alias for ``acme_p``; consensus-aggregator contract)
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
                    "n_bootstrap": n_bootstrap,
                    "seed": seed + ct_idx * 7919 + g_idx,
                    "covariates": cov_by_ct[ct_idx],
                    "bca_ci": bca_ci,
                    "batched_bootstrap": batched_bootstrap,
                }
            )

    # Drop inner pool to n_jobs=1 when nested inside the stability wrapper's
    # outer loky pool (loky-inside-loky oversubscribes the box).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    if inner_n_jobs == 1 or len(pair_args) == 1:
        rows = [_process_one_pair(**args) for args in pair_args]
    else:
        # Process-based loky: HC3 robust-covariance compute holds the GIL, so
        # threading would serialize onto ~1 core (~11.7x slower than loky).
        rows = Parallel(n_jobs=inner_n_jobs, backend="loky")(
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
            "acme",
            "acme_ci_lo_95",
            "acme_ci_hi_95",
            "acme_ci_pct_lo_95",
            "acme_ci_pct_hi_95",
            "acme_p",
            "acme_p_sobel",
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
