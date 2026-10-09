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
``delta_beta`` in the output for backward-compat).

The p-value for ``Delta_delta`` is produced by one of two methods, selected by
``se_method``:

-------------------------------------------------------------------------------
``se_method="analytic"`` (DEFAULT) — asymptotic inter-quantile SE per Koenker
(2005)
-------------------------------------------------------------------------------

WHY THIS IS THE DEFAULT (DEVIATION FROM THE PRIOR BOOTSTRAP DEFAULT):
The subject-bootstrap p (``se_method="bootstrap"``, below) is *structurally
floor-limited*. With ``n_bootstrap=300`` the smallest attainable two-sided
add-one p is ``2/(300+1) = 0.006645``. At single-cell multiple-testing scale
(the full (CT, gene) grid), Benjamini-Hochberg FDR < 0.10 requires thousands of
cells *simultaneously at that floor* — so the bootstrap p can NEVER yield an
FDR-significant hit regardless of the underlying biology. The analytic asymptotic p has no such floor (it is a
continuous function of the z-statistic) and is therefore the new default.
The bootstrap path is retained, fully intact and selectable, for the record.

WHAT KOENKER (2005) SAYS (the reference) — *Quantile Regression*, Cambridge
University Press, ch. 3-4 (asymptotic theory of the QR process). The joint
asymptotic covariance of the coefficient estimators at two quantiles
tau_i, tau_j is

    V(tau_i, tau_j) = H(tau_i)^{-1} J(tau_i, tau_j) H(tau_j)^{-1}

where (with x_k the k-th design row and f_k the conditional response density
at the tau-th conditional quantile)

    H(tau)         = (1/n) sum_k x_k x_k^T f_k(Q_k(tau))            ["Hessian"]
    J(tau_i,tau_j) = (min(tau_i,tau_j) - tau_i*tau_j) (1/n) sum_k x_k x_k^T .

In the iid-error simplification f_k(Q_k(tau)) = f(F^{-1}(tau)) is constant
across k, so H(tau) = f(F^{-1}(tau)) * Gram, with Gram = (1/n) sum_k x_k x_k^T
= (X^T X) / n, and the QR "sparsity" is s(tau) = 1 / f(F^{-1}(tau)).

WHAT THIS CODE COMPUTES (the translation, and a deliberate, flagged units
convention) — for each tau we fit QuantReg with ``vcov='iid'`` (NOT the
statsmodels default ``'robust'``) so that ``res.sparsity`` = s(tau) and
``res.cov_params()`` are on the *same* iid footing as the hand-assembled
cross block. statsmodels' ``vcov='iid'`` formula (read directly from
``QuantReg.fit`` source, statsmodels 0.14.6) is

    cov_params(tau) = s(tau)^2 * tau*(1-tau) * (X^T X)^{-1}                (A)

i.e. the covariance of the *estimator* beta_hat itself. We assemble ALL FOUR
blocks consistently in this same estimator-covariance convention:

    V(tau_i, tau_j) = s(tau_i) * s(tau_j) * (min(tau_i,tau_j) - tau_i*tau_j)
                      * (X^T X)^{-1}                                       (B)

The diagonal of (B) reduces to (A) exactly (verified to machine precision vs
statsmodels ``cov_params()`` under ``vcov='iid'``: max abs diff ~1e-18).

UNITS DEVIATION (flagged): the literal Koenker form V = H^{-1} J H^{-1} with
Gram = (X^T X)/n gives V_Avar = s_i s_j (min-prod) * n * (X^T X)^{-1}, which is
the covariance of sqrt(n)*(beta_hat - beta) — the *asymptotic* covariance.
The covariance of beta_hat itself is V_Avar / n, and the explicit factor of n
cancels, leaving (B). Formula (B) (no explicit n) is the estimator-covariance
convention statsmodels reports and the one needed for Var(delta_hat_i -
delta_hat_j). Using the literal n-bearing V_Avar here would inflate every
variance by exactly n (=516 in the production cohort) and drive every p -> 1.
This is a units/convention correction, not a methodological change: it is the
unique scaling that (i) matches statsmodels ``cov_params`` on the diagonal to
machine precision and (ii) matches a brute-force subject-bootstrap covariance
of the two-fit difference (ratio analytic/bootstrap-var ~= 0.97 on n=516
synthetic heteroskedastic data).

Then for the interaction coefficient (index 3 in [1, gpath, gene, gpath*gene]),
with e = e_4 the selector,

    Var(delta_hat_i - delta_hat_j) =
        e^T [ V(tau_i,tau_i) + V(tau_j,tau_j)
              - V(tau_i,tau_j) - V(tau_j,tau_i) ] e
    z      = Delta_delta / sqrt(Var)
    p      = 2 * (1 - Phi(|z|))          (two-sided)
    CI_95  = Delta_delta +/- 1.96 * sqrt(Var)

IID-ERROR ASSUMPTION + SPARSITY CAVEAT (stated explicitly): formula (B) assumes
iid errors (the conditional response density at the tau-th quantile is the same
for every subject). This is the standard simplification that makes the
inter-quantile difference tractable; under heteroskedastic errors the exact
H(tau) carries per-subject density weights f_k and does not telescope to a
clean cross block. The weak link is the sparsity estimate s(0.9): tau=0.9 is a
tail quantile and statsmodels estimates s(tau) by kernel density of the
residuals (Hall-Sheather bandwidth, Epanechnikov kernel), which is noisier in
the tail at n=516. The analytic p is therefore an asymptotic approximation; it
is the right tool to clear the FDR floor but its tail calibration rests on the
iid + kernel-sparsity assumptions above.

-------------------------------------------------------------------------------
``se_method="bootstrap"`` — subject-level bootstrap (retained, not default)
-------------------------------------------------------------------------------

For each iteration, resample subjects with replacement, refit BOTH QuantReg
models, and recompute Delta_delta. The two-sided empirical p is
``2 * min(P(Delta_boot < 0), P(Delta_boot > 0))`` with the standard add-one
floor used in permutation/bootstrap testing. This is the historical method;
it is floor-limited as described above and is kept for reproducibility + as a
cross-check where it has resolution.

-------------------------------------------------------------------------------

Multiple-testing adjustments (both methods): Storey 2002 q-values across all
(CT, gene) p, and per-CT BH-FDR within each CT's gene-level p.

References:
- Koenker & Bassett (1978), Econometrica 46(1): 33-50, DOI 10.2307/1913643.
- Koenker (2005), *Quantile Regression*, Cambridge University Press, ch. 3-4.
"""
from __future__ import annotations

import logging
import warnings
from typing import TypedDict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.stats import norm
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import IterationLimitWarning

from src.analysis.cohort_inference._bootstrap import empirical_two_sided_p
from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference._helpers import consensus_sign, covariate_blocks
from src.analysis.cohort_inference._parallel import resolve_inner_n_jobs
from src.analysis.cohort_inference.fdr import bh_fdr, storey_q_value

__all__ = ["fit_quantile_regression"]

logger = logging.getLogger(__name__)

# Emit a progress log line every this many completed (CT, gene) cells so a long
# run is observable via ``tail`` rather than looking like a hang.
_PROGRESS_EVERY = 10_000

# The two quantiles tested: resilient frontier (high) and median (reference).
# Defined once so the analytic cross-block math and the bootstrap fits stay in
# lock-step (changing one without the other would mis-pair tau in V(tau_i,tau_j)).
_TAU_HI = 0.9
_TAU_LO = 0.5

# Two-sided z-multiplier for the 95% analytic CI (Phi^-1(0.975) = 1.959964).
_Z_95 = float(norm.ppf(0.975))

_SE_METHODS = ("analytic", "bootstrap")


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


def _design_matrix(
    path: NDArray, gene: NDArray, covariates: NDArray | None = None,
) -> NDArray:
    """Build the (n, 4) design [1, gpath, gene, gpath*gene], or (n, 4 + k) with
    covariates ``Z`` appended as main effects after the interaction, so the
    interaction stays at index 3 (the column ``_analytic_var_delta_diff`` and
    ``_fit_delta`` read). ``None`` builds exactly the four-column design."""
    n = path.size
    if covariates is None:
        return np.column_stack(
            [np.ones(n, dtype=np.float64), path, gene, path * gene]
        )
    return np.column_stack(
        [np.ones(n, dtype=np.float64), path, gene, path * gene, covariates]
    )


class _DeltaFit(TypedDict):
    """Result of fitting both QuantReg models for one (CT, gene) pair.

    ``delta_*`` are the interaction-coefficient point estimates; ``sparsity_*``
    are the iid sparsity estimates s(tau) = 1/f(F^{-1}(tau)) returned by
    statsmodels (only meaningful, and only consumed, under the analytic SE
    path). The bootstrap path ignores the sparsities.
    """

    delta_hi: float
    delta_lo: float
    delta_diff: float
    sparsity_hi: float
    sparsity_lo: float


def _fit_delta(
    cogn: NDArray, X: NDArray, *, max_iter: int = 5000
) -> _DeltaFit | None:
    """Fit two QuantReg models at tau in {_TAU_HI, _TAU_LO} and return a
    :class:`_DeltaFit` (delta point estimates + iid sparsities) or ``None`` on
    failure.

    QuantReg can silently produce junk on rank-deficient designs, so the caller
    is responsible for an explicit ``matrix_rank`` check before calling this.

    ``vcov='iid'`` is requested explicitly (NOT the statsmodels default
    ``'robust'``). This is load-bearing for the analytic SE: it makes
    ``res.sparsity`` = s(tau) and ``res.cov_params()`` the iid estimator
    covariance s(tau)^2 * tau*(1-tau) * (X^T X)^{-1}, which is the SAME footing
    as the hand-assembled cross block V(tau_i, tau_j) (see module docstring).
    The point estimate ``params[3]`` is identical across vcov choices (vcov only
    affects the reported covariance, not the IRLS solution), so requesting
    ``'iid'`` does not change the bootstrap path's delta draws.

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
            res_hi = m.fit(q=_TAU_HI, vcov="iid", max_iter=max_iter)
            res_lo = m.fit(q=_TAU_LO, vcov="iid", max_iter=max_iter)
    except (np.linalg.LinAlgError, ValueError, IterationLimitWarning):
        return None
    delta_hi = float(res_hi.params[3])
    delta_lo = float(res_lo.params[3])
    sparsity_hi = float(res_hi.sparsity)
    sparsity_lo = float(res_lo.sparsity)
    if not (np.isfinite(delta_hi) and np.isfinite(delta_lo)):
        return None
    return _DeltaFit(
        delta_hi=delta_hi,
        delta_lo=delta_lo,
        delta_diff=delta_hi - delta_lo,
        sparsity_hi=sparsity_hi,
        sparsity_lo=sparsity_lo,
    )


def _analytic_var_delta_diff(
    X: NDArray, sparsity_hi: float, sparsity_lo: float
) -> float | None:
    """Asymptotic variance of ``delta_hat_{TAU_HI} - delta_hat_{TAU_LO}`` for the
    interaction coefficient (index 3), per Koenker (2005) iid form.

    Assembles all four blocks of the joint estimator covariance in the
    statsmodels ``vcov='iid'`` convention (covariance of beta_hat itself; see
    module docstring for the units derivation):

        V(tau_i, tau_j) = s(tau_i) * s(tau_j) * (min(tau_i,tau_j) - tau_i*tau_j)
                          * (X^T X)^{-1}

    and returns the e_4-selected difference variance

        Var = [V(hi,hi) + V(lo,lo) - V(hi,lo) - V(lo,hi)]_{3,3} .

    Because all four blocks share the common matrix (X^T X)^{-1}, the [3,3]
    element factors as the scalar combination of sparsities/quantiles times the
    (3,3) entry of (X^T X)^{-1}:

        Var = [s_hi^2*(hi-hi^2) + s_lo^2*(lo-lo^2)
               - 2*s_hi*s_lo*(min(hi,lo)-hi*lo)] * (X^T X)^{-1}_{3,3} .

    Returns ``None`` if (X^T X) is singular (caller already rank-guards the
    design, but the explicit check keeps this function safe in isolation) or if
    the assembled variance is non-finite / non-positive (a degenerate sparsity
    estimate can in principle drive the scalar negative; such a cell is NaN'd
    rather than producing a complex/invalid z).
    """
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return None
    gram_inv_33 = float(XtX_inv[3, 3])

    hi, lo = _TAU_HI, _TAU_LO
    s_hi, s_lo = sparsity_hi, sparsity_lo
    diag_hi = s_hi * s_hi * (hi - hi * hi)
    diag_lo = s_lo * s_lo * (lo - lo * lo)
    cross = s_hi * s_lo * (min(hi, lo) - hi * lo)
    scalar = diag_hi + diag_lo - 2.0 * cross
    var = scalar * gram_inv_33
    if not np.isfinite(var) or var <= 0.0:
        return None
    return float(var)


def _bootstrap_delta_diff(
    cogn: NDArray,
    path: NDArray,
    gene: NDArray,
    n_bootstrap: int,
    seed: int,
    *,
    max_iter: int = 5000,
    covariates: NDArray | None = None,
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
        X_b = _design_matrix(
            path_b, gene_b, None if covariates is None else covariates[idx]
        )
        # Same ill-conditioning guard as the point fit: a with-replacement
        # resample can be near-singular (near-constant gene within the resample)
        # even when the original design was well-conditioned, so screen it on the
        # same is_ill_conditioned criterion the point estimate uses.
        if is_ill_conditioned(X_b):
            continue
        fit = _fit_delta(cogn[idx], X_b, max_iter=max_iter)
        if fit is None:
            continue
        out[i] = fit["delta_diff"]
    return out[np.isfinite(out)]


def _bootstrap_delta_diff_with_se(
    cogn: NDArray, path: NDArray, gene: NDArray, n_bootstrap: int, seed: int,
    *, max_iter: int = 5000, covariates: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Single-pass subject bootstrap returning per-draw ``(delta_diff, se)``.

    One refit per resample yields BOTH the ``Delta_delta`` draw (for a percentile
    CI) and its Koenker analytic SE (for a studentized bootstrap-t CI), so a
    caller needing both pays a single set of QuantReg refits instead of two.
    Same ``seed`` => same resamples as :func:`_bootstrap_delta_diff`, so the
    returned ``deltas`` are exactly that function's draws; ``ses[i]`` is the
    analytic SE of draw ``i``, or NaN when :func:`_analytic_var_delta_diff` is
    degenerate for that resample (a studentized CI then uses only the finite-SE
    draws).

    Returns ``(deltas, ses)`` of equal length over the fit-OK draws (rank-OK +
    converged), in draw order.
    """
    rng = np.random.default_rng(seed)
    n = cogn.size
    deltas: list[float] = []
    ses: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        X_b = _design_matrix(
            path[idx], gene[idx], None if covariates is None else covariates[idx]
        )
        if is_ill_conditioned(X_b):  # same guard as the point fit (see _bootstrap_delta_diff)
            continue
        fit = _fit_delta(cogn[idx], X_b, max_iter=max_iter)
        if fit is None:
            continue
        deltas.append(fit["delta_diff"])
        var = _analytic_var_delta_diff(X_b, fit["sparsity_hi"], fit["sparsity_lo"])
        ses.append(float(np.sqrt(var)) if var is not None else float("nan"))
    return np.asarray(deltas, dtype=np.float64), np.asarray(ses, dtype=np.float64)


def _process_one_pair(
    *,
    ct_name: str,
    gene_name: str,
    cogn: NDArray,
    path: NDArray,
    gene_vec: NDArray,
    n_bootstrap: int,
    seed: int,
    se_method: str = "analytic",
    max_iter: int = 5000,
    covariates: NDArray | None = None,
) -> _RowDict:
    """Compute QuantReg(tau=_TAU_HI) - QuantReg(tau=_TAU_LO) interaction-
    coefficient contrast for one (CT, gene) pair after NaN drop.

    ``se_method`` selects how the p-value / CI for ``Delta_delta`` is produced:

    - ``"analytic"`` (default): asymptotic inter-quantile SE per Koenker (2005).
      Two fits only (no bootstrap). ``n_bootstrap`` / ``seed`` are unused;
      ``n_boot_used`` is 0. CI = Delta_delta +/- z_0.975 * sqrt(Var).
    - ``"bootstrap"``: subject-level bootstrap (historical, floor-limited).
      ``n_bootstrap`` refits at each draw; CI = 2.5/97.5 percentiles;
      p = two-sided add-one empirical p.

    Both paths populate the SAME row schema; ``p`` aliases ``p_diff``.

    ``covariates`` (``(n_subj, k)`` or ``None``) are appended as main effects
    to both quantile fits; a donor with a non-finite covariate is dropped.
    """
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
    # Design has 4 parameters; need n_used >= 5 for df_residual >= 1. Each
    # covariate adds one parameter.
    if n_used < 5 + n_cov:
        return row

    cogn_v = cogn[valid]
    path_v = path[valid]
    gene_v = gene_vec[valid]
    cov_v = covariates[valid] if covariates is not None else None

    X = _design_matrix(path_v, gene_v, cov_v)
    # Ill-conditioning guard (shared with interaction_term_de): QuantReg may
    # silently return junk on degenerate designs. This SUBSUMES the prior
    # matrix_rank check: an exactly rank-deficient design (e.g. gene == gpath ⇒
    # collinearity between cols 1,2 and 3 = col1*col2; or a constant gene) has
    # cond == inf, and the guard ALSO catches the dominant real-data failure the
    # rank check missed — a gene that is *nearly* (not exactly) constant within
    # the CT ⇒ technically full-rank but near-singular ⇒ diverged interaction
    # coefficient (|delta| up to 398k on real data). See src/.../_design.py for
    # the threshold rationale + empirical validation.
    if is_ill_conditioned(X):
        return row

    fit = _fit_delta(cogn_v, X, max_iter=max_iter)
    if fit is None:
        return row
    delta_09 = fit["delta_hi"]
    delta_05 = fit["delta_lo"]
    delta = fit["delta_diff"]

    if se_method == "analytic":
        var = _analytic_var_delta_diff(
            X, fit["sparsity_hi"], fit["sparsity_lo"]
        )
        if var is None:
            # Degenerate sparsity / singular Gram: leave inference NaN but keep
            # the point estimates (delta_09/05/diff) and the sign for the row.
            ci_lo = ci_hi = p_diff = nan
        else:
            se = float(np.sqrt(var))
            z = delta / se
            p_diff = float(2.0 * norm.sf(abs(z)))
            ci_lo = float(delta - _Z_95 * se)
            ci_hi = float(delta + _Z_95 * se)
        n_boot_used = 0
    else:  # se_method == "bootstrap"
        boot = _bootstrap_delta_diff(
            cogn_v, path_v, gene_v, n_bootstrap, seed, max_iter=max_iter,
            covariates=cov_v,
        )
        n_boot_used = int(boot.size)
        if boot.size > 0:
            ci_lo = float(np.percentile(boot, 2.5))
            ci_hi = float(np.percentile(boot, 97.5))
            p_diff = empirical_two_sided_p(boot)
        else:
            ci_lo = ci_hi = p_diff = nan

    row.update(
        delta_tau09=delta_09,
        delta_tau05=delta_05,
        delta_beta=delta,
        delta_beta_ci_lo_95=ci_lo,
        delta_beta_ci_hi_95=ci_hi,
        p_diff=p_diff,
        effect_size=abs(delta),
        effect_sign=consensus_sign(delta),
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
    outcome_col: str = "cogn_global",
    pathology_col: str = "gpath",
    se_method: str = "analytic",
    n_bootstrap: int = 300,
    seed: int = 42,
    n_jobs: int = -1,
    max_iter: int = 5000,
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Per-(CT, gene) quantile-regression interaction-coefficient contrast.

    Tests whether the gene-by-pathology interaction strengthens at the
    resilient frontier (tau=0.9) relative to the median (tau=0.5). Per (CT, gene):

    1. Fit ``cogn = alpha + beta * gpath + gamma * gene + delta_tau * (gpath*gene)``
       at tau=0.9 and tau=0.5 via ``statsmodels.regression.quantile_regression.QuantReg``
       (with ``vcov='iid'``).
    2. Compute ``Delta_delta = delta_0.9 - delta_0.5`` (column ``delta_beta`` in
       the output, kept for backward-compat with consensus aggregator).
    3. Produce the p-value / CI for ``Delta_delta`` via ``se_method``:

       - ``"analytic"`` (DEFAULT): asymptotic inter-quantile SE per Koenker
         (2005). Two fits only — assemble Var(Delta_delta) from the joint
         estimator covariance V(tau_i, tau_j) (iid form; see module docstring),
         then z = Delta_delta / sqrt(Var), two-sided p = 2*(1-Phi(|z|)), and
         a Wald CI Delta_delta +/- 1.96*sqrt(Var). NO floor.
       - ``"bootstrap"``: subject-level bootstrap of ``Delta_delta``
         (``n_bootstrap`` refits), 95% percentile CI, two-sided add-one
         empirical p. Historical method; structurally floor-limited at
         2/(n_bootstrap+1) (see DEVIATION note below).

    DEVIATION (default change): the prior default was ``"bootstrap"``. The
    bootstrap p is floor-limited at single-cell multiple-testing scale (with
    n_bootstrap=300 the add-one floor is 2/301 = 0.006645; at single-cell scale
    Benjamini-Hochberg FDR<0.10 needs thousands of cells simultaneously at the
    floor),
    so it can never produce an FDR-significant hit. ``"analytic"`` (Koenker 2005)
    has no floor and is the new default; ``"bootstrap"`` is retained, fully
    intact and selectable, for reproducibility + cross-check.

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
        names its own harmonized composite. The tau=0.9 frontier is then the
        SLOWEST decliners rather than the highest scorers, so read the sign
        against the outcome actually named.
    pathology_col
        Name of the pathology column in ``cohort_df``. Defaults to ``"gpath"``,
        the deployed ROSMAP global pathology burden. Cohort adapters name their
        own pathology (a gpath-mirroring neuropath composite, or CPS).
    se_method
        Inference method for the ``Delta_delta`` p-value / CI. One of
        ``"analytic"`` (default, Koenker 2005 asymptotic SE; no floor) or
        ``"bootstrap"`` (subject-level resampling; floor-limited). Under
        ``"analytic"`` the ``n_bootstrap`` / ``seed`` arguments are unused for
        inference and ``n_boot_used`` is 0 for every row.
    n_bootstrap
        Number of subject-level bootstrap iterations for the ``Delta_delta``
        CI / two-sided empirical p — ONLY consumed when
        ``se_method="bootstrap"``. Under bootstrap this is the only source of
        quant's p-value/CI, so it must stay >= ~200 for a valid p<0.05 (add-one
        floor 2/(B+1)) and a usable percentile CI. Default 300. NOTE: this is
        distinct from the OUTER subject-bootstrap of the stability wrapper
        (``scripts/resdec_mhe/resilience_ops/run_cohort_inference.py``
        ``--stability-bootstrap``), which only produces the cosmetic
        ``selection_freq`` column and does NOT override this inner value. The
        driver surfaces this inner default into provenance + the start-of-run
        log so it is auditable rather than invisibly hardcoded.
    seed
        Master RNG seed; per-pair seed = ``seed + ct_idx * 7919 + g_idx``
        for reproducibility across joblib workers (bootstrap path only). The
        7919 prime stride avoids seed collisions when ``n_gene`` is small.
        Per-pair determinism makes the result independent of the joblib backend,
        so the loky and threading backends produce bitwise-identical output
        (verified by micro-benchmark + ``test_backend_determinism_loky_vs_threading``).
        The analytic path is deterministic and does not consume the seed.
    n_jobs
        ``joblib`` parallel workers across (CT, gene) pairs, using the
        process-based ``loky`` backend. ``statsmodels`` ``QuantReg.fit`` is a
        pure-Python IRLS solver that HOLDS the GIL, so a threading backend
        serializes the cohort onto ~1 effective core regardless of thread
        count. Process-based ``loky`` is the only way to actually use all
        cores here, with bitwise-identical numbers. When this helper
        runs INSIDE the stability wrapper's outer loky pool, the inner per-cell
        loop is automatically downgraded to ``n_jobs=1`` (see
        :func:`src.analysis.cohort_inference._parallel.resolve_inner_n_jobs`)
        to avoid loky-inside-loky oversubscription.
    max_iter
        IRLS iteration cap forwarded to every ``QuantReg.fit`` (point estimate
        and each bootstrap refit). Default 5000 — exposed for auditability;
        lowering it would change which cells hit the limit and NaN out, a
        methodology change, so it is logged but unchanged by default.
    covariate_cols
        Donor-level columns of ``cohort_df`` added as main effects to both
        quantile fits: ``cogn ~ [1, gpath, gene, gpath*gene, Z]``. The analytic
        inter-quantile variance is then read from the interaction entry of the
        full ``(X^T X)^{-1}``. Used as given; standardize before passing.
        Default empty, which reproduces the unadjusted fit exactly.
    ct_covariate_cols
        ``{cell_type_name: [columns]}`` appended after ``covariate_cols`` for
        that cell type only.

    Returns
    -------
    pd.DataFrame
        One row per (CT, gene). Columns:

        - ``cell_type`` (str)
        - ``gene`` (str)
        - ``delta_tau09`` (float, interaction coefficient delta at tau=0.9)
        - ``delta_tau05`` (float, interaction coefficient delta at tau=0.5)
        - ``delta_beta`` (float, ``delta_tau09 - delta_tau05``)
        - ``delta_beta_ci_lo_95`` (float, 95% CI lower bound: analytic Wald
          ``delta_beta - 1.96*sqrt(Var)`` under ``se_method="analytic"``;
          2.5-percentile of bootstrap under ``"bootstrap"``)
        - ``delta_beta_ci_hi_95`` (float, 95% CI upper bound: analytic Wald
          ``delta_beta + 1.96*sqrt(Var)`` under ``se_method="analytic"``;
          97.5-percentile of bootstrap under ``"bootstrap"``)
        - ``p_diff`` (float, two-sided p: analytic ``2*(1-Phi(|z|))`` under
          ``"analytic"`` — no floor; add-one empirical under ``"bootstrap"``)
        - ``effect_size`` (float, ``abs(delta_beta)``; consensus-aggregator
          contract: downstream multiplies by sign and treats 0 as missing)
        - ``effect_sign`` (float, ``np.sign(delta_beta)``; consensus-aggregator
          contract: +1 for exact 0)
        - ``p`` (float, alias for ``p_diff``; consensus-aggregator contract)
        - ``q_storey`` (float, Storey 2002 q from ``p``)
        - ``q_per_ct_bh`` (float, BH-FDR within each CT's gene-level p)
        - ``n_boot_used`` (int, count of finite bootstrap draws used for CI / p;
          always 0 under ``se_method="analytic"``)
        - ``n_used`` (int, sample size after NaN drop per fit)
    """
    if se_method not in _SE_METHODS:
        raise ValueError(
            f"se_method={se_method!r} invalid; expected one of {_SE_METHODS}"
        )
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
                    "se_method": se_method,
                    "max_iter": max_iter,
                    "covariates": cov_by_ct[ct_idx],
                }
            )

    n_cells = len(pair_args)
    # Drop the inner per-cell pool to n_jobs=1 when this helper runs inside the
    # stability wrapper's outer loky pool (loky-inside-loky oversubscribes).
    inner_n_jobs = resolve_inner_n_jobs(n_jobs)
    # ``inner_bootstrap`` in the log reflects the value actually consumed: the
    # bootstrap count under se_method="bootstrap", or 0 under "analytic" (where
    # the bootstrap is not run). The literal n_bootstrap arg is still echoed in
    # parentheses so an analytic run records what the unused default was.
    effective_inner_boot = n_bootstrap if se_method == "bootstrap" else 0
    logger.info(
        "quantile_regression: %d (CT, gene) cells | se_method=%s "
        "inner_bootstrap=%d (n_bootstrap=%d) max_iter=%d backend=loky "
        "n_jobs=%d (requested=%d)",
        n_cells, se_method, effective_inner_boot, n_bootstrap, max_iter,
        inner_n_jobs, n_jobs,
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
        # every ``_PROGRESS_EVERY`` completed cells, keeping a long run
        # observable rather than silent until the end.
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
