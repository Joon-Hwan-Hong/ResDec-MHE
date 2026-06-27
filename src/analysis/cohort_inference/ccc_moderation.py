"""Directed ligand-receptor channel moderation: per-channel parametric test of
whether a directed CCC channel score moderates the pathology-to-cognition slope
above a composition-and-size confound baseline.

Per channel, fits OLS with HC3 robust standard errors on a 10-column design:

    cogn = b0 + b1*gpath + b2*Xz + b3*(gpath*Xz)
           + b4*comp_s + b5*comp_t + b6*size
           + b7*(gpath*comp_s) + b8*(gpath*comp_t) + b9*(gpath*size) + eps

The target coefficient ``beta_int`` is ``b3``, the ``gpath*Xz`` interaction at
design-column index 3. The composition (source/target subclass fractions) and
size confounds, both as main effects and as their own ``gpath`` interactions,
absorb moderation that is driven by cell-type abundance or library depth rather
than by the directed channel itself. ``X`` (the channel score) and the three
confounds are z-scored inside the fit; ``gpath`` stays raw so ``beta_int`` is on
the channel-score scale per unit ``gpath``.

Mirrors the NaN-guard and ``conf_int`` style of
:func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair` and
reuses :func:`src.analysis.cohort_inference._design.is_ill_conditioned` and
:func:`src.analysis.cohort_inference._helpers.consensus_sign`.
"""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from numpy.typing import NDArray

from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference._helpers import consensus_sign

# Design-column index of the gpath*Xz interaction (the moderation target b3).
_BETA_INT_COL = 3

# Condition-number cutoff for the 10-column CCC design. Empirically re-validated
# for this design in a follow-up task; 1e3 is the starting value carried from
# the 4-column interaction design.
CCC_COND_THRESHOLD = 1e3


def _zscore(v: NDArray) -> NDArray:
    """Z-score ``v``; mean-center only when the standard deviation is 0."""
    s = float(np.std(v))
    return (v - float(np.mean(v))) / s if s > 0 else v - float(np.mean(v))


def _nan_row() -> dict:
    """All-NaN result row, returned for an unusable or under-powered channel."""
    return {
        k: float("nan")
        for k in (
            "beta_int",
            "se_int",
            "ci_lo_95",
            "ci_hi_95",
            "t_stat",
            "p_hc3",
            "effect_sign",
        )
    }


def fit_ccc_channel(
    *,
    cogn: NDArray,
    gpath: NDArray,
    X: NDArray,
    comp_s: NDArray,
    comp_t: NDArray,
    size: NDArray,
) -> dict:
    """Fit the 10-column confound-adjusted OLS-HC3 moderation model for one channel.

    Fits ``cogn = b0 + b1*gpath + b2*Xz + b3*(gpath*Xz) + b4*comp_s + b5*comp_t
    + b6*size + b7*(gpath*comp_s) + b8*(gpath*comp_t) + b9*(gpath*size) + eps``
    via :func:`statsmodels.api.OLS` with ``fit(cov_type="HC3")`` and reports the
    test of ``b3 != 0`` (the ``gpath*Xz`` interaction at design-column index 3).

    HC3 (MacKinnon-White) is a heteroskedasticity-robust SE estimator, used here
    because the per-subject CCC scores carry variance heterogeneity (varying
    per-subject cell counts drive sampling-noise variance), violating the
    homoskedasticity assumption of default OLS SEs.

    ``X`` (the directed channel score) and the three confounds ``comp_s``,
    ``comp_t``, ``size`` are z-scored inside the function; ``gpath`` stays raw.

    Parameters
    ----------
    cogn
        Per-subject cognition outcome.
    gpath
        Per-subject pathology covariate (kept raw, not z-scored).
    X
        Per-subject directed-channel score (z-scored inside the fit).
    comp_s
        Per-subject source-subclass composition confound (z-scored).
    comp_t
        Per-subject target-subclass composition confound (z-scored).
    size
        Per-subject library-size confound (z-scored).

    Returns
    -------
    dict
        Result row with keys ``beta_int`` (OLS estimate of b3), ``se_int`` (HC3
        SE of b3), ``ci_lo_95`` / ``ci_hi_95`` (95% CI bounds for b3 from
        ``res.conf_int(alpha=0.05)``, z-based under HC3 since statsmodels sets
        ``use_t=False``, so internally consistent with ``t_stat`` / ``p_hc3``),
        ``t_stat`` (HC3 t-statistic for b3), ``p_hc3`` (two-sided p-value for
        b3 != 0), and ``effect_sign`` (``np.sign(b3)`` with +1 at exact 0, per
        the consensus contract). All keys are NaN when the channel has fewer
        than 50 valid rows, the design is ill-conditioned, or the fit returns a
        non-finite p/t.
    """
    cogn = np.asarray(cogn, float)
    gpath = np.asarray(gpath, float)
    Xz = _zscore(np.asarray(X, float))
    cs = _zscore(np.asarray(comp_s, float))
    ct = _zscore(np.asarray(comp_t, float))
    sz = _zscore(np.asarray(size, float))
    valid = (
        np.isfinite(cogn)
        & np.isfinite(gpath)
        & np.isfinite(Xz)
        & np.isfinite(cs)
        & np.isfinite(ct)
        & np.isfinite(sz)
    )
    if int(valid.sum()) < 50:
        return _nan_row()
    c = cogn[valid]
    g = gpath[valid]
    x = Xz[valid]
    cs = cs[valid]
    ct = ct[valid]
    sz = sz[valid]
    D = np.column_stack(
        [np.ones(c.size), g, x, g * x, cs, ct, sz, g * cs, g * ct, g * sz]
    )
    if is_ill_conditioned(D, cond_threshold=CCC_COND_THRESHOLD):
        return _nan_row()
    try:
        res = sm.OLS(c, D).fit(cov_type="HC3")
        b = float(res.params[_BETA_INT_COL])
        se = float(res.bse[_BETA_INT_COL])
        t = float(res.tvalues[_BETA_INT_COL])
        p = float(res.pvalues[_BETA_INT_COL])
    except (np.linalg.LinAlgError, ValueError):
        return _nan_row()
    if not (np.isfinite(p) and np.isfinite(t)):
        return _nan_row()
    ci = np.asarray(res.conf_int(alpha=0.05))
    return {
        "beta_int": b,
        "se_int": se,
        "ci_lo_95": float(ci[_BETA_INT_COL, 0]),
        "ci_hi_95": float(ci[_BETA_INT_COL, 1]),
        "t_stat": t,
        "p_hc3": p,
        "effect_sign": float(consensus_sign(b)),
    }
