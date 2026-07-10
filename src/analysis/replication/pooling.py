"""Random-effects meta-analysis (DerSimonian-Laird) for cross-cohort pooling.

Phase 6.1 of the SEA-AD moderation replication. Given a per-(cell_type, gene)
interaction beta and its standard error from two or more studies, this module
pools them with the DerSimonian & Laird (1986) random-effects estimator and
reports the pooled effect, its 95% CI, and the between-study heterogeneity
diagnostics (Cochran's Q, tau^2, I^2, and the Q heterogeneity p-value).

Statistical design note (why 2-study pools, not one 3-region pool)
------------------------------------------------------------------
In the SEA-AD replication the three regions (DFC / MTG / MEC) are profiled on the
SAME donors (shared brains), so the three regional interaction betas are NOT
independent studies and MUST NOT be pooled together as if they were. The formal
meta-analysis is therefore run as three SEPARATE 2-study pools -- ROSMAP paired
with ONE SEA-AD region at a time (ROSMAP+DFC, ROSMAP+MTG, ROSMAP+MEC) -- so every
pool combines two genuinely independent cohorts. This module is the pooling MATH
only and is agnostic to k; the 2-study restriction is enforced by the driver
(``run_seaad_pooling.py``), which always calls it with exactly two studies.

The estimator is the textbook DerSimonian-Laird moment estimator. No numerical
safeguards beyond the standard ``max(0, .)`` truncations of tau^2 and I^2 (which
are part of the method itself, not an ad-hoc clip) are applied.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2

__all__ = ["random_effects_meta"]

# Standard-normal 97.5th percentile used for the 95% CI, per the design spec
# ("beta_pool +/- 1.96 * se_pool"). Kept at the spec's stated 1.96 (not the more
# precise 1.959964) so the CI matches the documented formula exactly.
_Z_95: float = 1.96


def random_effects_meta(
    betas: ArrayLike, ses: ArrayLike, *, method: str = "DL"
) -> dict:
    """DerSimonian-Laird random-effects meta-analysis of ``k >= 2`` studies.

    Implements the DerSimonian & Laird (1986) moment estimator EXACTLY:

    - fixed-effect inverse-variance weights ``w_i = 1 / se_i^2``;
    - fixed-effect mean ``beta_fixed = sum(w_i beta_i) / sum(w_i)``;
    - Cochran's ``Q = sum(w_i (beta_i - beta_fixed)^2)`` with ``df = k - 1``;
    - between-study variance
      ``tau2 = max(0, (Q - df) / (sum(w_i) - sum(w_i^2)/sum(w_i)))``;
    - random-effects weights ``w*_i = 1 / (se_i^2 + tau2)``;
    - pooled effect ``beta_pool = sum(w*_i beta_i) / sum(w*_i)`` with
      ``se_pool = sqrt(1 / sum(w*_i))`` and 95% CI
      ``beta_pool +/- 1.96 * se_pool``;
    - ``I2 = max(0, (Q - df) / Q) * 100`` (0 when ``Q <= df`` or ``Q == 0``);
    - ``p_het`` = upper-tail chi-square(df) survival evaluated at ``Q``.

    Parameters
    ----------
    betas
        1-D array of per-study point estimates (e.g. the z-standardized
        interaction beta from each cohort).
    ses
        1-D array of the matching per-study standard errors (same length as
        ``betas``).
    method
        Only ``"DL"`` (DerSimonian-Laird) is supported; any other value raises.

    Returns
    -------
    dict
        Keys ``k`` (number of finite studies actually pooled), ``beta_fixed``,
        ``beta_pool``, ``se_pool``, ``ci_lo``, ``ci_hi``, ``Q``, ``df``,
        ``tau2``, ``I2``, ``p_het``. All values are Python floats/ints (JSON
        serialisable).

    Edge cases
    ----------
    - A study whose ``(beta, se)`` is non-finite, OR whose ``se <= 0`` (no valid
      inverse-variance weight), is DROPPED before any computation; ``k`` counts
      only the surviving finite studies.
    - ``k == 1`` (fewer than two finite studies): single-study passthrough --
      ``beta_pool``/``se_pool`` are that study's own estimate, the CI is
      ``beta +/- 1.96 se``, ``Q = 0``, ``tau2 = 0``, and heterogeneity is
      UNDEFINED (``I2 = NaN``, ``p_het = NaN``, ``df = 0``).
    - ``k == 0`` (no finite study): every statistic is ``NaN`` (``df = 0``).
    """
    if method != "DL":
        raise ValueError(
            f"only method='DL' (DerSimonian-Laird) is supported, got {method!r}"
        )

    beta_arr = np.asarray(betas, dtype=np.float64)
    se_arr = np.asarray(ses, dtype=np.float64)
    if beta_arr.shape != se_arr.shape:
        raise ValueError(
            f"betas shape {beta_arr.shape} != ses shape {se_arr.shape}"
        )
    if beta_arr.ndim != 1:
        raise ValueError(
            f"betas/ses must be 1-D, got ndim={beta_arr.ndim}"
        )

    # Drop invalid studies: non-finite beta/se, or a non-positive se (which has
    # no finite inverse-variance weight). This is the "guard se<=0" + NaN-drop.
    valid = np.isfinite(beta_arr) & np.isfinite(se_arr) & (se_arr > 0.0)
    b = beta_arr[valid]
    s = se_arr[valid]
    k = int(b.size)

    nan = float("nan")
    result: dict = {
        "k": k,
        "beta_fixed": nan,
        "beta_pool": nan,
        "se_pool": nan,
        "ci_lo": nan,
        "ci_hi": nan,
        "Q": nan,
        "df": 0,
        "tau2": nan,
        "I2": nan,
        "p_het": nan,
    }

    if k == 0:
        # No finite study to pool: everything stays NaN (df already 0).
        return result

    if k == 1:
        # Single-study passthrough: the pooled estimate IS that study; there is
        # no second study, so between-study heterogeneity is undefined.
        beta = float(b[0])
        se = float(s[0])
        result.update(
            {
                "beta_fixed": beta,
                "beta_pool": beta,
                "se_pool": se,
                "ci_lo": beta - _Z_95 * se,
                "ci_hi": beta + _Z_95 * se,
                "Q": 0.0,
                "df": 0,
                "tau2": 0.0,
                "I2": nan,
                "p_het": nan,
            }
        )
        return result

    # --- k >= 2: DerSimonian-Laird -----------------------------------------
    df = k - 1

    # Fixed-effect inverse-variance weights and mean.
    w = 1.0 / (s**2)
    sum_w = float(w.sum())
    beta_fixed = float((w * b).sum() / sum_w)

    # Cochran's Q.
    q = float((w * (b - beta_fixed) ** 2).sum())

    # Moment estimate of the between-study variance tau^2. The denominator
    # C = sum(w) - sum(w^2)/sum(w) is strictly positive for k >= 2 with finite
    # positive weights (Cauchy-Schwarz), so the guard is defensive only.
    sum_w2 = float((w**2).sum())
    c = sum_w - sum_w2 / sum_w
    tau2 = max(0.0, (q - df) / c) if c > 0.0 else 0.0

    # Random-effects weights, pooled effect, and its SE.
    w_star = 1.0 / (s**2 + tau2)
    sum_w_star = float(w_star.sum())
    beta_pool = float((w_star * b).sum() / sum_w_star)
    se_pool = float(np.sqrt(1.0 / sum_w_star))
    ci_lo = beta_pool - _Z_95 * se_pool
    ci_hi = beta_pool + _Z_95 * se_pool

    # I^2 (percent of total variation due to heterogeneity), truncated at 0 by
    # the q <= df branch. In the else-branch q > df >= 1 (k >= 2 -> df >= 1), so
    # (q - df)/q is strictly positive: no inner max() is needed. The q == 0 case
    # is already subsumed by q <= df (0 <= df since df >= 1).
    if q <= df:
        i2 = 0.0
    else:
        i2 = (q - df) / q * 100.0

    # Heterogeneity p-value: upper-tail chi-square(df) at Q.
    p_het = float(chi2.sf(q, df))

    result.update(
        {
            "beta_fixed": beta_fixed,
            "beta_pool": beta_pool,
            "se_pool": se_pool,
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "Q": q,
            "df": int(df),
            "tau2": float(tau2),
            "I2": float(i2),
            "p_het": p_het,
        }
    )
    return result
