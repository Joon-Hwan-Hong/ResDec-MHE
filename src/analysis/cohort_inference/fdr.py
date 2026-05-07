"""Shared FDR and q-value helpers for cohort_inference modules.

Public functions:

- :func:`bh_fdr` — Benjamini-Hochberg FDR-adjusted p-values (NaN-safe).
- :func:`storey_q_value` — Storey 2002 q-values from a p-value vector
  (NaN-safe; pi_0 estimated at ``lambda_=0.5`` by default).

Both helpers are NaN-preserving: NaN inputs propagate as NaN in the output
and are excluded from the rank/scaling computation.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _bh_style_adjust(p_finite: NDArray, scale: float) -> NDArray:
    """Shared BH-style adjustment: cumulative-min-from-right with optional scaling.

    Implements ``scale * n * p_(i) / i`` on ascending-sorted p-values, then
    enforces monotone non-decreasing q in ascending-p-rank by taking
    ``cumulative-min-from-right`` over the raw_q array, then clamps to 1.

    Parameters
    ----------
    p_finite
        1-D array of finite p-values (no NaN). Order is arbitrary; output is
        re-aligned to match input order.
    scale
        Scalar multiplier applied to the BH adjustment. Use ``1.0`` for
        plain BH-FDR; use the Storey ``pi_0`` estimate for Storey q-values.

    Returns
    -------
    NDArray
        Adjusted q-values aligned to the input ``p_finite`` order.
    """
    n = p_finite.size
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    raw_q = scale * n * ranked / ranks
    # Cumulative-min-from-right: q[i] = min over j>=i of raw_q[j]. Result: q is
    # non-decreasing in ascending-p-rank, matching Storey 2002.
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    q = np.empty(n, dtype=np.float64)
    q[order] = q_sorted
    return q


def storey_q_value(p: NDArray, lambda_: float = 0.5) -> NDArray:
    """Storey 2002 q-values from a p-value vector.

    pi_0 estimated at ``lambda_=0.5`` via the standard formula
    ``pi_0_hat = (p > lambda_).sum() / (n * (1 - lambda_))``, then clamped
    to ``[1/n, 1.0]``. The 1/n lower clamp prevents a degenerate q=0 when
    all p-values fall below ``lambda_`` (so the raw estimate would be 0).
    Storey q-values are the BH adjustment scaled by pi_0; unlike the
    BH-adjusted-p convention, Storey q can fall below the underlying p
    when pi_0 is small (this is a feature of Storey 2002, not a bug).

    NaN inputs propagate as NaN in the output.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    n_total = p_arr.size
    finite_mask = np.isfinite(p_arr)
    n = int(finite_mask.sum())
    out = np.full(n_total, np.nan, dtype=np.float64)
    if n == 0:
        return out

    p_finite = p_arr[finite_mask]
    pi_0_raw = float((p_finite > lambda_).sum()) / (n * (1.0 - lambda_))
    pi_0 = float(np.clip(pi_0_raw, 1.0 / n, 1.0))

    q_finite = _bh_style_adjust(p_finite, scale=pi_0)
    out[finite_mask] = q_finite
    return out


def bh_fdr(p: NDArray) -> NDArray:
    """Benjamini-Hochberg FDR-adjusted p-values; NaN-safe."""
    p_arr = np.asarray(p, dtype=np.float64)
    n_total = p_arr.size
    finite_mask = np.isfinite(p_arr)
    n = int(finite_mask.sum())
    out = np.full(n_total, np.nan, dtype=np.float64)
    if n == 0:
        return out
    p_finite = p_arr[finite_mask]
    adj = _bh_style_adjust(p_finite, scale=1.0)
    out[finite_mask] = adj
    return out
