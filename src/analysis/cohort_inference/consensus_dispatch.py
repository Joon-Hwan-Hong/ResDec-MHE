"""Vectorized batch dispatch over the 6 calibrated p-value aggregators.

:func:`aggregate_consensus_batch` applies all 6 aggregators (CCT, RRA,
EBM, MinP, MCM, HMP) per cell of a shared (n_cells, n_methods) p-value
matrix, using a (n_methods, n_cells) z-statistic matrix to estimate the
cross-method covariance for EBM. Returns a single ``pd.DataFrame`` with
the 6 combined p-value columns aligned to the cell axis.

Downstream use: Task 23 audit script reads each Tier-A/Tier-B per-(CT,
gene) effect table via the manifest, builds the matched p_matrix +
z_matrix + method_names triple, and calls :func:`aggregate_consensus_batch`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.cohort_inference.consensus_aggregators import (
    cct_batch,
    ebm_per_cell,
    hmp_batch,
    mcm_batch,
    minp_batch,
    rra,
)
from src.analysis.cohort_inference.cov_estimator import estimate_method_covariance

__all__ = ["aggregate_consensus_batch"]


def aggregate_consensus_batch(
    p_matrix: NDArray,
    z_matrix: NDArray,
    method_names: list[str],
    *,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Apply all 6 calibrated p-value aggregators per cell.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.
    z_matrix
        ``(n_methods, n_cells)`` signed-z matrix used to estimate the
        cross-method covariance for EBM. Methods that emit only p-values
        must convert via :func:`signed_normal_quantile` upstream.
    method_names
        Length-``n_methods`` list of method labels (used only for
        contract validation; column labels of the returned DataFrame are
        the aggregator names, not method names).
    n_jobs
        Reserved for future parallelization; currently unused. The
        per-aggregator implementations are vectorized over cells, so
        joblib parallelism is not needed at this layer.

    Returns
    -------
    pd.DataFrame
        Length-``n_cells`` DataFrame with columns:
        ``cct_p``, ``rra_p``, ``ebm_p``, ``minp_p``, ``mcm_p``, ``hmp_p``.

    Raises
    ------
    ValueError
        If ``p_matrix`` is empty, or if shapes are inconsistent
        (``p_matrix`` must be ``(n_cells, n_methods)`` while ``z_matrix``
        must be ``(n_methods, n_cells)``; ``z_matrix.T.shape ==
        p_matrix.shape`` is required), or if ``len(method_names) !=
        n_methods``.
    """
    del n_jobs  # reserved; not used at this layer
    if p_matrix.size == 0:
        raise ValueError("empty p_matrix")
    if z_matrix.size == 0:
        raise ValueError("empty z_matrix")
    if p_matrix.ndim != 2 or z_matrix.ndim != 2:
        raise ValueError(
            f"p_matrix and z_matrix must be 2-D; got "
            f"p_matrix.shape={p_matrix.shape}, z_matrix.shape={z_matrix.shape}"
        )
    n_cells, n_methods = p_matrix.shape
    if z_matrix.shape != (n_methods, n_cells):
        raise ValueError(
            f"z_matrix shape mismatch: expected ({n_methods}, {n_cells}) to "
            f"match p_matrix.T; got {z_matrix.shape}"
        )
    if len(method_names) != n_methods:
        raise ValueError(
            f"len(method_names)={len(method_names)} != n_methods={n_methods}"
        )

    cov_matrix = estimate_method_covariance(z_matrix)
    cct_p = cct_batch(p_matrix)
    rra_p = rra(p_matrix)
    ebm_p = ebm_per_cell(z_matrix.T, cov_matrix)
    minp_p = minp_batch(p_matrix)
    mcm_p = mcm_batch(p_matrix)
    hmp_p = hmp_batch(p_matrix)
    return pd.DataFrame(
        {
            "cct_p": cct_p,
            "rra_p": rra_p,
            "ebm_p": ebm_p,
            "minp_p": minp_p,
            "mcm_p": mcm_p,
            "hmp_p": hmp_p,
        }
    )
