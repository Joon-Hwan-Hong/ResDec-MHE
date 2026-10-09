"""Shared small helpers for the cohort-inference methods.

These are pure functions reused across the per-(CT, gene) inference helpers
(formal mediation, quantile regression, interaction-term DE, causal forest,
Bayesian hierarchical, GCM) to keep the cross-method consensus contract
identical across methods.
"""
from __future__ import annotations

import numpy as np

__all__ = ["consensus_sign", "covariate_blocks"]


def consensus_sign(effect: float) -> float:
    """Sign of ``effect`` coerced to +1 at exact 0 for the consensus contract.

    ``np.sign`` returns 0 for an exact-0 effect; the cross-method consensus
    aggregator multiplies by this sign and treats 0 as missing, so we coerce 0
    to +1. The +1 default is immaterial under H0: the consensus z is
    z = sign * Phi^-1(1 - p/2) (see p_to_z.signed_normal_quantile), and at an
    exact-0 effect p ~= 1 so 1 - p/2 ~= 0.5 and Phi^-1(0.5) = 0 => z ~= 0
    regardless of which sign is chosen.
    """
    sign = float(np.sign(effect))
    if sign == 0.0:
        sign = 1.0
    return sign


def covariate_blocks(
    cohort_df,
    cell_type_names: list[str],
    *,
    covariate_cols=(),
    ct_covariate_cols=None,
) -> list:
    """Per-cell-type covariate matrices for the added-main-effect adjustment.

    Returns one entry per cell type in ``cell_type_names`` order: ``None`` when no
    covariate applies to that cell type, otherwise a float64 ``(n_subj, k)``
    array whose columns are ``covariate_cols`` (donor-level, shared by every cell
    type) followed by ``ct_covariate_cols[ct]`` (cell-type-specific, e.g. the
    donor's nucleus count in that population). Columns are read from
    ``cohort_df`` as given; standardizing them is the caller's job, so the same
    frame can be resampled or reassigned without recomputing a scale.

    ``None`` for the empty set is load-bearing: the per-pair fits branch on it to
    build exactly the unadjusted design, so an empty adjustment reproduces the
    unadjusted output bit for bit rather than to a tolerance.
    """
    import numpy as np

    shared = [str(c) for c in covariate_cols]
    per_ct = {str(k): [str(c) for c in v] for k, v in (ct_covariate_cols or {}).items()}
    unknown_ct = sorted(set(per_ct) - set(cell_type_names))
    if unknown_ct:
        raise ValueError(f"ct_covariate_cols names unknown cell types: {unknown_ct}")
    missing = sorted(
        {c for c in shared + [c for v in per_ct.values() for c in v]}
        - set(cohort_df.columns)
    )
    if missing:
        raise ValueError(f"cohort_df missing covariate columns: {missing}")
    out: list = []
    for ct in cell_type_names:
        cols = shared + per_ct.get(ct, [])
        if not cols:
            out.append(None)
            continue
        if len(set(cols)) != len(cols):
            raise ValueError(f"duplicate covariate columns for {ct!r}: {cols}")
        out.append(cohort_df[cols].to_numpy(dtype=np.float64))
    return out
