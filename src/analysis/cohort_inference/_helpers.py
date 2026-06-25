"""Shared small helpers for the cohort-inference methods.

These are pure functions reused across the per-(CT, gene) inference helpers
(formal mediation, quantile regression, interaction-term DE, causal forest,
Bayesian hierarchical, GCM) to keep the cross-method consensus contract
identical across methods.
"""
from __future__ import annotations

import numpy as np

__all__ = ["consensus_sign"]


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
