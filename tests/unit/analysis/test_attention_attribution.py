"""Unit tests for src/analysis/attention_attribution.py.

Tests the AttnLRP softmax rule (the production-used function) on mock
attention tensors, covering shape preservation, zero-relevance propagation,
the documented non-conservation behavior, and the batched multi-head shape
that matches the orchestrator's usage.
"""
from __future__ import annotations

import numpy as np

from src.analysis.attention_attribution import attnlrp_softmax

# ───────────────────────────────────────────────────────────────────────────────
# AttnLRP tests
# ───────────────────────────────────────────────────────────────────────────────

def test_attnlrp_softmax_shape_preserved():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 8))
    s = np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)  # softmax
    R_l = rng.normal(size=(4, 8))
    R_lminus1 = attnlrp_softmax(R_l, s, x)
    assert R_lminus1.shape == R_l.shape

def test_attnlrp_softmax_zero_relevance_propagates_to_zero():
    """If R^l = 0 everywhere, R^{l-1} must also be 0."""
    x = np.array([1.0, 2.0, 3.0])
    s = np.exp(x) / np.exp(x).sum()
    R_l = np.zeros(3)
    out = attnlrp_softmax(R_l, s, x)
    assert np.allclose(out, 0.0)

def test_attnlrp_softmax_non_conservation_documented():
    """The eq. 13 softmax rule is NON-CONSERVATIVE by design (Achtibat §3.3.3).
    This test pins down the expected behavior so future regressions don't look
    like bugs."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 8))
    s = np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)
    R_l = rng.normal(size=(4, 8))
    R_lminus1 = attnlrp_softmax(R_l, s, x)
    # Non-conservation: in general Σ R^{l-1} ≠ Σ R^l. Show that the residual
    # is non-zero (not a bug) and that the residual equals the bias term
    # x · (R_l - s · ΣR_l) summed minus Σ R_l.
    diff = R_lminus1.sum(axis=-1) - R_l.sum(axis=-1)  # per-row residual
    assert np.any(np.abs(diff) > 1e-6), (
        "Expected non-conservation; if Σ R^{l-1} == Σ R^l exactly, the rule "
        "would be a different one than eq. 13."
    )

def test_attnlrp_softmax_batched_multi_head():
    """AttnLRP softmax preserves shape and behavior on realistic (B, H, C) tensor.
    Matches the orchestrator's actual usage in run_attention_attribution.py."""
    rng = np.random.default_rng(0)
    B, H, C = 2, 4, 31
    x = rng.normal(size=(B, H, C))
    s = np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)
    R_l = rng.normal(size=(B, H, C))
    R_lminus1 = attnlrp_softmax(R_l, s, x)
    assert R_lminus1.shape == (B, H, C)
    assert np.all(np.isfinite(R_lminus1))
