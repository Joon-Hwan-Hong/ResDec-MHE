"""Modern attention-attribution methods for transformer interpretability.

Three algorithms verified from primary PDF sources (2024-2026):

1. **AttnLRP** (Achtibat et al., ICML 2024 + Nature Machine Intelligence 2023).
   Layer-wise Relevance Propagation extended to non-linear attention.  Key rules:
     - Softmax (eq. 13):    R^{l-1}_i = x_i (R^l_i - s_i Σ_j R^l_j)   (s_i = softmax output)
     - Matmul (eq. 15):     for O_jp = Σ_i A_ji V_ip:
                            R^{l-1}_ji = Σ_p A_ji V_ip R^l_jp / (2 O_jp + ε)
     - LayerNorm/RMSNorm (eq. 19): identity rule R^{l-1}_i = R^l_i
     - Element-wise non-linearities (GELU, Swish): identity rule
     - Linear (γ-LRP for ViT): R^{l-1}_i = Σ_j W_ji x_i R^l_j / (z_j(x) + ε)
   Compute cost ≈ single backward pass (with O(1) memory checkpointing).
   Uniformly outperforms IG / SmoothGrad / GradCAM / AttnRoll / G×AttnRoll /
   AtMan / KernelSHAP / CP-LRP on faithfulness benchmarks.

2. **GMAR** (Jo & Jang, arXiv:2504.19414, April 2025) — Algorithm 1:
     - Backprop class-logit gradients; split G into per-head: G_hi = split(G, num_head)
     - Per-head importance: G_R = Σ|G_hi| (L1) or √(Σ G_hi²) (L2)  (L2 marginally better)
     - Normalize: w_h = G_R / Σ G_R
     - Weighted rollout (eq. 3):
         A_weighted = A_l ⊙ W      (W broadcast across heads)
         A_rollout  = A_rollout @ A_weighted + α · I_{N×N}     (α = residual ratio)

3. **GAF** (arXiv:2502.15765, Feb 2025) — Generalized Attention Flow.
   Three Information-Tensor variants:
     - AF  (Attention Flow):  Ā := E_h(A)
     - GF  (Grad Flow):       Ā := E_h(⌊∇A⌋_+)
     - AGF (Attention × Grad Flow):  Ā := E_h(⌊A ⊙ ∇A⌋_+)   ← the SOTA variant
   Where ⌊x⌋_+ = max(x, 0), ⊙ is Hadamard, ∇A := ∂y_t/∂A, E_h averages heads.
   Layered attribution graph 𝒢: super-source ss + super-target st with capacity u_∞;
   edge capacities u[I_(i,ℓ+1), I_(j,ℓ)] = Ā_(ℓ,i,j); cost c_(t,s) = -1.
   Solve max-flow via barrier method (eq. 12):
     min_{B^T f = 0} c^T f + ψ_μ(f),  ψ_μ(f) = -μ Σ_e [log(f_e - l_e) + log(u_e - f_e)]
   ε-approximation via μ ≤ ε / (2m).

This module provides numpy-based reference implementations of the three
algorithms.  GPU integration with the actual ResDec-MHE encoder is the next
step (separate orchestrator script in scripts/resdec_mhe/interpretability/).

Public API:

    attnlrp_softmax(R_l, s, x, eps=1e-6)
        Softmax LRP rule (eq. 13).  Returns R^{l-1}.

The GMAR per-head L2 weighting and the GAF AF/GF/AGF information-tensor
variants are applied inline by the orchestrator in their single-query,
single-layer degenerate form (scripts/resdec_mhe/interpretability/
run_attention_attribution.py), so only the softmax rule is exported here.
"""
from __future__ import annotations

import numpy as np


# ───────────────────────────────────────────────────────────────────────────────
# AttnLRP — Achtibat et al., ICML 2024
# ───────────────────────────────────────────────────────────────────────────────

def attnlrp_softmax(
    R_l: np.ndarray,
    s: np.ndarray,
    x: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Softmax LRP rule (Achtibat et al., eq. 13).

    R^{l-1}_i = x_i * (R^l_i - s_i * Σ_j R^l_j)

    Parameters
    ----------
    R_l
        Relevance at the softmax OUTPUT, shape ``(..., N)``.
    s
        Softmax output values, shape ``(..., N)``.
    x
        Softmax INPUT values, shape ``(..., N)``.
    eps
        Stabilizer; only used by the caller — not consumed inside this rule
        because the eq. 13 form is bias-free.

    Returns
    -------
    np.ndarray
        Relevance at the softmax INPUT, shape ``(..., N)``.

    Notes
    -----
    The eq. 13 form is **non-conservative by design**: relevance leaks into
    a virtual bias term per Achtibat et al. §3.3.3 ("hidden bias absorbing
    vanishing residuals"). Use ``Σ R^{l-1} ≈ Σ R^l`` as a heuristic check
    (typically holds when ``Σ R^l ≠ 0`` and ``s`` is non-degenerate), NOT
    as a strict invariant. ``test_attnlrp_softmax_non_conservation_documented``
    documents the expected non-conservation behavior.
    """
    R_l = np.asarray(R_l, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    sum_R = R_l.sum(axis=-1, keepdims=True)
    return x * (R_l - s * sum_R)
