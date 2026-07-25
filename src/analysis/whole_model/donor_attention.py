"""In-context donor attention of the TabPFN base (whole-model Task B1, P3).

The deployed prediction is ``y_hat = y_base + f_hat_1``. Every other attribution layer
in this package attributes ``f_hat_1`` only; this module opens the BASE by recovering
what the in-context tabular foundation model actually retrieves, namely which ROSMAP
context donors a query donor attends to.

WHERE THE ATTENTION LIVES
    tabpfn 8.0.8, architecture ``V2_6`` (requested explicitly at
    ``scripts/resdec_mhe/tabpfn/_helpers.py:74``; the package default is V3). The
    sample-axis attention is
    ``tabpfn/architectures/tabpfn_v2_6.py:403 TabPFNBlock.per_column_attention_between_cells``
    (class ``AlongColumnAttention`` at ``:205``, ``forward`` at ``:219``). v2_5 is a
    SEPARATE implementation and must not be hooked in its place: nothing would error,
    the attribution would just describe the wrong architecture.

    PROJECTION LAYOUT, verified against the installed package. ``AlongColumnAttention``
    in ``tabpfn_v2_6.py`` carries SEPARATE ``q_projection`` / ``k_projection`` /
    ``v_projection`` ``nn.Linear`` layers (``:153-161``), and :func:`project_qk` reads
    exactly those. A fused ``qkv_projection`` is NOT a runtime attribute anywhere in
    tabpfn 8.0.8: the name exists only as a state-dict KEY that
    ``tabpfn_v2_5.py:993-1009`` splits into the three separate projections before load,
    so even a legacy fused checkpoint arrives at a module with separate projections.

WHAT THE RECOMPUTE MUST MIRROR (getting either wrong is silent, not loud)
    * the train/test causal mask -- keys and values are computed on the first
      ``single_eval_pos`` rows only, so a test row attends ONLY to context rows and can
      place no mass on another test row;
    * the test-row multi-query optimisation -- every test-row QUERY head attends to
      key/value head 0 (``tabpfn_v2_6.py:260-262``), while train rows use their own
      per-head key.

AGGREGATION, pinned by P3 and design section 5.5 (no substitutions)
    * heads: MEAN over heads;
    * layers: BOTH the last-layer attention AND the attention-rollout over layers (the
      ordered product of the per-layer head-averaged matrices, later layer on the left,
      each earlier layer residual-augmented as ``A + alpha*I``), not one or the other.
      ``alpha`` is swept (:data:`ROLLOUT_ALPHAS`) and affects the ROLLOUT view ONLY --
      the last-layer view is a single layer's attention, never a product, so it is
      alpha-INVARIANT;
    * estimators: MEAN of the per-donor attention over the 8 TabPFN estimators, plus a
      per-estimator CONSISTENCY diagnostic (:func:`estimator_consistency`) reporting
      whether the estimators agree on which donors matter. This averaging (and every
      positional donor-id alignment downstream) presumes the context-donor axis is
      SHARED across estimators, which holds only while ``SUBSAMPLE_SAMPLES`` is None.
      That is an external package fact, so the driver ASSERTS it per fold rather than
      assuming it (``run_donor_attention._assert_context_rows_are_stable``). Note the
      estimators do NOT share a column count: features are subsampled per estimator, so
      only the ROW axis is common.

    Two reductions the design does not pin are exposed as REQUIRED parameters rather
    than silently defaulted, because both change the reported number:
    ``column_reduction`` (the attention is computed per feature-group column, and the
    prediction is read out of the LAST column, the target column --
    ``tabpfn_v2_6.py:724``) and ``donor_mass_mode`` (the context axis also holds 64
    non-donor "thinking rows", ``:558-561``, whose mass is either renormalised away or
    kept). See :data:`COLUMN_REDUCTIONS` and :data:`DONOR_MASS_MODES`.

ESTIMANDS (design section 5.5)
    * PRIMARY, covariate-matched retrieval: ``C_q = sum_d a_q(d) * cogn(d)``
      (:func:`covariate_matched_retrieval`), read out as ``Spearman(C_q, y_q)``.
    * SUPPORTING: per-donor influence (:func:`donor_influence`) and retrieval
      peakedness (:func:`attention_peakedness`).
    * STRUCTURAL FLOOR, mandatory alongside every observed value: shuffle the QUERY
      input (:func:`shuffle_query_features`) and recompute the whole chain. Phase 2's
      per-CT transport concordance read +0.951 and collapsed to ~0 once its floor was
      subtracted, so a bare ``C_q`` is not interpretable.

These are NEW methods with no cached reference, so they are exempt from the G1 fidelity
gate: correctness rests on the invariants tested here (softmax normalisation, the causal
mask, the multi-query key head, the rollout order) plus the structural floor.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import combinations

import numpy as np
import torch

from src.analysis.whole_model.transport_concordance import concordance_detail

LAST_LAYER = "last_layer"
ROLLOUT = "rollout"
ATTENTION_VIEWS = (LAST_LAYER, ROLLOUT)

# How the per-feature-group column axis is reduced to one attention row per query
# (D32: BOTH are computed, "target" is PRIMARY; the tuple is ordered primary-first).
#   "target" -- PRIMARY. The LAST column only, i.e. the target (y) column the prediction
#               is actually read out of (``tabpfn_v2_6.py:724``
#               ``x_BRCD[:, num_train_and_thinking_rows:, -1]``). Primary because the
#               estimand is about the READOUT path.
#   "mean"   -- SENSITIVITY arm. Average over every feature-group column the model saw.
COLUMN_REDUCTIONS = ("target", "mean")
PRIMARY_COLUMN_REDUCTION = "target"

# How the 64 non-donor "thinking rows" that share the context axis are handled
# (D32: BOTH are computed, "renormalize" is PRIMARY; ordered primary-first).
#   "renormalize" -- PRIMARY. Drop them and rescale the donor block to sum to 1, so a_q
#                    is a distribution over DONORS and C_q is a genuine covariate-matched
#                    retrieval AVERAGE (design section 5.5).
#   "raw"         -- SENSITIVITY arm. Drop them and keep the donor block's raw (sub-unit)
#                    mass, so a query that spends most of its attention on thinking rows
#                    yields a correspondingly smaller C_q.
# Either way the discarded mass is returned as ``donor_mass`` and must be reported.
DONOR_MASS_MODES = ("renormalize", "raw")
PRIMARY_DONOR_MASS_MODE = "renormalize"

# Residual ratio of the ROLLOUT view.
#
# RELATION TO THE HOUSE FORMULA (stated precisely, because the two are NOT the same).
# ``src/analysis/attention_attribution.py:23`` documents a house recursion that adds
# ``alpha * I`` to the RUNNING ACCUMULATOR once per step,
# ``((A_0 + aI) A_1 + aI) A_2 + aI``. What is implemented here instead augments EACH
# PER-LAYER matrix before multiplying and leaves the last layer un-augmented,
# ``A_2 (A_1 + aI) (A_0 + aI)``. These differ for every L >= 1 (and the multiplication
# side differs too), so this is NOT the house formula "literally": it is the canonical
# Abnar-Zuidema product of ``(A + alpha*I)`` terms, which is what the justification
# below rests on. The house recursion is cited as the reason a residual-augmented
# rollout is the project's convention at all, not as the source of this expression.
# Note the house form has also never actually run: the encoder has ONE attention layer,
# so ``run_attention_attribution.py:213-218`` records the rollout "degenerates to
# identity", which is why no alpha value exists anywhere in the codebase.
#
# Parameterisation: ``A_hat_l = A_l + alpha * I``.
#   0.0 -- SENSITIVITY arm. No residual term at all: the plain ordered product.
#   0.5 -- SENSITIVITY arm. Intermediate, attention-dominant; row-normalises to
#          (2/3)A + (1/3)I. NOTE this is NOT the equal-weight point, despite the
#          coefficient reading 0.5 (see below).
#   1.0 -- PRIMARY. The equal-weight point: ``tabpfn_v2_6.py:483`` wires the hooked
#          attention with ``residual=True``, a plain UNWEIGHTED add ``x + Attn(x)``, so
#          the residual path and the attention output enter the sum with equal weight,
#          which is ``A + I``, i.e. alpha=1.0 in this additive form. It row-normalises to
#          0.5A + 0.5I, so it is also canonical Abnar-Zuidema. The 1/2 is a global
#          scalar, inert for every rank readout and cancelled exactly by the
#          "renormalize" donor-mass mode.
#          This is the STANDARD ROLLOUT SIMPLIFICATION, not an exact architectural
#          consequence: the unweighted add at :483 is immediately followed by post-norm
#          RMSNorm (:489-495), which rescales the sum, so "equal weight" describes the
#          pre-norm combination rather than a literal invariant of the deployed forward.
#
# Two traps this sweep was nearly built on, recorded so they are not re-litigated:
#   * The ADDITIVE alpha is not the NORMALISED coefficient. Reading alpha=0.5 as "equal
#     weight" conflates the two: equal weight is A + I, which is alpha=1.0 here. alpha=0.5
#     row-normalises to (2/3)A + (1/3)I, an attention-dominant mix, so it does not support
#     an equal-weight or canonical-Abnar-Zuidema justification.
#   * Because a per-layer global scale survives to ONE global constant on the rollout,
#     and "renormalize" divides that out exactly, ``rownorm(A + I)`` and ``0.5A + 0.5I``
#     are the SAME arm. A grid that spent two points on those two descriptions would
#     ship a partially no-op axis. Pinned by
#     ``test_rollout_alphas_are_not_a_no_op_and_stay_distinct_after_renormalisation``
#     (one token, so grepping the name from here finds the test).
# A multiplicative reading ((1-alpha)A + alpha*I) is NOT used: it makes alpha=1.0 the
# pure identity, which collapses the rollout onto the last layer.
ROLLOUT_ALPHAS = (0.0, 0.5, 1.0)
PRIMARY_ROLLOUT_ALPHA = 1.0

# The one arm the headline number is read off. The other arms ride as sensitivity arms,
# reported alongside rather than instead (the project's standing resolution for an
# unpinned axis: compute BOTH and name the primary).
PRIMARY_ARM = {
    "column_reduction": PRIMARY_COLUMN_REDUCTION,
    "donor_mass": PRIMARY_DONOR_MASS_MODE,
    "rollout_alpha": PRIMARY_ROLLOUT_ALPHA,
}

__all__ = [
    "ATTENTION_VIEWS",
    "COLUMN_REDUCTIONS",
    "DONOR_MASS_MODES",
    "LAST_LAYER",
    "PRIMARY_ARM",
    "PRIMARY_COLUMN_REDUCTION",
    "PRIMARY_DONOR_MASS_MODE",
    "PRIMARY_ROLLOUT_ALPHA",
    "ROLLOUT",
    "ROLLOUT_ALPHAS",
    "attention_peakedness",
    "attention_rollout",
    "average_over_estimators",
    "column_attention_from_module",
    "compose_rollout_step",
    "covariate_matched_retrieval",
    "donor_influence",
    "estimator_consistency",
    "extract_donor_attention",
    "mean_over_heads",
    "permute_context_labels",
    "project_qk",
    "query_row_dispersion",
    "recompute_column_attention",
    "reduce_columns",
    "residual_augment",
    "retrieval_readout",
    "shuffle_query_features",
    "slice_donor_block",
]


# --------------------------------------------------------------------------- #
# q/k recovery
# --------------------------------------------------------------------------- #
def project_qk(
    module, x_BcRE: torch.Tensor, n_context: int, *, q_rows: slice | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ``x`` to ``(q_BcQHD, k_BcNHD)`` through an ``AlongColumnAttention``.

    Keys are projected on the first ``n_context`` rows ONLY, exactly as
    ``AlongColumnAttention.forward`` does (``tabpfn_v2_6.py:246``), which is what makes
    the train/test mask implicit.

    ``q_rows`` restricts which rows the QUERY projection is run on (default: all rows).
    Passing the test-row slice avoids projecting the far larger context-row block when
    only the query rows are wanted.
    """
    if not (hasattr(module, "q_projection") and hasattr(module, "k_projection")):
        raise ValueError(
            f"{type(module).__name__} exposes no q_projection/k_projection; it is not an "
            "AlongColumnAttention-shaped module"
        )
    num_heads, head_dim = _head_shape(module)
    x_q = x_BcRE if q_rows is None else x_BcRE[:, q_rows]
    q = module.q_projection(x_q)
    k = module.k_projection(x_BcRE[:, :n_context])
    return (
        q.view(*q.shape[:-1], num_heads, head_dim),
        k.view(*k.shape[:-1], num_heads, head_dim),
    )


def _head_shape(module) -> tuple[int, int]:
    num_heads = getattr(module, "num_heads", None)
    head_dim = getattr(module, "head_dim", None)
    if num_heads is None or head_dim is None:
        raise ValueError(
            f"{type(module).__name__} exposes no num_heads/head_dim; it is not an "
            "AlongColumnAttention-shaped module"
        )
    return int(num_heads), int(head_dim)


# --------------------------------------------------------------------------- #
# attention recompute
# --------------------------------------------------------------------------- #
_ROW_SELECTORS = ("all", "train", "test")


def recompute_column_attention(
    q_BcRHD: torch.Tensor, k_BcNHD: torch.Tensor, *, rows: str = "all"
) -> torch.Tensor:
    """Recompute ``softmax(QK^T / sqrt(head_dim))`` for the sample-axis attention.

    Parameters
    ----------
    q_BcRHD
        Query projections ``[Bc, n_rows, num_heads, head_dim]``. ``Bc`` is the folded
        (batch x feature-group column) axis TabPFN attends over.
    k_BcNHD
        Key projections for the CONTEXT rows only, ``[Bc, n_context, num_heads,
        head_dim]``. ``n_context`` (== ``single_eval_pos``) is read from this tensor.
    rows
        Which rows ``q_BcRHD`` holds: ``"all"`` (context rows first, then test rows,
        split at ``n_context``), ``"train"`` (context rows only) or ``"test"`` (test
        rows only).

    Returns
    -------
    torch.Tensor
        ``[Bc, n_rows, num_heads, n_context]`` in float32, each row summing to 1. There
        is no column for a test row at all, so a test row can place no mass on another
        test row: that is the implicit causal mask, preserved by construction.

    Notes
    -----
    Test rows use the multi-query path (all query heads attend to key head 0,
    ``tabpfn_v2_6.py:260-262``); train rows use their own per-head key. Inputs are
    upcast to float32 so a half-precision forward does not degrade the softmax.
    """
    if rows not in _ROW_SELECTORS:
        raise ValueError(f"unknown rows selector {rows!r}; expected one of {_ROW_SELECTORS}")
    q = q_BcRHD.float()
    k = k_BcNHD.float()
    n_context = k.shape[1]
    scale = 1.0 / math.sqrt(q.shape[-1])

    if rows == "all":
        if q.shape[1] < n_context:
            raise ValueError(
                f"rows='all' needs at least n_context={n_context} query rows; got "
                f"{q.shape[1]}"
            )
        blocks = []
        if n_context > 0:
            blocks.append(_train_row_attention(q[:, :n_context], k, scale))
        if q.shape[1] > n_context:
            blocks.append(_test_row_attention(q[:, n_context:], k, scale))
        return torch.cat(blocks, dim=1)
    if rows == "train":
        return _train_row_attention(q, k, scale)
    return _test_row_attention(q, k, scale)


def _train_row_attention(q, k, scale: float) -> torch.Tensor:
    """Context rows attend to the context with their OWN per-head key."""
    return torch.softmax(torch.einsum("bqhd,bkhd->bqhk", q, k) * scale, dim=-1)


def _test_row_attention(q, k, scale: float) -> torch.Tensor:
    """Test rows: every query head attends to key head 0 (multi-query attention)."""
    return torch.softmax(torch.einsum("bqhd,bkd->bqhk", q, k[:, :, 0]) * scale, dim=-1)


def column_attention_from_module(
    module, x_BcRE: torch.Tensor, n_context: int, *, rows: str = "all"
) -> torch.Tensor:
    """:func:`project_qk` then :func:`recompute_column_attention` for one module.

    Only the rows ``rows`` selects are projected on the query side, so a "test"-only
    call does not pay for the (much larger) context-row query projection.
    """
    if rows not in _ROW_SELECTORS:
        raise ValueError(f"unknown rows selector {rows!r}; expected one of {_ROW_SELECTORS}")
    if rows == "train":
        q_rows = slice(0, n_context)
    elif rows == "test":
        q_rows = slice(n_context, x_BcRE.shape[1])
    else:
        q_rows = None
    q, k = project_qk(module, x_BcRE, n_context, q_rows=q_rows)
    return recompute_column_attention(q, k, rows=rows)


# --------------------------------------------------------------------------- #
# aggregation primitives
# --------------------------------------------------------------------------- #
def mean_over_heads(attn: torch.Tensor) -> torch.Tensor:
    """MEAN over the head axis (P3). Input ``[..., n_heads, n_context]``."""
    return attn.mean(dim=-2)


def reduce_columns(attn_CQN: torch.Tensor, column_reduction: str) -> torch.Tensor:
    """Reduce the feature-group column axis of ``[n_columns, n_queries, n_context]``.

    See :data:`COLUMN_REDUCTIONS`. ``"target"`` takes the LAST column, which is the
    target (y) column the prediction is read out of; this is only the target column when
    the model batch size is 1, which every non-batched TabPFN inference engine satisfies
    (``inference.py:1355`` unsqueezes a singleton batch axis).

    This is the REFERENCE definition of the column reduction, stated on a whole stack.
    :class:`_LayerAccumulator` implements the same reduction in streaming form (it never
    holds the stack), and their equivalence is pinned by
    ``test_extractor_last_layer_matches_a_direct_recompute``. Keep both: the reference
    form is what a reader should check the streaming form against.
    """
    if column_reduction not in COLUMN_REDUCTIONS:
        raise ValueError(
            f"unknown column_reduction {column_reduction!r}; expected one of "
            f"{COLUMN_REDUCTIONS}"
        )
    if column_reduction == "mean":
        return attn_CQN.mean(dim=0)
    return attn_CQN[-1]


def compose_rollout_step(acc, mat):
    """One attention-rollout composition step: the LATER layer multiplies on the LEFT.

    ``acc`` is the product of every earlier layer (``None`` for the first layer).
    Keeping this as its own function lets the streaming extractor retain a single
    ``[n_context, n_context]`` accumulator instead of all L per-layer matrices while
    still producing exactly :func:`attention_rollout`'s value.
    """
    return mat if acc is None else mat @ acc


def residual_augment(mat: torch.Tensor, alpha: float) -> torch.Tensor:
    """``A_hat = A + alpha * I``, the house residual-augmented rollout term.

    The additive, un-row-normalised augmentation of ONE layer's matrix. This is the
    Abnar-Zuidema per-layer term; it is NOT the house recursion at
    ``src/analysis/attention_attribution.py:23``, which adds ``alpha * I`` to the running
    accumulator once per step instead (see the :data:`ROLLOUT_ALPHAS` note). Only defined
    for a SQUARE matrix: the identity term represents a row
    attending to ITSELF through the residual path, so it exists only where the row axis
    and the column axis are the same set. ``alpha == 0`` returns the input untouched.
    """
    if mat.shape[-2] != mat.shape[-1]:
        raise ValueError(
            f"residual_augment needs a square matrix to add alpha*I to; got "
            f"{tuple(mat.shape)}. A query-to-context block has no self-column, so it "
            "carries no residual term."
        )
    if alpha == 0.0:
        return mat
    # In-place diagonal add on a copy rather than ``mat + alpha * eye``: the deployed
    # context axis is ~500 rows and this runs once per (layer, reduction, alpha), so
    # materialising a full identity would allocate ~0.9 MB thousands of times per run.
    out = mat.clone()
    out.diagonal(dim1=-2, dim2=-1).add_(alpha)
    return out


def attention_rollout(mats: Sequence, *, alpha: float = 0.0):
    """Residual-augmented ordered matrix product of the per-layer attention matrices.

    ``mats`` is in FORWARD layer order (``mats[0]`` = earliest layer) and the result is
    ``mats[-1] @ A_hat(mats[-2]) @ ... @ A_hat(mats[0])`` with
    ``A_hat = A + alpha * I`` (:func:`residual_augment`), i.e. the Abnar-Zuidema product
    of augmented per-layer terms rather than the house accumulator recursion at
    ``attention_attribution.py:23``: a query row's attention at the
    last layer is propagated back through the context-to-context attention of the earlier
    layers, each of which also passes signal straight through its residual connection.

    The LAST matrix is deliberately NOT augmented. PIN-DETERMINED, not a free choice: the
    last layer contributes the query-to-context block, which is rectangular
    ``[n_queries, n_context]`` and has no self-column for an identity term to occupy (a
    query row is not a context row). Every earlier layer contributes its square
    context-to-context block, which is the only composition whose shapes chain for a
    query-to-context readout. Do not reopen this as a choice.

    ``alpha=0`` recovers the plain ordered product (the no-residual point of the sweep).
    """
    if len(mats) == 0:
        raise ValueError("attention_rollout needs at least one layer matrix; got an empty list")
    acc = None
    for i, mat in enumerate(mats):
        is_last = i == len(mats) - 1
        acc = compose_rollout_step(acc, mat if is_last else residual_augment(mat, alpha))
    return acc


def slice_donor_block(
    attn_QN, *, n_thinking_rows: int, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Split the context axis into thinking rows and DONOR rows.

    TabPFN prepends ``num_thinking_rows`` learned rows to every dataset
    (``tabpfn_v2_6.py:70-119``); they share the context axis with the real donors but
    are not donors. This drops them and returns ``(a_q over donors, donor_mass)`` per
    :data:`DONOR_MASS_MODES`. ``donor_mass`` is the pre-renormalisation share of the
    query's attention that landed on donors, and must be reported under BOTH modes: a
    low donor mass means the model is mostly attending to its own scratch rows.
    """
    if mode not in DONOR_MASS_MODES:
        raise ValueError(
            f"unknown donor_mass_mode {mode!r}; expected one of {DONOR_MASS_MODES}"
        )
    attn = np.asarray(attn_QN, dtype=np.float64)
    if attn.ndim != 2:
        raise ValueError(f"attention must be 2-D [n_queries, n_context]; got {attn.shape}")
    if not 0 <= n_thinking_rows < attn.shape[1]:
        raise ValueError(
            f"n_thinking_rows={n_thinking_rows} leaves no donor columns in a context "
            f"axis of width {attn.shape[1]}"
        )
    donors = attn[:, n_thinking_rows:]
    mass = donors.sum(axis=1)
    if mode == "raw":
        return donors, mass
    return (
        np.divide(donors, mass[:, None], out=np.zeros_like(donors), where=mass[:, None] > 0),
        mass,
    )


def average_over_estimators(per_estimator: Sequence) -> np.ndarray:
    """MEAN over the 8 TabPFN estimators of the per-donor attention (P3).

    Plain ``np.mean``, not ``nanmean``: a degenerate estimator must surface, matching
    ``fold_ensemble.average_over_folds``.
    """
    stack = np.stack([np.asarray(a, dtype=np.float64) for a in per_estimator], axis=0)
    return stack.mean(axis=0)


def estimator_consistency(per_estimator: Sequence) -> dict:
    """Per-estimator-PAIR agreement on which donors matter.

    Each element is one estimator's ``[n_queries, n_donors]`` attention. The comparison
    unit is that estimator's :func:`donor_influence` vector (the attention each donor
    RECEIVES), so the diagnostic answers the design's question directly. Returns one
    Spearman per unordered estimator pair (8 estimators -> 28 pairs), plus its mean and
    minimum.
    """
    if len(per_estimator) < 2:
        raise ValueError(
            f"estimator_consistency needs at least 2 estimators to form a pair; got "
            f"{len(per_estimator)}"
        )
    influence = [donor_influence(a) for a in per_estimator]
    pairs = list(combinations(range(len(per_estimator)), 2))
    rhos = [concordance_detail(influence[i], influence[j])["spearman"] for i, j in pairs]
    finite = [r for r in rhos if np.isfinite(r)]
    return {
        "n_estimators": len(per_estimator),
        "pairs": pairs,
        "spearman": rhos,
        "mean": float(np.mean(finite)) if finite else float("nan"),
        "min": float(np.min(finite)) if finite else float("nan"),
    }


# --------------------------------------------------------------------------- #
# estimands
# --------------------------------------------------------------------------- #
def covariate_matched_retrieval(attn_QD, covariate_D) -> np.ndarray:
    """PRIMARY estimand ``C_q = sum_d a_q(d) * covariate(d)`` (design section 5.5).

    ``covariate_D`` is the CONTEXT donors' covariate (``cogn_global`` for the primary
    readout), aligned position-for-position with the donor axis of ``attn_QD``.
    """
    attn = np.asarray(attn_QD, dtype=np.float64)
    cov = np.asarray(covariate_D, dtype=np.float64).ravel()
    if attn.ndim != 2:
        raise ValueError(f"attention must be 2-D [n_queries, n_donors]; got {attn.shape}")
    if attn.shape[1] != cov.shape[0]:
        raise ValueError(
            f"attention has {attn.shape[1]} context donors but the covariate has "
            f"{cov.shape[0]}; align them by donor id before calling"
        )
    return attn @ cov


def retrieval_readout(attn_QD, covariate_D, y_q) -> dict:
    """``C_q`` plus its ``Spearman(C_q, y_q)`` readout, NaN-safe.

    Uses ``transport_concordance.concordance_detail``, so the reduced support of a
    query set with missing outcomes is always visible as ``n_used``.
    """
    c_q = covariate_matched_retrieval(attn_QD, covariate_D)
    detail = concordance_detail(c_q, np.asarray(y_q, dtype=np.float64).ravel())
    return {"c_q": c_q, **detail}


def attention_peakedness(attn_QD) -> dict:
    """Per-query retrieval peakedness: Shannon entropy and effective #donors.

    The entropy is taken over the donor axis renormalised to a distribution regardless
    of ``donor_mass_mode`` (entropy is only defined on one); the discarded scale is the
    ``donor_mass`` :func:`slice_donor_block` returns. ``effective_n_donors = exp(H)``,
    which is ``n_donors`` for a uniform query and 1 for a query that retrieves a single
    donor. This is the domain-shift signature the design reads ROSMAP-query against
    SEA-AD-query.
    """
    attn = np.asarray(attn_QD, dtype=np.float64)
    if attn.ndim != 2:
        raise ValueError(f"attention must be 2-D [n_queries, n_donors]; got {attn.shape}")
    total = attn.sum(axis=1, keepdims=True)
    p = np.divide(attn, total, out=np.zeros_like(attn), where=total > 0)
    logp = np.log(p, out=np.zeros_like(p), where=p > 0)
    entropy = -(p * logp).sum(axis=1)
    return {"entropy": entropy, "effective_n_donors": np.exp(entropy)}


def query_row_dispersion(attn_QD) -> float:
    """How much the query rows still DIFFER from one another, scale-free and bounded.

    A deep rollout contracts toward a rank-1 matrix whose every query row is the same
    stationary distribution. At that point C_q carries no across-query signal, yet the
    rows are not EXACTLY equal, so a Spearman is still computed and reported as an
    ordinary number. This is the detector for that state.

    The statistic is the mean L1 distance of each query's RENORMALISED donor row from the
    across-query mean row::

        P[q] = a_q / sum_d a_q(d);   dispersion = mean_q sum_d |P[q, d] - mean_q P[:, d]|

    Three properties make it the right object, each of which a more obvious choice lacks:

      * **Invariant to the alpha global scale.** Every augmented layer ``A + alpha*I`` has
        row sums ``1 + alpha``, so an L-layer rollout carries a factor ``(1+alpha)^L`` --
        2^23 at alpha=1.0 with 24 layers. Renormalising the rows divides it out, so the
        value is comparable ACROSS alpha arms. An absolute deviation on the un-normalised
        mass is not, and inherits that factor instead.
      * **Invariant to the fold's stationary vector.** It measures deviation from the
        mean row, so it is 0 when the rows agree regardless of WHAT they agree on. Folds
        have different contexts and so different stationary vectors, which is why this
        must be computed PER FOLD: pooling folds first makes disagreement between folds
        masquerade as across-query signal.
      * **Bounded in [0, 2]** (an L1 distance between probability vectors), so "small"
        means the same thing at every context size.

    0 means fully collapsed. Healthy attention is O(0.1-1).
    """
    attn = np.asarray(attn_QD, dtype=np.float64)
    if attn.ndim != 2:
        raise ValueError(f"attention must be 2-D [n_queries, n_donors]; got {attn.shape}")
    if attn.shape[0] < 2:
        return float("nan")
    total = attn.sum(axis=1, keepdims=True)
    p = np.divide(attn, total, out=np.zeros_like(attn), where=total > 0)
    return float(np.mean(np.abs(p - p.mean(axis=0, keepdims=True)).sum(axis=1)))


def donor_influence(attn_QD) -> np.ndarray:
    """SUPPORTING readout: attention RECEIVED per context donor, meaned over queries."""
    attn = np.asarray(attn_QD, dtype=np.float64)
    if attn.ndim != 2:
        raise ValueError(f"attention must be 2-D [n_queries, n_donors]; got {attn.shape}")
    return attn.mean(axis=0)


def shuffle_query_features(x_query, rng: np.random.Generator) -> np.ndarray:
    """STRUCTURAL FLOOR: permute the FEATURE axis independently within each query row.

    The 2-D analog of ``structural_floor.shuffle_gene_axis_within_donor_ct`` (P-floor seeding at :23): each
    query's value MULTISET is preserved exactly and each row stays with its own donor
    (a donor-axis permutation is ruled out by P-floor), so only feature IDENTITY is
    destroyed. Re-running the whole chain on the shuffled query gives the floor that
    every observed ``C_q`` must be reported against.
    """
    arr = np.asarray(x_query, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"query must be 2-D [n_queries, n_features]; got {arr.shape}")
    order = np.argsort(rng.random(arr.shape), axis=1)
    return np.take_along_axis(arr, order, axis=1)


def permute_context_labels(y_context, rng: np.random.Generator) -> np.ndarray:
    """RANDOM-MODEL CONTROL: permute the context OUTCOME LABELS across context donors.

    The design (section 6) pins two forms of the random-model control, an untrained
    encoder for the residual/composite and a shuffled ROSMAP context for the base
    (mirroring the EXP-074 negative control). Donor attention is a BASE method, so the
    shuffled-context clause is the one that applies: the context keeps its donors, its
    feature matrix and its label MULTISET, and only the correspondence between them is
    destroyed, so no donor's features carry that donor's own outcome. The outcome is
    embedded as an extra column of every row before the transformer blocks run
    (``tabpfn_v2_6.py:689``, pinned behaviourally by a package-contract test), so the
    permutation reaches the sample-axis attention itself rather than only the read-out.

    Distinct from :func:`shuffle_query_features`, which reorders values INSIDE each
    query row and leaves the context untouched: that is the STRUCTURAL floor, this is
    the negative control, and the two answer different questions.

    Returns a COPY: the caller's true labels stay available as the covariates the
    retrieval estimand ``C_q`` is computed against.
    """
    arr = np.asarray(y_context)
    if arr.ndim != 1:
        raise ValueError(f"context labels must be 1-D [n_context]; got {arr.shape}")
    return rng.permutation(arr)


# --------------------------------------------------------------------------- #
# extraction from a live TabPFN forward
# --------------------------------------------------------------------------- #
class _LayerAccumulator:
    """Streaming column reduction for ONE attention layer.

    A layer's module may be called several times per forward (TabPFN chunks the folded
    batch when ``save_peak_memory_factor`` is set, ``chunked_evaluate.py:59``), and this
    class additionally chunks each call over columns to bound the peak attention tensor.
    Both are handled by accumulating a running column SUM plus the most recent column,
    so neither chunking scheme changes the result.

    The running sum and the last column are BOTH retained, which is what lets a single
    forward serve every entry in :data:`COLUMN_REDUCTIONS`: the two reductions are two
    reads of the same streamed state, so sweeping them costs no extra model compute.
    """

    def __init__(self):
        self.total: torch.Tensor | None = None
        self.last: torch.Tensor | None = None
        self.n_columns = 0

    def add(self, attn_CQN: torch.Tensor) -> None:
        chunk_sum = attn_CQN.sum(dim=0)
        self.total = chunk_sum if self.total is None else self.total + chunk_sum
        self.last = attn_CQN[-1]
        self.n_columns += int(attn_CQN.shape[0])

    def reduce(self, column_reduction: str) -> torch.Tensor:
        """The layer's ``[n_queries, n_context]`` matrix under one column reduction."""
        if self.total is None or self.last is None:
            raise ValueError("layer accumulator received no attention chunk")
        if column_reduction not in COLUMN_REDUCTIONS:
            raise ValueError(
                f"unknown column_reduction {column_reduction!r}; expected one of "
                f"{COLUMN_REDUCTIONS}"
            )
        if column_reduction == "mean":
            return self.total / float(self.n_columns)
        return self.last


class _AttentionRecorder:
    """Turns the hooked per-layer calls of ONE ``predict`` into per-estimator records.

    A TabPFN ``predict`` runs the ensemble as ``n_estimators`` SEQUENTIAL forward passes
    over the same architecture instance (single device: ``parallel_execute.py:84-86``),
    so the hooks see the layer indices cycle ``0, 1, ..., L-1`` once per estimator. A
    layer index that does not ADVANCE therefore marks the estimator boundary, which is
    what lets this driver use the public ``predict`` rather than reimplementing its
    preprocessing preamble around the private inference engine.

    Within one estimator the state is streamed: ONE ``[n_context, n_context]`` float64
    rollout accumulator PER (column reduction, alpha) combination -- up to
    ``len(COLUMN_REDUCTIONS) * len(ROLLOUT_ALPHAS)`` = 6 of them for the full sweep, about
    10 MB at the deployed context size -- plus one ``[n_queries, n_context]`` last-layer
    block per column reduction. What is never held is the L per-layer matrices or the
    full ``n_columns x n_rows x n_heads x n_context`` attention, so cost does not grow
    with depth.
    """

    def __init__(
        self, *, n_layers: int, n_thinking_rows: int, column_reductions: Sequence[str],
        rollout_alphas: Sequence[float], column_chunk: int,
    ):
        self.n_layers = n_layers
        self.last_index = n_layers - 1
        self.n_thinking_rows = n_thinking_rows
        self.column_reductions = tuple(column_reductions)
        self.rollout_alphas = tuple(rollout_alphas)
        self.column_chunk = column_chunk
        self.records: list[dict] = []
        self._pending: tuple[int, _LayerAccumulator] | None = None
        self._last_seen: int | None = None
        # One rollout accumulator per (column reduction, alpha) and one last-layer block
        # per column reduction. The rollout is a product of per-layer reduced,
        # residual-augmented matrices, so neither the reduction nor alpha can be derived
        # from another combination. The LAST-LAYER block carries no alpha axis: it is a
        # single layer's attention, never a product, so it is alpha-INVARIANT.
        self._rollout: dict[tuple[str, float], torch.Tensor] = {}
        self._last_layer: dict[str, torch.Tensor] = {}
        self._n_columns: int | None = None
        self._n_context: int | None = None

    # -- hook side ---------------------------------------------------------- #
    def observe(self, layer_idx: int, module, x_BcRE: torch.Tensor, n_context: int) -> None:
        if self._last_seen is not None and layer_idx != self._last_seen:
            self._close_layer()
            if layer_idx < self._last_seen:
                self._close_estimator()
        self._last_seen = layer_idx

        if self._n_context is None:
            self._n_context = n_context
        elif self._n_context != n_context:
            raise ValueError(
                f"layer {layer_idx} reports single_eval_pos={n_context} but an earlier "
                f"layer reported {self._n_context}; the context/query split must be "
                "constant within a forward"
            )
        if self._pending is None:
            self._pending = (layer_idx, _LayerAccumulator())
        acc = self._pending[1]

        rows = "test" if layer_idx == self.last_index else "train"
        with torch.no_grad():
            for start in range(0, x_BcRE.shape[0], self.column_chunk):
                attn = column_attention_from_module(
                    module, x_BcRE[start : start + self.column_chunk], n_context, rows=rows
                )
                acc.add(mean_over_heads(attn))
                del attn

    # -- boundaries --------------------------------------------------------- #
    def _close_layer(self) -> None:
        if self._pending is None:
            return
        layer_idx, acc = self._pending
        # WITHIN one estimator forward every layer must see the same column axis. This is
        # deliberately NOT checked across estimators, because a differing n_columns
        # BETWEEN estimators is the NORMAL deployed regime, not a fault:
        #   * TabPFN subsamples features per estimator once the panel exceeds that
        #     estimator's ``max_features_per_estimator`` budget. The authoritative budget
        #     for V2_6 is the config STORED IN THE CHECKPOINT, not the code-tree defaults
        #     or the v2/v2_5 presets -- ``inference_config.py:272-274`` states the config
        #     is carried in the checkpoint for every version after v2 and that
        #     ``get_default`` is not called for them. In the deployed v2.6 regressor
        #     checkpoint the two preprocessor configs carry DIFFERENT budgets (680 and
        #     500), and this project feeds 2000 top-k features, so subsampling is always
        #     on and the per-estimator column budget is not even uniform.
        #   * ``_remove_constant_features`` then drops a further, subset-dependent count.
        # The subsampling METHOD is deliberately not named here: it is configurable, the
        # deployed checkpoint omits the key (so the dataclass default applies), and every
        # available method subsamples per estimator, so the conclusion does not turn on
        # which one is active. Each estimator records its own count.
        if self._n_columns is None:
            self._n_columns = acc.n_columns
        elif self._n_columns != acc.n_columns:
            raise ValueError(
                f"layer {layer_idx} saw {acc.n_columns} feature-group columns but an "
                f"earlier layer of the SAME estimator forward saw {self._n_columns}; "
                "the forward is inconsistent"
            )
        is_last = layer_idx == self.last_index
        for reduction in self.column_reductions:
            mat = acc.reduce(reduction)
            if is_last:
                self._last_layer[reduction] = mat
            # The rollout is a product of up to 24 row-stochastic matrices with no
            # renormalisation between layers, so it contracts toward its stationary row
            # at a rate set by the second-eigenvalue modulus. In float32 the surviving
            # across-query spread can fall BELOW the accumulated round-off, at which
            # point the reported Spearman is ranking noise rather than signal -- and
            # silently so, because the rows are not exactly equal. float64 buys ~7 extra
            # decades of headroom for a few tenths of a TFLOP, negligible against the
            # model forward. The per-view degeneracy diagnostic in the driver is the
            # other half of this guard: it makes a collapse VISIBLE.
            mat64 = mat.double()
            for alpha in self.rollout_alphas:
                # PIN-DETERMINED, not a free choice: layers 0..L-2 contribute their
                # square context-to-context block and the last layer its rectangular
                # query-to-context block, which is the ONLY composition whose shapes
                # chain for a query-to-context readout. The last block therefore also
                # takes no alpha*I term (a query row is not a context row, so it has no
                # self-column). Do not reopen this. See attention_rollout.
                term = mat64 if is_last else residual_augment(mat64, alpha)
                self._rollout[(reduction, alpha)] = compose_rollout_step(
                    self._rollout.get((reduction, alpha)), term
                )
        self._pending = None

    def _close_estimator(self) -> None:
        missing = [r for r in self.column_reductions if r not in self._last_layer]
        if missing or self._n_context is None or self._n_columns is None:
            raise ValueError(
                f"an estimator forward ended without reaching the final attention layer "
                f"(layer {self.last_index}); the hooked attention is incomplete"
            )
        reductions = {
            reduction: {
                LAST_LAYER: self._last_layer[reduction].detach().cpu().numpy(),
                # Keyed by alpha; the last-layer view has no such axis by construction.
                ROLLOUT: {
                    alpha: self._rollout[(reduction, alpha)].detach().cpu().numpy()
                    for alpha in self.rollout_alphas
                },
            }
            for reduction in self.column_reductions
        }
        n_queries = int(self._last_layer[self.column_reductions[0]].shape[0])
        self.records.append(
            {
                "reductions": reductions,
                "n_thinking_rows": self.n_thinking_rows,
                "n_context_rows": self._n_context,
                "n_queries": n_queries,
                "n_columns": self._n_columns,
                "n_layers": self.n_layers,
            }
        )
        self._rollout = {}
        self._last_layer = {}
        self._last_seen = None
        self._n_context = None
        self._n_columns = None

    def finish(self) -> list[dict]:
        if self._pending is not None or self._last_layer:
            self._close_layer()
            self._close_estimator()
        return self.records


def _register_batch_size_guard(model, expect: int, observed: dict):
    """Pre-hook on the MODEL asserting the forward really carries ``expect`` batch items.

    The hooked attention runs on a FOLDED ``(batch x column)`` axis, so batch size is
    invisible downstream: with ``B > 1`` the "target" column reduction would silently
    take the last column of the LAST BATCH ITEM and "mean" would average across batch
    items, with nothing raising. ``_check_roster`` only guards the row axis. Every
    non-batched TabPFN engine feeds ``B == 1`` (``inference.py:1355`` unsqueezes a
    singleton batch axis), so this asserts the precondition rather than assuming it.

    The model's own forward takes ``x`` of shape ``(n_rows, batch, n_columns)``
    (``tabpfn_v2_6.py:671-672``), so the batch size is ``x.shape[1]``.
    """

    def _hook(module, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        if isinstance(x, dict):
            x = x.get("main")
        if not torch.is_tensor(x) or x.ndim < 2:
            # Declining to check here would be the same FAIL-OPEN shape this guard was
            # added to remove: the caller asked for the assertion, so an input this hook
            # cannot read is a broken precondition, not a pass.
            raise ValueError(
                "the batch-size guard was requested but the model was called with a "
                f"first argument it cannot inspect ({type(x).__name__}); expected a "
                "tensor of shape (n_rows, batch, n_columns)."
            )
        batch_size = int(x.shape[1])
        observed["batch_size"] = batch_size
        if batch_size != expect:
            raise ValueError(
                f"the model forward carries batch size {batch_size}, expected {expect}. "
                "The attention is hooked on a folded (batch x column) axis, so a batch "
                "size above 1 would make the 'target' column reduction pick the last "
                "column of the last batch item and 'mean' average across batch items, "
                "silently."
            )

    return model.register_forward_pre_hook(_hook, with_kwargs=True)


def _resolve_single_eval_pos(args, kwargs) -> int:
    sep = kwargs.get("single_eval_pos", args[1] if len(args) > 1 else None)
    if sep is None:
        raise ValueError(
            "the column attention was called with single_eval_pos=None (the whole input "
            "treated as context), so there are no query rows to attribute"
        )
    return int(sep)


def extract_donor_attention(
    model,
    run_forward: Callable[[], object],
    *,
    column_reductions: Sequence[str],
    rollout_alphas: Sequence[float] = (0.0,),
    column_chunk: int = 32,
    expect_batch_size: int | None = None,
) -> list[dict]:
    """Run ``run_forward`` under hooks and return one attention record per estimator.

    Parameters
    ----------
    model
        A TabPFN ``V2_6`` architecture instance, exposing ``model.blocks[i]
        .per_column_attention_between_cells`` and
        ``model.add_thinking_rows.num_thinking_rows``.
    run_forward
        Zero-argument callable that runs the ensemble forward over this model, i.e. the
        regressor's own ``predict``. Its return value is not consumed here; only the
        hooked activations are. Driving the PUBLIC predict (rather than the inference
        engine directly) means this layer never has to reimplement predict's dtype/NA
        preamble or its inference-mode handling, which would silently drift.
    column_reductions
        Which entries of :data:`COLUMN_REDUCTIONS` to emit. REQUIRED (never defaulted:
        the choice changes the reported number). Requesting several costs NO extra model
        compute -- the reductions are two reads of the same streamed accumulator -- so a
        full sweep is one forward, not one forward per arm.
    column_chunk
        Feature-group columns processed per attention recompute. Bounds the peak
        ``[chunk, n_queries, n_heads, n_context]`` tensor; it does not affect the result.
    expect_batch_size
        When set, a model-level pre-hook asserts the forward carries exactly this many
        batch items (see :func:`_register_batch_size_guard`). The driver passes 1. Left
        None the guard is not registered, which is what lets a caller drive a stub whose
        forward does not take the architecture's ``(n_rows, batch, n_columns)`` layout.

    Returns
    -------
    list[dict]
        One record per estimator forward, in forward order, each
        ``{"reductions": {<column_reduction>: {"last_layer": [n_queries, n_context],
        "rollout": {<alpha>: [n_queries, n_context]}}}, "n_thinking_rows",
        "n_context_rows", "n_queries", "n_columns", "n_layers"}``. Every view is
        head-averaged and column-reduced; the context axis still holds the thinking rows,
        which :func:`slice_donor_block` strips. Only the ROLLOUT view carries an alpha
        axis -- the last-layer view is a single layer's attention, never a product, so it
        is alpha-INVARIANT.

    Raises
    ------
    ValueError
        If ``column_reductions`` is empty or holds an unknown or duplicated entry; if
        ``rollout_alphas`` is empty or holds a duplicate; if ``column_chunk`` is < 1; if
        ``expect_batch_size`` is set and the model is called with a different batch size;
        if the model has fewer than 2 attention layers (estimator boundaries are read
        from the layer index advancing, which a single-layer model cannot express); or if
        no attention layer fired.
    """
    reductions = tuple(column_reductions)
    if not reductions:
        raise ValueError("column_reductions is empty; request at least one reduction")
    unknown = [r for r in reductions if r not in COLUMN_REDUCTIONS]
    if unknown:
        raise ValueError(
            f"unknown column_reduction(s) {unknown}; expected entries of "
            f"{COLUMN_REDUCTIONS}"
        )
    if len(set(reductions)) != len(reductions):
        raise ValueError(f"column_reductions has duplicates: {reductions}")
    if column_chunk < 1:
        raise ValueError(f"column_chunk must be >= 1; got {column_chunk}")

    attn_modules = [b.per_column_attention_between_cells for b in model.blocks]
    if len(attn_modules) < 2:
        raise ValueError(
            f"donor attention needs at least 2 attention layers to separate the "
            f"estimator forwards by the layer index advancing; the model has "
            f"{len(attn_modules)} (the deployed V2_6 has 24)"
        )

    alphas = tuple(rollout_alphas)
    if not alphas:
        raise ValueError("rollout_alphas is empty; request at least one alpha")
    if len(set(alphas)) != len(alphas):
        raise ValueError(f"rollout_alphas has duplicates: {alphas}")

    recorder = _AttentionRecorder(
        n_layers=len(attn_modules),
        n_thinking_rows=int(model.add_thinking_rows.num_thinking_rows),
        column_reductions=reductions,
        rollout_alphas=alphas,
        column_chunk=column_chunk,
    )

    def _make_hook(layer_idx: int):
        def _hook(module, args, kwargs):
            recorder.observe(layer_idx, module, args[0], _resolve_single_eval_pos(args, kwargs))
            # Returns nothing on purpose: a forward_pre_hook that returns a value
            # REPLACES the module's arguments, which would alter the very forward this
            # layer is only supposed to observe.

        return _hook

    observed: dict = {}
    handles = [
        module.register_forward_pre_hook(_make_hook(i), with_kwargs=True)
        for i, module in enumerate(attn_modules)
    ]
    if expect_batch_size is not None:
        handles.append(_register_batch_size_guard(model, expect_batch_size, observed))
    try:
        run_forward()
        records = recorder.finish()
    finally:
        for handle in handles:
            handle.remove()

    if not records:
        raise ValueError(
            "no column-attention layer fired during the forward; the hooks were "
            "registered on modules the forward never called (a wrong model object, or a "
            "forward that never reached the transformer blocks)"
        )
    # Stamped next to n_columns so the folded-axis precondition is auditable from the
    # output, not merely enforced at runtime.
    for record in records:
        record["batch_size"] = observed.get("batch_size")
    return records
