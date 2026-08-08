"""Per-subject counterfactual explanations (Wachter et al. 2017 Mode-A literal).

Minimizes ``L(x, λ) = ‖x − x_init‖² + λ · (f(x) − y_target)²`` with
adaptive λ doubling.

``--distance mad_l1`` replaces the squared-L2 term with the reference's
MAD-weighted L1, ``Σ_j |x_j − x_init,j| / MAD_j``, taken over the fold's
TRAIN subjects, which prices each feature's move in its own observed
dispersion and freezes features that have none. It is part of the run
identity, so the two distances cannot share an ``--out-dir``. It also
carries a pre-flight gate the squared L2 needs no equivalent of: the
proximal step has a threshold to clear, so a λ ladder whose top rung
cannot clear it returns ``x_cf == x_init`` for every subject after
spending the whole evaluation budget. The activating λ is computed per
subject from quantities the run already holds, logged, recorded in the
summary, and a ladder that can move nothing is refused before the
search starts (see :func:`lambda_activation_per_subject`). The
default is the squared L2 every deployed counterfactual number is
measured under. The ladder itself is unchanged:

  * Start λ at ``--lambda-start`` (small → distance dominates).
  * Run inner gradient descent for up to ``--max-steps`` iterations
    with unit-norm L2 gradient clipping for stability at high λ. Under
    ``mad_l1`` the step becomes proximal gradient: the same clipped
    gradient on the smooth λ-term, then a per-feature soft-threshold.
  * If target not reached (``|f(x) − target| > --tol``), reset
    ``x ← x_init``, multiply λ by ``--lambda-mult`` (default 2.0),
    and retry.
  * Terminate at success OR when ``λ > --lambda-max``. The result
    records which λ was the converging / closest attempt.

Perturbations are restricted to the PFC slice of ``region_pseudobulk``
(31 cell types × 4,785 genes = 148 K dimensions). The other five
regions are held at their original (typically zero, since most
ROSMAP subjects are PFC-only) values, and the gradient is taken
only with respect to the PFC slice.

Two target modes are supported:
  - ``relative`` — ``y_target = y_init ± target_delta``: each subject
    is asked to move a fixed displacement in the opposite-regime
    direction, giving constant per-subject search difficulty (best
    for top-K aggregation across subjects).
  - ``absolute`` — ``y_target = ± target_delta``: each subject is
    asked to reach a fixed regime-side prediction value regardless
    of starting point, giving variable difficulty.

Performance: a single batched forward+backward through the model is
used for all selected subjects per Mode-A inner-loop step (Phase 1/2
optimization). Compared to the legacy per-subject loop:

  * Cell-branch is precomputed once per subject via
    ``CognitiveResilienceModel.compute_cell_emb_only`` and reused
    across all GD steps via ``forward_with_cached_cell_emb``
    (the cell branch is independent of ``region_pseudobulk``).
  * The PFC perturbation tensor is shared across the batch so each
    inner-loop step is one batched forward + one batched backward.
  * Per-subject ragged-stop frees a subject from further updates as
    soon as it hits ``|f(x) − target| ≤ tol`` (handled by
    ``find_counterfactual_mode_a_adaptive_batch``).

Cohort seam (``--cohort`` / ``--region``): on ``--cohort rosmap`` (the default) subjects
are selected from the ROSMAP residual CSV and their PFC slices are perturbed. The search
itself is unchanged from the pre-seam driver; two pre-flight gates were added and DO
apply to ROSMAP, because both catch silent data loss rather than cohort-specific
mistakes: a residual CSV with duplicate subject ids is refused, and an ``--out-dir``
already holding a different run's output (mode, cohort, region, target delta or
distance) is refused. On ``--cohort seaad`` the deployed ROSMAP-trained fold model is
applied to a SEA-AD region instead: subjects are selected from that region's SEA-AD
residual CSV (``--seaad-residual-csv``) by the SAME top-N-largest / top-N-smallest
rule, and their per-donor batches come from ``build_seaad_region_batch`` (one
single-donor batch per donor, matching the ``dm.batch_size=1`` single-subject
perturbation contract). The counterfactual GD, the attributed function (``f̂_1``) and
the outputs are otherwise unchanged.

The two cohorts differ in what a fold means, which changes how their per-fold JSONs
aggregate. ROSMAP's residual is a single out-of-fold value, so each fold selects a
DIFFERENT set of held-out subjects and the 5 files are disjoint. SEA-AD's residual is
the 5-fold mean (no fold holds SEA-AD donors out), so all 5 folds select the SAME
donors: 5 SEA-AD files are one donor set attributed 5 times, NOT 5 disjoint sets, and
concatenating them counts every donor 5 times.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

# P1.3b: enable dynamo's tensor-int specialization for cell_transformer's
# `int(counts.amax())`. This is required by Phase 1's eager-mode-bit-identical
# refactor in src/models/branches/cell_transformer.py:156. Setting this at
# import time guarantees the flag is in effect before any torch.compile call.
#
# CURRENTLY INERT IN THIS MODULE, since nothing here compiles any more (see the note in
# main() where the wrapper used to be installed). Retained rather than deleted because it
# is a process-global setting that costs nothing when no tracing happens, and because it is
# exactly what would have to be re-established, ahead of the first traced call, the moment
# anything in this process does compile.
import torch._dynamo  # noqa: E402  (import ordering after torch)
torch._dynamo.config.capture_scalar_outputs = True

from omegaconf import OmegaConf  # noqa: E402

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.counterfactual_resilience import (  # noqa: E402
    find_counterfactual_mode_a_adaptive,
    find_counterfactual_mode_a_adaptive_batch,
    find_counterfactual_mode_a_adaptive_batch_torch,
    mad_weights,
)
from src.analysis.whole_model.batch_provider import (  # noqa: E402
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.structural_floor import (  # noqa: E402
    SHUFFLE_KINDS,
    region_multi_slot_consistent,
    shuffle_chunk_batches_multi_slot,
)
from src.data.cohorts.seaad import SeaadCohort  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER, PFC_REGION_IDX  # noqa: E402
from src.data.feature_loaders import compute_age_stats_from_training  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.models.heads import DeterministicPredictionHead  # noqa: E402
from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.captum_composite_attribution import (  # noqa: E402
    INPUT_SHUFFLE_NONE,
    shuffle_arm_out_dir,
    shuffle_stamps,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load("configs/default.yaml") convention). Only read on the
# ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# Region-scoped default for the SEA-AD residual CSV (``build_seaad_residual_csv.py``
# writes it beside the composite predictions it is built from). Derived from
# ``--region`` rather than defaulted to a literal, so the seaad path cannot silently
# fall through to the ROSMAP ``--residual-csv`` and select ROSMAP subject ids that no
# SEA-AD batch can satisfy.
_SEAAD_RESIDUAL_CSV_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/composite_predictions"
)
_SEAAD_RESIDUAL_CSV_NAME = "residual_per_subject.csv"

# Default output roots, one per cohort. A shared default would drop SEA-AD results into
# the ROSMAP canonical tree, which is both wrong and (once the run-identity gate sees the
# cohort mismatch) a hard failure on the first attempt.
_ROSMAP_OUT_DEFAULT = Path("outputs/canonical/interpretability/counterfactuals")
_SEAAD_OUT_ROOT = Path("outputs/replication/seaad/whole_model/counterfactuals")

# Stamped in every summary, on BOTH cohorts. The summary is where a reader meets the
# word "resilient", so it is where the word has to be defined; the residual is a model
# residual on both cohorts, which is exactly why the SEA-AD definition mirrors ROSMAP's.
_REGIME_DEFINITION = (
    "regime is a MODEL residual (observed cognition minus the model composite "
    "prediction), not the RADC cognition-versus-pathology resilience residual"
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Subject-batch merging (replicates collate_for_hgt_multiregion semantics over
# already-collated single-subject batches)
# ─────────────────────────────────────────────────────────────────────────────


def _stack_subject_batches(per_subject_batches: list[dict]) -> dict:
    """Merge a list of B single-subject batch dicts into one batched dict.

    Each input dict is the output of ``collate_for_hgt_multiregion`` with
    batch_size=1; the output mirrors the same collate, but with batch_size=B.
    Tensors are concatenated along the batch axis (or, for ragged cell/edge
    data, with proper offsetting) so the encoder accepts the merged dict
    without modification.

    Args:
        per_subject_batches: list of length B. Each entry is the
            ``(sid, batch_dict)``'s ``batch_dict`` from the val dataloader.

    Returns:
        dict with batched tensors:
          - region_pseudobulk: [B, n_regions, n_ct, n_gene]
          - region_mask: [B, n_regions]
          - pseudobulk: [B, n_ct, n_gene] (kept for completeness)
          - cell_type_mask: [B, n_ct]
          - cell_counts: [B, n_ct]
          - pathology: [B, n_pathology]
          - cognition: [B, 1]
          - metadata: [B, d_metadata] (if present in inputs)
          - ccc_edge_index: [2, E_total] with per-subject node offsets
          - ccc_edge_type: [E_total]
          - ccc_edge_attr: [E_total, edge_dim]
          - cell_data: [total_cells, n_genes]
          - cell_offsets: [B, n_ct + 1] (with per-subject offset shift)
          - subject_ids: list[str]
          - batch_size: int
    """
    if not per_subject_batches:
        raise ValueError("per_subject_batches must be non-empty")
    B = len(per_subject_batches)

    # Tensors that concatenate cleanly along dim=0 (each input is [1, ...]).
    stack_keys = (
        "region_pseudobulk", "region_mask", "pseudobulk",
        "cell_type_mask", "cell_counts", "pathology", "cognition",
    )
    out: dict = {}
    for key in stack_keys:
        if key in per_subject_batches[0] and per_subject_batches[0][key] is not None:
            out[key] = torch.cat(
                [b[key] for b in per_subject_batches], dim=0,
            )

    # Optional metadata (FiLM): concat along dim=0 if present.
    if "metadata" in per_subject_batches[0] and per_subject_batches[0]["metadata"] is not None:
        out["metadata"] = torch.cat(
            [b["metadata"] for b in per_subject_batches], dim=0,
        )

    # n_nodes_per_graph from the first batch (= n_cell_types). Each
    # subject's edge_index uses indices [0, n_nodes_per_graph); subject i's
    # indices must be shifted by i * n_nodes_per_graph so HGTEncoderTensor
    # treats them as separate graphs.
    s0_pseudobulk = per_subject_batches[0]["pseudobulk"]
    n_nodes_per_graph = int(s0_pseudobulk.shape[1])  # [1, n_ct, n_gene] -> n_ct

    edge_indices, edge_types, edge_attrs = [], [], []
    cell_data_chunks: list[torch.Tensor] = []
    cell_offsets_chunks: list[torch.Tensor] = []
    cumulative_cells = 0
    n_genes = int(s0_pseudobulk.shape[-1])

    for i, sb in enumerate(per_subject_batches):
        # Edges
        ei = sb.get("ccc_edge_index")
        if ei is not None and ei.numel() > 0:
            edge_indices.append(ei + i * n_nodes_per_graph)
            edge_types.append(sb["ccc_edge_type"])
            edge_attrs.append(sb["ccc_edge_attr"])

        # Cell data (variable-length flat tensor)
        cd = sb.get("cell_data")
        co = sb.get("cell_offsets")  # [1, n_ct + 1]
        # Per-subject offsets are [0, ..., total_cells_subj_i]; shift by
        # cumulative_cells so the merged offsets reference the merged cell_data.
        cell_offsets_chunks.append(co + cumulative_cells)
        if cd is not None and cd.shape[0] > 0:
            cell_data_chunks.append(cd)
        cumulative_cells += int(co[0, -1].item())

    if edge_indices:
        out["ccc_edge_index"] = torch.cat(edge_indices, dim=1)
        out["ccc_edge_type"] = torch.cat(edge_types, dim=0)
        out["ccc_edge_attr"] = torch.cat(edge_attrs, dim=0)
    else:
        device = s0_pseudobulk.device
        out["ccc_edge_index"] = torch.zeros(2, 0, dtype=torch.long, device=device)
        out["ccc_edge_type"] = torch.zeros(0, dtype=torch.long, device=device)
        out["ccc_edge_attr"] = torch.zeros(0, 1, device=device)

    if cell_data_chunks:
        out["cell_data"] = torch.cat(cell_data_chunks, dim=0)
    else:
        device = s0_pseudobulk.device
        out["cell_data"] = torch.empty(0, n_genes, device=device)

    out["cell_offsets"] = torch.cat(cell_offsets_chunks, dim=0)  # [B, n_ct+1]

    # Subject IDs as flat list (one per merged batch row).
    sids: list[str] = []
    for sb in per_subject_batches:
        sids.extend(list(sb.get("subject_ids", [])))
    out["subject_ids"] = sids
    out["batch_size"] = B
    return out


def _resolve_encoder(model: torch.nn.Module):
    """Return the underlying ResDecLightningModule, unwrapping a compiled wrapper.

    ``torch.compile`` returns an ``OptimizedModule`` whose ``_orig_mod`` is the
    original lightning module. Attribute access (``.encoder``, ``.head``)
    flows through to ``_orig_mod`` automatically, but for explicit wiring
    (e.g. dispatching ``compute_cell_emb_only``) we want a clear handle.

    NOTHING IN THIS MODULE WRAPS THE MODEL TODAY, so this is currently an identity. It is
    kept as a guard rather than inlined away: the closures below MUST call the raw module,
    and if a compiled wrapper is ever installed upstream, resolving it here is what stops
    them silently calling the wrapper instead. That silent call is the failure this
    function's absence would reintroduce, not a hypothetical.
    """
    return getattr(model, "_orig_mod", model)


def _resolve_region_slot(batch: dict) -> int:
    """The ONE region slot every row in ``batch`` shares, or ``PFC_REGION_IDX``.

    D28 follow-up: this orchestrator perturbs a single region slot per run (all
    subjects in one invocation share it -- ``--cohort seaad --region R`` batches
    only donors of region R, D28-routed into R's own native anatomical slot;
    e.g. EC for MEC/LEC). When ``batch["region_mask"]`` shows every row sharing
    exactly one active slot, that slot is used -- correctly generalizing beyond
    the hardcoded PFC assumption for a non-PFC-native SEA-AD region.

    Two DISTINCT reasons fall back to ``PFC_REGION_IDX`` (byte-identical to the
    original hardcoded behavior), and they are not equally expected:
      * mask absent, or ANY row has zero/multiple active slots -- the deployed
        multi-region ROSMAP regime, where this orchestrator perturbs the PFC
        slice BY DESIGN regardless of a subject's other real region data. This
        is the ROUTINE case and returns silently.
      * every row has exactly one active slot, but they DISAGREE across rows --
        this should never happen given ``--region`` is fixed per run (every
        SEA-AD donor in one invocation shares one region, hence one slot), so
        it signals a violated precondition rather than an expected regime. A
        warning is logged (not raised: a possible future multi-region-per-run
        mode could legitimately hit this) so a silent PFC-baseline substitution
        does not hide a broken assumption if one is ever introduced.
    """
    mask = batch.get("region_mask")
    if torch.is_tensor(mask) and bool(torch.all(mask.sum(dim=1) == 1).item()):
        slots = mask.long().argmax(dim=1)
        if bool(torch.all(slots == slots[0]).item()):
            return int(slots[0].item())
        logger.warning(
            "_resolve_region_slot: single-active-slot rows DISAGREE on which "
            "slot (%s) -- expected all subjects in one run to share one region "
            "(D28); falling back to PFC_REGION_IDX rather than guessing.",
            slots.tolist(),
        )
    return PFC_REGION_IDX


# ─────────────────────────────────────────────────────────────────────────────
# Per-subject closure (legacy single-subject path, preserved for cross-
# validation tests). Refactored to use the cached cell-branch boundary so it's
# byte-comparable in semantics to the batched path.
# ─────────────────────────────────────────────────────────────────────────────


def _build_pfc_only_closures(
    model: torch.nn.Module,
    template_batch: dict,
    device: torch.device,
    region_slot: int = PFC_REGION_IDX,
):
    """Build (f, grad_f) closures for single-slice perturbation (single subj).

    The perturbation vector ``x`` has shape (n_ct * n_gene,) and, when
    reshaped to (1, n_ct, n_gene), is injected into ``region_slot`` (default
    PFC, the original behavior; D28: the caller passes a SEA-AD region's own
    native anatomical slot instead) of a copy of the subject's
    ``region_pseudobulk`` tensor. Other regions retain whatever values they had
    in the template batch (usually zero for PFC-only subjects, real data for
    multi-region subjects). Gradient is taken only with respect to that slice.

    Optimizations applied (P1.1, P1.6, P2.5):
      * Cell-branch precomputed via ``compute_cell_emb_only`` and reused
        through ``forward_with_cached_cell_emb`` — saves the entire
        CellTransformer ISAB stack per inner-loop step.
      * Pre-allocated ``rp_buf`` (constant non-PFC regions) cloned each
        step into a non-leaf tensor; the differentiable PFC slice is
        index-assigned into the clone so autograd flows back to xt_buf.
      * Pre-allocated no-grad scratch tensor for the inference path.
      * ``return_attention_weights=False`` on every cached forward in this module.
        The closures read ``enc_out["attended"]`` and nothing else, so the pathology
        attention weights are computed and discarded; opting out removes a Q-K einsum,
        a softmax and one forced device sync per step. ``attended`` and the prediction
        are unaffected on the SDPA path, which
        ``tests/unit/interpretability/test_attribution_skips_attention_weights.py``
        pins with ``torch.equal`` rather than a tolerance.
    """
    if "region_pseudobulk" not in template_batch:
        raise KeyError(
            "template_batch is missing 'region_pseudobulk'; this orchestrator "
            "requires the multi-region format (datamodule always provides this)"
        )
    orig_rp = template_batch["region_pseudobulk"]
    _, n_regions, n_ct, n_gene = orig_rp.shape
    pfc_shape = (1, n_ct, n_gene)
    n_features = int(np.prod(pfc_shape))

    inner = _resolve_encoder(model)

    # P1.1: cache cell-branch embedding ONCE under no_grad. The cell branch
    # depends only on cell_data/cell_offsets, which never change across GD
    # steps. The cached embedding is reused through forward_with_cached_cell_emb
    # for every step.
    with torch.no_grad():
        cell_emb_const = inner.encoder.compute_cell_emb_only(template_batch)

    # P1.6: pre-allocate the constant non-PFC region buffer once. Each step
    # clones this buffer (so it becomes a non-leaf tensor), then index-assigns
    # the differentiable PFC slice. The clone is essentially free vs the
    # alternative of cat()-ing each step (which also costs an extra
    # allocation but additionally fragments memory).
    rp_buf = orig_rp.clone()  # [1, n_regions, n_ct, n_gene]
    # Zero out the active slice in the buffer so the +xt assignment in the
    # closure is unambiguous (in case the original slice was nonzero).
    rp_buf[:, region_slot, :, :] = 0.0

    # Pre-allocate the perturbation tensor once with requires_grad=True.
    xt_buf = torch.zeros(pfc_shape, dtype=torch.float32, device=device,
                         requires_grad=True)
    # P2.5: pre-allocated no-grad scratch (avoids reallocating per inference call).
    xt_no_grad_buf = torch.zeros(pfc_shape, dtype=torch.float32, device=device)

    # Reusable batch dict — the closure swaps region_pseudobulk per call.
    template_batch_copy = dict(template_batch)

    # Pull metadata once. _get_metadata returns either batch["metadata"] or
    # a zero-fallback. We cache the resulting tensor so the head call uses a
    # consistent FiLM vector.
    metadata_const = inner._get_metadata(template_batch, batch_size=orig_rp.shape[0])

    def _run_head(rp: torch.Tensor) -> torch.Tensor:
        """Run encoder (with cached cell branch) + head; returns [B] prediction."""
        template_batch_copy["region_pseudobulk"] = rp
        enc_out = inner.encoder.forward_with_cached_cell_emb(
            template_batch_copy, cell_emb_const, return_attention_weights=False,
        )
        head_out = inner.head(enc_out["attended"], metadata_const)
        return head_out["prediction"].squeeze()

    def _forward_with_x(x_np: np.ndarray, requires_grad: bool):
        if requires_grad:
            if xt_buf.grad is not None:
                xt_buf.grad = None
            with torch.no_grad():
                xt_buf.data.copy_(
                    torch.from_numpy(x_np).to(device).reshape(pfc_shape)
                )
            # Build a non-leaf rp tensor by cloning the constant buffer and
            # index-assigning the differentiable PFC slice. The clone is the
            # graph root (non-leaf), so index assignment is allowed and
            # gradient flows back to xt_buf.
            rp = rp_buf.clone()
            rp[:, region_slot, :, :] = xt_buf
            xt = xt_buf
        else:
            with torch.no_grad():
                xt_no_grad_buf.copy_(
                    torch.from_numpy(x_np).to(device).reshape(pfc_shape)
                )
            rp = rp_buf.clone()
            rp[:, region_slot, :, :] = xt_no_grad_buf
            xt = xt_no_grad_buf
        y = _run_head(rp)
        return y, xt

    def f(x: np.ndarray) -> float:
        with torch.no_grad():
            y, _ = _forward_with_x(x, requires_grad=False)
            return float(y.detach().cpu().numpy())

    def grad_f(x: np.ndarray) -> np.ndarray:
        y, xt = _forward_with_x(x, requires_grad=True)
        y.backward()
        return xt.grad.reshape(-1).detach().cpu().numpy().astype(np.float64)

    def f_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        """Combined forward + backward; saves one forward pass per GD step."""
        y, xt = _forward_with_x(x, requires_grad=True)
        y.backward()
        return (
            float(y.detach().cpu().numpy()),
            xt.grad.reshape(-1).detach().cpu().numpy().astype(np.float64),
        )

    return f, grad_f, f_and_grad, n_features, pfc_shape


# ─────────────────────────────────────────────────────────────────────────────
# Batched closure (B subjects × n_features in one call). Drives the
# find_counterfactual_mode_a_adaptive_batch path.
# ─────────────────────────────────────────────────────────────────────────────


def _build_batched_pfc_only_closure(
    model: torch.nn.Module,
    merged_batch: dict,
    device: torch.device,
    region_slot: int = PFC_REGION_IDX,
):
    """Build a single batched ``f_and_grad_batch`` for B subjects.

    ``region_slot`` (default PFC, the original behavior; D28: the caller passes
    a SEA-AD region's own native anatomical slot instead) is the ONE slot every
    subject in this batch is perturbed in -- all B subjects share it (either
    ROSMAP's fixed PFC-slice design, or one SEA-AD region's donors).

    The closure takes a numpy array ``X: [B, n_features]`` (each row is one
    subject's flattened PFC slice), runs ONE batched forward+backward, and
    returns ``(y: [B], g: [B, n_features])``. Per-subject gradients are
    isolated because each subject's prediction depends only on its own
    PFC slice (the shared cell branch is precomputed and detached from
    the autograd graph by virtue of being computed under no_grad).

    Returns:
        f_and_grad_batch, n_features, pfc_shape (per-subject [n_ct, n_gene])
    """
    if "region_pseudobulk" not in merged_batch:
        raise KeyError("merged_batch is missing 'region_pseudobulk'")
    orig_rp = merged_batch["region_pseudobulk"]  # [B, n_regions, n_ct, n_gene]
    B, n_regions, n_ct, n_gene = orig_rp.shape
    pfc_shape = (n_ct, n_gene)  # per-subject
    n_features = int(np.prod(pfc_shape))

    inner = _resolve_encoder(model)

    # Cell-branch embedding for ALL B subjects: [B, n_ct, d]. Computed once
    # under no_grad; reused for every CF step.
    with torch.no_grad():
        cell_emb_const = inner.encoder.compute_cell_emb_only(merged_batch)

    # Constant non-active-slot region buffer for the batch.
    rp_buf = orig_rp.clone()  # [B, n_regions, n_ct, n_gene]
    rp_buf[:, region_slot, :, :] = 0.0

    # Pre-allocated leaf tensor [B, n_ct, n_gene] for the differentiable slot.
    xt_buf = torch.zeros(B, n_ct, n_gene, dtype=torch.float32, device=device,
                         requires_grad=True)

    # Reusable dict shell. We must keep the cell_data / cell_offsets / etc.
    # references intact so forward_with_cached_cell_emb can read them.
    template_batch_copy = dict(merged_batch)

    # Cache metadata once (FiLM input). Same vector reused every step.
    metadata_const = inner._get_metadata(merged_batch, batch_size=B)

    def f_and_grad_batch(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batched forward + backward over B subjects.

        Args:
            X: ``[B, n_features]`` flattened PFC slices (one row per subject).

        Returns:
            (y: ``[B]``, g: ``[B, n_features]``) — predictions and per-subject
            gradients (rows are independent because each subject's pred only
            depends on its own X[i]).
        """
        # Reset gradient on the leaf buffer.
        if xt_buf.grad is not None:
            xt_buf.grad = None
        with torch.no_grad():
            xt_buf.data.copy_(
                torch.from_numpy(X.astype(np.float32))
                .to(device)
                .reshape(B, n_ct, n_gene)
            )
        # Build non-leaf rp by cloning the constant buffer and assigning the
        # differentiable slice. Gradient flows back to xt_buf.
        rp = rp_buf.clone()
        rp[:, region_slot, :, :] = xt_buf
        template_batch_copy["region_pseudobulk"] = rp

        enc_out = inner.encoder.forward_with_cached_cell_emb(
            template_batch_copy, cell_emb_const, return_attention_weights=False,
        )
        head_out = inner.head(enc_out["attended"], metadata_const)
        pred = head_out["prediction"].squeeze(-1) if head_out["prediction"].dim() == 2 else head_out["prediction"]
        # Sum-loss: each subject's pred depends only on its own X[i], so the
        # gradient of pred.sum() w.r.t. xt_buf is the per-row gradient
        # ∂pred[i]/∂X[i] (other rows are zero by construction).
        pred.sum().backward()

        y_np = pred.detach().cpu().numpy().astype(np.float64).reshape(-1)
        g_np = xt_buf.grad.detach().cpu().numpy().astype(np.float64).reshape(B, -1)
        return y_np, g_np

    return f_and_grad_batch, n_features, pfc_shape


def _build_batched_pfc_only_closure_torch(
    model: torch.nn.Module,
    merged_batch: dict,
    device: torch.device,
    region_slot: int = PFC_REGION_IDX,
):
    """On-device variant of :func:`_build_batched_pfc_only_closure`.

    ``region_slot`` (default PFC; D28: a SEA-AD region's native slot) is passed
    through identically to the numpy variant.

    The returned closure takes a leaf tensor ``x: [B, n_features]`` (float32,
    on ``device``, ``requires_grad=True``), runs ONE batched forward+backward,
    and returns ``(y: [B], g: [B, n_features])`` as **detached torch tensors on
    ``device``** (no ``.cpu().numpy()`` round-trip). This drives
    ``find_counterfactual_mode_a_adaptive_batch_torch``, which keeps the
    optimizer arithmetic on-device, removing the per-step host sync.

    The forward path (cached cell branch + encoder + head) and the per-subject
    gradient isolation (``pred.sum().backward()`` over a shared leaf, each
    subject's pred depending only on its own row) are identical to
    :func:`_build_batched_pfc_only_closure`; only the I/O dtype/device differ.

    Returns:
        f_and_grad_batch_torch, n_features, pfc_shape (per-subject [n_ct, n_gene])
    """
    if "region_pseudobulk" not in merged_batch:
        raise KeyError("merged_batch is missing 'region_pseudobulk'")
    orig_rp = merged_batch["region_pseudobulk"]  # [B, n_regions, n_ct, n_gene]
    B, n_regions, n_ct, n_gene = orig_rp.shape
    pfc_shape = (n_ct, n_gene)  # per-subject
    n_features = int(np.prod(pfc_shape))

    inner = _resolve_encoder(model)

    # Cell-branch embedding for ALL B subjects, computed once under no_grad.
    with torch.no_grad():
        cell_emb_const = inner.encoder.compute_cell_emb_only(merged_batch)

    # Constant non-active-slot region buffer for the batch.
    rp_buf = orig_rp.clone()  # [B, n_regions, n_ct, n_gene]
    rp_buf[:, region_slot, :, :] = 0.0

    template_batch_copy = dict(merged_batch)
    metadata_const = inner._get_metadata(merged_batch, batch_size=B)

    def f_and_grad_batch_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched forward + backward over B subjects, on-device.

        Args:
            x: leaf tensor ``[B, n_features]`` (float32, requires_grad) holding
                the current flattened PFC slices. The search loop copies the
                current state into this leaf and zeroes its grad before calling.

        Returns:
            (y: ``[B]``, g: ``[B, n_features]``) detached torch tensors on
            ``device``. Rows are independent because each subject's pred only
            depends on its own ``x[i]``.
        """
        # Build non-leaf rp by cloning the constant buffer and assigning the
        # differentiable slice (reshaped from the [B, n_features] leaf).
        rp = rp_buf.clone()
        rp[:, region_slot, :, :] = x.reshape(B, n_ct, n_gene)
        template_batch_copy["region_pseudobulk"] = rp

        enc_out = inner.encoder.forward_with_cached_cell_emb(
            template_batch_copy, cell_emb_const, return_attention_weights=False,
        )
        head_out = inner.head(enc_out["attended"], metadata_const)
        pred = head_out["prediction"].squeeze(-1) if head_out["prediction"].dim() == 2 else head_out["prediction"]
        pred.sum().backward()

        y = pred.detach().reshape(-1)
        g = x.grad.detach().reshape(B, -1)
        return y, g

    return f_and_grad_batch_torch, n_features, pfc_shape


# ─────────────────────────────────────────────────────────────────────────────
# SEA-AD per-donor batches (seaad path only)
# ─────────────────────────────────────────────────────────────────────────────


def _seaad_val_batches(
    args: argparse.Namespace,
    cfg,
    fold: int,
    *,
    cohort,
    donors: list[str],
) -> list[dict]:
    """SEA-AD per-donor batches that replace ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does (its
    ``fold_age_stats`` -> ``compute_age_stats_from_training`` on
    ``splits["folds"][fold]["train"]``), reads the ROSMAP ``metadata.csv`` from the
    same ``cfg.data.metadata_path`` the shared model-load used, then returns ONE
    single-donor batch PER requested donor.

    Per-donor (not one full-roster) batches: this orchestrator forces
    ``dm.batch_size = 1`` (single-subject perturbation), so the seaad path must
    likewise yield one subject per batch. Each batch is built with ``donors=[donor]``
    independently of the others, so restricting ``donors`` to the SELECTED subjects
    changes which batches are built and nothing about any one of them.

    ``cohort`` (a :class:`SeaadCohort`, left unannotated so the duck-typed test stubs
    the sibling drivers use type-check) and ``donors`` are REQUIRED, with no full-roster
    default: the caller has already built the cohort to get the selection pool, and only
    the selected donors need loading (each donor costs a pseudobulk ``.pt``, a
    cell-tensor ``.pt`` and a LIANA parquet read).

    The ROSMAP ``splits`` / ``metadata.csv`` are re-read here (a small JSON + the same
    CSV the model-load already used) so the age stats are guaranteed identical to
    the loaded fold model's, a negligible re-read kept for that faithfulness guarantee.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)
    return [
        build_seaad_region_batch(
            args.region, cohort, donors=[donor],
            age_mean=age_mean, age_std=age_std,
        )
        for donor in donors
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Residual-based subject selection (shared by both cohorts)
# ─────────────────────────────────────────────────────────────────────────────


def region_slot_support(subject_batches: list[tuple[str, dict]]) -> dict[int, int]:
    """How many SELECTED donors mark each region slot active.

    ``marginal_matched`` reproduces each (CT, gene) feature's mean and variance over the
    donors supporting that slot, so a slot with one supporting donor has zero variance
    and its matched draw is that donor's own values: the slot survives the floor
    unchanged. Recording the support per slot is what lets a reader tell a floor that
    reached the whole region path from one that could not, without re-deriving it from
    the roster.
    """
    support: dict[int, int] = {}
    for sid, batch in subject_batches:
        mask = batch.get("region_mask")
        if mask is None:
            raise ValueError(
                f"subject {sid} carries no region_mask, so which region slots its data "
                "occupies is unknown and the support counts would silently understate "
                "the roster"
            )
        for slot in mask.nonzero()[:, 1].tolist():
            support[int(slot)] = support.get(int(slot), 0) + 1
    return dict(sorted(support.items()))


# The floor destroys these two tensors and nothing else. Every other key
# (``cell_data`` / ``cell_offsets`` / ``ccc_edge_*`` / ``cell_type_mask`` / ``metadata``)
# passes through OBSERVED, matching every sibling producer's floor. For THIS producer
# that is not merely a convention: the closures precompute the cell-branch embedding
# from the unshuffled ``cell_data`` and reuse it on every gradient step, so
# ``observed - floor`` bounds the PSEUDOBULK-path signal and must not be read as
# bounding input-driven signal in general. Stamped so a reader need not infer it.
CF_SHUFFLED_INPUTS: tuple[str, ...] = ("pseudobulk", "region_pseudobulk")

# How the random key is shared across a donor's several active region slots. "shared" is
# the module's designated PRIMARY (cross-region gene-identity coherence preserved, so the
# shuffled input stays in-distribution for RegionHandler's cross-region attention).
#
# DEVIATION FROM THE OCCLUSION FLOOR, flagged rather than taken silently: that producer
# runs BOTH schemes on ROSMAP and reports "independent" as a separate sensitivity arm,
# on the rationale that this choice is not pin-determined. Here only the PRIMARY runs. A
# counterfactual arm costs 5.72 h per mode-region against the occlusion floor's whole run
# of 3.16 h, and this floor exists to decide whether the observed sweep is worth 114.5
# GPU-h at all, so doubling the deciding measurement before it has decided anything
# inverts the ordering. The sensitivity arm is a follow-up conditional on the primary's
# result, not a dropped requirement.
CF_REGION_SHUFFLE_SCHEME = "shared"

# Below this many supporting donors, a slot's ``marginal_matched`` draw stops destroying
# joint structure. At n=1 the per-feature variance is zero and the draw reproduces the
# donor exactly. At n=2 an exactly-standardized draw can only take the values -1 and +1
# per feature, so it degenerates into a per-feature swap between the two donors, leaving
# about half the entries at their observed values and reducing to the donor-axis
# permutation the floor's construction explicitly rules out. Three is the smallest
# support at which the draw has more than two attainable patterns per feature.
_MIN_INFORMATIVE_SLOT_SUPPORT = 3


def apply_cf_input_shuffle(
    subject_batches: list[tuple[str, dict]], kind: str, *, fold: int,
    slot_support: dict[int, int] | None = None,
) -> list[tuple[str, dict]]:
    """Replace the selected subjects' batches with their structural-floor counterpart.

    Applied AFTER both cohort branches converge, so ROSMAP and SEA-AD get identical
    treatment, and seeded with the FOLD INDEX (P-floor), matching every other floored
    producer.

    USES THE MULTI-SLOT SHUFFLE, NOT the single-slot ``apply_input_shuffle`` the
    gradient trio, the attention family and CCC share. Those three are licensed to use
    the single-slot seam by a PROPERTY: each reads ``pseudobulk`` alone and REBUILDS the
    region tensor from it, so the invalid multi-slot ``region_pseudobulk`` that seam
    returns is never consumed. This orchestrator CONSUMES that tensor twice --
    ``_build_pfc_only_closures`` holds ``region_pseudobulk.clone()`` as the constant
    background of every gradient step, and the optimized variable is initialized as one
    of its slots -- so the single-slot seam would hand the search real unshuffled data
    in a directory named for a floor. The mismatch is not only quantitative: the search
    perturbs ``_resolve_region_slot``'s slot, which is ``PFC_REGION_IDX`` under the
    deployed multi-slot ROSMAP regime, while the single-slot seam writes into
    ``argmax(region_mask)``, and those coincide only for donors whose PFC slot is active.

    The shuffle therefore runs over the SELECTED subjects only, which is also what fixes
    ``marginal_matched``'s moment scope: per-(CT, gene) mean and variance are reproduced
    for the donors the observed arm actually searched over, not for the roster they were
    drawn from. The selected donors are the extremes of the residual distribution, so
    roster moments would leave the floor differing from the observed arm in its marginal
    as well as in its joint structure. Selection itself is unaffected either way (it
    reads a precomputed residual CSV and subject ids, never the input), so scope is the
    only variable in play. ``gene_axis`` permutes within each (donor, CT) row and is
    insensitive to the scope entirely.

    The per-feature standard deviation is therefore estimated on the selection size
    (20 donors by default) across every (CT, gene) feature. That is a stated property of
    this floor, and it degenerates at small SLOT support: see
    :data:`_MIN_INFORMATIVE_SLOT_SUPPORT`.
    """
    if kind == INPUT_SHUFFLE_NONE:
        return subject_batches
    for sid, batch in subject_batches:
        if not region_multi_slot_consistent(batch):
            raise ValueError(
                f"subject {sid}: region_pseudobulk carries nonzero data in a slot "
                f"region_mask marks INACTIVE, so that slot would survive the "
                f"{kind!r} shuffle un-shuffled and contaminate the floor with real "
                "input structure. Refusing to run the arm."
            )
    if kind == "marginal_matched":
        support = (
            region_slot_support(subject_batches) if slot_support is None else slot_support
        )
        thin = {
            s: n for s, n in support.items() if n < _MIN_INFORMATIVE_SLOT_SUPPORT
        }
        if thin:
            logger.warning(
                "marginal_matched: region slot(s) %s are supported by fewer than %d "
                "selected donors. At n=1 the feature variance is zero and the matched "
                "draw IS that donor's own values, so the slot passes through UNSHUFFLED. "
                "At n=2 the standardized draw can only take the values -1 and +1 per "
                "feature, so the draw collapses into a per-feature swap between the two "
                "donors and about half the entries are unchanged. Either way that slot "
                "reaches the search's constant background largely observed. This is the "
                "floor's estimand at small support, not a fault; it is stamped as "
                "region_slot_support so the arm is read with it.",
                sorted(thin), _MIN_INFORMATIVE_SLOT_SUPPORT,
            )
    sids = [sid for sid, _ in subject_batches]
    batches = [batch for _, batch in subject_batches]
    shuffled = shuffle_chunk_batches_multi_slot(
        batches, kind, scheme=CF_REGION_SHUFFLE_SCHEME, seed=fold,
    )
    return list(zip(sids, shuffled))


def config_provenance(config_path: str | Path, cfg) -> dict:
    """The config identity a later reader needs: the PATH, and the CONTENT it resolved to.

    The path alone does not pin anything. A run recording only
    ``configs/resdec_mhe/canonical.yaml`` leaves a reader unable to tell whether that
    file has since changed, and this project has already had to answer that question by
    diffing git across two training runs to establish that the difference was a comment.
    The digest settles it without a repository lookup and without embedding the whole
    resolved tree in every summary.

    Digest is over the RESOLVED config (defaults merged, CLI overrides applied), not the
    file on disk, because that is what the run actually used. ``sort_keys`` makes it
    invariant to key order so a reformat does not read as a change.
    """
    resolved = OmegaConf.to_yaml(cfg, sort_keys=True)
    return {
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(resolved.encode()).hexdigest(),
    }


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    """The cohort's output dir, region-scoped on seaad (mirrors ``run_occlusion``)."""
    if args.out_dir is not None:
        out = Path(args.out_dir)
        for kind in SHUFFLE_KINDS:
            if out.name.endswith(f"_shuffle_{kind}"):
                raise ValueError(
                    f"--out-dir {out} already names a floor arm, and the arm suffix is "
                    f"appended again, giving {out.name}_shuffle_<kind>. Pass the "
                    "OBSERVED directory and select the arm with --input-shuffle."
                )
        return out
    if args.cohort == "seaad":
        return _SEAAD_OUT_ROOT / args.region
    return _ROSMAP_OUT_DEFAULT


def _resolve_seaad_residual_csv(args: argparse.Namespace) -> Path:
    """The SEA-AD residual CSV path, defaulting to the region-scoped build output."""
    if args.seaad_residual_csv is not None:
        return Path(args.seaad_residual_csv)
    return _SEAAD_RESIDUAL_CSV_ROOT / args.region / _SEAAD_RESIDUAL_CSV_NAME


def _load_residual_csv(path: str | Path) -> pd.DataFrame:
    """Read a residual CSV and normalize its id column to ``subject_id`` (str).

    Both cohorts' CSVs carry ``target`` / ``prediction`` / ``residual``; they differ
    only in the id column, ROSMAP naming it ``ROSMAP_IndividualID`` and the SEA-AD
    build naming it ``subject_id``. The first-column fallback is what lets the SEA-AD
    schema through unchanged, so its ``subject_id`` must stay the FIRST column.
    """
    res_df = pd.read_csv(path)
    id_col = (
        "ROSMAP_IndividualID" if "ROSMAP_IndividualID" in res_df.columns
        else res_df.columns[0]
    )
    res_df = res_df.rename(columns={id_col: "subject_id"})
    res_df["subject_id"] = res_df["subject_id"].astype(str)
    if not res_df["subject_id"].is_unique:
        repeated = sorted(
            res_df.loc[res_df["subject_id"].duplicated(), "subject_id"].unique()
        )
        raise ValueError(
            f"{path} has duplicate subject ids ({repeated}); one donor would occupy "
            "several selection slots and be perturbed more than once."
        )
    # Only ``residual`` is read here, so only ``residual`` is required: a caller with a
    # legitimate minimal CSV should not have to carry target / prediction as well. Both
    # checks exist so a malformed CSV fails by NAME on a path whose whole purpose is to
    # fail cheaply, instead of as a bare KeyError or a TypeError out of np.isfinite.
    if "residual" not in res_df.columns:
        raise ValueError(
            f"{path} has no 'residual' column (found {list(res_df.columns)[:10]}); the "
            "subject selection ranks on it."
        )
    try:
        res_df["residual"] = pd.to_numeric(res_df["residual"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path} has a non-numeric 'residual' column: {exc}"
        ) from exc
    return res_df


def _select_by_residual(
    res_df: pd.DataFrame, candidate_ids, n_resilient: int, n_vulnerable: int,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Top-N largest / smallest FINITE residual among ``candidate_ids``.

    A large positive residual is a subject the model UNDER-predicted (observed
    cognition above the composite prediction), which is the resilient end; the
    smallest residuals are the vulnerable end. The counterfactual needs that regime to
    fix each subject's target DIRECTION.

    ``np.isfinite`` is doing more than dropping unlabelled donors: ``nlargest`` /
    ``nsmallest`` already drop NaN themselves, so what the filter actually removes is an
    INFINITE residual, which would otherwise take the top slot at whichever end its sign
    points to.

    When the finite pool is smaller than ``n_resilient + n_vulnerable`` the two ends
    OVERLAP: the dict merge then labels the shared subject ``vulnerable`` and the
    caller's ``top_res + top_vul`` order repeats it, so it is perturbed twice. The guard
    against that lives at the SEA-AD call site rather than here, because the ROSMAP path
    is frozen and a live test exercises exactly this tolerance on a one-row pool.
    """
    pool = res_df[res_df["subject_id"].isin(candidate_ids)].copy()
    pool = pool[np.isfinite(pool["residual"])]
    top_res = pool.nlargest(n_resilient, "residual")["subject_id"].tolist()
    top_vul = pool.nsmallest(n_vulnerable, "residual")["subject_id"].tolist()
    regime_map: dict[str, str] = {**{s: "resilient" for s in top_res},
                                   **{s: "vulnerable" for s in top_vul}}
    return top_res, top_vul, regime_map


class _SeaadSelection(NamedTuple):
    """The seaad path's subject selection, resolved before any checkpoint load.

    ``cohort`` travels with the selection so the batch build reuses the one already
    constructed to read the roster, rather than re-reading the donor xlsx workbooks.
    """

    cohort: SeaadCohort
    top_res: list[str]
    top_vul: list[str]
    regime_map: dict[str, str]
    residual_csv: Path


def _select_seaad_donors(args: argparse.Namespace) -> _SeaadSelection:
    """Resolve, read and validate the SEA-AD selection.

    Depends on nothing the checkpoint load provides, so it runs FIRST: a missing,
    foreign or too-small residual CSV then costs a second instead of a whole model load.

    The candidate pool is the region's FULL donor roster, with no val-split filter. The
    ROSMAP filter restricts the search to that fold's held-out subjects AND to subjects
    the run can actually build a batch for; on SEA-AD ``seaad_region_roster`` satisfies
    both at once, since it is exactly the donor ``.pt`` stems
    ``build_seaad_region_batch`` can build, and every SEA-AD donor is already
    out-of-sample for every ROSMAP-trained fold.
    """
    residual_csv = _resolve_seaad_residual_csv(args)
    if not residual_csv.is_file():
        raise FileNotFoundError(
            f"SEA-AD residual CSV {residual_csv} is absent; build it with "
            "scripts/resdec_mhe/whole_model/run_composite_predictions.py then "
            "scripts/resdec_mhe/resilience_ops/build_seaad_residual_csv.py "
            f"--region {args.region}."
        )
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    roster = seaad_region_roster(cohort)
    top_res, top_vul, regime_map = _select_by_residual(
        _load_residual_csv(residual_csv), roster, args.n_resilient, args.n_vulnerable,
    )
    if not regime_map:
        raise ValueError(
            f"no donor of SEA-AD region {args.region} ({len(roster)} in the roster) has "
            f"a finite residual in {residual_csv}; the CSV is for a different region or "
            "its predictions are degenerate."
        )
    both = sorted(set(top_res) & set(top_vul))
    if both:
        raise ValueError(
            f"{len(both)} donor(s) rank in BOTH ends of the selection ({both}): "
            f"--n-resilient {args.n_resilient} + --n-vulnerable {args.n_vulnerable} "
            f"exceeds the finite-residual pool of SEA-AD region {args.region}. A donor "
            "cannot be pushed in both directions in one run."
        )
    logger.info(
        "seaad region %s: selected %d resilient + %d vulnerable donors from %s "
        "(roster %d)",
        args.region, len(top_res), len(top_vul), residual_csv, len(roster),
    )
    return _SeaadSelection(cohort, top_res, top_vul, regime_map, residual_csv)


# ─────────────────────────────────────────────────────────────────────────────
# The dispersion reference behind --distance mad_l1
# ─────────────────────────────────────────────────────────────────────────────


class _MadSpec(NamedTuple):
    """The dispersion metric a ``mad_l1`` search prices its moves in.

    ``region_slot`` travels WITH the vectors because ``mad``'s feature order is the
    flatten of ONE region slot's ``(n_cell_type, n_gene)`` block. A vector built for a
    different slot has the right length and the wrong meaning, so the search would
    complete normally with every feature priced in another slot's dispersion. The
    runner compares this field against the slot it resolved rather than assuming they
    agree.
    """

    mad: np.ndarray
    perturbable: np.ndarray
    region_slot: int
    n_reference_subjects: int


def _fold_train_mad(
    args: argparse.Namespace,
    dm,
    *,
    region_slot: int,
    searched_subject_ids: list[str],
) -> _MadSpec:
    """Per-feature MAD over the fold's TRAIN subjects, in the search's feature order.

    Wachter et al. 2017 take the MAD over the training set, and this driver already has
    that seam: ``_seaad_val_batches`` reads ``splits["folds"][fold]["train"]`` for the
    FiLM age statistics, and the same ids define the reference here. On the seaad path
    the reference stays the ROSMAP fold-train subjects for the same reason the age stats
    do, namely that they are the population the loaded model was fitted on.

    The SEARCHED subjects are held out by construction, so letting one into the
    reference would let a subject's own value set the price of moving it. Any such
    subject is refused rather than dropped.

    FEATURE ORDER IS THE ENTIRE CORRECTNESS CONDITION. The search optimises
    ``region_pseudobulk[:, region_slot, :, :]`` flattened per subject, so cell type c
    owns positions ``[c * n_gene, (c + 1) * n_gene)``. The reference is flattened by
    that same expression rather than by a rebuilt one: a transposed or otherwise
    re-ordered build gives every feature another feature's price, the run completes, and
    the numbers look plausible while meaning nothing.

    The floor arm does NOT re-derive this. ``apply_cf_input_shuffle`` destroys the
    SELECTED subjects' inputs, and holding the metric fixed across the two arms is what
    leaves the searched input as the only variable between them.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = {str(s) for s in splits["folds"][int(args.fold)]["train"]}
    searched = {str(s) for s in searched_subject_ids}

    rows: list[np.ndarray] = []
    seen: list[str] = []
    for batch in dm.train_dataloader():
        rp = batch["region_pseudobulk"]
        flat = (
            rp[:, region_slot, :, :]
            .detach().cpu().numpy().reshape(rp.shape[0], -1).astype(np.float64)
        )
        for i, sid in enumerate(str(s) for s in batch["subject_ids"]):
            if sid not in train_ids:
                raise ValueError(
                    f"the training loader yielded subject {sid}, which is not in "
                    f"fold {args.fold}'s train split of {args.splits_path}; the MAD "
                    "would be taken over a different population than the one named"
                )
            if sid in searched:
                raise ValueError(
                    f"subject {sid} is both in the MAD reference and among the "
                    "subjects being searched; its own value would set the price of "
                    "moving it"
                )
            rows.append(flat[i])
            seen.append(sid)

    if not rows:
        raise ValueError(
            f"fold {args.fold}'s training loader yielded no subject, so there is no "
            "population to take the MAD over"
        )
    mad, perturbable = mad_weights(np.stack(rows))
    n_perturbable = int(perturbable.sum())
    logger.info(
        "mad_l1 reference: %d fold-%d train subjects, region slot %d, "
        "%d of %d features perturbable (%d excluded at zero MAD)",
        len(seen), args.fold, region_slot, n_perturbable, mad.shape[0],
        mad.shape[0] - n_perturbable,
    )
    return _MadSpec(mad, perturbable, int(region_slot), len(seen))


def _distance_kwargs(
    args: argparse.Namespace, mad_spec: _MadSpec | None, region_slot: int,
) -> dict:
    """The distance arguments for one batched-solver call, checked against the slot.

    On the squared-L2 path ``mad`` and ``perturbable`` are passed as ``None``
    EXPLICITLY rather than omitted, so the deployed path reaches the solver with a
    fully-specified call and cannot inherit a weighting from anywhere.
    """
    if args.distance != "mad_l1":
        return {"distance": args.distance, "mad": None, "perturbable": None}
    if mad_spec is None:
        raise ValueError(
            "--distance mad_l1 reached the search with no MAD reference; the search "
            "would silently fall back to a distance the run is not named for"
        )
    if mad_spec.region_slot != region_slot:
        raise ValueError(
            f"the MAD reference was built for region slot {mad_spec.region_slot} and "
            f"the search perturbs slot {region_slot}; every feature would be priced in "
            "another slot's dispersion"
        )
    return {
        "distance": "mad_l1",
        "mad": mad_spec.mad,
        "perturbable": mad_spec.perturbable,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Whether a mad_l1 ladder can move anything at all
# ─────────────────────────────────────────────────────────────────────────────


class _LambdaActivation(NamedTuple):
    """Per-subject smallest λ that moves any coordinate, and how many λ never does.

    ``per_subject`` is ``[B]`` and holds ``inf`` for a subject no λ can move at all.
    ``n_inert`` counts the subjects whose activating λ exceeds the ladder's ceiling.
    """

    per_subject: np.ndarray
    n_inert: int


def lambda_activation_per_subject(
    g_init: np.ndarray,
    residual_init: np.ndarray,
    mad: np.ndarray,
    perturbable: np.ndarray,
) -> np.ndarray:
    """Smallest λ at which a ``mad_l1`` search can move ANY coordinate of subject i.

    A ``mad_l1`` rung can be a PROVABLE no-op, and it costs exactly what a working rung
    costs. At step 0 of every λ rung the iterate is ``x_init``, so the displacement
    ``d = x - x_init`` is zero and both sides of the proximal step take a closed form:

      * the smooth gradient is ``G_j = 2 λ r_i g_ij``, masked to the perturbable features,
      * the clipped step gives ``d⁺_j = -lr · scale_i · G_j``,
      * the proximal threshold is ``lr · scale_i / MAD_j``,
      * so coordinate j survives the soft-threshold iff ``|d⁺_j| > lr · scale_i / MAD_j``.

    ``lr`` and the clip scale ``scale_i`` are the same strictly positive factor on both
    sides and cancel exactly, so neither the step size nor the gradient's magnitude enters
    the condition, which reduces to

        2 · λ · |r_i| · |g_ij| · MAD_j  >  1.

    That is monotone in λ, so the smallest λ satisfying it for at least one coordinate is

        λ_activate_i = 1 / (2 · |r_i| · max_j (|g_ij| · MAD_j)),

    the max taken over the PERTURBABLE features only. An excluded feature has a zero
    gradient (the mask) and a zero threshold (``inv_mad`` is 0 there), so ``0 > 0`` is
    false and it never moves at any λ. Taking the max over every feature instead would
    let a feature the mask excludes at a nonzero MAD set the bound.

    Below λ_activate_i the entire rung is a fixed point from its first step: nothing
    moves, so ``x``, hence ``y``, hence ``g`` are unchanged, and each remaining inner step
    repeats the identity. The rung spends ``--max-steps`` model evaluations and returns
    ``x_init``.

    Returns ``inf`` for a subject whose initial residual is zero or whose gradient
    vanishes on every perturbable feature, both of which mean no λ moves it.
    """
    g = np.abs(np.asarray(g_init, dtype=np.float64))
    mad_arr = np.asarray(mad, dtype=np.float64)
    mask = np.asarray(perturbable, dtype=bool)
    r = np.abs(np.asarray(residual_init, dtype=np.float64).reshape(-1))
    if g.ndim != 2:
        raise ValueError(f"g_init must be 2D [B, n_features]; got shape {g.shape}")
    n_features = g.shape[1]
    if mad_arr.shape != (n_features,) or mask.shape != (n_features,):
        raise ValueError(
            f"mad {mad_arr.shape} and perturbable {mask.shape} must both be "
            f"({n_features},) to match the gradient's feature axis"
        )
    if r.shape != (g.shape[0],):
        raise ValueError(
            f"residual_init has {r.shape[0]} entries against {g.shape[0]} gradient rows"
        )
    if not mask.any():
        raise ValueError(
            "no feature is perturbable, so no coordinate can move at any λ and the "
            "search would return x_cf == x_init for every subject"
        )
    priced = g[:, mask] * mad_arr[mask][None, :]
    denom = 2.0 * r * priced.max(axis=1)
    out = np.full(r.shape, np.inf, dtype=np.float64)
    np.divide(1.0, denom, out=out, where=denom > 0.0)
    return out


def _check_lambda_activation(
    args: argparse.Namespace,
    mad_spec: _MadSpec | None,
    *,
    g_init: np.ndarray,
    residual_init: np.ndarray,
    subject_ids: list[str],
) -> _LambdaActivation | None:
    """Log the per-subject activating λ, and REFUSE a ladder that can move nothing.

    Runs on the ``mad_l1`` path only and returns None elsewhere: the squared-L2 step has
    no threshold to clear, so any nonzero gradient moves the iterate at every λ.

    Costs no model evaluation of its own. Both inputs are already resident by the time
    the search starts: :func:`_fold_train_mad` builds the MAD on the CPU, and the gradient
    is the one the caller's single evaluation at ``x_init`` returned while building the
    per-subject targets.

    The diagnostic is logged whether or not the run proceeds, because a reader comparing
    two ``mad_l1`` arms needs to know how much of the λ ladder either of them could use.
    """
    if args.distance != "mad_l1":
        return None
    lam_act = lambda_activation_per_subject(
        g_init, residual_init, mad_spec.mad, mad_spec.perturbable,
    )
    lambda_max = float(args.lambda_max)
    inert = lam_act > lambda_max
    for sid, lam_i, is_inert in zip(subject_ids, lam_act, inert):
        logger.info(
            "mad_l1 activation: subject %s moves its first coordinate at lambda %.6g%s",
            sid, float(lam_i), " (ABOVE --lambda-max, so never)" if is_inert else "",
        )
    lam_min = float(np.min(lam_act))
    logger.info(
        "mad_l1 activation over %d subjects: min %.6g, median %.6g, max %.6g, against "
        "--lambda-max %.6g",
        lam_act.size, lam_min, float(np.median(lam_act)), float(np.max(lam_act)),
        lambda_max,
    )
    if bool(inert.all()):
        # The remedy differs by CAUSE, and pointing at the wrong one costs a second
        # failed run: a finite minimum is a ladder that stops too low, an infinite one
        # is a search with no direction, which no ladder reaches.
        remedy = (
            f"Raise --lambda-max above {lam_min:.6g} (each doubling adds ONE rung to "
            "the ladder, so the cost of reaching it is linear in the number of "
            "doublings) or run a distance whose step has no threshold to clear."
            if np.isfinite(lam_min) else
            "No --lambda-max helps: an infinite activating lambda means every subject's "
            "initial residual, or its whole masked gradient, is zero, so the smooth term "
            "the proximal step has to overcome vanishes at x_init and the search has no "
            "direction to move in at any lambda."
        )
        raise ValueError(
            f"--distance mad_l1 with --lambda-max {lambda_max:.6g} is a provable no-op "
            f"for all {lam_act.size} subjects: the smallest activating lambda over "
            f"subjects is {lam_min:.6g}, so at every rung of the ladder the proximal "
            "step shrinks every coordinate back to x_init, the rung is a fixed point "
            "from its first step, and the search returns x_cf == x_init for every "
            f"subject after spending its whole evaluation budget. {remedy}"
        )
    if bool(inert.any()):
        logger.warning(
            "mad_l1 activation: %d of %d subjects have no rung that can move any "
            "coordinate (their activating lambda exceeds --lambda-max %.6g), so their "
            "x_cf equals x_init exactly and they enter every per-subject aggregate as a "
            "structural zero rather than as a searched result.",
            int(inert.sum()), lam_act.size, lambda_max,
        )
    return _LambdaActivation(lam_act, int(inert.sum()))


def _finite_or_none(value) -> float | None:
    """``float(value)``, or None when it is not finite.

    An activating λ is infinite for a subject no rung can move, and JSON has no number
    for that: ``json.dumps`` emits the bare token ``Infinity``, which is outside the JSON
    grammar and which a strict reader rejects.
    """
    v = float(value)
    return v if np.isfinite(v) else None


def _run_identity(args: argparse.Namespace, region: str | None) -> dict:
    """The settings that decide what a ``counterfactuals_fold{f}.json`` MEANS."""
    return {
        "target_mode": args.target_mode,
        "cohort": args.cohort,
        "region": region,
        "target_delta": args.target_delta,
        # An l2sq and a mad_l1 run differ in the objective they minimise and in nothing
        # a reader can see from the filename, so without this they share a directory and
        # one's delta sidecar is read as the other's.
        "distance": args.distance,
        # The arm belongs here for the same reason the mode does: a floor summary and an
        # observed summary are structurally identical, so nothing else would stop one
        # being read as the other if it landed in the wrong directory.
        "input_shuffle": args.input_shuffle,
        # Same reason: a projected summary and an unconstrained one are structurally
        # identical, and the projected arm exists to be COMPARED against the deployed
        # unconstrained one, so the two must never share a directory.
        "nonnegative": bool(args.nonnegative),
    }


# A key ABSENT from an older summary normally carries no opinion, because the field did
# not exist when that run was written. For a FLAG, absence carries the opposite of the
# flag: no run before the flag existed could have set it. Listing a key here is therefore
# a claim that the pre-flag code path is provably equivalent to this value, and it must be
# justified per key rather than applied to the dict as a whole.
_IDENTITY_ABSENT_DEFAULTS: dict[str, object] = {
    # Every deployed counterfactual summary predates `--nonnegative`, so absence proves
    # the unconstrained search. Without this the gate would let a projected run overwrite
    # the very unconstrained arm the projected arm exists to be compared against.
    "nonnegative": False,
    # Every deployed counterfactual summary predates `--distance`, so absence proves the
    # squared-L2 search: the solvers had no other distance to run, and both of them
    # default `distance` to "l2sq", so the pre-flag call sites are the squared-L2 path
    # by construction rather than by convention.
    "distance": "l2sq",
}


def _assert_out_dir_matches_run(out_dir: Path, identity: dict) -> None:
    """Refuse to write into a directory holding a DIFFERENT run's output.

    ``counterfactuals_fold{fold}.json`` is named by fold alone, so nothing in the path
    separates one run from another and any two runs sharing an ``--out-dir`` overwrite
    each other, per fold and across folds. That applies to every field that changes what
    the file means, not only the Wachter mode: at 10 regions x 2 modes and 134-168 min a
    run, two regions sharing one directory would destroy hours of work as quietly as two
    modes would. Re-running the SAME settings overwrites only its own output and is
    allowed.

    A key ABSENT from an existing summary is not a conflict: outputs written before that
    key was stamped carry no opinion about it.

    Unreadable or non-dict files are skipped rather than fatal. This gate runs before the
    model load on BOTH cohorts, so a stray file in a deployed ROSMAP output directory
    must not abort the run: a truncated JSON, a non-UTF8 file and a JSON array all reach
    here, and ``UnicodeDecodeError`` / ``JSONDecodeError`` are both ``ValueError``.
    """
    for path in sorted(out_dir.glob("counterfactuals_fold*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for key, value in identity.items():
            if key in payload:
                found = payload[key]
            elif key in _IDENTITY_ABSENT_DEFAULTS:
                found = _IDENTITY_ABSENT_DEFAULTS[key]
            else:
                continue
            if found != value:
                raise ValueError(
                    f"{out_dir} already holds output with {key}={found!r} and "
                    f"this run has {value!r} ({path.name}); the filename carries only "
                    "the fold, so writing here would overwrite it. Give this run its "
                    "own --out-dir."
                )


def _validate_selection_sizes(args: argparse.Namespace) -> None:
    """Reject selection sizes that would silently produce a different run.

    A negative count reaches ``nlargest`` / ``nsmallest``, which return an EMPTY frame
    rather than raising, so ``--n-resilient -1`` drops that whole end of the selection
    without a word. Zero on both ends yields an empty selection that the downstream
    empty-pool guard would then mis-diagnose as "no donor has a finite residual".
    """
    if args.n_resilient < 0 or args.n_vulnerable < 0:
        raise ValueError(
            f"--n-resilient ({args.n_resilient}) and --n-vulnerable "
            f"({args.n_vulnerable}) must be >= 0; a negative count silently selects "
            "nothing at that end."
        )
    if args.n_resilient == 0 and args.n_vulnerable == 0:
        raise ValueError(
            "--n-resilient and --n-vulnerable are both 0, so no subject would be "
            "selected and no counterfactual would be searched."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    # P3.1: env-var defaults for all path-like args. Allows shell drivers to
    # set ``CF_OUT_DIR=...`` etc. without baking literals into wrappers (per
    # feedback_no_hardcoded_paths.md).
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--config",
        default=os.environ.get("CF_CONFIG", "configs/resdec_mhe/canonical.yaml"),
    )
    p.add_argument("--fold", type=int, default=int(os.environ.get("CF_FOLD", 0)))
    p.add_argument(
        "--canonical-dir",
        default=os.environ.get(
            "CF_CANONICAL_DIR", "outputs/canonical/p5_canonical_seed42",
        ),
    )
    p.add_argument(
        "--splits-path",
        default=os.environ.get("CF_SPLITS_PATH", "outputs/splits.json"),
    )
    p.add_argument(
        "--residual-csv",
        default=os.environ.get(
            "CF_RESIDUAL_CSV",
            "outputs/canonical/interpretability/residual_per_subject.csv",
        ),
    )
    p.add_argument(
        "--seaad-residual-csv",
        default=os.environ.get("CF_SEAAD_RESIDUAL_CSV", None),
        help=(
            "SEA-AD per-region residual CSV driving the seaad subject-selection "
            "(build_seaad_residual_csv.py output: subject_id, target, prediction, "
            "residual). Default: outputs/replication/seaad/whole_model/"
            "composite_predictions/<region>/residual_per_subject.csv. Ignored for "
            "--cohort=rosmap, which reads --residual-csv."
        ),
    )
    p.add_argument(
        "--input-shuffle",
        choices=(INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS),
        default=os.environ.get("CF_INPUT_SHUFFLE", INPUT_SHUFFLE_NONE),
        help=(
            "Structural-floor arm. The default runs the observed arm and writes to "
            "--out-dir unchanged; every other kind recomputes the SAME search on an "
            "input whose biological structure is destroyed and writes to the sibling "
            "directory <out-dir>_shuffle_<kind>, so the input-driven signal is "
            "observed minus floor. Seeded with the fold index."
        ),
    )
    p.add_argument(
        "--device",
        default=os.environ.get("CF_DEVICE", "cuda:0"),
    )
    p.add_argument(
        "--out-dir",
        default=os.environ.get("CF_OUT_DIR", None),
        help=(
            "Output dir. Default: outputs/canonical/interpretability/counterfactuals "
            "for rosmap, outputs/replication/seaad/whole_model/counterfactuals/<region> "
            "for seaad. Each --target-mode needs its own dir (the filename carries only "
            "the fold); a collision is refused rather than overwritten."
        ),
    )
    p.add_argument(
        "--metadata-path",
        default=os.environ.get("CF_METADATA_PATH", None),
        help=(
            "Override cfg.data.metadata_path (parent dir of metadata.csv). "
            "Required when configs/default.yaml has the sanitized placeholder."
        ),
    )
    p.add_argument(
        "--precomputed-dir",
        default=os.environ.get("CF_PRECOMPUTED_DIR", None),
        help=(
            "Override cfg.data.precomputed_dir. Required when configs/default.yaml "
            "has the sanitized placeholder."
        ),
    )
    p.add_argument("--n-resilient", type=int, default=10)
    p.add_argument("--n-vulnerable", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=1000,
                   help="Inner GD steps per λ attempt.")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--tol", type=float, default=1e-3,
                   help="Convergence tolerance |f(x) - target| <= tol.")
    p.add_argument("--lambda-start", type=float, default=1e-3,
                   help="Initial λ (small = distance-dominant).")
    p.add_argument("--lambda-max", type=float, default=1e3,
                   help="Terminate search when λ exceeds this value.")
    p.add_argument("--lambda-mult", type=float, default=2.0,
                   help="λ multiplier per adaptive step (Wachter: 2.0).")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument(
        "--per-ct-top-k", type=int, default=100,
        help=(
            "Genes per cell type averaged into the BOUNDED per-CT score "
            "`per_ct_topk_mean`, emitted beside the unbounded `per_ct_abs_delta`. The "
            "same count for every cell type, so block magnitude cannot enter through "
            "the term count; the sum it accompanies correlates -0.8396 with ROSMAP mean "
            "expression and -0.8194 with SEA-AD cell count. Clamped to the block width."
        ),
    )
    p.add_argument(
        "--distance", choices=["l2sq", "mad_l1"], default="l2sq",
        help=(
            "Distance term in the Wachter objective. 'l2sq' is the deployed squared L2 "
            "and every deployed counterfactual number is measured under it. 'mad_l1' is "
            "the reference's MAD-weighted L1, which prices each feature's move in its "
            "own dispersion and excludes features that have none."
        ),
    )
    p.add_argument("--target-delta", type=float, default=0.5)
    p.add_argument(
        "--target-mode", choices=["relative", "absolute"], default="relative",
        help=(
            "relative: y_target = y_init ± target_delta (regime-direction; "
            "constant per-subject search difficulty, better for top-K "
            "aggregation). "
            "absolute: y_target = ± target_delta (regime-direction; "
            "variable per-subject difficulty, answers 'how hard to push "
            "THIS subject across the y=0 decision line?')."
        ),
    )
    p.add_argument("--seed", type=int, default=42,
                   help="Manual seed for torch / numpy (recorded in JSON).")
    p.add_argument(
        "--per-subject", action="store_true",
        help=(
            "Use legacy per-subject loop instead of batched API. Used by "
            "cross-validation tests; the batched path is canonical."
        ),
    )
    p.add_argument(
        "--nonnegative", action="store_true",
        help=(
            "Confine the search to the non-negative orthant, which is the region "
            "log1p pseudobulk can occupy. OFF by default: the deployed arms ran "
            "the literal unconstrained Mode-A form, and this is a DIAGNOSTIC arm "
            "against it, not a replacement. It is part of the run identity, so a "
            "projected run cannot write into an unconstrained run's directory."
        ),
    )
    p.add_argument(
        "--on-gpu", action="store_true",
        help=(
            "Keep the batched Mode-A optimizer state on the model's device in "
            "float32 (matching the fp32 model gradient), removing the per-step "
            "CPU<->GPU round-trip of the numpy reference. Same update equations, "
            "clipping, λ ladder, and ragged stop. Only affects the batched path "
            "(ignored under --per-subject). The numpy reference remains the "
            "default."
        ),
    )
    p.add_argument(
        "--record-trajectory", action="store_true",
        help=(
            "If set, record per-subject (lambda, residual_at_end_of_inner_loop) "
            "tuples per λ doubling and serialize them in the per-subject "
            "result dict. Default off to keep the JSON compact."
        ),
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to run the counterfactual search on. 'rosmap' (default) is "
             "the deployed path, byte-unchanged: subjects are selected from the "
             "residual CSV and their PFC slices perturbed. 'seaad' applies the "
             "ROSMAP-trained fold model to a SEA-AD region (requires --region), "
             "selecting subjects by the same top-N-by-residual rule over "
             "--seaad-residual-csv and sourcing their per-donor batches from "
             "build_seaad_region_batch instead of dm.val_dataloader(); the "
             "counterfactual GD, attributed function, and outputs are identical.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to run on (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    return p


def main(args):
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to run "
            "the counterfactual search on, e.g. DFC/MTG/MEC); got --region=None."
        )
    if args.distance == "mad_l1" and args.per_subject:
        raise ValueError(
            "--distance mad_l1 is not available under --per-subject: the legacy "
            "single-subject reference solver minimises the squared L2 only, so the run "
            "would produce squared-L2 counterfactuals in an output labelled mad_l1. Drop "
            "--per-subject to use the batched search, which carries both distances."
        )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    # The arm's directory is derived BEFORE the collision gate below, so a floor arm
    # can never be checked against, or written into, the observed arm's directory.
    out_dir = shuffle_arm_out_dir(_resolve_out_dir(args), args.input_shuffle)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Everything that can fail without the model runs BEFORE the model loads. The
    # selection comes first so ``region`` has ONE source (the selection's existence)
    # for both the output-collision gate and the summary.
    _validate_selection_sizes(args)
    seaad_selection = (
        _select_seaad_donors(args) if args.cohort == "seaad" else None
    )
    region = args.region if seaad_selection is not None else None
    _assert_out_dir_matches_run(out_dir, _run_identity(args, region))

    # Apply seed (P2.4 — actually use --seed instead of leaving it unused).
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(args.fold)
    if args.metadata_path is not None:
        cfg.data.metadata_path = args.metadata_path
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = args.precomputed_dir

    fold_dir = Path(args.canonical_dir) / f"fold{args.fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", args.fold, ckpt_path.name)

    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, args.fold, device,
        collect_val_batches=False,
    )
    # The search differentiates with respect to the INPUT alone and the model is never
    # updated, but the closure calls plain ``.backward()``, which prunes nothing: without
    # this every step computes and accumulates a ``.grad`` for every parameter and throws
    # it away. That is a heavier waste here than on the sibling attribution producers,
    # which call ``autograd.grad(out, inputs=[...])`` and so already prune the parameter
    # edge; there freezing changes only what gets SAVED, here it changes what EXECUTES.
    #
    # Inert: grad-w.r.t.-input and grad-w.r.t.-weight are separate autograd nodes, so
    # dropping the weight edge cannot alter the input gradient the search consumes.
    model.requires_grad_(False)
    dm.batch_size = 1  # per-subject perturbation; avoids flattened-edge-tensor slicing issues.

    # P1.3b: assert deterministic head — Bayesian heads use pyro.sample which
    # is incompatible with the gradient flow this orchestrator relies on.
    assert isinstance(model.encoder.prediction_head, DeterministicPredictionHead), (
        f"CF orchestrator requires a deterministic prediction head; "
        f"got {type(model.encoder.prediction_head).__name__}"
    )

    # NO torch.compile HERE, deliberately. A wrapper used to be installed at this point and
    # it was never entered: every closure builder resolves the raw module first (see
    # _resolve_encoder) and calls that, so dynamo saw no frame. Measured rather than argued,
    # by running main() with the wrapper installed and reading
    # torch._dynamo.utils.counters afterwards: 0 compiled frames, empty counters. It still
    # logged "torch.compile enabled" and still forked the inductor compile-worker pool,
    # which torch.compile spawns eagerly at WRAP time, so the log line and the visible
    # workers both suggested a fused step that did not exist.
    #
    # Making compile actually live means compiling at the boundary the closures call, which
    # is a REASSOCIATING change (Inductor fuses and reorders) and needs a tolerance plus a
    # matched control before any recorded number moves. That is a separate piece of work.

    # Branching on the selection object rather than re-testing args.cohort: it is
    # non-None for exactly the seaad path, so there is no invariant here to drift.
    if seaad_selection is not None:
        # The selection was resolved before the model load (see _select_seaad_donors);
        # here it only has to build the selected donors' batches. dm.val_dataloader()
        # is NOT touched.
        top_res = seaad_selection.top_res
        top_vul = seaad_selection.top_vul
        regime_map = seaad_selection.regime_map
        residual_csv_used = str(seaad_selection.residual_csv)

        subject_batches: list[tuple[str, dict]] = []
        for batch in _seaad_val_batches(
            args, cfg, args.fold,
            cohort=seaad_selection.cohort, donors=top_res + top_vul,
        ):
            sids = list(batch["subject_ids"])
            assert len(sids) == 1, f"expected single-donor seaad batch; got {len(sids)}"
            per = move_batch_to_device(batch, device)
            subject_batches.append((str(sids[0]), per))
    else:
        residual_csv_used = str(args.residual_csv)
        # Residuals for subject selection, restricted to this fold's held-out subjects.
        res_df = _load_residual_csv(args.residual_csv)
        val_subject_ids: set[str] = set()
        for batch in dm.val_dataloader():
            val_subject_ids.update(str(s) for s in batch["subject_ids"])
        top_res, top_vul, regime_map = _select_by_residual(
            res_df, val_subject_ids, args.n_resilient, args.n_vulnerable,
        )
        logger.info(
            "selected %d resilient + %d vulnerable val-fold subjects for CF search",
            len(top_res), len(top_vul),
        )

        subject_batches: list[tuple[str, dict]] = []
        for batch in dm.val_dataloader():
            sids = list(batch["subject_ids"])
            assert len(sids) == 1, f"expected batch_size=1; got {len(sids)}"
            sid_str = str(sids[0])
            if sid_str not in regime_map:
                continue
            per = move_batch_to_device(batch, device)
            subject_batches.append((sid_str, per))

        # Preserve a stable order keyed by selection order in `regime_map` so the
        # JSON has a deterministic per-subject layout independent of dataloader
        # iteration order on this fold.
        target_order = [s for s in (top_res + top_vul) if s in dict(subject_batches)]
        by_sid = dict(subject_batches)
        subject_batches = [(s, by_sid[s]) for s in target_order]

    # STRUCTURAL FLOOR arm, applied where both cohort branches converge so ROSMAP and
    # SEA-AD are treated identically, and seeded with the FOLD INDEX. The support is
    # read from the OBSERVED batches, before the shuffle, and is a property of the
    # selection rather than of the arm, so both arms stamp the same numbers.
    slot_support = region_slot_support(subject_batches)
    # Which slot the search actually perturbs, read the same way the closures read it.
    # The support counts alone cannot answer it: under the deployed multi-slot ROSMAP
    # regime _resolve_region_slot falls back to PFC while several slots carry data.
    slot_perturbed = (
        _resolve_region_slot(subject_batches[0][1]) if subject_batches else None
    )
    subject_batches = apply_cf_input_shuffle(
        subject_batches, args.input_shuffle, fold=args.fold, slot_support=slot_support,
    )

    # Built for the slot the search perturbs and for the subjects it does NOT search.
    # Nothing here runs on the default squared-L2 path, where the distance has no
    # reference population.
    mad_spec = (
        _fold_train_mad(
            args, dm, region_slot=slot_perturbed,
            searched_subject_ids=[sid for sid, _ in subject_batches],
        )
        if args.distance == "mad_l1" and subject_batches
        else None
    )

    if args.per_subject:
        results = _run_per_subject(
            model, subject_batches, regime_map, device, args,
        )
    else:
        results = _run_batched(
            model, subject_batches, regime_map, device, args, mad_spec=mad_spec,
        )

    n_features, pfc_shape = _shape_summary(subject_batches[0][1]) if subject_batches else (None, None)

    # _run_batched / _run_per_subject both return {"results": [...], "__elapsed_min__": ...}.
    results_list = results["results"]
    elapsed_min = results["__elapsed_min__"]
    # Absent on the per-subject path and on an empty selection, where there is no
    # gradient at x_init to derive it from.
    activation = results.get("__lambda_activation__")

    summary = {
        "method": (
            "Wachter et al. 2017 Mode-A literal, adaptive λ doubling"
            + (", projected onto the non-negative orthant" if args.nonnegative else "")
        ),
        # The distance term is the half of this the --distance flag selects, so the
        # string is built from the flag rather than fixed. A hardcoded squared-L2 form
        # would make a mad_l1 artifact state a loss it did not minimise.
        "loss": (
            "L(x, λ) = ‖x - x_init‖² + λ · (f(x) - y_target)²"
            if args.distance == "l2sq"
            else "L(x, λ) = Σ_j |x_j - x_init,j| / MAD_j + λ · (f(x) - y_target)²"
        ),
        "nonnegative": bool(args.nonnegative),
        "target_mode": args.target_mode,
        "cohort": args.cohort,
        "region": region,
        "fold": args.fold,
        "ckpt": str(ckpt_path),
        "n_cell_types": (pfc_shape[-2] if pfc_shape else None),
        # Names for the per-subject ``per_ct_abs_delta`` vectors, so a consumer
        # aligns by NAME rather than trusting a positional convention.
        "cell_types": (list(CELL_TYPE_ORDER[: pfc_shape[-2]]) if pfc_shape else None),
        "n_features_per_subject": n_features,
        "pfc_shape": list(pfc_shape) if pfc_shape else None,
        "n_subjects_processed": len(results_list),
        "n_resilient_targeted": len(top_res),
        "n_vulnerable_targeted": len(top_vul),
        "residual_csv": residual_csv_used,
        "regime_definition": _REGIME_DEFINITION,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "tol": args.tol,
        "lambda_start": args.lambda_start,
        "lambda_max": args.lambda_max,
        "lambda_mult": args.lambda_mult,
        "target_delta": args.target_delta,
        "top_k_per_subject": args.top_k,
        # The k behind `per_ct_topk_mean`. NOT part of the run identity: it changes no
        # search and leaves `per_ct_abs_delta` untouched, so two runs differing only in
        # this value are the same experiment. It is recorded because the bounded score's
        # VALUE depends on it, and a consumer reading that field otherwise cannot tell
        # which k produced the number it is comparing.
        "per_ct_top_k": args.per_ct_top_k,
        # All four are emitted UNCONDITIONALLY, as null on the squared-L2 path, so a
        # missing key and a null key mean different things: missing says the artifact
        # predates the field, null says the run recorded that it does not apply. A
        # consumer cannot recover the excluded count from the delta array, because an
        # excluded feature and a feature the search declined to move both read as
        # exactly 0.0 there.
        "distance": args.distance,
        "n_features_perturbable": (
            None if mad_spec is None else int(mad_spec.perturbable.sum())
        ),
        "n_features_excluded_zero_mad": (
            None if mad_spec is None else int((~mad_spec.perturbable).sum())
        ),
        "mad_reference": (
            "fold_train_subjects" if args.distance == "mad_l1" else None
        ),
        # The λ at which each subject's first coordinate can clear the mad_l1 proximal
        # threshold, emitted under the same unconditional rule as the four fields above.
        # A reader needs it even when the run proceeds: it says how much of the λ ladder
        # the search could actually use, which nothing else in the artifact records. A
        # null ENTRY inside the per-subject list is a subject no λ moves at all (its
        # initial residual, or its whole masked gradient, is zero), which is an infinite
        # activating λ and has no JSON number.
        "lambda_activate_per_subject": (
            None if activation is None
            else [_finite_or_none(v) for v in activation.per_subject]
        ),
        "lambda_activate_min": (
            None if activation is None
            else _finite_or_none(np.min(activation.per_subject))
        ),
        "lambda_activate_n_inert": (
            None if activation is None else int(activation.n_inert)
        ),
        "seed": args.seed,
        **shuffle_stamps(args.input_shuffle),
        # A list of records, not an int-keyed dict: json.dumps stringifies int keys, so a
        # consumer indexing by slot number would KeyError on the round-trip.
        "region_slot_support": [
            {"region_slot": s, "n_donors": n} for s, n in slot_support.items()
        ],
        "region_slot_perturbed": slot_perturbed,
        "region_shuffle_scheme": (
            None if args.input_shuffle == INPUT_SHUFFLE_NONE
            else CF_REGION_SHUFFLE_SCHEME
        ),
        "shuffled_inputs": (
            [] if args.input_shuffle == INPUT_SHUFFLE_NONE else list(CF_SHUFFLED_INPUTS)
        ),
        "elapsed_min": elapsed_min,
        **config_provenance(args.config, cfg),
        "git_commit": git_sha(_WORKTREE_ROOT),
        "results": results_list,
    }
    out_path = out_dir / f"counterfactuals_fold{args.fold}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s (%.1f min total)", out_path, summary["elapsed_min"],
    )

    # Sidecar: the PRE-REDUCTION perturbations, one row per subject.
    #
    # Every per-cell-type score here is a lossy reduction of this array, and the json
    # keeps only the 50 largest single features of 148335 with no cell-type label, so no
    # per-cell-type quantity can be rebuilt from what is written above. Adding one
    # bounded reduction therefore cost a full re-run of a search whose result was already
    # known, and any future reduction would cost another. At float32 this is about 12 MB
    # per fold against roughly 4.5 GPU-hours, so it is written unconditionally.
    deltas = results.get("__deltas__") or []
    if deltas:
        npz_path = out_dir / f"counterfactual_perturbations_fold{args.fold}.npz"
        np.savez_compressed(
            npz_path,
            delta=np.stack(deltas),
            subject_ids=np.asarray([r["subject_id"] for r in results_list], dtype=object),
            n_cell_types=np.asarray(summary["n_cell_types"]),
            per_ct_top_k=np.asarray(args.per_ct_top_k),
        )
        logger.info("wrote %s (%d subjects x %d features)", npz_path, *np.stack(deltas).shape)
    return 0


def _shape_summary(template_batch: dict) -> tuple[int, tuple[int, int, int]]:
    """Compute (n_features, pfc_shape) for the JSON summary."""
    rp = template_batch["region_pseudobulk"]
    _, _, n_ct, n_gene = rp.shape
    pfc_shape = (1, n_ct, n_gene)
    return int(n_ct * n_gene), pfc_shape


def _build_target_y(y_init: float, regime: str, args) -> float:
    """Translate (regime, args.target_mode) → numeric target_y."""
    if args.target_mode == "absolute":
        return -args.target_delta if regime == "resilient" else args.target_delta
    return y_init - args.target_delta if regime == "resilient" else y_init + args.target_delta


def _per_ct_abs_delta(cf, n_ct: int, n_gene: int) -> list[float]:
    """Total absolute perturbation within each cell type's gene block, length ``n_ct``.

    The optimized vector is the flattened ``(n_ct, n_gene)`` region slice, so cell type
    c owns positions ``[c * n_gene, (c + 1) * n_gene)``.

    This is DENSE by design. ``top_k_features`` retains 50 of 148335 positions (0.034%)
    and is a diagnostic of the largest single features, not a per-cell-type vector: on
    the deployed ROSMAP fold-0 artifacts those 50 touch only 20 of the 31 cell types and
    11 cell types appear for no subject at all. A per-CT score derived from it would give
    a third of the vector a structural zero that reports the truncation rather than the
    biology. 31 floats per subject costs nothing and is what
    ``transport_concordance.counterfactual_per_ct_scores`` reads.

    Emitted for EVERY subject, converged or not: the perturbation is defined either way,
    and gating it on ``success`` would make the vector's donor support depend on a target
    magnitude that is itself model-scale dependent.
    """
    delta = np.abs(cf.x_cf - cf.x_init)
    if delta.size != n_ct * n_gene:
        raise ValueError(
            f"perturbation has {delta.size} entries against a {n_ct}x{n_gene} region "
            "slice; the per-cell-type blocking would be misaligned"
        )
    return [float(v) for v in delta.reshape(n_ct, n_gene).sum(axis=1)]


def _per_ct_topk_mean(cf, n_ct: int, n_gene: int, k: int) -> list[float]:
    """Mean of the ``k`` largest ``|x_cf - x_init|`` within each cell type's gene block.

    A BOUNDED companion to :func:`_per_ct_abs_delta`, emitted beside it rather than
    replacing it. The unbounded sum runs over every gene in the block, so it inherits the
    magnitude of what it sums: measured Spearman -0.8396 against ROSMAP mean expression
    and -0.8194 against SEA-AD cell count, which makes a cross-cohort "the pattern
    transports" result true by construction. Averaging a FIXED count per cell type gives
    every cell type the same number of terms, so block magnitude cannot enter through the
    term count.

    ``k`` is the same for every cell type by design. Taking a per-cell-type ``k`` (a
    quantile, say) would reintroduce exactly the dependence this removes.

    Both fields are emitted because the choice of reduction is a live question and a
    convention that is invisible to its consumers is how the sum went unexamined. The
    sum stays the field ``transport_concordance.counterfactual_per_ct_scores`` reads, so
    adding this changes no existing number.

    Raises
    ------
    ValueError
        If the perturbation does not match ``n_ct * n_gene``, or if ``k`` is not in
        ``[1, n_gene]``.
    """
    if not 1 <= k <= n_gene:
        raise ValueError(
            f"k must be in [1, {n_gene}] to index a cell type's gene block; got {k}"
        )
    delta = np.abs(cf.x_cf - cf.x_init)
    if delta.size != n_ct * n_gene:
        raise ValueError(
            f"perturbation has {delta.size} entries against a {n_ct}x{n_gene} region "
            "slice; the per-cell-type blocking would be misaligned"
        )
    block = delta.reshape(n_ct, n_gene)
    # -k pivot puts the k largest in the tail of each row; their order does not matter.
    topk = np.partition(block, n_gene - k, axis=1)[:, n_gene - k:]
    return [float(v) for v in topk.mean(axis=1)]


def _make_top_k(cf, top_k: int) -> list[dict]:
    delta = np.abs(cf.x_cf - cf.x_init)
    top_k_idx = np.argsort(delta)[::-1][:top_k]
    return [
        {
            "feature_idx": int(i),
            "abs_delta": float(delta[i]),
            "x_init": float(cf.x_init[i]),
            "x_cf": float(cf.x_cf[i]),
        }
        for i in top_k_idx
    ]


def _run_per_subject(
    model, subject_batches, regime_map, device, args,
) -> dict:
    """Legacy single-subject loop. Used for cross-validation only."""
    results: list[dict] = []
    # Pre-reduction perturbations, kept so a future per-cell-type reduction never
    # needs another multi-hour search. The json retains only the 50 largest single
    # features of 148335, which cannot rebuild any per-cell-type quantity.
    deltas: list[np.ndarray] = []
    t0 = time.time()
    for idx, (sid, template_batch) in enumerate(subject_batches):
        if "region_pseudobulk" not in template_batch or template_batch["region_pseudobulk"] is None:
            logger.warning("subject %s: no region_pseudobulk; skipping", sid)
            continue
        region_slot = _resolve_region_slot(template_batch)
        f, grad_f, f_and_grad, _n_features, _pfc_shape = _build_pfc_only_closures(
            model, template_batch, device, region_slot=region_slot,
        )
        # (1, n_ct, n_gene) here; the batched runner's is (n_ct, n_gene).
        n_ct, n_gene = _pfc_shape[-2], _pfc_shape[-1]
        x_init = (
            template_batch["region_pseudobulk"][:, region_slot, :, :]
            .detach().cpu().numpy().reshape(-1).astype(np.float64)
        )
        y_init = f(x_init)
        regime = regime_map[sid]
        target_y = _build_target_y(y_init, regime, args)
        t_s = time.time()
        cf = find_counterfactual_mode_a_adaptive(
            f, grad_f, x_init, target_y,
            lr=args.lr, max_steps=args.max_steps, tol=args.tol,
            lambda_start=args.lambda_start, lambda_max=args.lambda_max,
            lambda_mult=args.lambda_mult,
            nonnegative=args.nonnegative,
            f_and_grad=f_and_grad,
            record_trajectory=args.record_trajectory,
        )
        # P2.2: emit ``gap`` and ``lambda_max_attempted`` alongside the legacy
        # ``lambda_used`` for downstream compat.
        result_dict = {
            "subject_id": sid,
            "regime": regime,
            "y_init": cf.y_init,
            "y_cf": cf.y_cf,
            "target_y": cf.target_y,
            "success": cf.success,
            "n_steps_used": cf.n_steps_used,
            "l2_distance": cf.l2_distance,
            "lambda_used": cf.lambda_best,
            "lambda_best": cf.lambda_best,
            "lambda_max_attempted": cf.lambda_max_attempted,
            "gap": cf.gap,
            "elapsed_s": round(time.time() - t_s, 1),
            "top_k_features": _make_top_k(cf, args.top_k),
            "per_ct_abs_delta": _per_ct_abs_delta(cf, n_ct, n_gene),
            "per_ct_topk_mean": _per_ct_topk_mean(
                cf, n_ct, n_gene, min(args.per_ct_top_k, n_gene)
            ),
        }
        if args.record_trajectory:
            # list of (lam, residual_at_end_of_inner_loop) per λ doubling
            result_dict["trajectory"] = [
                [float(lam), float(res)] for (lam, res) in cf.trajectory
            ]
        results.append(result_dict)
        deltas.append(np.asarray(cf.x_cf - cf.x_init, dtype=np.float32))
        logger.info(
            "[%d/%d] %s (%s): y=%+.3f -> %+.3f (target %+.3f), "
            "steps=%d, L2=%.3g, lam=%.3g, gap=%.3g, success=%s, t=%.1fs",
            idx + 1, len(subject_batches), sid, regime,
            cf.y_init, cf.y_cf, cf.target_y, cf.n_steps_used,
            cf.l2_distance, cf.lambda_best, cf.gap, cf.success,
            results[-1]["elapsed_s"],
        )
    return {
        "results": results,
        "__elapsed_min__": round((time.time() - t0) / 60, 2),
        "__deltas__": deltas,
    }


def _run_batched(
    model, subject_batches, regime_map, device, args, mad_spec=None,
) -> dict:
    """Canonical batched path: ONE forward+backward per CF inner-loop step.

    P1.2 — drives ``find_counterfactual_mode_a_adaptive_batch`` with a single
    batched closure that processes all B subjects in a single forward+backward.

    ``mad_spec`` carries the dispersion metric for ``--distance mad_l1`` and is None on
    the squared-L2 path. It is checked against the region slot resolved HERE rather than
    trusted, because the two are resolved from different objects: the caller reads one
    subject's batch and this reads the merged one.
    """
    if not subject_batches:
        return {"results": [], "__elapsed_min__": 0.0, "__deltas__": []}

    # Merge per-subject batches into one batched dict.
    per_subject_dicts = [b for _, b in subject_batches]
    sids_ordered = [sid for sid, _ in subject_batches]
    merged = _stack_subject_batches(per_subject_dicts)
    # Ensure all tensors live on `device`. _stack_subject_batches preserves the
    # input tensors' devices; per-subject batches were already moved to device
    # at collection time, so merged inherits that placement.

    rp = merged["region_pseudobulk"]
    B = rp.shape[0]
    region_slot = _resolve_region_slot(merged)
    distance_kwargs = _distance_kwargs(args, mad_spec, region_slot)

    if getattr(args, "on_gpu", False):
        # On-device path: optimizer state stays on `device` in float32; no
        # per-step CPU<->GPU round-trip. Same math as the numpy reference.
        f_and_grad_batch_torch, _n_features, pfc_shape = (
            _build_batched_pfc_only_closure_torch(
                model, merged, device, region_slot=region_slot,
            )
        )
        # Initial x as a [B, n_features] float32 tensor on device.
        x_init_t = (
            rp[:, region_slot, :, :].detach().reshape(B, -1).to(torch.float32)
        )
        # Initial y: ONE batched forward to determine relative-mode targets. Its
        # GRADIENT is the other half of the mad_l1 pre-flight check below, so it is
        # kept rather than discarded and the check costs no evaluation of its own.
        xt0 = x_init_t.clone().requires_grad_(True)
        y_init_t, g_init_t = f_and_grad_batch_torch(xt0)
        y_init_np = y_init_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
        target_y_batch = np.zeros(B, dtype=np.float64)
        for i, sid in enumerate(sids_ordered):
            target_y_batch[i] = _build_target_y(
                float(y_init_np[i]), regime_map[sid], args,
            )
        activation = _check_lambda_activation(
            args, mad_spec,
            g_init=g_init_t.detach().cpu().numpy().astype(np.float64),
            residual_init=y_init_np - target_y_batch,
            subject_ids=sids_ordered,
        )
        t0 = time.time()
        logger.info(
            "starting batched CF search (on-GPU fp32): B=%d, n_features=%d, "
            "max_steps=%d, lambda in [%.3g, %.3g]",
            B, _n_features, args.max_steps, args.lambda_start, args.lambda_max,
        )
        cf_results = find_counterfactual_mode_a_adaptive_batch_torch(
            f_and_grad_batch_torch,
            x_init_t,
            torch.from_numpy(target_y_batch).to(device),
            device=device,
            lr=args.lr, max_steps=args.max_steps, tol=args.tol,
            lambda_start=args.lambda_start, lambda_max=args.lambda_max,
            lambda_mult=args.lambda_mult,
            **distance_kwargs,
            nonnegative=args.nonnegative,
            record_trajectory=args.record_trajectory,
            progress_cb=lambda s, _t0=t0: logger.info(
                "CF lambda=%.4g: %d/%d converged, |residual| mean %.4g max %.4g, %.1f min elapsed",
                s["lam"], s["n_converged"], s["n_total"],
                s["mean_abs_residual"], s["max_abs_residual"],
                (time.time() - _t0) / 60,
            ),
        )
        elapsed_min = round((time.time() - t0) / 60, 2)
        logger.info("batched CF search complete (on-GPU): %.1f min", elapsed_min)
    else:
        f_and_grad_batch, _n_features, pfc_shape = _build_batched_pfc_only_closure(
            model, merged, device, region_slot=region_slot,
        )

        # Initial x: each subject's active-slot slice flattened. Stack into
        # [B, n_features].
        x_init_batch = (
            rp[:, region_slot, :, :]
            .detach().cpu().numpy().reshape(B, -1).astype(np.float64)
        )

        # Initial y: ONE batched forward to determine relative-mode targets.
        # We call f_and_grad_batch directly (it manages its own requires_grad
        # via the closure-internal leaf buffer). This y_init is then re-derived
        # inside find_counterfactual_mode_a_adaptive_batch's first invocation,
        # which is fine — both calls are at the same x_init so the model is
        # bit-identical and only one inner-loop step's worth of work is wasted.
        # The GRADIENT this returns is the other half of the mad_l1 pre-flight
        # check below, so it is kept rather than discarded and that check costs
        # no evaluation of its own.
        y_init_batch, g_init_batch = f_and_grad_batch(x_init_batch)

        target_y_batch = np.zeros(B, dtype=np.float64)
        for i, sid in enumerate(sids_ordered):
            target_y_batch[i] = _build_target_y(
                float(y_init_batch[i]), regime_map[sid], args,
            )

        activation = _check_lambda_activation(
            args, mad_spec, g_init=g_init_batch,
            residual_init=y_init_batch - target_y_batch,
            subject_ids=sids_ordered,
        )

        t0 = time.time()
        logger.info(
            "starting batched CF search: B=%d, n_features=%d, max_steps=%d, "
            "lambda in [%.3g, %.3g]",
            B, _n_features, args.max_steps, args.lambda_start, args.lambda_max,
        )
        cf_results = find_counterfactual_mode_a_adaptive_batch(
            f_and_grad_batch, x_init_batch, target_y_batch,
            lr=args.lr, max_steps=args.max_steps, tol=args.tol,
            lambda_start=args.lambda_start, lambda_max=args.lambda_max,
            lambda_mult=args.lambda_mult,
            **distance_kwargs,
            nonnegative=args.nonnegative,
            record_trajectory=args.record_trajectory,
            progress_cb=lambda s, _t0=t0: logger.info(
                "CF lambda=%.4g: %d/%d converged, |residual| mean %.4g max %.4g, %.1f min elapsed",
                s["lam"], s["n_converged"], s["n_total"],
                s["mean_abs_residual"], s["max_abs_residual"],
                (time.time() - _t0) / 60,
            ),
        )
        elapsed_min = round((time.time() - t0) / 60, 2)
        logger.info("batched CF search complete: %.1f min", elapsed_min)

    # Both batched closures return a PER-SUBJECT (n_ct, n_gene), unlike the
    # per-subject closure's leading-1 shape, so the last two axes are read in both.
    n_ct, n_gene = pfc_shape[-2], pfc_shape[-1]
    results: list[dict] = []
    # Pre-reduction perturbations, kept so a future per-cell-type reduction never
    # needs another multi-hour search. The json retains only the 50 largest single
    # features of 148335, which cannot rebuild any per-cell-type quantity.
    deltas: list[np.ndarray] = []
    for i, cf in enumerate(cf_results):
        sid = sids_ordered[i]
        regime = regime_map[sid]
        result_dict = {
            "subject_id": sid,
            "regime": regime,
            "y_init": cf.y_init,
            "y_cf": cf.y_cf,
            "target_y": cf.target_y,
            "success": cf.success,
            "n_steps_used": cf.n_steps_used,
            "l2_distance": cf.l2_distance,
            # The distance the search was actually steering under --distance mad_l1,
            # and the size of the feature space it ran in. Null on the squared-L2 path,
            # where l2_distance is the minimised quantity and every feature is movable.
            # Emitted beside l2_distance rather than in place of it so both runs report
            # the same fields and a reader can tell which one was being minimised.
            "mad_l1_distance": cf.mad_l1_distance,
            "n_features_perturbable": cf.n_features_perturbable,
            "lambda_used": cf.lambda_best,
            "lambda_best": cf.lambda_best,
            "lambda_max_attempted": cf.lambda_max_attempted,
            "gap": cf.gap,
            "elapsed_s": None,  # batched: per-subject wall time not separable
            "top_k_features": _make_top_k(cf, args.top_k),
            "per_ct_abs_delta": _per_ct_abs_delta(cf, n_ct, n_gene),
            "per_ct_topk_mean": _per_ct_topk_mean(
                cf, n_ct, n_gene, min(args.per_ct_top_k, n_gene)
            ),
        }
        if args.record_trajectory:
            # list of (lam, residual_at_end_of_inner_loop) per λ doubling
            result_dict["trajectory"] = [
                [float(lam), float(res)] for (lam, res) in cf.trajectory
            ]
        results.append(result_dict)
        deltas.append(np.asarray(cf.x_cf - cf.x_init, dtype=np.float32))
        logger.info(
            "[%d/%d] %s (%s): y=%+.3f -> %+.3f (target %+.3f), "
            "steps=%d, L2=%.3g, lam=%.3g, gap=%.3g, success=%s",
            i + 1, len(cf_results), sid, regime,
            cf.y_init, cf.y_cf, cf.target_y, cf.n_steps_used,
            cf.l2_distance, cf.lambda_best, cf.gap, cf.success,
        )
    return {
        "results": results,
        "__elapsed_min__": elapsed_min,
        "__deltas__": deltas,
        "__lambda_activation__": activation,
    }


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
