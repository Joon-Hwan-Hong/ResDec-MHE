"""GPU integration of AttnLRP / GMAR / GAF for ResDec-MHE pathology-stratified attention.

For each canonical fold checkpoint, runs forward + backward to obtain per-subject
attention weights and gradients on the PathologyStratifiedAttention layer, then
applies AttnLRP / GMAR / GAF reference implementations from
``src/analysis/attention_attribution.py`` to produce per-CT relevance scores.

On ``--cohort rosmap`` the 5 folds PARTITION the cohort, so concatenating them
yields one out-of-fold row per subject and that order is the published property. On
``--cohort seaad`` every ROSMAP-trained fold model attributes the FULL SEA-AD
roster, so the rows are collapsed to one per donor by
``fold_ensemble.collapse_or_concat`` and come out ordered by donor id.

How attention is put into the autograd graph
--------------------------------------------
``PathologyStratifiedAttention`` carries a supported in-graph branch, selected by
its ``compute_attention_with_grad`` flag: it computes the attention weights with
an explicit einsum + softmax and derives ``attended`` from those weights, so both
share one node and a gradient taken on the weights reaches the head. The default
fast path instead runs SDPA and re-derives the weights under ``torch.no_grad()``,
which no gradient can traverse. This producer therefore sets the flag on the
loaded module and calls the module's own forward; the only thing that branch does
not hand back is the softmax INPUT, which AttnLRP's rule needs, so the scores are
captured off the softmax call itself (:class:`_SoftmaxInputCapture`).

Output under ``--out-dir``:
  - per_subject_attribution.npz       — keys: subject_ids [N], attnlrp [N, C],
                                          gmar [N, C], gaf_af [N, C], gaf_gf [N, C],
                                          gaf_agf [N, C], fold [N], plus the seaad-only
                                          n_folds_ensembled / folds_ensembled
  - attention_attribution_summary.json
                                      — per-CT mean importance per method;
                                          rank-1 CT per method; cross-method top-5,
                                          with the run's cohort, region, arm and
                                          fold-roster stamps
  - attention_attribution_summary_absfirst.json
                                      — SEA-AD only: the same summary over the
                                          abs-first collapse (see main)

SEA-AD encoder chunking (``--seaad-encoder-chunk``, SEA-AD only): a region roster is
attributed as one attention and head call over every donor, and the encoder branches
that feed it are the memory cost. The flag runs those branches one donor-chunk at a
time and concatenates the result, which bounds the peak without touching the head's
co-batch context. The size is stamped into the SEA-AD summary as
``encoder_chunk_size``; see :func:`attention_forward_backward` for which half of the
seam is splittable and why.

Structural floor (``--input-shuffle``): the same attribution recomputed on an input
whose biological structure is destroyed and whose stated marginal is preserved, seeded
with the fold index. A floor arm writes to the SIBLING directory
``<out-dir>_shuffle_<kind>``, leaving the observed arm's path and streaming profile
untouched, and stamps its kind and seed rule into the summary so a consumer can tell
the arms apart from their content.

An ``--out-dir`` that is a direct child of ``outputs/canonical/interpretability/``
is REFUSED unless ``--allow-canonical-overwrite`` is passed, and an out-dir already
holding either file is refused unless ``--allow-overwrite`` is.

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/run_attention_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/attention_attribution \\
        --allow-canonical-overwrite
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.overrides import TorchFunctionMode
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.attention_attribution import attnlrp_softmax
from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.fold_ensemble import (
    ABSFIRST_ESTIMAND,
    PRIMARY_ESTIMAND,
    FoldRows,
    average_rows_over_folds,
    collapse_or_concat,
    stamp_fold_ensemble,
)
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
    stamp_provenance,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.utils.cell_types import pad_cell_type_names
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    SeaadRegionBatches,
    apply_input_shuffle,
    rosmap_val_loader,
    seaad_encoder_chunk_size,
    shuffle_arm_out_dir,
    shuffle_stamps,
    split_donor_chunks,
    stamp_encoder_chunk,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load("configs/default.yaml") convention). Only read on the
# ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# The five per-cell-type readouts this producer emits, named once so the fold loop,
# the fold reduction and the summary cannot disagree on which arrays exist. AttnLRP
# is the only SIGNED one; the other four are non-negative by construction.
READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")

# The artifacts THIS producer writes, and therefore the ones whose presence in the
# out-dir means a previous run is about to be clobbered. The ``_absfirst`` summary is
# written on the seaad path only, and it is listed because it is a complete artifact
# in its own right rather than something derived from the two beside it.
SUMMARY_FILENAME = "attention_attribution_summary.json"
ABSFIRST_SUMMARY_FILENAME = "attention_attribution_summary_absfirst.json"
OUTPUT_FILENAMES = (
    "per_subject_attribution.npz",
    SUMMARY_FILENAME,
    ABSFIRST_SUMMARY_FILENAME,
)

logger = logging.getLogger(__name__)


def _route_region_pseudobulk_per_row(
    pseudobulk: torch.Tensor, batch_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``region_pseudobulk``/``region_mask`` from ``pseudobulk``, per donor row.

    Each row lands in its OWN active slot, read from ``batch_mask`` when EVERY row
    has exactly one active slot (SEA-AD's single-region-per-batch regime: a
    region's real native anatomical slot, e.g. EC for MEC/LEC). Falls back to
    ``PFC_REGION_IDX`` for every row when ``batch_mask`` is ``None`` or ANY row has
    zero/multiple active slots (the deployed multi-region ROSMAP regime) --
    byte-identical to the original PFC-only reconstruction in that case.
    """
    B, n_ct, n_genes = pseudobulk.shape
    device, dtype = pseudobulk.device, pseudobulk.dtype
    region_pseudobulk = torch.zeros(B, N_REGIONS, n_ct, n_genes, device=device, dtype=dtype)
    region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool, device=device)
    if torch.is_tensor(batch_mask) and bool(torch.all(batch_mask.sum(dim=1) == 1).item()):
        rows = torch.arange(B, device=device)
        slots = batch_mask.long().argmax(dim=1)
        region_pseudobulk[rows, slots, :, :] = pseudobulk
        region_mask[rows, slots] = True
    else:
        region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
        region_mask[:, PFC_REGION_IDX] = True
    return region_pseudobulk, region_mask


class _SoftmaxInputCapture(TorchFunctionMode):
    """Record the argument every ``softmax`` call inside the context is applied to.

    AttnLRP's softmax rule needs the softmax INPUT, and the attention module returns
    only its output. Recomputing the scores here from the module's projections would
    put a second copy of the score expression in this file, which is exactly what
    goes stale when the module changes; intercepting the call records the tensor the
    module itself passed, so there is no second copy to drift.

    A torch-function mode is disabled while it is servicing a call, so a functional
    ``softmax`` that dispatches to the tensor method is recorded once rather than
    twice. :meth:`only` therefore refuses anything but exactly one call, which is
    what a single-layer, single-query attention makes: more than one means the
    context wrapped more than the attention module.
    """

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if getattr(func, "__name__", None) == "softmax" and args:
            self.inputs.append(args[0])
        return func(*args, **kwargs)

    def only(self) -> torch.Tensor:
        """The single recorded softmax input."""
        if len(self.inputs) != 1:
            raise RuntimeError(
                f"expected exactly one softmax call inside the attention forward, "
                f"recorded {len(self.inputs)}"
            )
        return self.inputs[0]


def _roster_cell_type_mask(parts: list[torch.Tensor | None]) -> torch.Tensor | None:
    """The whole-roster ``cell_type_mask`` from one per-donor-chunk mask each.

    A mask is a dense per-donor-row tensor ``[B, n_cell_types]``, so the roster's mask
    is the chunks' concatenation along the batch axis, in chunk order. A single chunk
    returns its own mask unchanged rather than a copy of it.

    A mask present on some chunks and absent on others is REFUSED. Concatenating the
    present ones would silently shorten the mask against the roster's row count, and
    substituting an all-active mask for the absent ones would attribute over cell types
    a donor does not have. Both are complete, plausible, wrong attributions.
    """
    if len(parts) == 1:
        return parts[0]
    present = [p is not None for p in parts]
    if not any(present):
        return None
    if not all(present):
        absent = [i for i, p in enumerate(present) if not p]
        raise ValueError(
            f"cell_type_mask is present on some donor chunks and absent on chunk(s) "
            f"{absent} of {len(parts)}; the roster mask cannot be assembled from a "
            "partial set without either shortening it or inventing active cell types."
        )
    return torch.cat(parts, dim=0)


def attention_forward_backward(
    model, kwargs: dict | Iterable[dict],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention weights, ``d prediction / d A`` and the softmax scores for one roster.

    The encoder branches run under ``torch.no_grad``, so the fused representation and
    the pathology embedding enter attention as constants. The gradient is unaffected:
    the backward path of the returned gradient is
    ``prediction -> head -> out_proj -> einsum(A, V) -> A``, which never enters the
    encoder, so the branches contribute activations to a graph nothing differentiates.
    They dominate that graph's size (the 3-layer HGT over a whole-roster batch), so
    excluding them is the difference between a SEA-AD region fitting on one card and
    not.

    ONE HALF OF THE SEAM IS SPLITTABLE AND THE OTHER IS NOT, and the asymmetry is the
    gradient path, not memory.

    The ATTENTION and HEAD calls are made ONCE over the whole roster and cannot be
    split. ``NPTStage`` attends over the BATCH axis, so a subject's latent depends on
    the subjects co-batched with it, and re-chunking there would change the attributed
    function itself and with it the comparability to the other whole-model
    attributions.

    The ENCODER can be, and ``kwargs`` is therefore either one whole-roster mapping or
    an iterable of donor-chunk mappings whose concatenation is the roster. Nothing
    inside the branches is differentiated and they run under ``no_grad``, so no chunk's
    activations are retained for a backward: the live set is one chunk's worth and the
    peak scales with the chunk size rather than with the roster. Gradient
    checkpointing, which a chunked encoder inside an autograd graph needs to bound
    anything, would recompute a forward whose activations are already not being kept.

    Splitting the encoder is not bit-exact and is not claimed to be. It is the same
    mathematics in a different order: ``CellTransformer`` pads to each chunk's own
    maximum cell count, the batched einsums reduce in a batch-size-dependent order, and
    CUDA ``scatter_add_`` accumulates by atomic add in undefined order. On the per-CT
    estimand the summary ranks, the two are indistinguishable, and the chunk size is
    stamped into the SEA-AD summary (``encoder_chunk_size``) so an artifact can say
    which chunking produced it.

    Returns
    -------
    (A, grad_A, scores)
        Each ``[B, n_heads, n_cell_types]`` and detached, with ``B`` the roster.
    """
    pa = model.encoder.pathology_attention
    if not getattr(pa, "compute_attention_with_grad", False):
        raise ValueError(
            "pathology_attention.compute_attention_with_grad is False, so the module "
            "takes its SDPA fast path and re-derives the attention weights under "
            "torch.no_grad(); a gradient cannot be taken on them. Set the flag before "
            "attributing."
        )
    chunks = [kwargs] if isinstance(kwargs, dict) else kwargs
    fused_parts: list[torch.Tensor] = []
    path_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor | None] = []
    with torch.no_grad():
        for chunk in chunks:
            branches = model.encoder.forward_fusion_only(**chunk)
            fused_parts.append(branches["fused"])
            path_parts.append(branches["path_emb"])
            mask_parts.append(chunk.get("cell_type_mask"))
            # Drop this chunk's encoder inputs and intermediates before the next chunk
            # allocates its own, which is the whole of what the split buys.
            del branches, chunk
    fused = fused_parts[0] if len(fused_parts) == 1 else torch.cat(fused_parts, dim=0)
    path_emb = path_parts[0] if len(path_parts) == 1 else torch.cat(path_parts, dim=0)
    cell_type_mask = _roster_cell_type_mask(mask_parts)
    # Nothing below the encoder reads an encoder INPUT, so every reference to one is
    # dropped here. Both names are needed: on the mapping path ``chunks`` is a list
    # holding ``kwargs``, and on the streaming path it IS ``kwargs``, the now-exhausted
    # generator. Left bound, a whole-roster batch stays resident through attention, the
    # head and the backward.
    del fused_parts, path_parts, mask_parts, chunks, kwargs

    with torch.enable_grad(), _SoftmaxInputCapture() as capture:
        attended, A = pa(
            fused, path_emb,
            cell_type_mask=cell_type_mask,
            return_attention_weights=True,
        )
    scores = capture.only()
    with torch.enable_grad():
        metadata = torch.zeros(
            fused.shape[0], model._d_metadata,
            device=attended.device, dtype=attended.dtype,
        )
        scalar = model.head(attended, metadata)["prediction"].sum()
    grad_A = torch.autograd.grad(scalar, A, retain_graph=False)[0]
    return A.detach(), grad_A.detach(), scores.detach()


def _per_subject_attribution(
    A: np.ndarray,        # [H, C]   softmax outputs
    grad_A: np.ndarray,   # [H, C]   d output / d A
    scores: np.ndarray,   # [H, C]   pre-softmax scores
) -> dict[str, np.ndarray]:
    """Return per-CT vectors for AttnLRP (softmax rule), GMAR (L2 head weights),
    and GAF (AF / GF / AGF information-tensor variants).

    Outputs are 1D arrays of length C (one entry per cell type).
    """
    H = A.shape[0]
    # Clamp -inf scores at masked CTs (attn_bias = -inf for absent cell types
    # or -1e9 for fully-masked subjects). These positions have A=0 and grad=0
    # by construction; -inf * 0 = NaN in IEEE float, so we replace -inf with 0
    # before AttnLRP. The relevance at those positions stays 0.
    scores_safe = np.where(np.isfinite(scores), scores, 0.0)
    # AttnLRP: R^l = A * grad_A (canonical relevance of softmax output);
    # propagate through softmax to scores: R^{l-1}_i = x_i (R^l_i - s_i Σ_j R^l_j)
    R_l = A * grad_A  # [H, C]
    R_input = attnlrp_softmax(R_l, A, scores_safe)  # [H, C]
    # Force masked positions (where A is at-or-near zero across all heads) to
    # 0 relevance. Threshold 1e-10 is robust to float32 underflow of
    # softmax(-inf) ≈ subnormal vs exact 0; both should be treated as masked.
    R_input = np.where(A < 1e-10, 0.0, R_input)
    attnlrp_per_ct = R_input.mean(axis=0)  # mean over heads → [C]

    # GMAR Algorithm 1 (L2 norm) — DEVIATION from literal Algorithm 1 noted:
    # The literal GMAR algorithm operates on the full multi-token attention
    # matrix [H, N, N] and applies a weighted rollout across L layers. Here
    # we have a single-query attention [H, C] (pathology query attending over
    # C cell types) and only ONE attention layer (PathologyStratifiedAttention),
    # so the rollout step degenerates to identity and we apply only the
    # gradient-based per-head L2 weighting + weighted-mean across heads.
    # Output is therefore "GMAR-style head-weighted attention" (single-query,
    # single-layer adaptation), NOT literal Algorithm 1. Same per-head L2
    # weighting as the paper; only the rollout step is simplified-by-degeneracy.
    per_head_l2 = np.sqrt(np.sum(grad_A ** 2, axis=-1))  # [H]
    denom = per_head_l2.sum()
    w_h = per_head_l2 / denom if denom > 1e-12 else np.full(H, 1.0 / H)
    gmar_per_ct = (w_h[:, None] * A).sum(axis=0)

    # GAF AF / GF / AGF — compute per-CT importance directly
    # (full information-tensor not applicable since query length = 1)
    af_per_ct = A.mean(axis=0)
    gf_per_ct = np.maximum(grad_A, 0).mean(axis=0)
    agf_per_ct = np.maximum(A * grad_A, 0).mean(axis=0)

    return {
        "attnlrp": attnlrp_per_ct.astype(np.float32),
        "gmar": gmar_per_ct.astype(np.float32),
        "gaf_af": af_per_ct.astype(np.float32),
        "gaf_gf": gf_per_ct.astype(np.float32),
        "gaf_agf": agf_per_ct.astype(np.float32),
    }


def _seaad_val_batches(
    args: argparse.Namespace, cfg, fold: int,
    cache: dict[str, SeaadRegionBatches] | None = None,
) -> list[dict]:
    """SEA-AD region batch(es) that replace ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does
    (``compute_age_stats_from_training`` on ``splits["folds"][fold]["train"]``) and
    reads the ROSMAP ``metadata.csv`` from the same ``cfg.data.metadata_path`` the
    shared model-load used.

    Returns the FULL region roster for THIS fold (all donors), as ONE batch when
    :func:`seaad_encoder_chunk_size` reads no chunk size off ``args`` and otherwise as
    one batch per donor-chunk. The chunks are ENCODER inputs, not attention groups:
    ``attribute_one_fold`` hands the whole returned list to a single
    :func:`attention_forward_backward` call, which encodes the chunks one at a time and
    concatenates them for ONE attention plus head call over the whole roster. The
    across-fold reduction to one row per donor is ``main``'s job.

    Chunking is faithful because ``build_seaad_region_batch`` is called per chunk, so
    the collate's BATCH-RELATIVE quantities (the running ``cell_offsets`` and the
    ``31 * i`` CCC node offset) are rebuilt for each chunk rather than sliced out of a
    full-roster batch, and the chunks are contiguous slices of ``seaad_region_roster``,
    so the chunk-concatenated donor order is the roster order.

    The chunk size is read off ``args`` here rather than passed in, so this function
    resolves it through the same single :func:`seaad_encoder_chunk_size` call site the
    stamp does and the summary cannot claim a chunking the batches do not have. The
    cache key is the REGION ALONE, so a cached region is served whatever chunk size a
    later call asks for; that holds because the size comes off ``args``, which is fixed
    for a run.

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region). The region is fold-invariant apart from its FiLM metadata vector, so a
    cached region is rebuilt from disk only once per run rather than once per fold;
    see :class:`SeaadRegionBatches` for what that costs and for what is refreshed per
    fold. With ``cache=None`` the region is rebuilt for this fold.

    The ROSMAP ``splits`` / ``metadata.csv`` are re-read on EVERY fold either way (a
    small JSON plus the same CSV the model-load already used) so the age stats are
    guaranteed identical to the loaded fold model's. Note the attribution here feeds
    the head zero metadata (see the loop), so these FiLM stats do not change the
    attribution; they are carried for structural parity with the other seam'd scripts.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)

    region = str(args.region)
    batches = None if cache is None else cache.get(region)
    if batches is None:
        cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=region)
        batches = SeaadRegionBatches.build(
            region, cohort,
            donor_chunks=split_donor_chunks(
                seaad_region_roster(cohort), seaad_encoder_chunk_size(args),
            ),
            batch_builder=build_seaad_region_batch,
            age_mean=age_mean, age_std=age_std,
        )
        if cache is not None:
            cache[region] = batches
    return batches.for_fold(age_mean=age_mean, age_std=age_std)


def _encoder_kwargs(batch: dict, device: torch.device) -> dict:
    """One batch's encoder keyword arguments, on ``device``.

    ``region_pseudobulk`` / ``region_mask`` are rebuilt from ``pseudobulk`` and
    ``region_mask`` here rather than read off the batch, so every donor is routed into
    its own anatomical slot from the one tensor a caller is free to have rewritten.
    """
    batch_d = move_batch_to_device(batch, device, cast_float=True)
    region_pseudobulk, region_mask = _route_region_pseudobulk_per_row(
        batch_d["pseudobulk"], batch_d.get("region_mask"),
    )
    return {
        "ccc_edge_index": batch_d.get("ccc_edge_index"),
        "ccc_edge_type": batch_d.get("ccc_edge_type"),
        "ccc_edge_attr": batch_d.get("ccc_edge_attr"),
        "cell_type_mask": batch_d.get("cell_type_mask"),
        "pathology": batch_d.get("pathology"),
        "cell_data": batch_d.get("cell_data"),
        "cell_offsets": batch_d.get("cell_offsets"),
        "region_pseudobulk": region_pseudobulk,
        "region_mask": region_mask,
    }


def _encoder_inputs(group: list[dict], device: torch.device, *,
                    context: str) -> dict | Iterator[dict]:
    """The encoder input for one attention group: a mapping, or a LAZY stream of them.

    A single-batch group is handed over as the mapping ITSELF, so the whole-roster call
    passes exactly the object the branches produced and no concatenation runs on it.
    That is the arithmetic the deployed ROSMAP attribution is anchored to, and every
    ROSMAP batch reaches it.

    A multi-batch group is handed over as a GENERATOR, not a list. Each donor-chunk's
    device tensors are then materialised immediately before its own encoder call and
    released immediately after it, which is what makes the split bound the peak; a list
    would hold every chunk's inputs resident at once and bound nothing.

    An empty group is FATAL and names ``context``. An empty roster is a malformed input,
    not an empty attribution, and left to reach the concatenation it raises out of
    ``torch.cat`` with no cohort, region or fold to act on.
    """
    if not group:
        raise ValueError(
            f"attention group for {context} is empty: there is no donor to encode. An "
            "empty roster is a malformed input, not an empty attribution."
        )
    if len(group) == 1:
        return _encoder_kwargs(group[0], device)
    return (_encoder_kwargs(batch, device) for batch in group)


def attribute_one_fold(args: argparse.Namespace, fold: int,
                       device: torch.device,
                       seaad_cache: dict[str, SeaadRegionBatches] | None = None,
                       ) -> dict:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "attribute, e.g. DFC/MTG/MEC); got --region=None."
        )
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    if getattr(args, "metadata_path", None) is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if getattr(args, "precomputed_dir", None) is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )

    # Select the module's in-graph attention branch for the whole fold. The loaded
    # checkpoint carries the flag off (the canonical run trains with no loss term on
    # attention), and with it off no gradient can be taken on the attention weights.
    model.encoder.pathology_attention.compute_attention_with_grad = True

    sids_all: list[str] = []
    out: dict[str, list[np.ndarray]] = {key: [] for key in READOUTS}

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: the SEA-AD region batch is structurally
        # identical to a ROSMAP val batch, so the attributed function, the attention
        # methods and the loop below are all unchanged. This fold attributes the FULL
        # roster, so its rows are one per donor and main collapses them across folds.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = rosmap_val_loader(dm, args.input_shuffle)
    # STRUCTURAL FLOOR arm. Applied AFTER the cohort's batch source is chosen, so both
    # cohorts get the identical treatment, and BEFORE the grouping below, because the
    # shuffle must see the fold's whole roster: a per-batch call would rescope
    # marginal_matched's moments to one batch and hand every batch of a fold the same
    # rng stream. On the observed arm this is a pass-through of the very object the
    # cohort branch produced.
    #
    # The returned batches' ``region_pseudobulk`` is NOT a valid multi-slot image (the
    # shuffled values land in each row's FIRST active slot only, so a multi-slot ROSMAP
    # row keeps real unshuffled data in its other active slots) and must not be
    # consumed. It is not: ``_encoder_kwargs`` REBUILDS the region tensor from
    # ``pseudobulk`` through ``_route_region_pseudobulk_per_row``, which is pinned by a
    # test because a comment cannot notice when someone starts reading the batch's
    # region tensor instead.
    val_loader = apply_input_shuffle(val_loader, args.input_shuffle, fold=fold)

    if args.cohort == "seaad":
        # The region roster is ONE attention group however many donor-chunks the
        # encoder's input was split into: the roster is the attributed function's own
        # batch axis (see :func:`attention_forward_backward`), so it is never split.
        groups: Iterable[list[dict]] = [list(val_loader)]
        n_groups = 1
    else:
        # One group per val batch, drained lazily so the loader holds one batch at a
        # time. A ROSMAP val batch is the as-trained co-batch and is its own group.
        groups = ([batch] for batch in val_loader)
        n_groups = len(val_loader)
    context = f"attention/{args.cohort}/{args.region}/fold{fold}"
    for group in tqdm(groups, desc=f"fold {fold} attn-attr", unit="batch",
                      total=n_groups):
        sids_all.extend(sid for batch in group for sid in batch["subject_ids"])
        A_full, grad_A, scores = attention_forward_backward(
            model, _encoder_inputs(group, device, context=context),
        )
        A_np = A_full.cpu().numpy()
        grad_np = grad_A.cpu().numpy()
        scores_np = scores.cpu().numpy()  # [B, H, C]

        for b in range(A_np.shape[0]):
            res = _per_subject_attribution(A_np[b], grad_np[b], scores_np[b])
            for k in out:
                out[k].append(res[k])

        # The three device tensors this group produced, dropped before the next group
        # allocates its own so two groups' peaks do not overlap. The group's own batches
        # are CPU-resident and are released by the loop rebinding, or held by the
        # single-element seaad list either way.
        del A_full, grad_A, scores

    # Release this fold's model before the next fold's checkpoint is loaded, so two
    # models are never resident at once. The SEA-AD region cache is unaffected: it
    # holds CPU batch tensors and is owned by main's fold loop.
    del model, dm, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "subject_ids": np.array(sids_all, dtype=object),
        **{k: np.stack(v).astype(np.float32) for k, v in out.items()},
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


def summarize(per_subject: dict[str, np.ndarray],
              ct_names: list[str], top_k: int = 10) -> dict:
    """Aggregate per-subject [N, C] attribution matrices into per-CT ranks per method.

    ``attnlrp`` is the only signed readout, so it is the only one the ``|.|`` here
    changes: ``gmar`` is a non-negative weighting of the softmax output, ``gaf_af`` is
    a mean of that output, and ``gaf_gf`` / ``gaf_agf`` are relu'd. Taken after a fold
    collapse this is mean-then-abs; taken after a collapse that already applied ``|.|``
    per fold it is a no-op, which is what makes the abs-first sensitivity arm differ
    from the primary on ``attnlrp`` alone.
    """
    summary: dict[str, dict] = {}
    for m in READOUTS:
        arr = np.abs(per_subject[m]) if m == "attnlrp" else per_subject[m]
        per_ct_mean = arr.mean(axis=0)  # [C]
        order = np.argsort(-per_ct_mean)
        summary[m] = {
            "rank_by_mean_importance": [
                {"cell_type": ct_names[c], "mean_importance": float(per_ct_mean[c])}
                for c in order
            ],
            "top_1_cell_type": ct_names[int(order[0])],
            "top_k_cell_types": [ct_names[int(c)] for c in order[:top_k]],
        }
    return summary


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = shuffle_arm_out_dir(Path(args.out_dir), args.input_shuffle)
    # Both guards run on the RESOLVED arm directory, and BEFORE mkdir. The stakes differ
    # per guard: the overwrite check would clear the WRONG directory if it read the
    # un-derived --out-dir, while the canonical check's verdict is derivation-invariant
    # (an arm is a sibling of its observed dir, so both share a parent) and what the
    # resolved path buys there is a refusal naming the directory that would actually
    # have been written. Ahead of mkdir either way, so a refused run leaves no stray
    # empty arm dir behind.
    refuse_canonical_interpretability_write(
        out_dir, allow_canonical_overwrite=args.allow_canonical_overwrite,
    )
    refuse_existing_outputs(
        out_dir, OUTPUT_FILENAMES, allow_overwrite=args.allow_overwrite,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    per_fold: dict[int, dict] = {}
    fold_order = list(range(int(args.n_folds)))
    # One region cache for the WHOLE fold loop: the region is fold-invariant apart
    # from its FiLM metadata (SeaadRegionBatches).
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    for f in fold_order:
        per_fold[f] = attribute_one_fold(args, f, device, seaad_cache=seaad_cache)
        logger.info("fold %d: shape=%s", f, per_fold[f]["attnlrp"].shape)

    ensemble = args.cohort == "seaad"
    context = f"cohort={args.cohort} region={args.region} out_dir={out_dir}"
    rows = collapse_or_concat(
        per_fold, fold_order, READOUTS, ensemble=ensemble, context=context,
    )
    sids = rows.arrays["subject_ids"]
    folds = rows.arrays["fold"]
    merged = {key: rows.arrays[key] for key in READOUTS}

    absfirst_merged: dict[str, np.ndarray] | None = None
    if ensemble:
        logger.info("Ensembled folds %s -> %d donor(s)",
                    [int(f) for f in rows.require_stamps()[1]], len(sids))
        # SENSITIVITY arm, SEA-AD only: summarize() takes |.| AFTER the collapse, so
        # the primary per-cell-type score for the signed readout is |mean_f attr|
        # while taking |.| per fold first gives mean_f |attr|. The two agree only
        # where the folds agree in sign, and where they disagree the primary shrinks
        # cell-type-dependently, which a rank correlation does not absorb. ROSMAP has
        # no collapse and therefore no second reading to take.
        collapsed = average_rows_over_folds(
            per_fold, READOUTS, expected_n_folds=len(fold_order),
            context=context, per_fold_transform=np.abs,
        )
        absfirst_merged = {key: collapsed[key] for key in READOUTS}
        del collapsed
    del per_fold

    n_subj, n_ct = merged["attnlrp"].shape
    logger.info("Total: %d subjects × %d cell types per method", n_subj, n_ct)

    out_npz = out_dir / "per_subject_attribution.npz"
    if rows.n_folds_ensembled is None:
        np.savez(out_npz, subject_ids=sids, fold=folds, **merged)
    else:
        n_folds_arr, fold_ids_arr = rows.require_stamps()
        np.savez(out_npz, subject_ids=sids, fold=folds, **merged,
                 n_folds_ensembled=n_folds_arr, folds_ensembled=fold_ids_arr)
    logger.info("Wrote %s", out_npz)

    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)

    _write_summary(out_dir / SUMMARY_FILENAME, merged, ct_names,
                   args=args, rows=rows, estimand=PRIMARY_ESTIMAND)
    if absfirst_merged is not None:
        _write_summary(out_dir / ABSFIRST_SUMMARY_FILENAME, absfirst_merged, ct_names,
                       args=args, rows=rows, estimand=ABSFIRST_ESTIMAND)
    return 0


def _write_summary(path: Path, per_subject: dict[str, np.ndarray],
                   ct_names: list[str], *, args: argparse.Namespace,
                   rows: FoldRows, estimand: str) -> None:
    """Summarize one collapse, stamp its identity, and write it to ``path``.

    The primary and the sensitivity arm differ ONLY in the rows they summarize and in
    the estimand they name, so they are stamped through one call site: a stamp cannot
    then reach one artifact and not the other.

    ``input_shuffle`` and ``shuffle_seed_rule`` describe the structural-floor arm and
    are stamped on EVERY run, the observed one included, so a consumer's arm-identity
    guard can be strict: an unstamped summary is an unidentifiable arm, not an
    observed one.
    """
    n_subj, n_ct = per_subject["attnlrp"].shape
    summary = summarize(per_subject, ct_names, top_k=int(args.top_k))
    summary["n_subjects"] = int(n_subj)
    summary["n_cell_types"] = int(n_ct)
    summary["n_folds"] = int(args.n_folds)
    # Run provenance goes on BOTH cohorts: a consumer must be able to identify the arm
    # without first knowing the cohort.
    stamp_provenance(summary, cohort=args.cohort, region=args.region,
                     smoke=False, estimand=estimand,
                     **shuffle_stamps(args.input_shuffle))
    # The fold-ensemble and encoder-chunk stamps are SEA-AD ONLY, deliberately. The
    # presence of ``fold_ensembled`` is the content-derived cohort discriminator
    # downstream, so tidying these into both branches would silently kill that guard.
    if rows.n_folds_ensembled is not None:
        stamp_fold_ensemble(summary, rows)
        stamp_encoder_chunk(summary, args)
    summary["provenance"] = {
        "git_commit": git_sha(_WORKTREE_ROOT),
        "config_path": str(args.config),
        "pred_root": str(args.pred_root),
        "splits_path": str(args.splits_path),
    }
    path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", path)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AttnLRP / GMAR / GAF on ResDec-MHE pathology-stratified attention",
    )
    p.add_argument("--config", type=Path,
                   default=Path("configs/resdec_mhe/canonical.yaml"))
    p.add_argument("--pred-root", type=Path, required=True,
                   help="Per-fold output root (canonical seed42 default).")
    p.add_argument("--splits-path", type=Path,
                   default=Path("outputs/splits.json"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--metadata-path", type=Path, default=None,
                   help="Override cfg.data.metadata_path (variant pipelines).")
    p.add_argument("--precomputed-dir", type=Path, default=None,
                   help="Override cfg.data.precomputed_dir.")
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to attribute. 'rosmap' (default) is the deployed ROSMAP val "
             "path, byte-unchanged. 'seaad' attributes the SEA-AD region batch from "
             "build_seaad_region_batch instead of dm.val_dataloader() (requires "
             "--region); the attributed function and the attention methods are "
             "identical. On seaad every fold attributes the full roster, so the rows "
             "are collapsed to one per donor and ordered by donor id, and the "
             "abs-first sensitivity summary is written beside the primary.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to attribute (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=None,
        help="Donor-chunk size for the SEA-AD ENCODER sub-batching. Read on --cohort "
             "seaad only. Default None: the roster is encoded as ONE batch, which is "
             "what the small regions fit in. The encoder is run one donor-chunk at a "
             "time under no_grad, then the per-chunk fused representations are "
             "concatenated for ONE attention and head call over the whole roster, so "
             "this bounds the encoder's peak without changing the head's co-batch "
             "context. The largest rosters need it: the HGT edge step's per-edge gather "
             "scales with the roster's edge count and overruns a 47.4 GB card on the "
             "biggest regions. A value at or above the roster size gives one chunk. "
             "Must be >= 1. Stamped into the SEA-AD summary as encoder_chunk_size, "
             "because it perturbs the result at float level even though it does not "
             "change the attributed function.",
    )
    p.add_argument(
        "--input-shuffle", choices=[INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS],
        default=INPUT_SHUFFLE_NONE,
        help="Structural-floor arm. 'none' (default) is the observed arm and writes "
             "to --out-dir unchanged. A shuffle kind recomputes the SAME attribution "
             "on an input whose biological structure is destroyed but whose stated "
             "marginal is preserved ('gene_axis' permutes the gene axis within each "
             "(donor, cell type) row; 'marginal_matched' redraws every (cell type, "
             "gene) feature at its own mean and variance), seeded with the FOLD "
             "INDEX, and writes to the SIBLING directory <out-dir>_shuffle_<kind>, "
             "never nested under --out-dir and never a filename suffix.",
    )
    p.add_argument(
        "--allow-overwrite", action="store_true",
        help="Permit writing into an out-dir that already holds this producer's npz "
             "or summary. Off by default: a retry writes to a NEW suffixed directory, "
             "so a rerun cannot silently replace an artifact a consumer has already "
             "read.",
    )
    p.add_argument(
        "--allow-canonical-overwrite", action="store_true",
        help="Permit writing into a DIRECT CHILD of "
             "outputs/canonical/interpretability/, the deployed v8 attribution tree "
             "read by run_fidelity_anchor (the G1 gate), the supplementary-table "
             "builders and the consensus figure. Off by default: regenerating those "
             "artifacts is legitimate but must be intentional.",
    )
    return p


if __name__ == "__main__":
    sys.exit(main(_build_argparser().parse_args()))
