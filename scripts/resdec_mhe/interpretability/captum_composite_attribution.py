"""Captum Integrated Gradients composite attribution for ResDec-MHE canonical model.

For each fold, loads the max-R² ``best-*.ckpt``, wraps the encoder + ResDec-MHE
head as a single-input module that takes pseudobulk ``[B, n_cell_types, n_genes]``
as the differentiable input and returns the head's residual scalar ``f̂_1`` (the
neural correction on top of TabPFN). Runs Integrated Gradients with a zero
baseline, then aggregates across all 5 folds → per-subject ``[N, n_cell_types,
n_genes]`` attribution matrix. (On ``--cohort rosmap`` the 5 folds PARTITION the
cohort, so concatenating them is one out-of-fold row per subject; on ``--cohort
seaad`` every fold model attributes the FULL SEA-AD roster, so the per-fold rows are
collapsed to one per-donor MEAN row by ``fold_ensemble.collapse_or_concat``, ordered
by sorted donor id rather than by fold.)

Why we attribute ``f̂_1`` rather than the composite ``ŷ = ŷ_tabpfn + f̂_1``:
TabPFN-2.6 predictions are pre-cached (in-context learning, not differentiable
in our PyTorch graph). IG on f̂_1 isolates what the encoder + head learned to
contribute on top of TabPFN, exactly the biologically interpretable signal
unique to our architecture. The TabPFN base is OUTSIDE the attributed function
by construction (it is added at val time outside the gradient graph), so
"attribution through the model" here means the encoder + head residual only,
not the composite prediction.

Structural floor (``--input-shuffle``): the same attribution recomputed on an input
whose biological structure has been destroyed but whose stated marginal is preserved,
so a downstream concordance can be read as ``observed - floor`` rather than at face
value. ``none`` (default) is the observed arm and leaves the ROSMAP source path
untouched; ``gene_axis`` / ``marginal_matched`` are the two P-floor shuffle kinds, and
each writes to a SIBLING output directory suffixed ``_shuffle_<kind>`` so no arm can
overwrite another.

SEA-AD encoder chunking (``--seaad-encoder-chunk``, SEA-AD only): a SEA-AD region is
attributed as ONE Captum call over the whole roster, and at DFC's 3,556,597 CCC edges the
HGT edge step's saved-for-backward tensors come to 31,366 B per edge across the 3 layers,
so the whole-roster gradient graph asks for 111.6 GB. (One of those tensors, ``v_j`` at
256 B per edge, is the 868 MiB allocation the first OOM reported; the 111.6 GB is the sum
over every saved tensor of all 3 layers, of which that is one.) The ENCODER is therefore
run one donor-chunk at a time inside :class:`_ChunkedEncoderCompositeWrapper`, each chunk
under ``torch.utils.checkpoint(use_reentrant=False)``, and the per-chunk embeddings are
concatenated for ONE full-roster head call. Both halves are required, for different
reasons: chunking alone reduces the peak but does not SCALE it with the chunk size,
because the gradient flows through the whole graph and every chunk's activations stay
alive until backward, while checkpointing alone bounds nothing at all, because the
recompute rebuilds the whole unchunked graph. ROSMAP does not use this path: its
as-trained inference batch is 24 donors. See :data:`SEAAD_ENCODER_CHUNK_DEFAULT` for the
memory bound the default comes from, and
:class:`_ChunkedEncoderCompositeWrapper` for the two numerical perturbations chunking and
checkpointing introduce, both measured.

Output (default ``outputs/canonical/interpretability/captum_ig/``):
  - composite_attributions.npz       — keys: subject_ids [N], attributions [N, C, G],
                                        predictions_residual [N], fold [N]. On the
                                        fold-ensembled seaad path ``fold`` is the
                                        sentinel -1 (no single fold owns a collapsed
                                        row) and both ``n_folds_ensembled`` (0-d) and
                                        ``folds_ensembled`` [n_folds] are added: the
                                        count alone cannot say WHICH folds ran.
  - composite_attribution_summary.json
                                      — global top-K genes, per-cell-type top-K,
                                        top-K (cell_type, gene) pairs. The PRIMARY
                                        estimand, |mean_f attr|. Carries a ``timing``
                                        block (checkpoint-and-datamodule load versus
                                        attribute, summed over folds) so the run's
                                        load share is readable from the artifact.
  - composite_attribution_summary_absfirst.json
                                      — seaad only. The SENSITIVITY estimand,
                                        mean_f |attr|, same summarize() over
                                        per-fold-absolute attributions. The two
                                        agree only where folds agree in sign; each
                                        file stamps its own ``estimand``.
  - per_fold_attributions.npz         — seaad only. The SIGNED per-(fold, donor)
                                        rows the collapse consumes, one array per
                                        fold under ``<name>_fold<id>``, plus a
                                        ``provenance_json`` stamp block. A ROSMAP
                                        fold set partitions the cohort, so no
                                        cross-fold stack exists there and none is
                                        written. Keeping it is what lets a further
                                        collapse estimand be computed from disk
                                        instead of from a re-run of the grid.
  - top_pairs_table.csv               — top-100 (cell_type, gene) pairs by mean |attribution|
  - _partial_folds/fold<N>.npz        — one fold's rows, written the moment that fold
                                        finishes. Not a result and not read by any
                                        consumer: it exists so a crash costs the fold in
                                        flight rather than every fold the invocation had
                                        already completed. Re-invoking with the same
                                        arguments serves the finished folds back off disk
                                        and computes only the rest.

Resume
------
Each spill carries a stamp of the producer, the worktree HEAD, the device kind and every
CLI argument that can move a value, and is reused only on an exact match, so an artifact
cannot be silently assembled from two different arms. A mismatch names the differing keys
in the log and recomputes the fold. The clobber refusal is untouched by any of this: the
spills live in their own subdirectory, outside the guarded output roster, so a directory
holding a COMPLETE prior result is refused exactly as before and resume is reachable only
where that refusal did not fire. Deleting ``_partial_folds/`` forces a full recompute.
``resumed_folds`` on every summary records which folds an artifact took off disk, since
the ``timing`` block beside it covers only the folds the last invocation ran.

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
    uv run python scripts/resdec_mhe/interpretability/captum_composite_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/captum_ig \\
        --n-steps 50 --internal-batch-size 4

``PYTORCH_CUDA_ALLOC_CONF`` is shown because the SEA-AD path needs it: without
``expandable_segments:True`` the largest regions die with 12 to 15 GiB reserved but
unallocated, at chunk sizes whose ALLOCATED total fits comfortably. ``main`` sets it for
you on the CUDA seaad path when it is unset, and refuses to run when it is set to
something that lacks the option rather than overriding a deliberate choice. Setting it in
the environment, as above, is still the clearer record of what a run used.

Arguments
---------
    --config <path>            Phase YAML merged on top of configs/default.yaml
                               (default: canonical configs/resdec_mhe/canonical.yaml).
    --pred-root <path>         Per-fold output dir with fold{0..4}/checkpoints/best-*.ckpt.
    --splits-path <path>       Splits JSON (default: outputs/splits.json).
    --out-dir <path>           Output directory (created if missing).
    --n-steps <int>            IG interpolation steps (default 50; lower = faster but noisier).
    --internal-batch-size <int> IG's micro-batch over the STEP axis (default 4). Captum
                               splits the ``n_steps`` interpolation points, never the
                               examples: a value below the batch's example count is
                               clamped up to it with a warning
                               (``captum/attr/_utils/batching.py:50-58``). On the seaad
                               path one batch carries the whole region roster, so any
                               value BELOW the roster size behaves identically, and a
                               value at or above TWICE the roster size stacks two or more
                               interpolation steps into one forward, which the chunked
                               encoder cannot map back onto its per-chunk fixed inputs.
                               ``main`` refuses that pre-flight, before the checkpoint
                               load. Raising it is therefore a ROSMAP-only lever.
    --top-k <int>              Top-K rows to surface in summary tables (default 50).
    --input-shuffle <kind>     Structural-floor arm: none (default) / gene_axis /
                               marginal_matched. A shuffle kind redirects the output
                               to the sibling ``<out-dir>_shuffle_<kind>``.
    --seaad-encoder-chunk <int>
                               Donor-chunk size for the SEA-AD encoder sub-batching
                               (default 6). Read on ``--cohort seaad`` only. The head
                               still runs ONCE over the whole roster whatever this is.
    --allow-overwrite          Permit writing over this producer's own npz / summary
                               already present in the resolved out-dir. Off by default.
    --allow-canonical-overwrite
                               Permit writing into a direct child of
                               ``outputs/canonical/interpretability/``, the deployed
                               v8 tree. Off by default, which means the ``--out-dir``
                               DEFAULT above is refused unless this flag is passed:
                               that default is the deployed artifact the G1 anchor
                               and the published tables read, and regenerating it must
                               be intentional rather than the consequence of a missing
                               flag on one invocation.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypedDict

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.replication.seaad_batch import build_seaad_metadata_vector
from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.fold_ensemble import (
    ABSFIRST_ESTIMAND,
    N_FOLDS,
    PER_FOLD_ATTRIBUTIONS_FILENAME,
    PER_FOLD_ESTIMAND,
    PRIMARY_ESTIMAND,
    average_rows_over_folds,
    collapse_or_concat,
    fold_spill_stamp,
    run_folds_with_resume,
    save_per_fold_stack,
    stamp_fold_ensemble,
    stamp_resumed_folds,
)
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SHUFFLE_SEED_RULE,
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
    shuffle_arm_dir_name,
    stamp_provenance,
)
from src.analysis.whole_model.structural_floor import (
    SHUFFLE_KINDS,
    gene_axis_order_for_roster,
    shuffle_chunk_batches,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.utils.cell_types import pad_cell_type_names
from src.utils.gene_names import load_gene_names as _load_gene_names_util
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load("configs/default.yaml") convention). Only read on the
# ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# The FiLM metadata arm both the batch BUILD and the per-fold metadata REFRESH use
# (:class:`SeaadRegionBatches`). Named once so the two cannot drift: a build in one mode
# refreshed in the other would silently swap the FiLM input mid-run.
_SEAAD_METADATA_MODE = "faithful"

# The artifacts THIS producer writes, and therefore the ones whose presence in a
# resolved out-dir means a previous run is about to be clobbered.
# ``top_pairs_table.csv`` and the seaad-only ``_absfirst`` summary are derived from
# these two and never exist without them, so listing them would add no coverage.
# The seaad-only per-fold sidecar IS listed, because it is written BEFORE the two
# below and is therefore the one artifact a crashed run can leave behind alone, and
# because it is the only copy of the stack the collapse discards.
IG_OUTPUT_FILENAMES = (
    "composite_attributions.npz",
    "composite_attribution_summary.json",
    PER_FOLD_ATTRIBUTIONS_FILENAME,
)

# Donor-chunk size for the SEA-AD encoder sub-batching (:class:`_ChunkedEncoderCompositeWrapper`).
#
# 6 is the largest chunk that runs, with headroom, on BOTH of the two largest rosters
# (full DFC at 80 donors / 3,556,597 edges and full MEC at 81 donors / 4,062,448 edges)
# on one 47.4 GB card; 10 does not fit DFC at all. The peak is dominated by a
# CHUNK-INDEPENDENT term, about 12 GiB of the roster's own batch tensors resident on the
# device that no chunking removes, so the whole k=2..k=8 range spans under 7 GiB and a
# larger chunk buys speed on the small regions and nothing on the large ones.
# ``n_steps`` does not move the peak. The allocator option is not optional at this
# scale: with the default allocator even k=6 dies on DFC with 12.8 GiB reserved but
# unallocated, at an ALLOCATED total that fits.
#
# The 20 that ``whole_model/run_occlusion.py:599``,
# ``whole_model/run_composite_predictions.py:427`` and
# ``whole_model/run_structural_floor.py:742`` default to, and the ``None`` (one whole-roster
# chunk) that ``whole_model/run_per_gene_faithfulness.py:802`` defaults to, do NOT transfer
# here, and the difference is not a safety margin: all four chunk the encoder under
# ``torch.no_grad``, so a chunk's intermediates are freed as it goes and none of them ever
# holds 31,366 B per edge alive for a backward pass.
SEAAD_ENCODER_CHUNK_DEFAULT = 6

# The CUDA caching-allocator option the large SEA-AD rosters need
# (:func:`_require_expandable_segments`), named once so the setter, the refusal message
# and the Usage block cannot drift.
_ALLOC_CONF_ENV = "PYTORCH_CUDA_ALLOC_CONF"
_EXPANDABLE_SEGMENTS = "expandable_segments:True"

logger = logging.getLogger(__name__)


def shuffle_arm_out_dir(out_dir: Path, kind: str) -> Path:
    """The output directory for one structural-floor arm.

    The observed arm keeps ``out_dir`` exactly, which is what leaves the deployed
    ROSMAP artifact path unchanged. Every other kind writes to a SIBLING directory
    suffixed ``_shuffle_<kind>``, never a nested subdirectory and never a filename
    suffix, so the consumer driver's ``summary_path`` resolves it and no two arms can
    overwrite one another.
    """
    if kind == INPUT_SHUFFLE_NONE:
        return out_dir
    if kind not in SHUFFLE_KINDS:
        raise ValueError(
            f"unknown input shuffle kind {kind!r} for out-dir {out_dir}; expected "
            f"{INPUT_SHUFFLE_NONE!r} or one of {SHUFFLE_KINDS}"
        )
    return out_dir.parent / shuffle_arm_dir_name(out_dir.name, kind)


class ShuffleStamps(TypedDict):
    """The two arm-identity stamps, typed per key so ``**`` unpacking stays checked."""

    input_shuffle: str
    shuffle_seed_rule: str | None


def shuffle_stamps(kind: str) -> ShuffleStamps:
    """The two arm-identity stamps for ``kind``, as ``stamp_provenance`` kwargs.

    The seed rule is ``None`` on the observed arm: there was no draw to describe, and
    naming one would let a copied observed summary read as a floor.
    """
    return {
        "input_shuffle": kind,
        "shuffle_seed_rule": None if kind == INPUT_SHUFFLE_NONE else SHUFFLE_SEED_RULE,
    }


def apply_input_shuffle(val_batches, kind: str, *, fold: int):
    """Replace a fold's val batches with their structural-floor counterpart.

    ``val_batches`` is deliberately unannotated: it is whatever the cohort branch
    produced, a ``DataLoader`` on ROSMAP (declared optional upstream) and a list of
    prebuilt batches on SEA-AD, and an ``Iterable[dict]`` annotation reports that
    union as a type error rather than describing it.

    Uses the SINGLE-slot ``shuffle_chunk_batches`` on BOTH cohorts, once per fold, even
    though the committed occlusion floor branches to
    ``shuffle_chunk_batches_multi_slot(..., scheme="shared")`` on ROSMAP
    (``run_structural_floor.py:398-404``). That is sound here because the two agree on
    ``pseudobulk`` for the same seed (exactly, in the float32 container the collate
    produces) and the attributed function reads only ``pseudobulk``:
    ``_ResDecCompositeWrapper.set_fixed_inputs`` never caches
    ``region_pseudobulk`` and ``forward`` rebuilds the region tensor from its
    pseudobulk argument. Both halves of that premise are pinned by tests, because a
    comment cannot notice when someone caches the region tensor.

    CONSEQUENCE, disclosed rather than fixed: the returned batches' ``region_pseudobulk``
    is NOT a valid multi-slot image and must not be consumed. ``_apply_pseudobulk``
    writes the shuffled values into each row's FIRST active slot only, so on a deployed
    multi-slot ROSMAP batch the row's other active slots keep real unshuffled data. That
    is inert here for exactly the reason above (the wrapper reads ``pseudobulk`` and
    rebuilds the region tensor), and it would silently contaminate a floor for any caller
    that read the returned region tensor instead.

    ``seed=fold``, matching ``run_structural_floor.py:401,404``, so the two floors draw
    the same shuffle for the same fold.

    The loader is materialized with ``list`` ONLY when a shuffle is requested:
    ``shuffle_chunk_batches`` shuffles the whole roster at once and so needs a
    ``Sequence``, while the observed arm must keep its streaming memory profile and
    hand the wrapper the very tensors the loader yielded.
    """
    if kind == INPUT_SHUFFLE_NONE:
        return val_batches
    return shuffle_chunk_batches(list(val_batches), kind, seed=fold)


def rosmap_val_loader(dm, kind: str):
    """The ROSMAP validation loader for one structural-floor arm.

    A shuffle arm is drained into a list by :func:`apply_input_shuffle`, so the fold's
    whole roster is resident at once. Built with the configured pinning, that page-locks
    every batch of the fold simultaneously and charges one process's locked-memory limit
    for all of them, which fails sporadically at deployed roster sizes while the GPU sits
    nearly empty. The pinning buys the arm nothing either: each batch is consumed once and
    its copy to the device overlaps with nothing. The shuffle arms therefore build the
    loader unpinned.

    Pinning is a HOST allocation attribute, so this changes no batch, no order and no
    byte that reaches the device, and the attributions are unaffected.

    The observed arm streams one batch at a time, never holds the fold, and passes no
    override at all, so it reaches the datamodule exactly as it always has.

    ``dm`` is unannotated because the seam tests hand it a stand-in exposing only
    ``val_dataloader``.
    """
    if kind == INPUT_SHUFFLE_NONE:
        return dm.val_dataloader()
    return dm.val_dataloader(pin_memory=False)


class _ResDecCompositeWrapper(torch.nn.Module):
    """Wraps ResDecLightningModule's encoder + head as pseudobulk → scalar.

    Builds region_pseudobulk on the fly from the pseudobulk input, placing it, PER
    DONOR ROW, in one region slot and zeroing every other slot for that row. The
    per-row slot is read from ``batch["region_mask"]`` in :meth:`set_fixed_inputs`
    when EVERY row has exactly one active slot; otherwise every row defaults to
    ``PFC_REGION_IDX`` -- the ROSMAP behavior of this class, which is the
    G1-anchored deployed path against the cached v8 canonical
    IG/GradientSHAP/SmoothGrad artifacts (a TOLERANCE, per-CT Spearman >= 0.99,
    not an equality: GPU arithmetic here is not deterministic and must not be
    forced to be). A ROSMAP batch with any multi-slot donor row falls back to
    all-PFC. On SEA-AD (every donor row shares that region's own native anatomical
    slot, e.g. EC for MEC/LEC) this correctly attributes into the region's real
    slot instead of a hardcoded PFC placeholder. All other encoder inputs (CCC
    edges, cell_data, pathology, cell_type_mask) are held fixed via
    ``set_fixed_inputs()`` so they're treated as constants by autograd.

    Returns f̂_1 (the head's residual scalar) — TabPFN base is added at val
    time outside the gradient graph.

    The CELL BRANCH is a constant of the attributed function: it reads only
    ``cell_data`` / ``cell_offsets``, never the ``pseudobulk`` being attributed,
    so no gradient path runs through it and building it inside the autograd
    graph only retains CellTransformer activations that the backward never
    traverses. It is therefore taken through the encoder's cached-cell-branch
    boundary (:meth:`_cell_branch_embedding`), computed under ``no_grad`` and
    reused across the forwards that share one bound batch.

    Both this wrapper and its chunked subclass ask the encoder for
    ``return_attention_weights=False``. SDPA returns no attention weights, so the
    encoder's eval-mode default re-derives them from a second Q-K einsum plus
    softmax, and nothing here reads them: the forward returns the head's
    ``prediction`` and takes ``attended`` alone off the encoder. Declined per call
    site rather than by a changed encoder default, which the extract scripts and
    the attention-attribution driver read.
    """

    def __init__(self, lit_module: _WrappedLitModule):
        # Annotated by what it USES (encoder, head, _d_metadata) rather than by
        # ResDecLightningModule, which is what it is always handed in production. The
        # concrete annotation overstated the requirement and made every stand-in a type
        # error at the call site while satisfying the real contract. The Protocol is
        # declared below, next to the subclass that needs it most; the annotation resolves
        # because ``from __future__ import annotations`` defers it.
        super().__init__()
        self.lit_module = lit_module
        self._fixed_kwargs: dict = {}
        self._d_metadata = lit_module._d_metadata
        self._active_slot_per_row: torch.Tensor | None = None
        # The cell tensors the cached embedding belongs to, and the embedding itself.
        # See :meth:`_cell_branch_embedding` for why identity is the key.
        self._cell_branch_inputs: tuple[Any, Any] | None = None
        self._cell_emb: torch.Tensor | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        """Cache non-pseudobulk batch keys for the encoder forward.

        Also derives the per-row active region slot from ``batch["region_mask"]``
        for :meth:`forward`: when every donor row has exactly one active slot
        (SEA-AD's single-region-per-batch regime, or an all-PFC-only ROSMAP
        batch), that per-row slot is used. Otherwise (mask absent, or ANY row has
        zero/multiple active slots -- the deployed multi-region ROSMAP regime)
        ``_active_slot_per_row`` is set to ``None``, and :meth:`forward` falls
        back to placing every row in ``PFC_REGION_IDX`` -- the original,
        unchanged behavior.

        Rebinds the cell-branch cache to THIS batch's cell tensors and drops any
        embedding held for the previous ones, so no forward after this call can
        attribute one batch's pseudobulk through another batch's cells.
        """
        self._fixed_kwargs = {
            "ccc_edge_index": batch.get("ccc_edge_index"),
            "ccc_edge_type": batch.get("ccc_edge_type"),
            "ccc_edge_attr": batch.get("ccc_edge_attr"),
            "cell_type_mask": batch.get("cell_type_mask"),
            "pathology": batch.get("pathology"),
            "cell_data": batch.get("cell_data"),
            "cell_offsets": batch.get("cell_offsets"),
        }
        mask = batch.get("region_mask")
        if torch.is_tensor(mask) and bool(torch.all(mask.sum(dim=1) == 1).item()):
            self._active_slot_per_row = mask.long().argmax(dim=1)
        else:
            self._active_slot_per_row = None
        self._cell_branch_inputs = (
            self._fixed_kwargs["cell_data"], self._fixed_kwargs["cell_offsets"],
        )
        self._cell_emb = None

    def _cell_branch_embedding(self, kwargs: dict) -> torch.Tensor:
        """The cell-branch embedding for the cell tensors ``kwargs`` carries.

        Computed under ``no_grad``, which is sound and is the point: the branch reads
        only ``cell_data`` / ``cell_offsets``, never the attributed ``pseudobulk``, so
        the attribution's gradient path does not run through it and the graph the
        default path would build over the CellTransformer is retained for a backward
        that never traverses it. The embedding itself is orders of magnitude smaller
        than those activations.

        Reused only when ``kwargs`` carries the very tensors the last
        :meth:`set_fixed_inputs` bound, compared by IDENTITY rather than by value. A
        caller may substitute batch-replicated cell tensors into ``_fixed_kwargs`` for
        the duration of one forward without going through ``set_fixed_inputs`` (this is
        how the GradientSHAP / SmoothGrad producer serves Captum's replicated input),
        and an embedding served from the bind against those would carry the wrong donor
        rows entirely. Such a forward recomputes, and its embedding is not retained, so
        the substitution cannot displace the bound batch's own cache either.
        """
        cell_data = kwargs.get("cell_data")
        cell_offsets = kwargs.get("cell_offsets")
        bound = self._cell_branch_inputs
        if bound is None or cell_data is not bound[0] or cell_offsets is not bound[1]:
            with torch.no_grad():
                return self.lit_module.encoder.compute_cell_emb_only(kwargs)
        if self._cell_emb is None:
            with torch.no_grad():
                self._cell_emb = self.lit_module.encoder.compute_cell_emb_only(kwargs)
        return self._cell_emb

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        """pseudobulk: [B, n_cell_types, n_genes] → scalar [B] head output."""
        B, n_ct, n_genes = pseudobulk.shape
        device, dtype = pseudobulk.device, pseudobulk.dtype

        # Place pseudobulk in each row's active slot; all other regions zero.
        # region_mask marks only that slot as present (RegionHandler's masked
        # softmax handles the zero regions).
        region_pseudobulk = torch.zeros(B, N_REGIONS, n_ct, n_genes,
                                        device=device, dtype=dtype)
        region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool, device=device)
        if self._active_slot_per_row is not None:
            rows = torch.arange(B, device=device)
            slots = self._active_slot_per_row.to(device)
            region_pseudobulk[rows, slots, :, :] = pseudobulk
            region_mask[rows, slots] = True
        else:
            region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
            region_mask[:, PFC_REGION_IDX] = True

        kwargs = dict(self._fixed_kwargs)
        kwargs["region_pseudobulk"] = region_pseudobulk
        kwargs["region_mask"] = region_mask

        enc_out = self.lit_module.encoder.forward_with_cached_cell_emb(
            kwargs, self._cell_branch_embedding(kwargs),
            return_attention_weights=False,
        )
        z = enc_out["attended"]  # [B, d_subject]

        # A ZERO metadata vector, so the attributed function is pseudobulk-only by
        # construction: nothing here varies with a donor's metadata, and the FiLM
        # conditioning is near-identity at zero, so the prediction stays well-defined.
        metadata = torch.zeros(B, self._d_metadata, device=device, dtype=dtype)

        head_out = self.lit_module.head(z, metadata)
        return head_out["prediction"]  # [B]


class _WrappedLitModule(Protocol):
    """What the two wrappers actually need off a ``ResDecLightningModule``.

    Narrower than the concrete class, and true: the wrappers read exactly these three
    attributes, so annotating the concrete type overstates the requirement and makes any
    stand-in a type error at the call site even when it satisfies the real contract.
    """

    encoder: Any
    head: Any
    _d_metadata: int


def _region_inputs_from_slots(
    pseudobulk: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(region_pseudobulk, region_mask)`` for one donor-chunk's pseudobulk rows.

    ``rows`` and ``slots`` are the chunk's precomputed row indices and per-row active
    region slot, both already on the chunk's device
    (:meth:`_ChunkedEncoderCompositeWrapper.__init__`). They are passed in rather than
    derived here because this runs once per chunk per forward AND again per chunk during
    every checkpoint recompute, and neither depends on the pseudobulk values.

    There is NO all-PFC fallback, unlike :meth:`_ResDecCompositeWrapper.forward`. That
    fallback is correct there, because that path serves deployed multi-slot ROSMAP
    batches. It would be a silent defect here: the chunked path is SEA-AD-only, every
    SEA-AD batch is single-slot by construction (``batch_provider._load_donor_sample``
    marks exactly one native anatomical slot per donor), and a fallback would route, say,
    MEC's pseudobulk into the PFC slot and return a complete, plausible, wrong
    attribution. The precondition is enforced in ``__init__`` instead.

    This duplicates the placement arithmetic in :meth:`_ResDecCompositeWrapper.forward`
    rather than factoring it out. That forward is the G1-anchored deployed ROSMAP path and
    is also the function ``gradient_shap_smoothgrad_attribution`` attributes through, so a
    shared helper would put both producers' numbers behind one edit. The two copies are
    held together by the equivalence test, which runs this wrapper and a single
    full-roster :class:`_ResDecCompositeWrapper` forward on the same input and compares
    them, so a divergence fails a test rather than silently re-routing a region.
    """
    B, n_ct, n_genes = pseudobulk.shape
    region_pseudobulk = torch.zeros(B, N_REGIONS, n_ct, n_genes,
                                    device=pseudobulk.device, dtype=pseudobulk.dtype)
    region_mask = torch.zeros(B, N_REGIONS, dtype=torch.bool, device=pseudobulk.device)
    region_pseudobulk[rows, slots, :, :] = pseudobulk
    region_mask[rows, slots] = True
    return region_pseudobulk, region_mask


class _ChunkedEncoderCompositeWrapper(_ResDecCompositeWrapper):
    """Same attributed function, encoder run per donor-chunk under gradient checkpointing.

    WHY. A SEA-AD region is attributed as one Captum call over the whole roster, and the
    HGT edge step's saved-for-backward tensors are 31,366 B per edge across the 3 layers.
    DFC's roster carries 3,556,597 edges, so the whole-roster gradient graph asks for
    111.6 GB and the run dies in the first forward. ROSMAP never reaches this: its
    as-trained inference batch is 24 donors.

    WHAT CHANGES, AND WHAT MUST NOT. The ENCODER is run one donor-chunk at a time, each
    chunk wrapped in ``torch.utils.checkpoint(..., use_reentrant=False)`` so only the
    chunk being recomputed is live during backward, and the per-chunk ``attended``
    embeddings are concatenated for ONE head call over the full roster. The head call
    stays whole because ``NPTStage`` attends over the BATCH axis
    (``npt_stage.py:104-121``), so a donor's ``f_hat_1`` depends on which donors are
    co-batched with it: re-chunking the roster would change every SEA-AD attribution, not
    just its memory profile. ``whole_model/run_occlusion.py:331-335`` /
    ``occlusion.residual_ct_deltas_chunked`` make exactly this split on exactly this
    cohort, and this is the gradient-carrying counterpart of it.

    BOTH HALVES ARE LOAD-BEARING, for different reasons, and the asymmetry is measured
    rather than asserted. Chunking without checkpointing DOES reduce the peak (26% on the
    measured case) but does not SCALE it with the chunk size, because the gradient flows
    through the whole graph and every chunk's activations stay alive until backward.
    Checkpointing without chunking bounds nothing at all, because the recompute rebuilds
    the entire unchunked graph. It is the two together that make the live set one chunk's
    worth.

    WHY THE CELL BRANCH IS NOT CACHED HERE, unlike in the parent. The parent caches it to
    avoid RETAINING CellTransformer activations for a backward that never traverses them.
    Checkpointing already denies that retention: nothing inside a chunk is saved by the
    forward, and the backward rebuilds one chunk at a time, so the live set this would
    remove is one chunk's worth of a branch that does not carry the gradient, against a
    peak dominated by the roster's own resident batch tensors. What caching would remove
    on this path is the branch's share of each chunk's backward RECOMPUTE, which is wall
    time and not the memory bound, at the cost of moving this cohort's float values.

    WHY NOT ``use_gradient_checkpointing``. ``configs/default.yaml``'s
    ``use_gradient_checkpointing: true`` is gated on ``self.training``
    (``full_model.py:525,680``, ``branches/hgt_encoder_tensor.py:176``), so it is inert in
    eval mode and therefore in every attribution run. Relaxing that gate would change
    every other eval-mode consumer of the encoder, so the checkpointing lives here.

    TWO NUMERICAL PERTURBATIONS, both inherent, both measured, neither suppressed.
    ``use_deterministic_algorithms`` must NOT be enabled here: it would move the ROSMAP
    numbers relative to the cached v8 artifacts the G1 anchor reads. Neither
    perturbation is bit-exactness, and neither is claimed to be.

      1. CHUNKING. ``CellTransformer`` pads to the chunk's own ``max_cells`` and CUDA
         ``scatter_add_`` is nondeterministic by atomic-add ordering
         (``hgt_conv_tensor.py:244-246``), so a chunked forward differs from a single
         full-roster forward. Measured on real LEC substrate, 8 donors at k=3, fold 0:
         prediction ``max|diff| 6.7e-08``, attribution ``max|diff| 7.0e-10``
         (``2.7e-07`` relative), per-CT Spearman ``1.0``.
      2. CHECKPOINTING, which is a SEPARATE source and is not bounded by (1). The backward
         is evaluated on activations RECOMPUTED through a second, differently-ordered
         ``scatter_add_``, so the gradient sees inputs that differ from the ones the
         forward produced. Measured directly at DFC edge scale, float32, CUDA, one layer:
         ``max|a-b| 1.068e-04`` absolute, ``6.429e-07`` relative, not bitwise identical.
      3. AT THE SCALE THE GRID RUNS, the two combine, and the combined sensitivity is
         bracketed by running the full DFC roster twice at different chunk sizes. It
         cannot be bracketed against an UNCHUNKED run, because that is precisely the run
         that does not fit. Full DFC, 80 donors, 3,556,597 edges, fold 0, production
         ``--n-steps 50``, k=6 against k=3, over all 11,866,800 attribution elements:
         ``max|diff| 1.86e-09`` against a largest attribution of ``8.59e-03``
         (``2.2e-07`` relative), prediction ``max|diff| 1.19e-07``, flat / per-gene /
         per-CT Spearman all ``1.0000000000`` and the per-CT rank order identical.

         Two figures that read better than they are, stated so they cannot be
         over-read. 55.25% of elements are EXACTLY ZERO in both runs, at identical
         positions (IG on a zero baseline gives ``attribution = input * avg_grad`` and
         the pseudobulk is sparse, so those zeros are structural, not agreement), and
         among the 5,309,992 remaining elements only 16.2% are bitwise equal. And the
         worst PER-ELEMENT relative difference is 0.767, on an element of magnitude
         ``7.9e-14``, about ``9e-12`` of the largest attribution; restricted to elements
         above 1% of the max (3.65% of them) the worst relative difference is
         ``2.0e-06``. The conclusion rests on the Spearmans and the ``max|diff|``, not on
         any equal-element fraction.

    So the chunk size does not change what is attributed, and at the P6 per-CT estimand
    the two chunkings are indistinguishable. It does move individual float values, which
    is why the size is stamped into the SEA-AD summary (``encoder_chunk_size``) rather
    than left to be inferred.

    The ``max|diff| 1.2e-7`` quoted for the cached cell-branch forward is NOT a bound on
    any of this: it compares two ``no_grad`` forwards (``occlusion.py:380``), where no
    recompute happens.

    What IS unchanged is the ROSMAP source path and the artifact schema.
    """

    def __init__(self, lit_module: _WrappedLitModule, chunk_batches: list[dict], *,
                 region: str) -> None:
        super().__init__(lit_module)
        if not chunk_batches:
            raise ValueError(
                f"_ChunkedEncoderCompositeWrapper (region {region!r}) needs at least one "
                "donor-chunk batch; got an empty list (an empty region roster is a fatal "
                "input, not an empty attribution)"
            )
        self.region = region
        # The per-chunk fixed inputs and active region slots are derived by the PARENT's
        # set_fixed_inputs, once per chunk, so the slot-derivation rule cannot drift
        # between the two wrappers.
        self._chunk_fixed: list[dict] = []
        self._chunk_rows: list[torch.Tensor] = []
        self._chunk_slots: list[torch.Tensor] = []
        self._chunk_sizes: list[int] = []
        for index, chunk in enumerate(chunk_batches):
            super().set_fixed_inputs(chunk)
            if self._active_slot_per_row is None:
                # REFUSED, not fallen back on. The parent sets this to None when
                # region_mask is absent or when ANY row has zero or several active slots,
                # and its forward then places every row in PFC. That is right for deployed
                # multi-slot ROSMAP and wrong here: this path is SEA-AD-only, so a None
                # would mean a malformed region batch, and placing MEC in the PFC slot
                # would produce a complete, plausible, silently wrong attribution rather
                # than a failure.
                raise ValueError(
                    f"SEA-AD region {region!r} chunk {index} has no single active region "
                    "slot per donor row: its batch carries no 'region_mask', or some row "
                    "has zero or several active slots. The chunked encoder refuses to "
                    "fall back to the PFC slot, which would attribute this region's "
                    "pseudobulk into the wrong anatomical slot with no error to show "
                    "for it."
                )
            device = chunk["pseudobulk"].device
            n_chunk_rows = int(chunk["pseudobulk"].shape[0])
            self._chunk_fixed.append(self._fixed_kwargs)
            # Hoisted out of the per-chunk forward: these are re-derived on every
            # checkpoint RECOMPUTE as well as on every forward, and neither depends on the
            # pseudobulk values. ``.to(device)`` is a no-op when the batch is already on
            # device, which is how the driver hands them over, but it is not free.
            self._chunk_rows.append(torch.arange(n_chunk_rows, device=device))
            self._chunk_slots.append(self._active_slot_per_row.to(device))
            self._chunk_sizes.append(n_chunk_rows)
        # Clear the inherited single-batch state after harvesting it: this subclass's
        # forward never reads it, and leaving the LAST chunk's inputs there would let any
        # call that fell through to the parent forward attribute one chunk's fixed inputs
        # to the whole roster.
        self._fixed_kwargs = {}
        self._active_slot_per_row = None
        self._cell_branch_inputs = None
        self._cell_emb = None
        self._chunk_starts = np.cumsum([0, *self._chunk_sizes[:-1]]).tolist()
        self._n_rows = int(sum(self._chunk_sizes))

    @property
    def chunk_sizes(self) -> tuple[int, ...]:
        """The donor-chunk row counts this wrapper actually holds, in chunk order.

        Public and read-only because the driver logs it, and a driver reading
        ``_chunk_sizes`` would make a private name part of the driver-wrapper contract and
        force every stand-in to grow the same underscore. The tuple is rebuilt per call,
        so a caller cannot append to the list behind the forward's row-count guard.
        """
        return tuple(self._chunk_sizes)

    def set_fixed_inputs(self, batch: dict) -> None:
        """Refused: this wrapper's fixed inputs are the per-chunk ones from ``__init__``.

        The parent's single-batch entry point is what every other caller uses, so a caller
        that reached for it here would set state this forward ignores and would attribute
        the roster with no error to show for it.
        """
        raise TypeError(
            f"_ChunkedEncoderCompositeWrapper (region {self.region!r}) takes its fixed "
            "inputs per donor-chunk at construction; set_fixed_inputs() would be silently "
            "ignored by its forward. Build a new wrapper with the chunk batches instead."
        )

    def _encode_chunk(self, pseudobulk_chunk: torch.Tensor,
                      chunk_index: int) -> torch.Tensor:
        """One donor-chunk's ``attended`` embedding. The unit ``checkpoint`` recomputes."""
        kwargs = dict(self._chunk_fixed[chunk_index])
        region_pseudobulk, region_mask = _region_inputs_from_slots(
            pseudobulk_chunk,
            self._chunk_rows[chunk_index],
            self._chunk_slots[chunk_index],
        )
        kwargs["region_pseudobulk"] = region_pseudobulk
        kwargs["region_mask"] = region_mask
        return self.lit_module.encoder.forward_encoder_only(
            **kwargs, return_attention_weights=False,
        )["attended"]

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        """pseudobulk: [N_roster, n_cell_types, n_genes] → scalar [N_roster] head output."""
        n_rows = int(pseudobulk.shape[0])
        if n_rows != self._n_rows:
            raise ValueError(
                f"chunked encoder wrapper (region {self.region!r}) was built for "
                f"{self._n_rows} donor row(s) "
                f"(chunk sizes {self._chunk_sizes}) but was handed {n_rows}. Captum "
                "forwards ``internal_batch_size // n_examples`` interpolation steps at "
                "once (captum/attr/_utils/batching.py:57), so an --internal-batch-size "
                "at or above twice the region roster size stacks several steps into one "
                "forward, which cannot be mapped back onto the per-chunk fixed inputs."
            )
        # use_reentrant=False so the chunk's inputs need not be leaves and the recompute
        # runs under the same autograd rules as the forward.
        chunk_embeddings = [
            checkpoint(
                self._encode_chunk, pseudobulk[start : start + size], index,
                use_reentrant=False,
            )
            for index, (start, size) in enumerate(
                zip(self._chunk_starts, self._chunk_sizes)
            )
        ]
        z = torch.cat(chunk_embeddings, dim=0)  # [N_roster, d_subject]

        # Identical to the parent's metadata handling (zeros, near-identity FiLM), so the
        # attributed function is the same one the deployed path attributes.
        metadata = torch.zeros(n_rows, self._d_metadata,
                               device=pseudobulk.device, dtype=pseudobulk.dtype)

        # ONE head call, over the whole roster. See the class docstring.
        head_out = self.lit_module.head(z, metadata)
        return head_out["prediction"]  # [N_roster]


def seaad_encoder_chunk_size(args: argparse.Namespace) -> int | None:
    """The SEA-AD encoder donor-chunk size for this run, or ``None`` for whole-roster.

    Read through ``getattr`` with a ``None`` default rather than as a plain attribute, so
    an ``argparse.Namespace`` assembled without this field keeps the un-chunked
    whole-roster path. Every CLI invocation goes through :func:`build_parser`, which
    always supplies the field, so ``None`` is reachable only from a hand-built Namespace.

    A size below 1 is refused rather than clamped: ``whole_model/run_occlusion.py:281``'s
    ``max(1, ...)`` would silently reinterpret ``--seaad-encoder-chunk 0`` as 1, and a
    chunk size is the one knob on this path whose value the memory bound depends on.
    """
    chunk = getattr(args, "seaad_encoder_chunk", None)
    if chunk is None:
        return None
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(
            f"--seaad-encoder-chunk must be >= 1 donor per chunk; got {chunk}"
        )
    return chunk


def split_donor_chunks(roster: list[str], chunk_size: int | None) -> list[list[str]]:
    """Split a region roster into CONTIGUOUS donor-chunks, preserving roster order.

    ``chunk_size=None`` returns the roster as one chunk. A size at or above the roster
    length also yields one chunk, so the two are the same SPLIT and a caller that wants
    to disable the sub-batching may use either.

    What a one-chunk split then executes is the CALLER's, not this function's: one
    consumer runs its chunked forward unconditionally and another short-circuits a
    single chunk onto its whole-roster path. Both are single-chunk splits, and neither
    property is promised here.
    """
    if chunk_size is None:
        return [list(roster)]
    return [
        list(roster[i : i + chunk_size]) for i in range(0, len(roster), chunk_size)
    ]


class SeaadRegionBatches:
    """One SEA-AD region's batches, built ONCE and re-used across the whole fold loop.

    A fold enters ``build_seaad_region_batch`` through exactly one door, the ROSMAP
    fold-train ``age_mean`` / ``age_std``, and those reach exactly one output: the
    ``[B, 8]`` FiLM metadata vector (``batch_provider.py:376-378``). Every other input
    is fold-invariant -- the per-donor pseudobulk, cell tensors, LIANA edges, pathology
    and cognition all come off disk or out of the cohort with no fold in sight. Building
    the region once per FOLD therefore re-read the region's ``.pt`` tree five times per
    run to change 8 floats per donor, and the region trees are large (3.1 GB for MTG's
    cell tensors alone) and live on a shared filesystem.

    So the batches are built once, here, and :meth:`for_fold` recomputes ONLY the
    metadata vector, from the same cohort covariates and the same builder the provider
    itself uses. Held across the fold loop rather than rebuilt, the region's cell
    tensors stay resident in CPU memory for the run instead of being freed and re-read
    between folds; peak RSS is unchanged (a fold already holds the whole region while it
    runs), only the lifetime is.

    Batching is the CALLER's choice and is passed in as ``donor_chunks``: the IG
    producer hands the region roster over as ONE chunk and the GradientSHAP producer as
    one chunk per donor, and neither is arbitrary (see each ``_seaad_val_batches``).
    """

    def __init__(self, region: str, batches: list[dict],
                 sex_chunks: list[np.ndarray], age_chunks: list[np.ndarray]) -> None:
        self.region = region
        self._batches = batches
        self._sex_chunks = sex_chunks
        self._age_chunks = age_chunks

    @classmethod
    def build(
        cls, region: str, cohort, *, donor_chunks: list[list[str]],
        batch_builder: Callable[..., dict], age_mean: float, age_std: float,
    ) -> SeaadRegionBatches:
        """Build every chunk's batch, and cache the covariates the refresh needs.

        ``batch_builder`` is the CALLER's ``build_seaad_region_batch`` reference rather
        than this module's. Both producers share this class, so resolving the provider
        here would make the GradientSHAP producer's own module-level symbol dead and
        would quietly redirect anything that replaced it (a test's spy, a future
        provider swap) to the IG module instead.

        ``sex`` / ``age`` are read once per chunk in the SAME way the provider reads
        them (``cohort.covariates().reindex(donors)``), so :meth:`for_fold` reproduces
        the provider's metadata rather than approximating it.
        """
        covariates = cohort.covariates()
        batches, sex_chunks, age_chunks = [], [], []
        for donors in donor_chunks:
            batches.append(batch_builder(
                region, cohort, donors=donors,
                age_mean=age_mean, age_std=age_std,
                metadata_mode=_SEAAD_METADATA_MODE,
            ))
            chunk_covariates = covariates.reindex(donors)
            sex_chunks.append(chunk_covariates["sex"].to_numpy(dtype=float))
            age_chunks.append(chunk_covariates["age"].to_numpy(dtype=float))
        return cls(region, batches, sex_chunks, age_chunks)

    def for_fold(self, *, age_mean: float, age_std: float) -> list[dict]:
        """The region's batches with THIS fold's FiLM metadata vector.

        INERT FOR THE TWO GRADIENT PRODUCERS, and refreshed anyway. Both wrappers feed the
        head ``torch.zeros(B, d_metadata)`` rather than the batch's ``metadata`` key
        (``_ResDecCompositeWrapper.forward`` and
        ``_ChunkedEncoderCompositeWrapper.forward``), so nothing either producer writes
        depends on this refresh today. It is kept correct rather than dropped because the
        key is part of the batch contract this class hands out, the cost is 8 floats per
        donor, and a batch carrying one fold's metadata under another fold's model would
        be a defect waiting for the first consumer that reads it.

        Each batch is a fresh shallow copy over the same tensors, so a caller holding
        one fold's list while the next fold runs keeps its own metadata; the heavy
        tensors are shared, not copied.

        A batch with no ``metadata`` key is refused rather than given one: the refresh
        OVERWRITES the provider's vector, so silently ADDING the key would feed the head
        a FiLM input the per-fold rebuild never produced.
        """
        out: list[dict] = []
        for batch, sex, age in zip(self._batches, self._sex_chunks, self._age_chunks):
            if "metadata" not in batch:
                raise KeyError(
                    f"SEA-AD region {self.region!r} batch carries no 'metadata' key, so "
                    "the per-fold FiLM metadata refresh has nothing to replace; "
                    "build_seaad_region_batch is expected to emit it for every donor."
                )
            refreshed = dict(batch)
            refreshed["metadata"] = torch.as_tensor(
                build_seaad_metadata_vector(
                    sex, age, age_mean, age_std, mode=_SEAAD_METADATA_MODE,
                ),
                dtype=torch.float32,
            )
            out.append(refreshed)
        return out


class RunTiming:
    """Per-fold wall time, split into checkpoint-and-datamodule LOAD versus ATTRIBUTE.

    Task 3 is 99 process invocations, so 495 checkpoint loads and 495 datamodule builds
    for work that differs by one flag. If the load share is material, a single-process
    loop over a root's three arms recovers most of it with no method change at all, and
    that decision needs the ratio measured rather than assumed.

    What lands where: LOAD is the config merge, the checkpoint pick and
    ``load_fold_model_and_val_batches``. ATTRIBUTE is everything after it, which
    includes the SEA-AD region batch build -- that is neither the checkpoint nor the
    datamodule, and since the region is now built once per run it is paid on the first
    fold only, so it reads as a fold-0 outlier in the per-fold log rather than as a
    share of the totals.
    """

    def __init__(self) -> None:
        self.load_seconds = 0.0
        self.attribute_seconds = 0.0
        self.n_folds = 0

    def record(self, fold: int, *, load_seconds: float,
               attribute_seconds: float) -> None:
        self.load_seconds += load_seconds
        self.attribute_seconds += attribute_seconds
        self.n_folds += 1
        logger.info(
            "fold %d timing: load %.1fs, attribute %.1fs",
            fold, load_seconds, attribute_seconds,
        )

    def log_totals(self) -> None:
        total = self.load_seconds + self.attribute_seconds
        share = 100.0 * self.load_seconds / total if total > 0 else 0.0
        logger.info(
            "timing over %d fold(s): load %.1fs + attribute %.1fs = %.1fs "
            "(load is %.1f%% of the run)",
            self.n_folds, self.load_seconds, self.attribute_seconds, total, share,
        )

    def summary_block(self) -> dict:
        """The ``timing`` block stamped into every summary this run writes."""
        return {
            "load_seconds": round(self.load_seconds, 3),
            "attribute_seconds": round(self.attribute_seconds, 3),
        }


def _seaad_val_batches(
    args: argparse.Namespace, cfg, fold: int,
    cache: dict[str, SeaadRegionBatches] | None = None,
) -> list[dict]:
    """SEA-AD region batch(es) that replace ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does (its
    ``fold_age_stats`` -> ``compute_age_stats_from_training`` on
    ``splits["folds"][fold]["train"]``, lines 259-265 / 679-682), reads the ROSMAP
    ``metadata.csv`` from the same ``cfg.data.metadata_path`` the shared model-load
    used, and returns the region's batches: one element holding the whole roster when
    :func:`seaad_encoder_chunk_size` reads no chunk size off ``args``, otherwise one
    element per donor-chunk.

    The ATTRIBUTED roster is never split. Every ResDec-MHE stage routes through
    ``NPTStage``, whose attention runs over the BATCH axis (``npt_stage.py:104-121``), so
    the attributed ``f_hat_1`` for a donor depends on the donors co-batched with it, and
    re-chunking the head's context would change every SEA-AD attribution, observed and
    floor alike, with no change to the npz schema to show for it. What
    ``--seaad-encoder-chunk`` splits is the ENCODER's input only: the returned batches are
    donor-chunks that :class:`_ChunkedEncoderCompositeWrapper` encodes one at a time and
    then concatenates for ONE full-roster head call, exactly as
    ``whole_model/run_occlusion.py:331-335`` / ``occlusion.residual_ct_deltas_chunked`` do
    on this same cohort.

    The chunk size is read off ``args`` here rather than passed in, so this function and
    ``attribute_one_fold``'s branch resolve it through the ONE
    :func:`seaad_encoder_chunk_size` call site and cannot end up chunking the batches
    while attributing them un-chunked, or the reverse.

    Chunking is faithful because ``build_seaad_region_batch`` is called per chunk, so the
    collate's BATCH-RELATIVE quantities (the running ``cell_offsets`` and the ``31 * i``
    CCC node offset) are rebuilt for each chunk rather than sliced out of a full-roster
    batch, and the chunks are contiguous slices of ``seaad_region_roster``, so the
    chunk-concatenated donor order is the roster order.

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region). With ``cache=None`` the region is rebuilt from disk for this fold; see
    :class:`SeaadRegionBatches` for what that costs and for what is refreshed per fold.
    The cache key is the REGION ALONE, not ``(region, chunk_size)``, so a cached region is
    served whatever chunk size a later call asks for. That holds because the size comes
    off ``args``, which is fixed for a run. It is not enforced, so the caller LOGS the
    chunk sizes it actually got (``attribute_one_fold``) rather than the size it asked
    for, and a served-from-cache mismatch would show up there.

    The ROSMAP ``splits`` / ``metadata.csv`` are re-read on EVERY fold either way (a small
    JSON plus the same CSV the model-load already used) so the age stats are guaranteed
    identical to the loaded fold model's.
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


def _fold_donor_mean_baseline(args: argparse.Namespace, cfg, fold: int,
                              device: torch.device) -> torch.Tensor:
    """The fold's TRAINING donors' mean pseudobulk, as an IG baseline of shape [1, n_ct, n_genes].

    WHY THIS EXISTS. IG attributes ``(x - baseline) * integral(gradient)``. With a ZERO baseline and
    non-negative expression the first factor is identically ``x``, so attribution MAGNITUDE ranks by
    abundance by construction: Spearman(mean |attribution|, mean expression) is +0.9410 / +0.9242 /
    +0.9576 over 132,585 gene x cell-type pairs, which is why the top genes are mitochondrial and why
    no gene list from this pipeline has ever been reportable. A donor-mean baseline makes the first
    factor a DEVIATION FROM A TYPICAL BRAIN instead.

    TRAIN DONORS ONLY, AND IT IS ASSERTED. Averaging over all 516 would put the scored fold's own
    donors into the reference the fold is measured against. The disjointness check below aborts rather
    than warning, because a leaked baseline produces a plausible number rather than an error.

    COMPUTED ONCE PER FOLD BY THE CALLER, NEVER INSIDE THE ATTRIBUTION CALL. The ROSMAP path calls
    ``_ig_attribute_and_predict`` PER VAL BATCH while the SEA-AD path calls it ONCE over the whole
    roster, so a baseline built inside that function would be a per-batch mean on one cohort and a
    whole-roster mean on the other, silently making the two incomparable.

    The stored pseudobulk reaches the model untransformed (``PrecomputedDataset`` returns
    ``cached["pseudobulk"]`` verbatim), so this mean is in the same space as the model input and needs
    no normalisation to match.
    """
    # D-1 IS AN OPEN OPERATOR DECISION AND THIS FUNCTION WOULD OTHERWISE RESOLVE IT SILENTLY.
    # `args.splits_path` and `cfg.data.precomputed_dir` are the ROSMAP tree on BOTH cohort paths, so
    # running --cohort seaad with --ig-baseline donor_mean applies ROSMAP's donor-mean to SEA-AD, which
    # is Option B of D-1. That may well be the right choice - the SEA-AD path already sources ROSMAP
    # fold-train age statistics for FiLM z-scoring - but it must be CHOSEN, not inherited from which
    # arguments happened to be in scope. Refuse until it is stated.
    if str(getattr(args, "cohort", "rosmap")) == "seaad":
        src = getattr(args, "seaad_baseline_source", None)
        if not src:
            raise SystemExit(
                "--cohort seaad with --ig-baseline donor_mean requires --seaad-baseline-source, "
                "because the two cohorts would otherwise silently share ROSMAP's reference: this "
                "code reads the ROSMAP splits and precomputed tree on BOTH cohort paths, so the "
                "choice would be inherited from which arguments happen to be in scope rather than "
                "made. Pass 'rosmap' for one fixed "
                "reference across cohorts (Option B, consistent with how FiLM age stats already "
                "cross cohorts), or 'own' for each cohort's own donor-mean (Option A, attribution as "
                "deviation from a typical brain IN THAT COHORT). They answer different questions and "
                "give different transport numbers."
            )
        if src == "own":
            raise SystemExit(
                "--seaad-baseline-source own is not implemented: it needs the SEA-AD region's own "
                "donor tensors, which this function does not load. Implement it deliberately rather "
                "than letting 'own' silently fall through to the ROSMAP tree."
            )
        logger.info("fold %d: SEA-AD donor-mean baseline sourced from ROSMAP "
                    "(--seaad-baseline-source rosmap)", fold)

    splits = load_splits(str(args.splits_path))
    train_ids = [str(s) for s in splits["folds"][int(fold)]["train"]]
    val_ids = {str(s) for s in splits["folds"][int(fold)]["val"]}
    leaked = sorted(set(train_ids) & val_ids)
    if leaked:
        raise SystemExit(
            f"fold {fold}: {len(leaked)} donor(s) are in BOTH train and val, so the baseline would "
            f"contain the scored fold: {leaked[:5]}"
        )

    pre = Path(cfg.data.precomputed_dir)
    total, n = None, 0
    for sid in train_ids:
        f = pre / f"{sid}.pt"
        if not f.exists():
            continue
        pb = torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].to(torch.float32)
        total = pb.clone() if total is None else total + pb
        n += 1
    if n == 0:
        raise SystemExit(f"fold {fold}: no training donor tensors found under {pre}")
    if n < 0.9 * len(train_ids):
        raise SystemExit(
            f"fold {fold}: only {n} of {len(train_ids)} training donors had a tensor under {pre}. "
            "A baseline built from a fraction of the training set is not the training mean."
        )
    logger.info("fold %d: donor-mean IG baseline over %d/%d training donors",
                fold, n, len(train_ids))
    return (total / float(n)).unsqueeze(0).to(device)


def _require_shuffle_baseline_choice(args: argparse.Namespace) -> str:
    """With a MOVED baseline, is the floor's reference permuted along with the input? (decision D-5)

    Under a ZERO baseline the question does not exist. ``x_shuffled - 0`` IS the permuted
    ``x_real - 0``, so the two readings coincide and the pinned P-floor never had to answer it.

    Once the baseline is a donor-mean they diverge, and MEASURABLY so (EXP-249): with one shared
    unshuffled reference the floor's input term becomes ``x_shuffled - mean_unshuffled``, a
    mismatched difference through which gene identity re-enters via the reference. That arm stays
    abundance-coupled at +0.5398, against +0.3117 for the zero-baseline shuffled arm, although its
    input carries no gene identity at all. It also drove the ig/MEC transport margin from +0.1588
    to -0.0118, so which reading is used decides whether an arm looks alive or dead.

    Refuse to pick. Returns the stated choice.
    """
    kind = str(getattr(args, "input_shuffle", INPUT_SHUFFLE_NONE))
    if getattr(args, "ig_baseline", "zeros") == "zeros" or kind == INPUT_SHUFFLE_NONE:
        return "fixed"          # no moved baseline, or no shuffle: the readings coincide
    choice = getattr(args, "shuffle_baseline", None)
    if not choice:
        raise SystemExit(
            f"--input-shuffle {kind} with --ig-baseline donor_mean requires --shuffle-baseline, "
            "because whether the floor's REFERENCE is permuted along with its input changes the "
            "margin and there is no safe default. Pass 'matched' for a "
            "per-donor reference permuted with the SAME order, so the floor's input term is "
            "pi(x - mean), the faithful analog of the zero-baseline floor; or 'fixed' for one "
            "shared unshuffled reference, which was MEASURED to reintroduce the abundance "
            "coupling the donor-mean baseline exists to remove: its shuffled attributions stay "
            "correlated with expression at rho +0.54, against -0.19 for the matched reading, "
            "although the shuffled input carries no gene identity at all."
        )
    if choice == "matched" and kind != "gene_axis":
        raise SystemExit(
            f"--shuffle-baseline matched is only defined for --input-shuffle gene_axis, not "
            f"{kind!r}. gene_axis MOVES values between gene slots, which is what desynchronises "
            "them from a fixed reference. marginal_matched instead redraws each (cell type, gene) "
            "feature from its OWN marginal, so every value stays in its own slot and a fixed "
            "donor-mean reference is already gene-matched; there is nothing to permute. Use "
            "'fixed' there rather than inventing a permutation that has no counterpart."
        )
    return choice


def _matched_shuffle_baselines(
    val_batches: list, ig_baseline: torch.Tensor, *, fold: int,
) -> list[torch.Tensor]:
    """Per-donor donor-mean references permuted with the SAME order the input shuffle used.

    Returns one ``[n_i, n_ct, n_genes]`` tensor per batch, aligned with ``val_batches`` in order,
    so the ROSMAP per-batch loop and the SEA-AD whole-roster concatenation both line up.

    The order is drawn over the CONCATENATED roster shape, exactly as ``shuffle_chunk_batches``
    does, because that function concatenates the chunks and draws once so the chunking cannot
    reach the floor. Slicing that single draw back by batch size is the only way to recover the
    per-donor permutations; re-drawing per batch would consume a different number of random values
    and misalign every batch after the first (pinned by
    ``test_gene_axis_matched_baseline.py::test_per_batch_shape_gives_a_DIFFERENT_order_than_the_roster``).
    """
    sizes = [int(b["pseudobulk"].shape[0]) for b in val_batches]
    mean = ig_baseline.detach().cpu().numpy()                       # [1, n_ct, n_genes]
    shape = (sum(sizes), int(mean.shape[1]), int(mean.shape[2]))
    order = gene_axis_order_for_roster(shape, seed=fold)
    full = np.take_along_axis(np.broadcast_to(mean, shape), order, axis=2)
    out, start = [], 0
    for n in sizes:
        out.append(torch.from_numpy(np.ascontiguousarray(full[start:start + n])))
        start += n
    logger.info("fold %d: matched floor reference built for %d donor(s) over %d batch(es) "
                "(--shuffle-baseline matched)", fold, shape[0], len(sizes))
    return out


def _ig_attribute_and_predict(
    ig, wrapper, pseudobulk: torch.Tensor, args: argparse.Namespace,
    baseline: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One IG call plus the matching un-attributed prediction, as numpy rows.

    ONE definition for both cohort paths. The ROSMAP branch runs this per val batch and
    the SEA-AD branch once over the whole roster, and the two must stay the same
    attribution: same zero baseline, same ``n_steps``, same ``internal_batch_size``, and
    the prediction taken from the SAME wrapper under ``no_grad``. Two copies of five lines
    is how the two arms of a comparison drift apart one flag at a time, and one of these
    two callers is the G1-anchored ROSMAP path.

    ``ig`` and ``wrapper`` are unannotated on purpose: ``ig`` is a real
    ``IntegratedGradients`` in production and a stand-in in the seam tests, and ``wrapper``
    is either wrapper class.
    """
    # ``baseline`` is None on the historical zero-baseline path, which keeps that arm bit-identical.
    # A supplied baseline is either [1, n_ct, n_genes], which broadcasts over the example axis (the
    # shared donor-mean), or the full [n, n_ct, n_genes], which does not (the D-5 matched floor
    # reference, where each donor carries its OWN permutation of that mean). Captum accepts both.
    baselines = (torch.zeros_like(pseudobulk) if baseline is None
                 else baseline.to(pseudobulk.dtype).to(pseudobulk.device))
    if baselines.shape[0] not in (1, pseudobulk.shape[0]) or baselines.shape[1:] != pseudobulk.shape[1:]:
        raise SystemExit(
            f"baseline shape {tuple(baselines.shape)} matches neither the broadcast form "
            f"(1, {tuple(pseudobulk.shape[1:])}) nor the per-example form {tuple(pseudobulk.shape)}. "
            "A silently-broadcasting mismatch would attribute against the wrong reference."
        )

    # COMPLETENESS. Integrated Gradients only means anything if the attributions SUM to the change in
    # the function between the baseline and the input: sum(attr) == f(x) - f(baseline). Captum returns
    # that residual directly as the convergence delta, so the axiom is checked rather than assumed.
    # It matters more here than usual: changing the baseline changes f(baseline), and a baseline the
    # integration path cannot resolve at the configured n_steps would yield attributions that still
    # look like numbers. Enabled by --assert-completeness; it ABORTS rather than printing, because a
    # violated axiom means the output is not an attribution.
    tol = float(getattr(args, "assert_completeness", 0.0) or 0.0)
    if tol > 0.0:
        attr, delta = ig.attribute(
            pseudobulk,
            baselines=baselines,
            n_steps=int(args.n_steps),
            internal_batch_size=int(args.internal_batch_size),
            return_convergence_delta=True,
        )
        worst = float(delta.abs().max().detach().cpu())
        if worst > tol:
            raise SystemExit(
                f"IG COMPLETENESS VIOLATED: max |sum(attr) - (f(x) - f(baseline))| = {worst:.6g} "
                f"exceeds the --assert-completeness tolerance {tol:.6g} at n_steps="
                f"{int(args.n_steps)}. The attributions are not a decomposition of the prediction "
                f"change and must not be read. Raise --n-steps or revisit the baseline."
            )
        logger.info("IG completeness holds: max |delta| %.6g <= tol %.6g", worst, tol)
    else:
        attr = ig.attribute(
            pseudobulk,
            baselines=baselines,
            n_steps=int(args.n_steps),
            internal_batch_size=int(args.internal_batch_size),
        )
    with torch.no_grad():
        pred = wrapper(pseudobulk)
    return attr.detach().cpu().numpy(), pred.detach().cpu().numpy()


def attribute_one_fold(args: argparse.Namespace, fold: int,
                       device: torch.device, *,
                       seaad_cache: dict[str, SeaadRegionBatches] | None = None,
                       timing: RunTiming | None = None) -> dict:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "attribute, e.g. DFC/MTG/MEC); got --region=None."
        )
    load_start = time.perf_counter()
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    if args.metadata_path is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)

    # ONCE per fold, before either attribution branch, so the ROSMAP per-batch loop and the SEA-AD
    # whole-roster call receive the SAME reference. See _fold_donor_mean_baseline.
    shuffle_baseline_mode = _require_shuffle_baseline_choice(args)
    ig_baseline = (None if getattr(args, "ig_baseline", "zeros") == "zeros"
                   else _fold_donor_mean_baseline(args, cfg, fold, device))

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # IG requires fp32 for stable gradients (bf16 mantissa is too short).
    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )
    # The attributed function is differentiated with respect to the INPUT alone, so no
    # parameter gradient is ever computed. But matmul and bmm decide what to SAVE for
    # backward at FORWARD time, from requires_grad on BOTH operands, so a trainable weight
    # keeps the other operand resident for a grad_weight that is then pruned. Freezing
    # drops those saves. It changes no arithmetic that executes, forward or backward, so
    # the attribution is bitwise unchanged.
    model.requires_grad_(False)
    load_seconds = time.perf_counter() - load_start
    attribute_start = time.perf_counter()

    sids_all: list[str] = []
    attrs_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []

    # The SEA-AD encoder donor-chunk size, and the switch between the two attribution
    # paths below. ``None`` on ROSMAP always: its as-trained inference batch is 24 donors,
    # it fits, and it is the G1-anchored deployed path.
    chunk_size = seaad_encoder_chunk_size(args) if args.cohort == "seaad" else None

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: the SEA-AD region batch is structurally
        # identical to a ROSMAP val batch, so the attributed function (f̂_1, zeros
        # baseline) is unchanged.
        # ROSMAP folds PARTITION the cohort (one out-of-fold attribution per donor),
        # but every ROSMAP-trained fold model attributes the FULL SEA-AD roster here,
        # so this function returns one row per (fold, donor). The across-fold collapse
        # to a per-donor mean is main()'s job (fold_ensemble.collapse_or_concat),
        # deliberately NOT done inside this seam: a fold's rows must stay separable
        # until every fold has been attributed, and the abs-first sensitivity arm
        # needs those same signed per-fold rows.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = rosmap_val_loader(dm, args.input_shuffle)
    # STRUCTURAL FLOOR arm. Applied AFTER the cohort's batch source is chosen, so both
    # cohorts get the identical treatment, and BEFORE the per-batch loop, because the
    # shuffle must see the fold's whole roster (a per-batch call would rescope
    # marginal_matched's moments to one batch and hand every batch of a fold the same
    # rng stream). On the observed arm this is a pass-through. It is also what makes the
    # donor-chunking below inert for the floor: shuffle_chunk_batches concatenates the
    # chunks, draws once, and slices back, so the draw cannot see the chunking
    # (structural_floor.py:277-297, pinned by test_gradient_run_efficiency).
    val_loader = apply_input_shuffle(val_loader, args.input_shuffle, fold=fold)

    # D-5. On the matched reading the floor's reference is permuted with the SAME order as its
    # input, so the attribution's input term is pi(x - mean) rather than the mismatched
    # x_shuffled - mean_unshuffled. Built HERE because it needs the shuffled roster's batch sizes,
    # which are only known after the loader is materialised; the shared [1, n_ct, n_genes] mean was
    # already computed once per fold above and is what gets permuted.
    matched_baselines = None
    if shuffle_baseline_mode == "matched":
        val_loader = list(val_loader)
        matched_baselines = _matched_shuffle_baselines(val_loader, ig_baseline, fold=fold)

    if chunk_size is not None:
        # SEA-AD: ONE Captum call over the concatenated roster, so the NPT head still
        # attends over every donor, with the ENCODER run per donor-chunk under gradient
        # checkpointing inside the wrapper. See _ChunkedEncoderCompositeWrapper for why
        # both halves are needed and why the head call cannot be split.
        chunks = [
            move_batch_to_device(chunk, device, cast_float=True) for chunk in val_loader
        ]
        wrapper = _ChunkedEncoderCompositeWrapper(
            model, chunks, region=str(args.region),
        ).to(device)
        ig = IntegratedGradients(wrapper)
        sids = [str(s) for chunk in chunks for s in chunk["subject_ids"]]
        pseudobulk = torch.cat([chunk["pseudobulk"] for chunk in chunks], dim=0)
        # The chunk sizes the wrapper ACTUALLY holds, not the requested size: the region
        # cache is keyed by region alone, so a cached region could in principle have been
        # built for a different size (see _seaad_val_batches).
        logger.info(
            "fold %d: IG over %d donor(s), encoder chunks %s (requested <=%d)",
            fold, len(sids), list(wrapper.chunk_sizes), chunk_size,
        )
        # The wrapper holds every chunk's tensors; this list is the only other reference
        # and it is dead from here.
        del chunks

        # The chunks were concatenated in loader order just above, and the matched references were
        # sliced from a single roster-wide draw in that same order, so this cat lines them up.
        fold_baseline = (ig_baseline if matched_baselines is None
                         else torch.cat(matched_baselines, dim=0))
        attr, pred = _ig_attribute_and_predict(ig, wrapper, pseudobulk, args, fold_baseline)
        sids_all.extend(sids)
        attrs_all.append(attr)
        preds_all.append(pred)
    else:
        wrapper = _ResDecCompositeWrapper(model).to(device)
        ig = IntegratedGradients(wrapper)
        for bi, batch in enumerate(tqdm(val_loader, desc=f"fold {fold} IG", unit="batch")):
            sids = list(batch["subject_ids"])
            batch_d = move_batch_to_device(batch, device, cast_float=True)
            wrapper.set_fixed_inputs(batch_d)

            batch_baseline = (ig_baseline if matched_baselines is None
                              else matched_baselines[bi])
            attr, pred = _ig_attribute_and_predict(
                ig, wrapper, batch_d["pseudobulk"], args, batch_baseline,
            )
            sids_all.extend(sids)
            attrs_all.append(attr)
            preds_all.append(pred)

    if timing is not None:
        timing.record(
            fold, load_seconds=load_seconds,
            attribute_seconds=time.perf_counter() - attribute_start,
        )
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "attributions": np.concatenate(attrs_all, axis=0).astype(np.float32),
        "predictions_residual": np.concatenate(preds_all, axis=0).astype(np.float32),
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


def summarize(attr_npz_path: Path, ct_names: list[str], gene_names: list[str],
              top_k: int = 50, attr: np.ndarray | None = None) -> dict:
    """Build top-K summaries from the per-subject attribution array.

    Pass ``attr`` to use an in-memory array directly; otherwise the array is
    read back from ``attr_npz_path``. The path-based entry point is kept for
    callers (e.g. tests) that only have the saved ``.npz``.
    """
    if attr is None:
        attr = np.load(attr_npz_path, allow_pickle=True)["attributions"]  # [N, C, G]
    # The name lists index the same axes as ``attr``, so a short one is a caller wiring
    # error. Checked once here rather than absorbed at each lookup: a per-lookup fallback
    # emits a placeholder name into a summary that is otherwise complete and plausible.
    if len(ct_names) < attr.shape[1] or len(gene_names) < attr.shape[2]:
        raise ValueError(
            f"summarize needs one name per axis entry; got {len(ct_names)} cell-type "
            f"name(s) and {len(gene_names)} gene name(s) for an attribution of shape "
            f"{tuple(attr.shape)}"
        )
    abs_attr = np.abs(attr)

    global_importance = abs_attr.mean(axis=(0, 1))  # [G]
    per_ct_importance = abs_attr.mean(axis=0)       # [C, G]

    # All argsort calls below use ``kind="stable"`` so ties break by
    # original index — matches gsea_from_captum.py and keeps top-K rankings
    # deterministic across reruns.
    # Global top-K genes (averaged over subjects + cell types).
    top_global_idx = np.argsort(-global_importance, kind="stable")[:top_k]
    top_global = [
        {"gene": gene_names[i], "mean_abs_attribution": float(global_importance[i])}
        for i in top_global_idx
    ]

    # Per-cell-type top-K genes.
    top_per_ct: dict[str, list[dict]] = {}
    for c, ct in enumerate(ct_names[:per_ct_importance.shape[0]]):
        idx = np.argsort(-per_ct_importance[c], kind="stable")[:top_k]
        top_per_ct[ct] = [
            {"gene": gene_names[i],
             "mean_abs_attribution": float(per_ct_importance[c, i])}
            for i in idx
        ]

    # Top-K (cell_type, gene) pairs across the entire C × G heatmap.
    flat = per_ct_importance.flatten()
    top_pair_idx = np.argsort(-flat, kind="stable")[:top_k]
    top_pairs = []
    for k in top_pair_idx:
        c, g = divmod(int(k), per_ct_importance.shape[1])
        top_pairs.append({
            "cell_type": ct_names[c],
            "gene": gene_names[g],
            "mean_abs_attribution": float(per_ct_importance[c, g]),
        })

    # Per-cell-type total importance (summed over genes).
    per_ct_total = per_ct_importance.sum(axis=1)
    ct_rank = [
        {"cell_type": ct_names[c], "total_abs_attribution": float(per_ct_total[c])}
        for c in np.argsort(-per_ct_total, kind="stable")
    ]

    return {
        "n_subjects": int(attr.shape[0]),
        "n_cell_types": int(attr.shape[1]),
        "n_genes": int(attr.shape[2]),
        "top_global_genes": top_global,
        "top_genes_per_cell_type": top_per_ct,
        "top_cell_type_gene_pairs": top_pairs,
        "cell_types_ranked_by_total_attribution": ct_rank,
    }


def _load_gene_names(precomputed_dir: Path, n_genes: int) -> tuple[list[str], bool]:
    """Try to load the gene-name list from precomputed feature metadata.

    Thin wrapper over ``src.utils.gene_names.load_gene_names`` that returns
    a ``(names, used_real_names)`` tuple. The boolean flag lets the caller
    stamp ``_no_gene_names`` in the summary JSON when placeholders are
    used (downstream interpretability output is unreadable in that case).

    Used by both ``captum_composite_attribution`` and
    ``gradient_shap_smoothgrad_attribution`` (which imports this name).
    """
    return _load_gene_names_util(precomputed_dir, n_genes)


def stamp_ig_baseline(summary: dict, args: argparse.Namespace) -> None:
    """Stamp WHICH REFERENCE POINT the attribution was taken against.

    Without this an artifact cannot say whether it is a deviation from silence or from a typical
    brain, and the two are not comparable: the same npz schema, the same (C, G) shape, the same
    cohort/region/shuffle stamps, and a per-cell-type vector that correlates at +0.97 between them
    while the GENE level differs completely (coupling +0.9410 against +0.6402). A consumer that
    mixes them reports a baseline difference as a method-robustness or transport statistic.

    STAMPED ONLY ON THE NON-DEFAULT ARM, and that is not a compromise. Absent already means the zero
    reference: every artifact written before this flag existed used the hardwired zero baseline, and a
    run that passes `--ig-baseline zeros` produces the same attribution as one that passes nothing. So
    "absent" and "zeros" are the same statement, and the consumer-side guard reads them identically.

    Writing it unconditionally would widen the summary's KEY SET on every arm, and this producer's key
    set is a pinned contract that unrelated consumers assert on exactly
    (`test_gradient_input_shuffle.py::test_gs_summaries_stamp_the_real_kind_and_seed_rule` compares
    `set(summary)` for equality). An earlier version of this function did stamp unconditionally and
    broke 19 tests in files nobody had opened. A key that appears only on a genuinely new arm cannot do
    that, because no existing artifact or consumer has ever seen that arm.
    """
    if str(getattr(args, "ig_baseline", "zeros")) != "zeros":
        summary["ig_baseline"] = str(args.ig_baseline)


DEFAULT_PRED_ROOT = "outputs/canonical/p5_canonical_seed42"


def stamp_model_arm(summary: dict, args: argparse.Namespace) -> None:
    """Stamp WHICH TRAINED MODEL the attribution came off, for a non-default arm only.

    The npz schema, its (C, G) shape and every cohort, region, shuffle and baseline stamp are
    identical across models trained on different targets, so a consumer holding two of them has
    nothing to tell them apart. That is not hypothetical: this producer's default --ig-npz-path
    is the level arm's tree, and a decline-arm run that does not override it correlates its own
    attributions against the level arm's and stamps the result as method robustness.

    ABSENT MEANS THE DEFAULT ARM, the same reading `stamp_ig_baseline` uses, and for the same
    reason: this summary's key set is a contract that unrelated consumers assert on for equality,
    and stamping every arm unconditionally broke 19 tests in files nobody had opened.
    """
    if str(getattr(args, "pred_root", DEFAULT_PRED_ROOT)) != DEFAULT_PRED_ROOT:
        summary["model_arm"] = str(args.pred_root)


def stamp_shuffle_baseline(summary: dict, args: argparse.Namespace) -> None:
    """Stamp which floor reading produced this artifact, but ONLY for the non-default 'matched' arm.

    Deliberately additive and deliberately silent on every existing arm. Every artifact already
    on disk was produced with a shared reference, and widening a stamp schema that unrelated
    consumers read is how a figure-builder change once broke a test in a directory nobody had
    reason to run. A key that appears only on a brand-new arm cannot do that: no consumer reads
    that arm yet.

    It is worth a key at all because the choice is not recoverable from the numbers. Two floor
    arms with the same shuffle kind, same seed, same fold and same donor-mean differ only in
    whether the reference was permuted, and that difference moved a transport margin by 0.17.
    """
    if getattr(args, "shuffle_baseline", None) == "matched":
        summary["shuffle_baseline"] = "matched"


def stamp_encoder_chunk(summary: dict, args: argparse.Namespace) -> None:
    """Stamp ``encoder_chunk_size`` into a SEA-AD summary.

    SEA-AD ONLY, and the COHORT GUARD IS THE CALLER'S. This helper stamps whatever
    summary it is handed, so every call site must already be inside its own
    ``seaad``-only branch: a seaad-only key on a ROSMAP summary kills the
    content-derived cohort discriminator a consumer checks against.

    Worth a key because the size is a per-invocation choice that the code default does not
    determine: the largest rosters need a smaller value than the small ones tolerate, so
    across a 99-job grid different artifacts will carry different chunkings. The size does
    not change the attributed function, but it does change the float-level result (see
    :class:`_ChunkedEncoderCompositeWrapper`), so an artifact that cannot say which
    chunking produced it cannot be compared with one that can. ``null`` means the roster
    was attributed as ONE un-chunked batch.
    """
    summary["encoder_chunk_size"] = seaad_encoder_chunk_size(args)


def _require_expandable_segments(region: str) -> None:
    """Ensure the CUDA caching allocator uses expandable segments, or refuse to run.

    Not a tuning preference. On the large SEA-AD rosters the default allocator dies with
    12 to 15 GiB reserved but unallocated at chunk sizes whose ALLOCATED total fits, so
    the run fails for fragmentation rather than for capacity. The HGT edge step allocates
    large, short-lived blocks whose size varies with each chunk's edge count, which is the
    shape that fragments a size-bucketed allocator.

    Set here rather than only documented, because it is read by
    ``torch.cuda.CUDAAllocatorConfig`` at the first allocation, not at import, so setting
    it after ``import torch`` and before any CUDA tensor exists does take effect (verified
    on torch 2.8.0+cu129). ``main`` calls this before it allocates anything.

    An EXISTING value that lacks the option is refused, not overridden: the operator may
    have set something deliberate, and silently replacing it would make the run's memory
    behaviour differ from what the environment says it is.
    """
    current = os.environ.get(_ALLOC_CONF_ENV)
    if current is None or current.strip() == "":
        os.environ[_ALLOC_CONF_ENV] = _EXPANDABLE_SEGMENTS
        logger.info(
            "set %s=%s for the SEA-AD region %s (unset in the environment); the large "
            "rosters fail on allocator fragmentation without it",
            _ALLOC_CONF_ENV, _EXPANDABLE_SEGMENTS, region,
        )
        return
    options = [opt.strip() for opt in current.split(",")]
    if _EXPANDABLE_SEGMENTS not in options:
        raise ValueError(
            f"{_ALLOC_CONF_ENV} is set to {current!r}, which does not include "
            f"{_EXPANDABLE_SEGMENTS!r}, and the SEA-AD region {region!r} needs it: without "
            "expandable segments the large rosters die with 12 to 15 GiB reserved but "
            "unallocated at chunk sizes whose allocated total fits. Refusing to override "
            f"a deliberate setting. Either SET the expandable_segments option to True in "
            f"{_ALLOC_CONF_ENV} (appending a second one would leave a duplicate key), or "
            "unset the variable and let this script set it."
        )
    logger.info("%s=%s already carries %s", _ALLOC_CONF_ENV, current, _EXPANDABLE_SEGMENTS)


def _refuse_stacked_interpolation_steps(args: argparse.Namespace,
                                        roster_size: int) -> None:
    """Refuse an ``--internal-batch-size`` the chunked encoder could not map back.

    Captum runs ``max(1, internal_batch_size // n_examples)`` interpolation steps per
    forward (``captum/attr/_utils/batching.py:57``), and the SEA-AD roster IS the example
    count, so a value at or above twice the roster stacks two or more steps into one
    forward and hands the wrapper a multiple of the roster's rows. The wrapper refuses
    that, correctly, but it refuses it after five checkpoint loads on a 99-job grid, so
    the same condition is checked here from the roster size alone.
    """
    internal_batch_size = int(args.internal_batch_size)
    if internal_batch_size >= 2 * roster_size:
        raise ValueError(
            f"--internal-batch-size {internal_batch_size} is at or above twice the "
            f"SEA-AD region {args.region!r} roster ({roster_size} donors), so Captum "
            f"would stack {internal_batch_size // roster_size} interpolation steps into "
            "one forward and the chunked encoder could not map the stacked rows back "
            f"onto its per-chunk fixed inputs. Use a value below {2 * roster_size} "
            "(anything at or below the roster size behaves identically here, since "
            "Captum clamps up to the example count)."
        )


def _seaad_preflight(args: argparse.Namespace, device: torch.device) -> None:
    """Everything that can be refused before the first checkpoint load.

    The cohort is rebuilt here rather than threaded out of the fold loop: it reads the
    donor metadata only, not the per-donor ``.pt`` trees, and it runs once per run against
    five checkpoint loads.
    """
    if device.type == "cuda":
        _require_expandable_segments(str(args.region))
    roster_size = len(
        seaad_region_roster(
            SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=str(args.region))
        )
    )
    logger.info("SEA-AD region %s roster: %d donor(s)", args.region, roster_size)
    _refuse_stacked_interpolation_steps(args, roster_size)


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = shuffle_arm_out_dir(Path(args.out_dir), args.input_shuffle)
    # Both guards run on the RESOLVED arm directory, and BEFORE mkdir: an arm derived
    # from a deployed --out-dir is a sibling of the deployed artifacts, so a check on
    # the un-derived path would miss it, and a directory created before the refusal
    # would leave a stray empty arm dir behind on every refused run.
    refuse_canonical_interpretability_write(
        out_dir, allow_canonical_overwrite=args.allow_canonical_overwrite,
    )
    refuse_existing_outputs(
        out_dir, IG_OUTPUT_FILENAMES, allow_overwrite=args.allow_overwrite,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # ``is_available`` initialises the driver but allocates nothing through the caching
    # allocator, so the allocator config _seaad_preflight sets is still read in time.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s (input_shuffle=%s)", device, args.input_shuffle)
    if args.cohort == "seaad":
        _seaad_preflight(args, device)

    fold_order = range(N_FOLDS)
    # One region batch cache and one timer for the WHOLE fold loop: the region is
    # fold-invariant apart from its FiLM metadata (SeaadRegionBatches), and the
    # load-versus-attribute split is a per-run measurement (RunTiming).
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    timing = RunTiming()

    def _log_fold(fold: int, fold_dict: dict, resumed: bool) -> bool:
        logger.info("fold %d: %s attributions %s", fold,
                    fold_dict["attributions"].shape,
                    "resumed" if resumed else "extracted")
        return True

    # Each fold reaches disk as it finishes, and a re-invocation with the same
    # arguments serves the finished ones back instead of recomputing them. Only
    # reachable when the completed-output guards above did not fire, so resume
    # never touches a finished result.
    run = run_folds_with_resume(
        out_dir, list(fold_order),
        stamp=fold_spill_stamp("captum_ig", vars(args),
                               device_type=device.type, git_sha=git_sha(_WORKTREE_ROOT)),
        compute=lambda fold: attribute_one_fold(
            args, fold, device, seaad_cache=seaad_cache, timing=timing,
        ),
        after_fold=_log_fold,
    )
    per_fold = run.per_fold
    resumed_folds = run.resumed
    # The tuple holds a SECOND reference to the full per-(fold, donor) stack, so
    # the ``del per_fold`` below would free nothing while it is alive.
    del run
    timing.log_totals()

    ensemble = args.cohort == "seaad"
    context = f"cohort={args.cohort} region={args.region} out_dir={out_dir}"
    rows = collapse_or_concat(
        per_fold, fold_order, ("attributions", "predictions_residual"),
        ensemble=ensemble, context=context,
    )
    sids = rows.arrays["subject_ids"]
    attr = rows.arrays["attributions"]
    preds = rows.arrays["predictions_residual"]
    folds = rows.arrays["fold"]

    # This producer has no smoke arm: ``fold_order`` above is the full roster on every
    # invocation and ``build_parser`` defines no ``--smoke``. The stamp is written anyway
    # so a consumer reads one schema across both gradient producers, one of which does
    # have the arm.
    smoke = False
    attr_absfirst: np.ndarray | None = None
    if ensemble:
        logger.info("Ensembled folds %s -> %d donor(s)",
                    [int(f) for f in rows.require_stamps()[1]], len(sids))
        # The SIGNED per-fold rows, to disk, seaad only: ROSMAP's folds partition
        # the cohort, so each donor has exactly one row there and no cross-fold
        # stack exists to keep. Written FIRST, before the sensitivity arm
        # allocates on top of the stack, and stamped through the same helpers as
        # the summaries so a stamp cannot reach one artifact and not the other.
        # Its estimand names the pre-collapse rows rather than either collapse.
        per_fold_provenance: dict = {}
        stamp_provenance(per_fold_provenance, cohort=args.cohort,
                         region=args.region, smoke=smoke,
                         estimand=PER_FOLD_ESTIMAND,
                         **shuffle_stamps(args.input_shuffle))
        stamp_shuffle_baseline(per_fold_provenance, args)
        stamp_ig_baseline(per_fold_provenance, args)
        per_fold_provenance["timing"] = timing.summary_block()
        stamp_resumed_folds(per_fold_provenance, resumed_folds)
        stamp_fold_ensemble(per_fold_provenance, rows)
        stamp_encoder_chunk(per_fold_provenance, args)
        per_fold_path = out_dir / PER_FOLD_ATTRIBUTIONS_FILENAME
        save_per_fold_stack(per_fold_path, per_fold,
                            provenance=per_fold_provenance)
        logger.info("Wrote %s", per_fold_path)

        # SENSITIVITY arm: summarize() takes |.| AFTER the collapse, so the
        # primary per-cell-type score is |mean_f attr| while a single-fold ROSMAP
        # row gives |attr|. Where folds disagree in sign the collapsed magnitude
        # shrinks, cell-type-dependently, and Spearman is not invariant to that.
        # It is computed here rather than from the sidecar because the stack is
        # already resident, so reading it back would be a second full-size copy.
        attr_absfirst = average_rows_over_folds(
            per_fold, ("attributions",), expected_n_folds=N_FOLDS,
            context=context, per_fold_transform=np.abs,
        )["attributions"]
    # per_fold pins the full per-(fold, donor) stack, and everything below (the
    # summaries, the config reload) allocates on top of it.
    del per_fold

    n_subj, n_ct, n_genes = attr.shape
    logger.info("Total: %d subjects × %d cell types × %d genes (%.1f MB)",
                n_subj, n_ct, n_genes, attr.nbytes / 1e6)

    out_npz = out_dir / "composite_attributions.npz"
    if rows.n_folds_ensembled is None:
        np.savez(out_npz, subject_ids=sids, attributions=attr,
                 predictions_residual=preds, fold=folds)
    else:
        n_folds_arr, fold_ids_arr = rows.require_stamps()
        np.savez(out_npz, subject_ids=sids, attributions=attr,
                 predictions_residual=preds, fold=folds,
                 n_folds_ensembled=n_folds_arr, folds_ensembled=fold_ids_arr)
    logger.info("Wrote %s", out_npz)

    # Cell-type names from constants (truncate / pad to actual n_ct).
    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)

    # Gene names — best-effort from precomputed_dir; fall back to placeholders.
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)
    gene_names, used_real_gene_names = _load_gene_names(
        Path(cfg.data.precomputed_dir), n_genes
    )

    # Pass the in-memory attribution array (still live from the savez above)
    # so summarize() does not re-read the multi-MB .npz from disk.
    summary = summarize(out_npz, ct_names, gene_names, top_k=int(args.top_k), attr=attr)
    # Stamp gene-name provenance so a downstream consumer can detect that
    # ``gene_<i>`` placeholders were used (the summary is then unreadable
    # without re-running with a real sidecar).
    summary["_no_gene_names"] = not used_real_gene_names
    # Run provenance goes on BOTH cohorts: a consumer must be able to identify
    # the arm without first knowing the cohort.
    stamp_provenance(summary, cohort=args.cohort, region=args.region,
                     smoke=smoke, estimand=PRIMARY_ESTIMAND,
                     **shuffle_stamps(args.input_shuffle))
    stamp_shuffle_baseline(summary, args)
    stamp_ig_baseline(summary, args)
    stamp_model_arm(summary, args)
    # Cost, on BOTH cohorts (see RunTiming): the Task-3 gate reads the load share off
    # the artifact rather than off 99 scattered logs. Cohort-symmetric on purpose, so
    # the seaad-only fold-ensemble stamps stay the cohort discriminator.
    summary["timing"] = timing.summary_block()
    # Which folds came off a spill rather than being run here, so the timing
    # block above is read as covering this invocation's folds and not the artifact's.
    stamp_resumed_folds(summary, resumed_folds)
    # The fold-ensemble stamps are SEA-AD ONLY, deliberately. The presence of
    # ``fold_ensembled`` is the content-derived cohort discriminator downstream,
    # so tidying these into both branches would silently kill that guard.
    if rows.n_folds_ensembled is not None:
        stamp_fold_ensemble(summary, rows)
        stamp_encoder_chunk(summary, args)
    summary_path = out_dir / "composite_attribution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", summary_path)

    if attr_absfirst is not None:
        absfirst = summarize(out_npz, ct_names, gene_names,
                             top_k=int(args.top_k), attr=attr_absfirst)
        absfirst["_no_gene_names"] = not used_real_gene_names
        stamp_provenance(absfirst, cohort=args.cohort, region=args.region,
                         smoke=smoke, estimand=ABSFIRST_ESTIMAND,
                         **shuffle_stamps(args.input_shuffle))
        stamp_shuffle_baseline(absfirst, args)
        stamp_ig_baseline(absfirst, args)
        stamp_model_arm(absfirst, args)
        absfirst["timing"] = timing.summary_block()
        stamp_resumed_folds(absfirst, resumed_folds)
        stamp_fold_ensemble(absfirst, rows)
        stamp_encoder_chunk(absfirst, args)
        absfirst_path = out_dir / "composite_attribution_summary_absfirst.json"
        absfirst_path.write_text(json.dumps(absfirst, indent=2))
        logger.info("Wrote %s", absfirst_path)

    # Top-100 (cell_type, gene) pairs CSV — paper-table-ready. List slicing
    # already truncates if fewer than 100 pairs exist; no min() guard needed.
    top_pairs_top100 = summary["top_cell_type_gene_pairs"][:100]
    pd.DataFrame(top_pairs_top100).to_csv(out_dir / "top_pairs_table.csv", index=False)
    logger.info("Wrote %s", out_dir / "top_pairs_table.csv")

    print()
    print("=== Top-10 (cell_type, gene) pairs by mean |attribution| ===")
    for i, p in enumerate(summary["top_cell_type_gene_pairs"][:10], 1):
        print(f"  {i:>2}. {p['cell_type']:<40s}  {p['gene']:<20s}  {p['mean_abs_attribution']:.6f}")

    print()
    print("=== Cell types ranked by total attribution mass ===")
    for i, c in enumerate(summary["cell_types_ranked_by_total_attribution"][:10], 1):
        print(f"  {i:>2}. {c['cell_type']:<40s}  {c['total_abs_attribution']:.4f}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Captum IG composite attribution.")
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", default="outputs/splits.json")
    # The default must match downstream consumers which read
    # outputs/canonical/interpretability/captum_ig/ (e.g., make_attention_figures,
    # make_figures, gradient_shap_smoothgrad_attribution). Writing to the parent
    # dir would conflict with sibling artifacts there.
    p.add_argument("--out-dir", default="outputs/canonical/interpretability/captum_ig")
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument(
        "--assert-completeness", type=float, default=0.0,
        help="If > 0, request Captum's convergence delta and ABORT when any example's "
             "|sum(attr) - (f(x) - f(baseline))| exceeds this tolerance. Off by default so the "
             "historical runs are unchanged. Turn it on whenever the BASELINE changes: a new "
             "reference point changes f(baseline), and an integration path the configured n_steps "
             "cannot resolve still returns numbers that look like attributions.",
    )
    p.add_argument(
        "--seaad-baseline-source", choices=["rosmap", "own"], default=None,
        help="Which donor-mean the SEA-AD path uses as the IG baseline. REQUIRED when --cohort seaad "
             "is combined with --ig-baseline donor_mean, because there is no safe default: this code "
             "reads the ROSMAP splits and precomputed tree on both cohort paths, so leaving it "
             "unset would apply ROSMAP's reference to SEA-AD by inheritance rather than by choice. "
             "and would otherwise be inherited from the ROSMAP arguments in scope. 'rosmap' = one "
             "fixed reference across cohorts; 'own' = each cohort's own donor-mean (not yet "
             "implemented).",
    )
    p.add_argument(
        "--ig-baseline", choices=["zeros", "donor_mean"], default="zeros",
        help="IG reference point. 'zeros' (default) is the historical behaviour and is kept so the "
             "existing artifacts stay reproducible. 'donor_mean' uses the fold's TRAINING donors' "
             "mean pseudobulk, which makes attribution measure deviation from a typical brain rather "
             "than from silence. The zero baseline makes |attribution| rank by abundance BY "
             "CONSTRUCTION, because expression is non-negative so (x - 0) = x.",
    )
    p.add_argument(
        "--internal-batch-size", type=int, default=4,
        help="Captum's micro-batch over the STEP axis, not the example axis. Captum runs "
             "max(1, internal_batch_size // n_examples) interpolation steps per forward "
             "(captum/attr/_utils/batching.py:57), and a value below n_examples is "
             "clamped up to it with a warning. On --cohort rosmap n_examples is the "
             "as-trained 24-donor val batch, so this is a real memory-versus-speed lever. "
             "On --cohort seaad ONE batch carries the whole region roster, so every value "
             "below TWICE the roster size behaves identically (one step per forward), and "
             "every value at or above twice the roster stacks two or more steps into one "
             "forward, which the chunked encoder cannot map back onto its per-chunk fixed "
             "inputs and which main refuses pre-flight. It is therefore inert on seaad.",
    )
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument(
        "--metadata-path", type=Path, default=None,
        help="Override cfg.data.metadata_path (the directory containing "
             "metadata.csv). Useful when configs/default.yaml ships placeholder paths.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=None,
        help="Override cfg.data.precomputed_dir (PrecomputedDataset cache "
             "of R*.pt files).",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to attribute. 'rosmap' (default) is the deployed ROSMAP val "
             "path, with its source path and its artifact schema unchanged (NOT its "
             "numbers: GPU arithmetic here is not deterministic and is deliberately not "
             "made so). 'seaad' attributes the SEA-AD region batch from "
             "build_seaad_region_batch instead of dm.val_dataloader() (requires "
             "--region); the attributed function and wrapper are identical. NOTE: on "
             "seaad every fold attributes the full roster, so the per-fold rows are "
             "collapsed to ONE per-donor mean row, sorted by donor id, with fold=-1 "
             "and an added n_folds_ensembled scalar.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to attribute (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=SEAAD_ENCODER_CHUNK_DEFAULT,
        help="Donor-chunk size for the SEA-AD ENCODER sub-batching (default "
             f"{SEAAD_ENCODER_CHUNK_DEFAULT}). Read on --cohort seaad only. The encoder "
             "is run one donor-chunk at a time under gradient checkpointing, then the "
             "per-chunk embeddings are concatenated for ONE head call over the whole "
             "roster, so this bounds memory without changing the head's co-batch "
             "context. The default is the largest size measured to run on BOTH of the two "
             "biggest rosters with headroom on a 47.4 GB card (full DFC peaks 42.0 GiB at "
             "6, 44.3 at 8, and does not fit at 10; full MEC peaks 42.2 GiB at 6), and "
             "those runs need PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, which "
             "this script sets on the CUDA seaad path when it is unset. See "
             "SEAAD_ENCODER_CHUNK_DEFAULT for the full table. Raising it above the "
             "default is a speed lever for the SMALL regions only. A value at or above "
             "the roster size gives one chunk. Must be >= 1. Stamped into the SEA-AD "
             "summary as encoder_chunk_size, because it perturbs the result at float "
             "level even though it does not change the attributed function.",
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
             "INDEX, and writes to the sibling <out-dir>_shuffle_<kind>.",
    )
    p.add_argument(
        "--shuffle-baseline", choices=["matched", "fixed"], default=None,
        help="REQUIRED when --input-shuffle is a shuffle kind AND --ig-baseline is "
             "donor_mean; ignored otherwise, because with a zero baseline the two readings "
             "are identical ('x_shuffled - 0' IS the permuted 'x_real - 0'). 'matched' gives "
             "each donor a reference permuted with the SAME gene_axis order as its input, so "
             "the floor's input term is pi(x - mean), the faithful analog of the zero-baseline "
             "floor. 'fixed' keeps one shared unshuffled donor-mean, which was MEASURED to let "
             "gene identity back in through the reference: that arm stays abundance-coupled at "
             "+0.54 against -0.19 for the matched reading, although its input carries no gene "
             "identity at all. No default: the two readings give materially different margins, "
             "so the choice is stated rather than inherited.",
    )
    p.add_argument(
        "--allow-overwrite", action="store_true",
        help="Permit writing into a resolved out-dir that already holds this "
             "producer's npz or summary. Off by default: a retry writes to a NEW "
             "suffixed directory, so a rerun cannot silently replace an artifact a "
             "consumer has already read.",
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
    sys.exit(main(build_parser().parse_args()))
