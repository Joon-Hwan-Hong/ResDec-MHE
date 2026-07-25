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
  - top_pairs_table.csv               — top-100 (cell_type, gene) pairs by mean |attribution|

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/captum_composite_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/captum_ig \\
        --n-steps 50 --internal-batch-size 4

Arguments
---------
    --config <path>            Phase YAML merged on top of configs/default.yaml
                               (default: canonical configs/resdec_mhe/canonical.yaml).
    --pred-root <path>         Per-fold output dir with fold{0..4}/checkpoints/best-*.ckpt.
    --splits-path <path>       Splits JSON (default: outputs/splits.json).
    --out-dir <path>           Output directory (created if missing).
    --n-steps <int>            IG interpolation steps (default 50; lower = faster but noisier).
    --internal-batch-size <int> IG's micro-batch over the STEP axis (default 4; raise if
                               VRAM permits). Captum splits the ``n_steps`` interpolation
                               points, never the examples: a value below the batch's
                               example count is clamped up to it with a warning
                               (``captum/attr/_utils/batching.py:50-58``), so on the
                               seaad path, where one batch carries the whole region
                               roster, only values ABOVE the roster size have any effect.
    --top-k <int>              Top-K rows to surface in summary tables (default 50).
    --input-shuffle <kind>     Structural-floor arm: none (default) / gene_axis /
                               marginal_matched. A shuffle kind redirects the output
                               to the sibling ``<out-dir>_shuffle_<kind>``.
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
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from omegaconf import OmegaConf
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
    PRIMARY_ESTIMAND,
    average_rows_over_folds,
    collapse_or_concat,
    stamp_fold_ensemble,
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
    shuffle_chunk_batches,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.training.resdec_lightning_module import ResDecLightningModule
from src.utils.cell_types import pad_cell_type_names
from src.utils.gene_names import load_gene_names as _load_gene_names_util
from src.utils.provenance import pick_max_r2_ckpt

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
# resolved out-dir means a previous run is about to be clobbered (contract section 9).
# ``top_pairs_table.csv`` and the seaad-only ``_absfirst`` summary are derived from
# these two and never exist without them, so listing them would add no coverage.
IG_OUTPUT_FILENAMES = (
    "composite_attributions.npz",
    "composite_attribution_summary.json",
)

logger = logging.getLogger(__name__)


def shuffle_arm_out_dir(out_dir: Path, kind: str) -> Path:
    """The output directory for one structural-floor arm (contract section 4).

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

    Uses the SINGLE-slot ``shuffle_chunk_batches`` on BOTH cohorts (contract section
    7), even though the committed occlusion floor branches to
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

    ``seed=fold``, matching ``run_structural_floor.py:401,404``. Inherited from the
    shipped floor, not re-derived here.

    The loader is materialized with ``list`` ONLY when a shuffle is requested:
    ``shuffle_chunk_batches`` shuffles the whole roster at once and so needs a
    ``Sequence``, while the observed arm must keep its streaming memory profile and
    hand the wrapper the very tensors the loader yielded.
    """
    if kind == INPUT_SHUFFLE_NONE:
        return val_batches
    return shuffle_chunk_batches(list(val_batches), kind, seed=fold)


class _ResDecCompositeWrapper(torch.nn.Module):
    """Wraps ResDecLightningModule's encoder + head as pseudobulk → scalar.

    Builds region_pseudobulk on the fly from the pseudobulk input, placing it, PER
    DONOR ROW, in one region slot and zeroing every other slot for that row. The
    per-row slot is read from ``batch["region_mask"]`` in :meth:`set_fixed_inputs`
    when EVERY row has exactly one active slot; otherwise every row defaults to
    ``PFC_REGION_IDX`` -- the ROSMAP behavior this class has always had
    (byte-identical, G1-anchored, matches the cached v8 canonical
    IG/GradientSHAP/SmoothGrad numbers, and is NOT changed here: a ROSMAP batch
    with any multi-slot donor row falls back to all-PFC exactly as before). On
    SEA-AD (D28: every donor row shares that region's real native anatomical
    slot, e.g. EC for MEC/LEC) this correctly attributes into the region's real
    slot instead of a hardcoded PFC placeholder. All other encoder inputs (CCC
    edges, cell_data, pathology, cell_type_mask) are held fixed via
    ``set_fixed_inputs()`` so they're treated as constants by autograd.

    Returns f̂_1 (the head's residual scalar) — TabPFN base is added at val
    time outside the gradient graph.
    """

    def __init__(self, lit_module: ResDecLightningModule):
        super().__init__()
        self.lit_module = lit_module
        self._fixed_kwargs: dict = {}
        self._d_metadata = lit_module._d_metadata
        self._active_slot_per_row: torch.Tensor | None = None

    def set_fixed_inputs(self, batch: dict) -> None:
        """Cache non-pseudobulk batch keys for the encoder forward.

        Also derives the per-row active region slot from ``batch["region_mask"]``
        for :meth:`forward`: when every donor row has exactly one active slot
        (SEA-AD's single-region-per-batch regime, D28, or an all-PFC-only ROSMAP
        batch), that per-row slot is used. Otherwise (mask absent, or ANY row has
        zero/multiple active slots -- the deployed multi-region ROSMAP regime)
        ``_active_slot_per_row`` is set to ``None``, and :meth:`forward` falls
        back to placing every row in ``PFC_REGION_IDX`` -- the original,
        unchanged behavior.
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
        # cognition not needed for forward-only; pop if present.
        kwargs.pop("cognition", None)

        enc_out = self.lit_module.encoder.forward_encoder_only(**kwargs)
        z = enc_out["attended"]  # [B, d_subject]

        # Metadata wiring is not needed for attribution — fall back to zeros.
        # FiLM is near-identity init at zero metadata, so prediction is
        # well-defined; this also matches the canonical zero-metadata FiLM
        # decision (real metadata HURTS — see project_resdec_mhe_phase5_results
        # and agent.md).
        metadata = torch.zeros(B, self._d_metadata, device=device, dtype=dtype)

        head_out = self.lit_module.head(z, metadata)
        return head_out["prediction"]  # [B]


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
    used, and returns a one-element list holding the region batch (so the fold IG loop
    below is unchanged).

    The region roster is batched WHOLE, deliberately. Every ResDec-MHE stage routes
    through ``NPTStage``, whose attention runs over the BATCH axis
    (``npt_stage.py:104-121``), so the attributed ``f_hat_1`` for a donor depends on the
    donors co-batched with it. ``run_occlusion.py:331-335`` makes the same call on this
    cohort explicitly, chunking the ENCODER to bound its memory while still running the
    head ONCE over the full roster so its deltas match a single full-roster forward.
    Splitting the roster here would change every SEA-AD attribution, observed and floor
    alike, with no change to the npz schema to show for it.

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region). With ``cache=None`` the region is rebuilt from disk for this fold, which is
    the behaviour every fold used to get; see :class:`SeaadRegionBatches` for what that
    cost and for what is refreshed per fold. The ROSMAP ``splits`` / ``metadata.csv``
    are re-read on EVERY fold either way (a small JSON plus the same CSV the model-load
    already used) so the age stats are guaranteed identical to the loaded fold model's.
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
            region, cohort, donor_chunks=[seaad_region_roster(cohort)],
            batch_builder=build_seaad_region_batch,
            age_mean=age_mean, age_std=age_std,
        )
        if cache is not None:
            cache[region] = batches
    return batches.for_fold(age_mean=age_mean, age_std=age_std)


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

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # IG requires fp32 for stable gradients (bf16 mantissa is too short).
    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )
    load_seconds = time.perf_counter() - load_start
    attribute_start = time.perf_counter()

    wrapper = _ResDecCompositeWrapper(model).to(device)
    ig = IntegratedGradients(wrapper)

    sids_all: list[str] = []
    attrs_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: the SEA-AD region batch is structurally
        # identical to a ROSMAP val batch, so the attributed function (f̂_1, zeros
        # baseline), the wrapper, and the loop below are all unchanged.
        # ROSMAP folds PARTITION the cohort (one out-of-fold attribution per donor),
        # but every ROSMAP-trained fold model attributes the FULL SEA-AD roster here,
        # so this function returns one row per (fold, donor). The across-fold collapse
        # to a per-donor mean is main()'s job (fold_ensemble.collapse_or_concat),
        # deliberately NOT done inside this seam: a fold's rows must stay separable
        # until every fold has been attributed, and the abs-first sensitivity arm
        # needs those same signed per-fold rows.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = dm.val_dataloader()
    # STRUCTURAL FLOOR arm. Applied AFTER the cohort's batch source is chosen, so both
    # cohorts get the identical treatment, and BEFORE the per-batch loop, because the
    # shuffle must see the fold's whole roster (a per-batch call would rescope
    # marginal_matched's moments to one batch and hand every batch of a fold the same
    # rng stream). On the observed arm this is a pass-through.
    val_loader = apply_input_shuffle(val_loader, args.input_shuffle, fold=fold)
    for batch in tqdm(val_loader, desc=f"fold {fold} IG", unit="batch"):
        sids = list(batch["subject_ids"])
        batch_d = move_batch_to_device(batch, device, cast_float=True)
        wrapper.set_fixed_inputs(batch_d)
        pseudobulk = batch_d["pseudobulk"]  # [B, n_ct, n_genes]

        baseline = torch.zeros_like(pseudobulk)
        attr = ig.attribute(
            pseudobulk,
            baselines=baseline,
            n_steps=int(args.n_steps),
            internal_batch_size=int(args.internal_batch_size),
        )
        with torch.no_grad():
            pred = wrapper(pseudobulk)

        sids_all.extend(sids)
        attrs_all.append(attr.detach().cpu().numpy())
        preds_all.append(pred.detach().cpu().numpy())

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
    abs_attr = np.abs(attr)

    global_importance = abs_attr.mean(axis=(0, 1))  # [G]
    per_ct_importance = abs_attr.mean(axis=0)       # [C, G]

    # All argsort calls below use ``kind="stable"`` so ties break by
    # original index — matches gsea_from_captum.py and keeps top-K rankings
    # deterministic across reruns.
    # Global top-K genes (averaged over subjects + cell types).
    top_global_idx = np.argsort(-global_importance, kind="stable")[:top_k]
    top_global = [
        {"gene": gene_names[i] if i < len(gene_names) else f"gene_{i}",
         "mean_abs_attribution": float(global_importance[i])}
        for i in top_global_idx
    ]

    # Per-cell-type top-K genes.
    top_per_ct: dict[str, list[dict]] = {}
    for c, ct in enumerate(ct_names[:per_ct_importance.shape[0]]):
        idx = np.argsort(-per_ct_importance[c], kind="stable")[:top_k]
        top_per_ct[ct] = [
            {"gene": gene_names[i] if i < len(gene_names) else f"gene_{i}",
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
            "cell_type": ct_names[c] if c < len(ct_names) else f"ct_{c}",
            "gene": gene_names[g] if g < len(gene_names) else f"gene_{g}",
            "mean_abs_attribution": float(per_ct_importance[c, g]),
        })

    # Per-cell-type total importance (summed over genes).
    per_ct_total = per_ct_importance.sum(axis=1)
    ct_rank = [
        {"cell_type": ct_names[c] if c < len(ct_names) else f"ct_{c}",
         "total_abs_attribution": float(per_ct_total[c])}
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s (input_shuffle=%s)", device, args.input_shuffle)

    fold_order = range(N_FOLDS)
    per_fold: dict[int, dict] = {}
    # One region batch cache and one timer for the WHOLE fold loop: the region is
    # fold-invariant apart from its FiLM metadata (SeaadRegionBatches), and the
    # load-versus-attribute split is a per-run measurement (RunTiming).
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    timing = RunTiming()
    for f in fold_order:
        d = attribute_one_fold(args, f, device, seaad_cache=seaad_cache, timing=timing)
        per_fold[f] = d
        logger.info("fold %d: %s attributions extracted", f, d["attributions"].shape)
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

    # SENSITIVITY arm (seaad only): summarize() takes |.| AFTER the collapse, so
    # the primary per-cell-type score is |mean_f attr| while a single-fold ROSMAP
    # row gives |attr|. Where folds disagree in sign the collapsed magnitude
    # shrinks, cell-type-dependently, and Spearman is not invariant to that. The
    # per-fold rows are gone once written, so the alternative estimand has to be
    # computed here or re-run on the whole GPU grid.
    attr_absfirst: np.ndarray | None = None
    if ensemble:
        logger.info("Ensembled folds %s -> %d donor(s)",
                    [int(f) for f in rows.require_stamps()[1]], len(sids))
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
    smoke = bool(getattr(args, "smoke", False))
    # Run provenance goes on BOTH cohorts: a consumer must be able to identify
    # the arm without first knowing the cohort.
    stamp_provenance(summary, cohort=args.cohort, region=args.region,
                     smoke=smoke, estimand=PRIMARY_ESTIMAND,
                     **shuffle_stamps(args.input_shuffle))
    # Cost, on BOTH cohorts (see RunTiming): the Task-3 gate reads the load share off
    # the artifact rather than off 99 scattered logs. Cohort-symmetric on purpose, so
    # the seaad-only fold-ensemble stamps stay the cohort discriminator.
    summary["timing"] = timing.summary_block()
    # The fold-ensemble stamps are SEA-AD ONLY, deliberately. The presence of
    # ``fold_ensembled`` is the content-derived cohort discriminator downstream,
    # so tidying these into both branches would silently kill that guard.
    if rows.n_folds_ensembled is not None:
        stamp_fold_ensemble(summary, rows)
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
        absfirst["timing"] = timing.summary_block()
        stamp_fold_ensemble(absfirst, rows)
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
    # CC1 fix: default must match downstream consumers which read
    # outputs/canonical/interpretability/captum_ig/ (e.g., make_attention_figures,
    # make_figures, gradient_shap_smoothgrad_attribution). Writing to the parent
    # dir would conflict with sibling artifacts there.
    p.add_argument("--out-dir", default="outputs/canonical/interpretability/captum_ig")
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument(
        "--internal-batch-size", type=int, default=4,
        help="Captum's micro-batch over the STEP axis, not the example axis. A value "
             "below the batch's example count is clamped up to it with a warning, so "
             "on --cohort seaad (one batch, the whole region roster) only values above "
             "the roster size change anything.",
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
             "path, byte-unchanged. 'seaad' attributes the SEA-AD region batch from "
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
