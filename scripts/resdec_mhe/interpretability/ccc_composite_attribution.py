"""5-fold CCC interpretability sweep for ResDec-MHE canonical model.

For each fold:

1. Loads the max-R² ``best-*.ckpt`` from ``<pred-root>/fold{f}/checkpoints/``.
2. Runs one val-set forward pass with ``return_hgt_attention=True`` to extract
   HGT edge attention, aggregated at two levels:

   - per-edge-type (5-way): Secreted / ECM / Cell-Cell / Non-protein / Novel.
   - per-(source_ct, target_ct, edge_type): 31 × 31 × 5 triples, averaged over
     all HGT layers + attention heads + batches in the val set.

3. Runs per-edge-type ablation — 5 extra val passes, each with one edge type's
   rows dropped from every batch. Reports R² delta (baseline − ablated).

4. Aggregates (source_ct, target_ct, edge_type) attention across folds, then
   correlates the per-(source, target) summary against LIANA's CellChatDB
   reference (mean ``magnitude_rank`` over the same subject set). Aggregation
   across edge types is an edge-weighted mean (equivalent to summing attention
   mass and dividing by total edge count), which aligns with LIANA's pair-level
   score that does not split by edge type.

Outputs (default ``outputs/canonical/interpretability/ccc/``):

- ``ccc_importance.json``       — baseline / ablated R² per fold + aggregated
                                  per-edge-type attention + LIANA correlation.
- ``ccc_ablation_table.csv``    — per-fold × edge-type R² deltas (long format).
- ``ccc_edge_attention.csv``    — per-fold × (source, target, edge_type) mean
                                  attention (long format, aggregated across subjects).
- ``ccc_celltype_pair_importance.csv``
                                — cross-fold aggregated (source_ct, target_ct) importance
                                  + LIANA score (joined), used for correlation.

Usage
-----
::

    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/ccc_composite_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --liana-dir data/liana_cache/rosmap \\
        --out-dir outputs/canonical/interpretability/ccc

``--tabpfn-dir`` is no longer a CLI arg — the TabPFN outer cache path is read
from ``cfg.data.tabpfn_outer_dir`` and recorded in the provenance block.

The default ``--out-dir`` above is a direct child of the deployed attribution tree
and already holds the published tables, so a run into it is refused unless it passes
``--allow-canonical-overwrite`` (and ``--allow-overwrite`` for the files themselves).
A fresh run should point ``--out-dir`` at its own root instead.

Cohort seam
-----------
On ``--cohort rosmap`` (default) the 5 folds PARTITION the cohort, so the sweep
above is one out-of-fold pass per subject. On ``--cohort seaad`` every fold model
runs on the FULL SEA-AD region roster (from ``build_seaad_region_batch``, requires
``--region``), so the raw per-fold outputs carry ~5 rows per donor pending Phase-3
per-donor fold-averaging (see the seaad branch in ``analyze_one_fold``). The HGT
edge-attention extraction and the LIANA correlation run unchanged on the SEA-AD
batch, and the seaad run must pass the matching ``--liana-dir
data/liana_cache/seaad_<region>`` ground truth. The per-edge-type ablation's
composite R2 composes the head residual with the ROSMAP TabPFN outer cache (keyed
by ROSMAP subject IDs), so a real seaad run must point ``cfg.data.tabpfn_outer_dir``
at a SEA-AD outer cache keyed by SEA-AD donors, else the ablation's TabPFN lookup
raises (a Phase-3 concern, not wired here).
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.resdec_ccc_importance import (
    extract_hgt_edge_attention,
    liana_correlation,
    load_liana_reference,
    per_edge_type_ablation,
)
from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.inputs import (
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import (
    ALL_EDGE_TYPES,
    CELL_TYPE_ORDER,
    EDGE_TYPE_DISPLAY_NAMES,
    N_EDGE_TYPES,
)
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.utils.provenance import pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
    INPUT_SHUFFLE_NONE,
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

# LIANA columns where "higher = more important" (no sign flip needed for
# correlation). Rank-percentile columns (magnitude_rank / specificity_rank) are
# "lower = more important" and are handled with the default sign flip.
HIGHER_IS_BETTER_LIANA_COLS: frozenset[str] = frozenset({"lrscore", "lr_means"})

# The artifacts THIS script writes, and therefore the ones whose presence in --out-dir
# means a previous run is about to be clobbered.
CCC_OUTPUT_FILENAMES = (
    "ccc_importance.json",
    "ccc_ablation_table.csv",
    "ccc_edge_attention.csv",
    "ccc_celltype_pair_importance.csv",
)

logger = logging.getLogger(__name__)


def _idx_to_name(idx: int, names: tuple[str, ...] | list[str], prefix: str) -> str:
    """Map index → name; fall back to ``{prefix}_{idx}`` when out of range.

    Single source of truth for the three near-identical lambda blocks that
    used to map source_ct_idx / target_ct_idx / edge_type to their display
    names.
    """
    i = int(idx)
    if 0 <= i < len(names):
        return names[i]
    return f"{prefix}_{i}"


def _seaad_val_batches(
    args: argparse.Namespace, cfg, fold: int,
    cache: dict[str, SeaadRegionBatches] | None = None,
) -> list[dict]:
    """SEA-AD region batch that replaces ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does
    (``compute_age_stats_from_training`` on ``splits["folds"][fold]["train"]``),
    reads the ROSMAP ``metadata.csv`` from the same ``cfg.data.metadata_path`` the
    shared model-load used, builds the region ``SeaadCohort`` (only when the region is
    not already cached), and returns a one-element list holding the
    ``build_seaad_region_batch`` batch (so BOTH the fold attention-extraction loop AND
    the per-edge-type ablation sweep below consume it unchanged).

    Returns the FULL region roster for THIS fold (all donors) in a SINGLE batch:
    both consumers here already iterate WITHIN a batch (``extract_hgt_edge_attention``
    over the flat edge set, ``per_edge_type_ablation`` over the concatenated donors),
    so one multi-donor batch matches the ROSMAP val batches. The across-fold
    5-rows-per-donor reduction is a Phase-3 step (see the seaad branch). The ROSMAP
    ``splits`` / ``metadata.csv`` are re-read on every fold (a small JSON plus the same
    CSV the model-load already used) so the age stats are guaranteed identical to the
    loaded fold model's, a negligible re-read kept for that faithfulness guarantee.

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region). With ``cache=None`` the region's ``.pt`` tree is re-read from disk for this
    fold; the fold-varying part of the batch is the FiLM metadata vector alone, which
    :class:`SeaadRegionBatches` recomputes per fold from the same builder the provider
    uses.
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
            # Split through the SHARED helper rather than passing one whole-roster
            # chunk. The encoder's peak scales with the chunk size, not the roster,
            # and the largest rosters exhaust a 48 GB card unchunked. Nothing here is
            # differentiated and the branches run under no_grad, so no chunk's
            # activations are retained. This reassociates the encoder's arithmetic
            # (each chunk pads to its own roster), so the bar is a tolerance against a
            # matched control, never bit-identity.
            donor_chunks=split_donor_chunks(
                seaad_region_roster(cohort), seaad_encoder_chunk_size(args),
            ),
            batch_builder=build_seaad_region_batch,
            age_mean=age_mean, age_std=age_std,
        )
        if cache is not None:
            cache[region] = batches
    return batches.for_fold(age_mean=age_mean, age_std=age_std)


def analyze_one_fold(
    args: argparse.Namespace,
    fold: int,
    device: torch.device,
    *,
    seaad_cache: dict[str, SeaadRegionBatches] | None = None,
) -> dict:
    """Run the full CCC analysis on one fold: load ckpt → extract → ablate."""
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "analyze, e.g. DFC/MTG/MEC); got --region=None."
        )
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

    # Cast to fp32: attention accumulation in bf16 is too lossy for per-edge-type
    # means (attention weights ~1/n_edges; bf16 mantissa = 7 bits).
    lit_module, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: the SEA-AD region batch is structurally
        # identical to a ROSMAP val batch, so BOTH consumers below run on it
        # unchanged -- the HGT edge-attention extractor (step 1) AND the
        # per-edge-type ablation (step 2), which iterates this same val_loader.
        # NOTE (aggregation, THIS script): ROSMAP folds PARTITION the cohort (one
        # out-of-fold pass per donor), but every ROSMAP-trained fold model runs on the
        # FULL SEA-AD roster here, so main()'s across-fold concatenate yields ~5 rows
        # per SEA-AD donor (one per fold). Per-donor fold-averaging (ensemble, as in
        # EXP-074) is still a driver step for this script. The gradient-trio scripts
        # no longer share that state: they collapse in main() via
        # fold_ensemble.collapse_or_concat.
        # NOTE (seaad ablation R2 only): per_edge_type_ablation composes the head
        # residual with lit_module.tabpfn_val_map (the ROSMAP outer cache keyed by
        # ROSMAP subject IDs). On a SEA-AD batch the subject_ids are SEA-AD donors,
        # so a real seaad run must point cfg.data.tabpfn_outer_dir at a SEA-AD outer
        # cache keyed by those donors, else the composite lookup raises. The
        # attention extraction + LIANA correlation (ccc's primary comparison) do NOT
        # touch TabPFN and run cleanly here.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = rosmap_val_loader(dm, args.input_shuffle)
    # STRUCTURAL FLOOR arm, applied AFTER the cohort's batch source is chosen so both
    # cohorts get identical treatment, and seeded with the FOLD INDEX. On the observed
    # arm this is a pass-through of the object the cohort branch produced.
    val_loader = apply_input_shuffle(val_loader, args.input_shuffle, fold=fold)
    n_edge_types = N_EDGE_TYPES  # 5
    n_nodes_per_graph = len(CELL_TYPE_ORDER)  # 31

    # ---------------------------------------------------------------- #
    # 1. Walk val loader once with return_hgt_attention=True, calling  #
    #    the library extractor with return_pair_breakdown=True so the  #
    #    per-(source_ct, target_ct, edge_type) DataFrame is assembled  #
    #    in one place. We accumulate per-edge-type sums directly from  #
    #    the extractor's per-batch counts, then take an edge-weighted  #
    #    mean across batches.                                          #
    # ---------------------------------------------------------------- #
    per_type_sums = np.zeros(n_edge_types, dtype=np.float64)
    per_type_counts = np.zeros(n_edge_types, dtype=np.int64)

    pair_frames: list[pd.DataFrame] = []
    val_subject_ids: list[str] = []

    logger.info("fold %d: extracting HGT edge attention from val set", fold)
    # Bound before the loop so the release after it is defined for an empty loader.
    batch: dict | None = None
    for batch in tqdm(val_loader, desc=f"fold {fold} attention", unit="batch"):
        batch = move_batch_to_device(batch, device)
        attn_out = extract_hgt_edge_attention(
            lit_module.encoder,
            batch,
            device=device,
            n_edge_types=n_edge_types,
            n_nodes_per_graph=n_nodes_per_graph,
            return_pair_breakdown=True,
        )

        # Per-edge-type accumulation — combine per-batch per-type mean (finite
        # entries only) with per-batch edge counts into a global edge-weighted
        # mean across batches. per_layer_attention [n_layers, n_edge_types] has
        # NaN for absent types; their counts are 0 so they contribute nothing.
        per_type_mean_batch = attn_out["per_edge_type_attention"]  # [n_edge_types]
        per_type_counts_batch = attn_out["per_edge_type_counts"]  # [n_edge_types]
        for k in range(n_edge_types):
            cnt = int(per_type_counts_batch[k])
            if cnt == 0:
                continue
            per_type_counts[k] += cnt
            per_type_sums[k] += float(per_type_mean_batch[k]) * cnt

        pair_df = attn_out["per_pair_attention"]
        if not pair_df.empty:
            pair_df = pair_df.copy()
            pair_df["fold"] = fold
            # Weight the per-batch means by n_edges so cross-batch averaging
            # is equivalent to averaging over the full flat edge set.
            pair_df["weighted_sum"] = pair_df["mean_attention"] * pair_df["n_edges"]
            pair_frames.append(pair_df)

        # Batches are disjoint by val-loader contract; the cross-fold dedup
        # at `set().union(*[fr["val_subject_ids"] ...])` is defensive only.
        val_subject_ids.extend(list(batch["subject_ids"]))

    # Python leaves the loop variable bound after the loop ends, so without this the
    # last batch's DEVICE copy stays alive through the ablation sweep below, which
    # materialises its own device copy of every batch. On the SEA-AD path val_loader is
    # a one-element list, so that is two full device copies of the same roster resident
    # at once. Nothing below reads the loop variable.
    del batch

    # Cross-batch per-edge-type mean (edge-weighted).
    with np.errstate(invalid="ignore", divide="ignore"):
        per_type_mean = np.where(
            per_type_counts > 0,
            per_type_sums / np.maximum(per_type_counts, 1),
            np.nan,
        )

    # Cross-batch per-pair aggregation: re-group on the concatenated frame.
    if pair_frames:
        all_pairs = pd.concat(pair_frames, ignore_index=True)
        pair_agg = (
            all_pairs.groupby(["source_ct_idx", "target_ct_idx", "edge_type"], as_index=False)
            .agg(
                weighted_sum=("weighted_sum", "sum"),
                n_edges=("n_edges", "sum"),
            )
        )
        pair_agg["mean_attention"] = pair_agg["weighted_sum"] / pair_agg["n_edges"]
        pair_agg["fold"] = fold
        # Use _idx_to_name helper instead of three near-identical lambda blocks
        # (single source of truth for the bounds-check + fallback name format).
        pair_agg["source_ct"] = pair_agg["source_ct_idx"].map(
            lambda i: _idx_to_name(i, CELL_TYPE_ORDER, "ct")
        )
        pair_agg["target_ct"] = pair_agg["target_ct_idx"].map(
            lambda i: _idx_to_name(i, CELL_TYPE_ORDER, "ct")
        )
        pair_agg["edge_type_name"] = pair_agg["edge_type"].map(
            lambda i: _idx_to_name(i, ALL_EDGE_TYPES, "et")
        )
    else:
        pair_agg = pd.DataFrame(
            columns=[
                "source_ct_idx", "target_ct_idx", "edge_type",
                "weighted_sum", "n_edges", "mean_attention", "fold",
                "source_ct", "target_ct", "edge_type_name",
            ]
        )

    logger.info(
        "fold %d: per-edge-type attention mean = %s (counts=%s)",
        fold,
        np.round(per_type_mean, 4).tolist(),
        per_type_counts.tolist(),
    )

    # ---------------------------------------------------------------- #
    # 2. Per-edge-type ablation sweep (1 + n_edge_types passes).       #
    # ---------------------------------------------------------------- #
    if args.skip_ablation:
        logger.info("fold %d: per-edge-type ablation SKIPPED", fold)
        ablation = None
    else:
        logger.info("fold %d: running per-edge-type ablation", fold)
        ablation = per_edge_type_ablation(
            lit_module=lit_module,
            val_dataloader=val_loader,
            n_edge_types=n_edge_types,
            device=device,
            edge_type_names=list(ALL_EDGE_TYPES),
        )

    # ---------------------------------------------------------------- #
    # 3. Release GPU memory before the next fold.                      #
    # ---------------------------------------------------------------- #
    del lit_module, dm, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "fold": fold,
        "ckpt_path": str(ckpt_path),
        "val_subject_ids": val_subject_ids,
        "per_edge_type_attention_mean": per_type_mean.tolist(),
        "per_edge_type_edge_counts": per_type_counts.tolist(),
        "pair_agg": pair_agg,
        "ablation": ablation,
    }


def _tabpfn_outer_dir(base_cfg) -> str | None:
    """The configured TabPFN outer-cache path for the provenance block, or ``None``.

    ``OmegaConf.select`` yields ``None`` for an absent key, and ``str()`` over that
    stamps the literal ``"None"``, which a reader of the provenance block cannot
    distinguish from a path.
    """
    value = OmegaConf.select(base_cfg, "data.tabpfn_outer_dir", default=None)
    return None if value is None else str(value)


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    # Resolved BEFORE both guards so an arm cannot slip past a check made on the
    # un-derived --out-dir: the overwrite check would otherwise clear the wrong
    # directory. A shuffle arm is a SIBLING of the observed dir, never nested under it.
    out_dir = shuffle_arm_out_dir(Path(args.out_dir), args.input_shuffle)
    # Both guards run BEFORE mkdir: this script's default --out-dir is a direct child of
    # the deployed attribution tree and already holds published artifacts, and a
    # directory created before the refusal would leave a stray empty dir behind on every
    # refused run.
    refuse_canonical_interpretability_write(
        out_dir, allow_canonical_overwrite=args.allow_canonical_overwrite,
    )
    refuse_existing_outputs(
        out_dir, CCC_OUTPUT_FILENAMES, allow_overwrite=args.allow_overwrite,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    logger.info("Edge types: %s", ALL_EDGE_TYPES)

    # Load the fold-agnostic portion of the config once up front so we can
    # record cfg.data.tabpfn_outer_dir in the provenance block (the TabPFN
    # cache path is config-driven, not a CLI arg).
    base_cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    tabpfn_outer_dir = _tabpfn_outer_dir(base_cfg)

    # ──────────────────────────────────────────────────────────── #
    # Per-fold sweep                                               #
    # ──────────────────────────────────────────────────────────── #
    fold_results: list[dict] = []
    # One region batch cache for the WHOLE fold loop: the SEA-AD region is
    # fold-invariant apart from its FiLM metadata (SeaadRegionBatches).
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    for f in range(int(args.n_folds)):
        fr = analyze_one_fold(args, f, device, seaad_cache=seaad_cache)
        fold_results.append(fr)
        if fr["ablation"] is None:
            logger.info("fold %d done (ablation skipped)", f)
        else:
            logger.info(
                "fold %d done: baseline R²=%.4f",
                f, fr["ablation"]["baseline_r2"],
            )

    # ──────────────────────────────────────────────────────────── #
    # Aggregate ablation table (per-fold × edge-type)               #
    # ──────────────────────────────────────────────────────────── #
    abl_rows: list[dict] = []
    for fr in fold_results:
        if fr["ablation"] is None:
            continue
        for row in fr["ablation"]["per_edge_type"]:
            abl_rows.append({
                "fold": fr["fold"],
                "edge_type_idx": row["edge_type_idx"],
                "edge_type_name": row["edge_type_name"],
                "edge_type_display": EDGE_TYPE_DISPLAY_NAMES.get(
                    row["edge_type_name"], row["edge_type_name"]
                ),
                "baseline_r2": fr["ablation"]["baseline_r2"],
                "ablated_r2": row["ablated_r2"],
                "r2_delta": row["r2_delta"],
                "n_edges_ablated": row["n_edges_ablated"],
            })
    abl_df = pd.DataFrame(abl_rows)
    if abl_rows:
        abl_csv = out_dir / "ccc_ablation_table.csv"
        abl_df.to_csv(abl_csv, index=False)
        logger.info("Wrote %s (%d rows)", abl_csv, len(abl_df))
    else:
        # No empty table. A zero-row csv is indistinguishable from an ablation that
        # ran and found nothing, and a consumer would read the absence as a result.
        logger.info("ablation skipped on every fold; no ablation table written")

    # Per-edge-type aggregates across folds (mean R² delta).
    # std uses ddof=0 (pstdev) — project-wide convention matching canonical
    # N=10 perm summary + statistics.pstdev in aggregate_step_d/e.
    abl_summary = pd.DataFrame() if abl_df.empty else (
        abl_df.groupby(["edge_type_idx", "edge_type_name", "edge_type_display"], as_index=False)
        .agg(
            mean_baseline_r2=("baseline_r2", "mean"),
            mean_ablated_r2=("ablated_r2", "mean"),
            mean_r2_delta=("r2_delta", "mean"),
            std_r2_delta=("r2_delta", lambda x: float(x.std(ddof=0))),
            total_edges_ablated=("n_edges_ablated", "sum"),
        )
        .sort_values("mean_r2_delta", ascending=False)
    )

    # ──────────────────────────────────────────────────────────── #
    # Aggregate edge-attention per fold × (source, target, type)    #
    # ──────────────────────────────────────────────────────────── #
    all_pairs = pd.concat(
        [fr["pair_agg"] for fr in fold_results if not fr["pair_agg"].empty],
        ignore_index=True,
    )
    attn_csv = out_dir / "ccc_edge_attention.csv"
    all_pairs.to_csv(attn_csv, index=False)
    logger.info("Wrote %s (%d rows)", attn_csv, len(all_pairs))

    # ──────────────────────────────────────────────────────────── #
    # Cross-fold aggregation at (source_ct, target_ct) level        #
    # (LIANA's reference doesn't split by edge_type; we take an     #
    #  edge-weighted mean of per-edge-type attention, aligning with #
    #  LIANA's pair-level score. Equivalent to total attention mass #
    #  over total edge count, across folds × edge types.)           #
    # ──────────────────────────────────────────────────────────── #
    if not all_pairs.empty:
        pair_ct = (
            all_pairs
            .assign(weighted_mass=lambda d: d["mean_attention"] * d["n_edges"])
            .groupby(["source_ct", "target_ct"], as_index=False)
            .agg(
                weighted_mass=("weighted_mass", "sum"),
                total_edges=("n_edges", "sum"),
                n_folds_seen=("fold", "nunique"),
            )
        )
        pair_ct["importance"] = pair_ct["weighted_mass"] / pair_ct["total_edges"]
        pair_ct = pair_ct.drop(columns=["weighted_mass"])
    else:
        pair_ct = pd.DataFrame(columns=["source_ct", "target_ct", "importance", "total_edges", "n_folds_seen"])

    # ──────────────────────────────────────────────────────────── #
    # LIANA reference + correlation                                 #
    # ──────────────────────────────────────────────────────────── #
    logger.info("Loading LIANA reference from %s", args.liana_dir)
    # Union all val subjects across folds == every subject once (5-fold CV).
    all_val_subjects = sorted(set().union(*[fr["val_subject_ids"] for fr in fold_results]))
    liana_full = load_liana_reference(
        liana_dir=Path(args.liana_dir),
        subject_ids=all_val_subjects,
        score_col=args.liana_score_col,
    )
    logger.info(
        "LIANA: loaded %d rows from %d subjects (score_col=%s)",
        len(liana_full), liana_full["subject_id"].nunique(), args.liana_score_col,
    )

    # Correlation: our per-(source_ct, target_ct) importance ↔ LIANA score.
    # Sign of the LIANA score depends on the column: magnitude_rank /
    # specificity_rank are percentile ranks where lower = better (flip sign);
    # lrscore / lr_means are magnitude-style where higher = better.
    higher_is_better = args.liana_score_col in HIGHER_IS_BETTER_LIANA_COLS
    liana_corr = liana_correlation(
        our_ranking=pair_ct[["source_ct", "target_ct", "importance"]],
        liana_df=liana_full,
        score_col=args.liana_score_col,
        higher_is_better=higher_is_better,
    )
    logger.info(
        "LIANA correlation: Pearson=%.4f, Spearman=%.4f, n_pairs=%d, n_missing=%d",
        liana_corr["pearson_r"], liana_corr["spearman_rho"],
        liana_corr["n_pairs"], liana_corr["n_missing"],
    )

    # Save joined per-pair table (our importance + LIANA score) for plotting.
    if not pair_ct.empty:
        liana_pair = (
            liana_full.groupby(["source", "target"], as_index=False)[args.liana_score_col]
            .mean()
            .rename(columns={"source": "source_ct", "target": "target_ct"})
        )
        joined = pair_ct.merge(liana_pair, on=["source_ct", "target_ct"], how="left")
        joined = joined.rename(columns={args.liana_score_col: f"liana_{args.liana_score_col}"})
        joined_csv = out_dir / "ccc_celltype_pair_importance.csv"
        joined.to_csv(joined_csv, index=False)
        logger.info("Wrote %s (%d rows)", joined_csv, len(joined))

    # ──────────────────────────────────────────────────────────── #
    # Consolidated JSON report                                      #
    # ──────────────────────────────────────────────────────────── #
    report = {
        "provenance": {
            **shuffle_stamps(args.input_shuffle),
            "ablation_skipped": bool(args.skip_ablation),
            **({"encoder_chunk_size": seaad_encoder_chunk_size(args)}
               if args.cohort == "seaad" else {}),
            "pred_root": str(args.pred_root),
            "tabpfn_outer_dir": tabpfn_outer_dir,
            "liana_dir": str(args.liana_dir),
            "liana_score_col": args.liana_score_col,
            "liana_higher_is_better": bool(higher_is_better),
            "n_folds": int(args.n_folds),
            "edge_types": list(ALL_EDGE_TYPES),
            "edge_type_display_names": {
                k: EDGE_TYPE_DISPLAY_NAMES.get(k, k) for k in ALL_EDGE_TYPES
            },
            "n_cell_types": len(CELL_TYPE_ORDER),
            "ckpt_paths": {
                str(fr["fold"]): fr["ckpt_path"] for fr in fold_results
            },
            "val_subjects_union_n": len(all_val_subjects),
        },
        "per_fold": [
            {
                "fold": fr["fold"],
                "baseline_r2": (
                    None if fr["ablation"] is None
                    else fr["ablation"]["baseline_r2"]
                ),
                "baseline_n": (
                    None if fr["ablation"] is None
                    else fr["ablation"]["baseline_n"]
                ),
                "per_edge_type_attention_mean": fr["per_edge_type_attention_mean"],
                "per_edge_type_edge_counts": fr["per_edge_type_edge_counts"],
                "ablation": (
                    None if fr["ablation"] is None
                    else fr["ablation"]["per_edge_type"]
                ),
            }
            for fr in fold_results
        ],
        "ablation_summary_across_folds": abl_summary.to_dict(orient="records"),
        "liana_correlation": liana_corr,
    }
    report_path = out_dir / "ccc_importance.json"
    report_path.write_text(json.dumps(report, indent=2, default=_jsonify))
    logger.info("Wrote %s", report_path)

    # Human-readable stdout summary.
    print()
    print("=== Per-edge-type ablation (averaged across folds) ===")
    for r in abl_summary.itertuples():
        print(
            f"  [{r.edge_type_idx}] {r.edge_type_display:<24s}"
            f"  mean ΔR²={r.mean_r2_delta:+.4f} ± {r.std_r2_delta:.4f}"
            f"  (n_edges_total={r.total_edges_ablated})"
        )
    print()
    print("=== LIANA correlation (our importance vs LIANA "
          f"{args.liana_score_col}) ===")
    print(f"  Pearson r    : {liana_corr['pearson_r']:.4f}")
    print(f"  Spearman ρ   : {liana_corr['spearman_rho']:.4f}")
    print(f"  n_pairs      : {liana_corr['n_pairs']}")
    print(f"  n_missing    : {liana_corr['n_missing']}")

    return 0


def _jsonify(o):
    """Fallback encoder for NumPy scalars and arrays.

    Converts NaN/Inf to ``None`` explicitly (strict consumers reject the
    bare ``NaN`` token; not standard JSON). The single-fold edge case
    (``--n-folds 1``) produces NaN std_r2_delta which would otherwise hit
    this path and emit ``NaN``.
    """
    if isinstance(o, np.floating):
        x = float(o)
        if np.isnan(x) or np.isinf(x):
            return None
        return x
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float):
        if np.isnan(o) or np.isinf(o):
            return None
        return o
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Cannot JSON-serialize {type(o)}: {o!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="5-fold CCC interpretability sweep")
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    p.add_argument(
        "--liana-dir", default="data/liana_cache/rosmap",
        help="LIANA CCC ground-truth cache to correlate against. On "
             "--cohort=seaad pass the matching SEA-AD region cache, e.g. "
             "data/liana_cache/seaad_<region>; the default is the ROSMAP cache.",
    )
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--out-dir", default="outputs/canonical/interpretability/ccc")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument(
        "--liana-score-col",
        default="magnitude_rank",
        choices=["magnitude_rank", "specificity_rank", "lrscore", "lr_means"],
        help="LIANA column to correlate against. 'magnitude_rank' / "
             "'specificity_rank' are percentile ranks (lower = better); "
             "'lrscore' / 'lr_means' are magnitude-style (higher = better). "
             "Reported pearson_r/spearman_rho are sign-aligned to 'higher "
             "importance' direction — rank columns are sign-flipped "
             "internally, so a positive r/rho means 'our model agrees with "
             "LIANA' regardless of which column is selected.",
    )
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
        help="Cohort to analyze. 'rosmap' (default) is the deployed ROSMAP val "
             "path, byte-unchanged. 'seaad' sources the region batch from "
             "build_seaad_region_batch instead of dm.val_dataloader() (requires "
             "--region), feeding BOTH the HGT edge-attention extractor and the "
             "per-edge-type ablation. Pass the matching --liana-dir "
             "data/liana_cache/seaad_<region>. NOTE: every fold runs on the full "
             "roster, so raw outputs carry ~5 rows/donor (per-donor fold-averaging "
             "is a Phase-3 step), and the ablation's composite R2 needs a SEA-AD "
             "TabPFN outer cache (see analyze_one_fold).",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to analyze (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=None,
        help="SEA-AD only. Split the region roster into donor chunks of this size "
             "before the encoder, bounding peak VRAM by the chunk rather than by the "
             "roster. Default None runs the whole roster in one chunk, which exhausts "
             "a 48 GB card on the largest regions. Stamped into the summary as "
             "encoder_chunk_size so an artifact records which chunking produced it.",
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
        "--skip-ablation", action="store_true",
        help="Extract HGT edge attention without the per-edge-type R2 ablation. The "
             "ablation composes the TabPFN base term, whose outer cache is keyed by "
             "ROSMAP subject IDs, so it raises on a SEA-AD roster. This flag makes "
             "that an EXPLICIT choice: without it the run fails loudly rather than "
             "falling back to an encoder-only R2, which would report a different "
             "quantity per cohort under one column name.",
    )
    p.add_argument(
        "--allow-overwrite", action="store_true",
        help="Permit writing into an --out-dir that already holds this script's "
             "tables or json. Off by default: a retry writes to a NEW directory, so "
             "a rerun cannot silently replace an artifact a consumer has already read.",
    )
    p.add_argument(
        "--allow-canonical-overwrite", action="store_true",
        help="Permit writing into a DIRECT CHILD of "
             "outputs/canonical/interpretability/, the deployed attribution tree the "
             "supplementary tables and figures read. Off by default: regenerating "
             "those artifacts is legitimate but must be intentional. This script's "
             "own default --out-dir is such a child.",
    )
    return p


if __name__ == "__main__":
    sys.exit(main(build_parser().parse_args()))
