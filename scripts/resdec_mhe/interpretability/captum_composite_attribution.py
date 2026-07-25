"""Captum Integrated Gradients composite attribution for ResDec-MHE canonical model.

For each fold, loads the max-R² ``best-*.ckpt``, wraps the encoder + ResDec-MHE
head as a single-input module that takes pseudobulk ``[B, n_cell_types, n_genes]``
as the differentiable input and returns the head's residual scalar ``f̂_1`` (the
neural correction on top of TabPFN). Runs Integrated Gradients with a zero
baseline, then aggregates across all 5 folds → per-subject ``[N, n_cell_types,
n_genes]`` attribution matrix. (On ``--cohort rosmap`` the 5 folds PARTITION the
cohort, so concatenating them is one out-of-fold row per subject; on ``--cohort
seaad`` every fold model attributes the FULL SEA-AD roster, so the per-fold rows are
collapsed to one per-donor MEAN row by ``ensemble_folds_by_donor``, ordered by sorted
donor id rather than by fold.)

Why we attribute ``f̂_1`` rather than the composite ``ŷ = ŷ_tabpfn + f̂_1``:
TabPFN-2.6 predictions are pre-cached (in-context learning, not differentiable
in our PyTorch graph). IG on f̂_1 isolates what the encoder + head learned to
contribute on top of TabPFN, exactly the biologically interpretable signal
unique to our architecture. The TabPFN base is OUTSIDE the attributed function
by construction (it is added at val time outside the gradient graph), so
"attribution through the model" here means the encoder + head residual only,
not the composite prediction.

Output (default ``outputs/canonical/interpretability/captum_ig/``):
  - composite_attributions.npz       — keys: subject_ids [N], attributions [N, C, G],
                                        predictions_residual [N], fold [N]. On the
                                        fold-ensembled seaad path ``fold`` is the
                                        sentinel -1 (no single fold owns a collapsed
                                        row) and the scalar ``n_folds_ensembled``
                                        is added.
  - composite_attribution_summary.json
                                      — global top-K genes, per-cell-type top-K,
                                        top-K (cell_type, gene) pairs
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
    --internal-batch-size <int> IG's micro-batch size (default 4; raise if VRAM permits).
    --top-k <int>              Top-K rows to surface in summary tables (default 50).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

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

from src.analysis.whole_model.batch_provider import build_seaad_region_batch
from src.analysis.whole_model.fold_ensemble import average_over_folds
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

# The canonical fold count. Bound to one name so the fold loop and the
# ``expected_n_folds`` the ensemble enforces cannot drift apart.
_N_FOLDS = 5

logger = logging.getLogger(__name__)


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


def _seaad_val_batches(args: argparse.Namespace, cfg, fold: int) -> list[dict]:
    """SEA-AD region batch(es) that replace ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does (its
    ``fold_age_stats`` -> ``compute_age_stats_from_training`` on
    ``splits["folds"][fold]["train"]``, lines 259-265 / 679-682), reads the ROSMAP
    ``metadata.csv`` from the same ``cfg.data.metadata_path`` the shared model-load
    used, builds the region ``SeaadCohort``, and returns a one-element list holding
    the ``build_seaad_region_batch`` batch (so the fold IG loop below is unchanged).

    Returns the FULL region roster for THIS fold (all donors); ``main`` collapses the
    resulting per-(fold, donor) rows to one per-donor mean. The ROSMAP
    ``splits``/``metadata.csv`` are re-read here (a small JSON + the same CSV the
    model-load already used) so the age stats are guaranteed identical to the loaded
    fold model's -- a negligible re-read, kept for that faithfulness guarantee.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    batch = build_seaad_region_batch(
        args.region, cohort, age_mean=age_mean, age_std=age_std,
    )
    return [batch]


def attribute_one_fold(args: argparse.Namespace, fold: int,
                       device: torch.device) -> dict:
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
        # to a per-donor mean is main()'s job (ensemble_folds_by_donor), deliberately
        # NOT done inside this seam: a fold's rows must stay separable until every
        # fold has been attributed.
        val_loader = _seaad_val_batches(args, cfg, fold)
    else:
        val_loader = dm.val_dataloader()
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


def ensemble_folds_by_donor(
    per_fold: Mapping[int, Mapping[str, np.ndarray]],
    array_keys: Sequence[str],
    *,
    expected_n_folds: int,
) -> dict[str, np.ndarray]:
    """Collapse per-fold attribution rows to ONE per-donor mean row.

    ROSMAP's folds PARTITION the ROSMAP cohort, so concatenating the per-fold
    outputs already gives one out-of-fold row per subject. On an external cohort
    the folds carry no holdout meaning: every ROSMAP-trained fold model
    attributes the FULL roster, so the same concatenation gives one row per
    (fold, donor) and every downstream per-donor statistic counts a donor once
    per fold. This is the array-shaped adapter over
    ``src.analysis.whole_model.fold_ensemble.average_over_folds``, which owns the
    unweighted mean plus the roster and fold-count invariants; it is shared by
    the gradient-trio attribution scripts (IG here, GradientSHAP + SmoothGrad in
    ``gradient_shap_smoothgrad_attribution``, which imports this name).

    Row order is SORTED BY DONOR ID (``average_over_folds``'s contract), NOT the
    fold-then-arrival order the ROSMAP concatenation produces. ``subject_ids``
    and every collapsed array are built in that one order, so a consumer must
    not assume the two cohort paths share a row order.

    ``predictions_residual`` is one scalar per donor per fold, and
    ``average_over_folds`` REJECTS a 0-d score (a scalar would otherwise stand in
    for a whole score vector). Any 1-D per-fold array is therefore averaged as a
    shape-``(1,)`` vector per donor and squeezed back to 1-D here, rather than
    relaxing that guard.

    The mean accumulates in float64 inside ``average_over_folds``; each collapsed
    array is cast back to its per-fold input dtype so an ensembled npz keeps the
    dtype of the ROSMAP one it sits beside.

    Parameters
    ----------
    per_fold
        ``{fold_id: fold_dict}``, each fold dict shaped as ``attribute_one_fold``
        returns it: ``subject_ids`` plus one ``[n_rows, ...]`` array per key.
    array_keys
        Every key to collapse, ``predictions_residual`` included. Listing it
        explicitly keeps the caller's schema visible at the call site.
    expected_n_folds
        Fold count the run intended. A different count is an error, so a
        truncated or crashed run cannot pass as a whole one.

    Returns
    -------
    dict[str, numpy.ndarray]
        ``subject_ids`` (sorted donor ids), one collapsed array per requested
        key, a ``fold`` sentinel of ``-1`` (no single fold owns a collapsed row),
        the scalar ``n_folds_ensembled``, and ``folds_ensembled``, the sorted ids
        of the folds actually averaged. The count alone cannot say WHICH folds
        contributed, so a one-fold smoke artifact and a resumed run that lost a
        fold would otherwise be indistinguishable from each other.

    Raises
    ------
    ValueError
        If ``array_keys`` is empty, if a fold lists a donor twice, if a key's
        row count disagrees with that fold's subject-id count, or if a key's rank
        differs across folds. The roster, fold-count and score-shape failures are
        raised by ``average_over_folds``.
    """
    if not array_keys:
        raise ValueError(
            "array_keys is empty: there is nothing to collapse, and the roster "
            "and fold-count invariants would go unchecked."
        )

    fold_ids = sorted(per_fold)
    rosters: dict[int, list[str]] = {}
    for fold_id in fold_ids:
        roster = [str(sid) for sid in per_fold[fold_id]["subject_ids"]]
        duplicates = sorted({d for d, n in Counter(roster).items() if n > 1})
        if duplicates:
            raise ValueError(
                f"fold {fold_id} lists donor(s) {duplicates} more than once. "
                "Donors are keyed by id for the per-fold alignment, so a "
                "duplicate would silently drop all but one of that donor's rows."
            )
        rosters[fold_id] = roster
    donor_order = sorted({donor for roster in rosters.values() for donor in roster})

    collapsed: dict[str, np.ndarray] = {}
    for key in array_keys:
        scores: dict[int, dict[str, np.ndarray]] = {}
        ranks: set[int] = set()
        dtypes: list[np.dtype] = []
        for fold_id in fold_ids:
            arr = np.asarray(per_fold[fold_id][key])
            roster = rosters[fold_id]
            if arr.shape[0] != len(roster):
                raise ValueError(
                    f"fold {fold_id} key {key!r} has {arr.shape[0]} row(s) but "
                    f"{len(roster)} subject id(s); rows and ids must correspond."
                )
            ranks.add(arr.ndim)
            dtypes.append(arr.dtype)
            # 1-D means one scalar per donor: keep it a shape-(1,) vector so it
            # clears average_over_folds' 0-d rejection, then squeeze below.
            rows = arr.reshape(len(roster), 1) if arr.ndim == 1 else arr
            scores[fold_id] = dict(zip(roster, rows, strict=True))
        if len(ranks) > 1:
            raise ValueError(
                f"key {key!r} has a different rank in different folds "
                f"{fold_ids}: ranks {sorted(ranks)}."
            )
        averaged = average_over_folds(scores, expected_n_folds=expected_n_folds)
        stacked = np.stack([averaged[donor] for donor in donor_order])
        if ranks == {1}:
            stacked = stacked[:, 0]
        collapsed[key] = stacked.astype(np.result_type(*dtypes))

    return {
        "subject_ids": np.array(donor_order, dtype=object),
        **collapsed,
        "fold": np.full(len(donor_order), -1, dtype=np.int32),
        "n_folds_ensembled": np.array(len(fold_ids), dtype=np.int32),
        "folds_ensembled": np.array(fold_ids, dtype=np.int32),
    }


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    per_fold: dict[int, dict] = {}
    for f in range(_N_FOLDS):
        d = attribute_one_fold(args, f, device)
        per_fold[f] = d
        logger.info("fold %d: %s attributions extracted", f, d["attributions"].shape)

    n_folds_ensembled: int | None = None
    folds_ensembled: list[int] = []
    if args.cohort == "seaad":
        # Every ROSMAP-trained fold model attributed the FULL roster, so
        # concatenating would carry one row per (fold, donor). Collapse to the
        # per-donor mean; rows come back sorted by donor id, not fold order.
        ensembled = ensemble_folds_by_donor(
            per_fold,
            ("attributions", "predictions_residual"),
            expected_n_folds=_N_FOLDS,
        )
        sids = ensembled["subject_ids"]
        attr = ensembled["attributions"]
        preds = ensembled["predictions_residual"]
        folds = ensembled["fold"]
        n_folds_ensembled = int(ensembled["n_folds_ensembled"])
        folds_ensembled = [int(f) for f in ensembled["folds_ensembled"]]
        logger.info("Ensembled folds %s -> %d donor(s)", folds_ensembled, len(sids))
    else:
        # ROSMAP folds PARTITION the cohort: concatenating is already one
        # out-of-fold row per subject. Iterate the SAME range the fold loop above
        # used, so the published row order is fixed by that loop rather than
        # coinciding with it.
        sids = np.concatenate([per_fold[f]["subject_ids"] for f in range(_N_FOLDS)])
        attr = np.concatenate(
            [per_fold[f]["attributions"] for f in range(_N_FOLDS)], axis=0
        )
        preds = np.concatenate(
            [per_fold[f]["predictions_residual"] for f in range(_N_FOLDS)]
        )
        folds = np.concatenate([per_fold[f]["fold"] for f in range(_N_FOLDS)])

    n_subj, n_ct, n_genes = attr.shape
    logger.info("Total: %d subjects × %d cell types × %d genes (%.1f MB)",
                n_subj, n_ct, n_genes, attr.nbytes / 1e6)

    out_npz = out_dir / "composite_attributions.npz"
    if n_folds_ensembled is None:
        np.savez(out_npz, subject_ids=sids, attributions=attr,
                 predictions_residual=preds, fold=folds)
    else:
        np.savez(out_npz, subject_ids=sids, attributions=attr,
                 predictions_residual=preds, fold=folds,
                 n_folds_ensembled=np.array(n_folds_ensembled, dtype=np.int32))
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
    # Stamp the fold ensemble so a consumer can tell a collapsed per-donor row
    # from a raw per-(fold, donor) one without inspecting the fold sentinel.
    if n_folds_ensembled is not None:
        summary["fold_ensembled"] = True
        summary["n_folds_ensembled"] = n_folds_ensembled
        summary["folds_ensembled"] = folds_ensembled
    summary_path = out_dir / "composite_attribution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", summary_path)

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
    p.add_argument("--internal-batch-size", type=int, default=4)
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
    return p


if __name__ == "__main__":
    sys.exit(main(build_parser().parse_args()))
