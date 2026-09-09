"""Per-gene primitive bake-off (P1) + per-gene importance driver (Task 2.3, P4/P9/P10/P11).

Two stages, cohort-seam'd (``--cohort`` / ``--region``):

1. BAKE-OFF (ROSMAP only, residual target, P1/P10). For each of the 5 canonical folds
   compute the residual per-gene importance by TWO primitives -- ``occlusion`` (zero gene g
   in the pseudobulk) and ``permutation`` (a fold-seeded donor shuffle of gene g) -- and
   score each ranking by the P10 deletion-AUC (remove genes in DESCENDING importance in 5%
   steps, zero them in the pseudobulk, record the residual f_hat_1 R2 vs the true cognition
   label; AUC via ``np.trapz``; LOWER = more faithful). SELECT the lower-AUC primitive; if
   the two are within 0.02 SELECT ``occlusion`` (consistency with the per-CT primitive).
   The choice + BOTH deletion-AUCs are recorded.

2. PER-GENE IMPORTANCE (3 targets, both cohorts). The base + residual targets use the
   SELECTED primitive (P1 "use the selected primitive for all per-gene work"): base = the P4
   TabPFN per-gene occlusion/permutation (fit the fold regressor once, perturb gene g ->
   flatten -> select top-k -> predict; only the fold top-2000-reachable genes can move the
   base, others are EXACTLY 0, P9); residual = the deployed encoder per-gene forward with the
   CellTransformer cell branch cached ONCE per batch/chunk and reused across all genes (D20:
   an EXACT ~5x optimisation, cached-vs-naive max|diff| 1.2e-7; on SEA-AD this frees enough
   memory that the default is a SINGLE full-cohort forward, encoder-split chunking held in
   reserve as an OOM lever). The composite target is ALWAYS
   the whole-model OCCLUSION prediction-change (P11): composite = base_occlusion +
   residual_occlusion, the valid single-perturbation Delta-y-hat (``y_hat = y_base +
   f_hat_1``); a permutation-based composite would sum two UNCOORDINATED donor shuffles and
   is not a coherent prediction-change. When occlusion is selected (the tie-default), the
   base/residual reuse the same occlusion deltas so composite == base + residual (no extra
   compute); only a permutation selection needs the extra occlusion pass for the composite.
   Per-gene importance = mean over subjects of ``|Delta_g|``.

Cohort seam (identical to run_occlusion / run_loco):
  * ``rosmap`` (default) -- the 5 folds PARTITION the cohort; per-gene deltas are
    CONCATENATED across folds (out-of-fold, one occurrence per subject). The bake-off runs
    here (the residual R2 is meaningful on ROSMAP; EXP-074 shows the SEA-AD absolute R2 is
    negative, so the AUC is ROSMAP-only).
  * ``seaad`` (``--region <R>``) -- every ROSMAP-trained fold scores the FULL region roster;
    the per-donor ensemble is the MEAN over the 5 folds. The bake-off is NOT re-run: the
    selected primitive is read from the ROSMAP bake-off output (``--primitive auto``) or
    forced (``--primitive occlusion|permutation``). The residual batch comes from
    ``build_seaad_region_batch`` (real CCC edges); the base uses the ROSMAP-context ->
    SEA-AD-query path (EXP-074 base arm). The base context is ALWAYS the ROSMAP fold-train
    (P4), on BOTH cohorts.

Bracket seam (``--bracket``, P13): ``raw`` (default, PRIMARY) attributes the native
encoder inputs; ``scale-align`` (SEA-AD only) first rescales the SEA-AD encoder inputs
onto the ROSMAP fold-train per-gene mean/std with the REUSED EXP-074 full-stack
scale-align and writes under ``<out-dir>/scale_align/``. The base arm's TabPFN query
stays RAW under both brackets (the EXP-074 bracket governs the encoder inputs only).

PSEUDOBULK-ONLY CAVEAT (D14): "perturb gene g" touches ONLY the pseudobulk column
``[:, :, g]`` (and region_pseudobulk column g), NOT cell_data / ccc_edge_* /
cell_type_mask. The residual/composite delta is an HGT-pathway prediction change, not a
complete gene removal; this caveat is stamped in the output json.

BASE SELF-CHECK (ROSMAP-only, default ON via ``--check-base``): before the multi-hour job,
the recomputed UNoccluded per-gene base is verified against the deployed OOF base cache
(``tabpfn_outer_fold{f}.npz``, Spearman >= 0.999, hard-raise on drift), independently
guarding the run rather than relying on Task 2.1 having run. Skipped on ``--cohort seaad``
(the OOF cache is keyed by ROSMAP donors).

RUNTIME NOTE (M1, accepted): the ROSMAP bake-off computes the base for BOTH primitives per
fold (only the selected one feeds base/residual; the occlusion base always feeds the
composite). The unused primitive's base is <= the top-2000-reachable gene count of TabPFN
predicts/fold (P9), negligible vs the residual bake-off's 2 x n_genes encoder forwards, so
a two-phase (defer-base) refactor is not worth it.

The deployed ``configs/default.yaml`` ships PLACEHOLDER data paths, so ``--metadata-path``
and ``--precomputed-dir`` are REQUIRED to reach the real ROSMAP data (both default to the
verified on-disk dirs here).

Outputs (fresh dir; never clobbers a deployed output):
  * ``<out-dir>/per_gene_deltas.npz``       -- subject_ids, base/residual/composite
    per-gene delta arrays [N, n_genes] (+ per-subject ``fold`` on rosmap).
  * ``<out-dir>/per_gene_importance.json``  -- per-target per-gene importance vectors
    [n_genes] + the bake-off record + the D14 caveat + provenance.

Usage (ROSMAP real run; controller runs the heavy GPU job in tmux):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_per_gene_faithfulness.py \\
        --cohort rosmap \\
        --metadata-path data/metadata_ROSMAP \\
        --precomputed-dir data/precomputed
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.replication.base_transport import select_top_k
from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.brackets import (
    BRACKETS,
    BRACKET_NOTE,
    RAW,
    bracket_out_dir,
    prepare_seaad_batches,
    validate_bracket,
)
from src.analysis.whole_model.occlusion import (
    BASE_ESTIMATORS,
    base_estimator_kwargs,
    align_deltas_by_subject,
    composite_ct_deltas,
    deployed_residual_forward,
    ensemble_mean_over_folds,
    occlusion_batching_provenance,
)
from src.analysis.whole_model.per_gene import (
    DELETION_STEP,
    PRIMITIVE_TIE_TOL,
    base_per_gene_deltas,
    deletion_auc,
    per_gene_importance_from_deltas,
    per_gene_occlusion_deltas,
    per_gene_occlusion_deltas_chunked,
    per_gene_permutation_deltas,
    per_gene_permutation_deltas_chunked,
    select_primitive,
    zero_gene_in_batch,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.feature_loaders import (
    compute_age_stats_from_training,
    load_flat_features,
    load_base_context_targets,
)
from src.data.splits import load_splits
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.tabpfn._helpers import (
    filter_usable_subjects,
    outer_output_filename,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k

logger = logging.getLogger("run_per_gene_faithfulness")

# SEA-AD cohort config (relative to the repo-root cwd, matching the sibling seam'd
# scripts). Only read on the ``--cohort seaad`` path.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"
_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"

_TARGETS = ("base", "residual", "composite")

_ROSMAP_DEFAULT_OUT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/per_gene"
)
_SEAAD_OUT_ROOT = _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/per_gene"

# D14 pseudobulk-only faithfulness caveat, stamped in every output json.
_PSEUDOBULK_ONLY_CAVEAT = (
    "Pseudobulk-only per-gene perturbation (D14): 'perturb gene g' touches ONLY the "
    "pseudobulk column [:, :, g] (and region_pseudobulk column g), NOT cell_data / "
    "cell_offsets / ccc_edge_* / cell_type_mask. Gene g's expression persists in the "
    "per-cell transformer branch and its CCC edges persist in the graph, so the "
    "residual/composite delta is an HGT-pathway prediction change, NOT a complete gene "
    "removal. This keeps the per-gene layer comparable to the gradient/IG methods (which "
    "attribute the pseudobulk only)."
)

_DELETION_AUC_SCORING = (
    "P10 deletion-AUC: rank genes by importance, remove them in DESCENDING order in 5% "
    "steps (fractions 0.0..1.0), ZERO the top-fraction genes in the pseudobulk, and record "
    "the RESIDUAL target's prediction (the deployed encoder forward f_hat_1) R2 vs the true "
    "cognition label; deletion-AUC = np.trapz(R2, fractions). LOWER = more faithful. The "
    "residual f_hat_1 is scored directly (not composed with the base): the selection is a "
    "relative comparison of the occlusion vs permutation rankings, both scored identically. "
    "IT IS NOT INVARIANT TO A FIXED ADDITIVE BASE, and an earlier version of this string "
    "claimed it was. With base b, arm predictions p_A/p_B and label y, writing r = y - b: "
    "sum((y-p_A)^2) - sum((y-p_B)^2) = [sum((r-p_A)^2) - sum((r-p_B)^2)] + 2*sum(b*(p_B-p_A)). "
    "The cross term is not zero in general, so neither the AUC value nor the SIGN of the "
    "arm difference carries over between the residual-scored and composite-scored regimes. "
    "That matters here because the two regimes are far apart (R2(base, y) is 0.32 to 0.53 "
    "against R2(f_hat_1, y) of -0.20 to -0.52) and the observed arm gap is 0.0121 against a "
    "0.02 tolerance, so the tie-break is decided inside the margin this omission concerns."
)

# ROSMAP base self-check thresholds (rank + loose value; NOT bitwise -- TabPFN GPU
# inference is not reproducible), mirroring run_occlusion._check_base_faithfulness.
_BASE_CHECK_SPEARMAN_MIN = 0.999
_BASE_CHECK_ATOL = 1e-2


# --------------------------------------------------------------------------- #
# ROSMAP base self-check (runtime invariant, before the multi-hour job)
# --------------------------------------------------------------------------- #
def _check_base_faithfulness(
    fold: int, sids: list[str], unocc_base: np.ndarray, base_oof_dir: Path | str
) -> None:
    """Assert the recomputed UNoccluded per-gene base reproduces the deployed OOF base cache.

    Byte-identical policy to ``run_occlusion._check_base_faithfulness`` (the per-gene base
    reuses the same fit-once / unoccluded-predict recipe as ``base_ct_deltas``): loads
    ``tabpfn_outer_fold{fold}.npz`` (keys ``val_subject_ids`` / ``y_tabpfn``), aligns on
    subject id, and requires ``Spearman(unocc_base, cached y_tabpfn) >= 0.999`` (else RAISE =
    a STOP: the base recipe drifted). RANK + loose value, NOT bitwise (TabPFN GPU inference
    is not reproducible); the ``np.allclose(atol=1e-2, rtol=0)`` value check is a SOFT warn
    only. Skips (warn) when the cache is absent or fewer than 3 subjects overlap.
    """
    npz_path = outer_output_filename(Path(base_oof_dir), fold, _FEATURE_SET)
    if not npz_path.is_file():
        logger.warning(
            "base self-check fold %d: cached OOF base %s absent; skipping (a fresh "
            "checkout may lack it -- the real ROSMAP run should have it).", fold, npz_path,
        )
        return
    cache = np.load(npz_path, allow_pickle=True)
    cached_map = {
        str(s): float(v) for s, v in zip(cache["val_subject_ids"], cache["y_tabpfn"])
    }
    recomputed: list[float] = []
    cached: list[float] = []
    for i, sid in enumerate(sids):
        if sid in cached_map:
            recomputed.append(float(unocc_base[i]))
            cached.append(cached_map[sid])
    n_shared = len(recomputed)
    if n_shared < 3:
        logger.warning(
            "base self-check fold %d: only %d subjects shared with the OOF cache "
            "(<3, Spearman ill-defined); skipping.", fold, n_shared,
        )
        return
    recomputed_arr = np.asarray(recomputed, dtype=np.float64)
    cached_arr = np.asarray(cached, dtype=np.float64)
    rho, _ = spearmanr(recomputed_arr, cached_arr)
    if not np.isfinite(rho) or rho < _BASE_CHECK_SPEARMAN_MIN:
        raise ValueError(
            f"BASE SELF-CHECK FAILED (fold {fold}): Spearman(unoccluded per-gene base, "
            f"cached compute_outer y_tabpfn) = {rho:.6f} < {_BASE_CHECK_SPEARMAN_MIN} over "
            f"{n_shared} shared subjects. The base recipe has drifted from the deployed OOF "
            "base -- STOP and reconcile before the heavy run (use --no-check-base only after "
            "confirming the drift is benign)."
        )
    max_abs = float(np.max(np.abs(recomputed_arr - cached_arr)))
    if not np.allclose(recomputed_arr, cached_arr, atol=_BASE_CHECK_ATOL, rtol=0):
        logger.warning(
            "base self-check fold %d: Spearman %.6f PASS (rank preserved) but loose value "
            "check max|diff|=%.4f > %g (expected under GPU nondeterminism).",
            fold, rho, max_abs, _BASE_CHECK_ATOL,
        )
    else:
        logger.info(
            "base self-check fold %d: PASS (Spearman %.6f, max|diff|=%.4f <= %g).",
            fold, rho, max_abs, _BASE_CHECK_ATOL,
        )


# --------------------------------------------------------------------------- #
# Per-fold building blocks (base context + SEA-AD chunks; identical to run_occlusion)
# --------------------------------------------------------------------------- #
def _load_base_context(cfg, args: argparse.Namespace, fold: int, splits: dict):
    """ROSMAP fold-train base context (P4): (X_ctx_topk, y_ctx, top_k_indices).

    Byte-identical prep to ``run_occlusion._load_base_context`` (load the fold-train flat
    feature-set-"A" vectors + ``cogn_global`` labels, drop context ids missing either, then
    select the fold's top-2000 columns). This is the ROSMAP context for BOTH cohorts (the
    SEA-AD base transport predicts the SEA-AD query from the ROSMAP context, EXP-074 base
    arm). ``splits`` is loaded once in ``main()`` and threaded through.
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(args.metadata_path) / "metadata.csv"
    precomputed_dir = Path(args.precomputed_dir)

    features = load_flat_features(precomputed_dir, train_ids)
    targets = load_base_context_targets(cfg, metadata_csv, train_ids, fold)
    kept_ids, dropped_no_feat, dropped_no_tgt = filter_usable_subjects(
        train_ids, features, targets
    )
    logger.info(
        "fold %d: base context usable=%d/%d (dropped no_features=%d, no_target=%d)",
        fold, len(kept_ids), len(train_ids), dropped_no_feat, dropped_no_tgt,
    )
    X_ctx_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
    y_ctx = np.array([targets[s] for s in kept_ids], dtype=np.float32)

    top_k_path = top_k_filename(Path(args.top_k_dir), args.top_k, fold, _FEATURE_SET)
    indices = load_validated_top_k(top_k_path, X_ctx_full.shape[1], _FEATURE_SET)
    return select_top_k(X_ctx_full, indices), y_ctx, indices


def _seaad_chunk_batches(
    args: argparse.Namespace, cfg, fold: int, splits: dict
) -> list[dict]:
    """SEA-AD region batches for THIS fold (a single full-cohort chunk by default; D20).

    Sources the FiLM ``age_mean`` / ``age_std`` from the ROSMAP fold-train split (never a
    leaked SEA-AD statistic), builds the region ``SeaadCohort``, and returns ONE
    ``build_seaad_region_batch`` batch per chunk over ``seaad_region_roster`` in CONTIGUOUS
    order. With ``--seaad-encoder-chunk`` unset (the default, ``None``) the whole roster is a
    SINGLE full-cohort chunk (no encoder split): the cached cell branch (D20) frees the ~12
    GiB of transient CellTransformer activations, so the full-cohort per-gene forward should
    fit even for the densest region (MEC). A positive ``--seaad-encoder-chunk`` re-adds
    encoder-split chunking (a memory lever, exact -- the NPT head still attends over the FULL
    cohort) ONLY if a real-GPU run still OOMs.
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    roster = seaad_region_roster(cohort)
    if args.seaad_encoder_chunk is None:
        chunks = [roster]  # single full-cohort chunk (no encoder split; cached cell branch)
    else:
        chunk_size = max(1, int(args.seaad_encoder_chunk))
        chunks = [roster[i : i + chunk_size] for i in range(0, len(roster), chunk_size)]
    return [
        build_seaad_region_batch(
            args.region, cohort, donors=chunk, age_mean=age_mean, age_std=age_std,
        )
        for chunk in chunks
    ]


def _load_fold_model(args, cfg, fold: int, device: torch.device, *, collect_val: bool):
    """Load the fold checkpoint (per-fold cfg copy with data.fold set) + optional val batches.

    Mirrors ``run_occlusion.process_fold``'s model-load preamble: a per-fold cfg copy sets
    ``cfg.data.fold`` (the ResDec lightning module __init__ REQUIRES it so its TabPFN
    residual base loads the correct fold .npz). On seaad the discarded ROSMAP val dataloader
    is not materialised (``collect_val=False``).
    """
    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.data.fold = fold

    model, _dm, val_batches = load_fold_model_and_val_batches(
        fold_cfg, ckpt_path, args.splits_path, fold, device,
        assert_canonical_batching=True,
        collect_val_batches=collect_val,
    )
    return model, fold_cfg, val_batches


# --------------------------------------------------------------------------- #
# ROSMAP: per-fold residual bake-off + base (both primitives)
# --------------------------------------------------------------------------- #
def rosmap_bake_off_fold(
    args: argparse.Namespace, cfg, fold: int, device: torch.device, splits: dict
) -> dict:
    """Per-fold residual bake-off deltas + AUCs + base deltas (both primitives) for ROSMAP.

    Iterates the deployed val batches (head per batch, matching the reported regime):
    computes the residual per-gene OCCLUSION and PERMUTATION deltas per batch and
    concatenates them, computes the base per-gene deltas for BOTH primitives ONCE on the
    concatenated fold query (fit-once; the base is per-subject-independent so the full-fold
    predict equals the per-batch predict), and scores the two residual rankings by the P10
    deletion-AUC on this fold's val set (residual f_hat_1 R2 vs the true cognition label).

    Base is computed for BOTH primitives here (a single clean fold loop with no model
    retention) even though only the selected one is kept: the residual bake-off (2 x
    n_genes forwards) dominates the cost, and the base is gene-set-restricted (P9, <= the
    number of top-2000-reachable genes) so the unused primitive's base is a minor overhead.

    Returns ``{subject_ids, base_occ, base_perm, res_occ, res_perm, occ_auc, perm_auc}``.
    """
    model, _fold_cfg, val_batches = _load_fold_model(
        args, cfg, fold, device, collect_val=True
    )
    X_ctx_topk, y_ctx, top_k_indices = _load_base_context(cfg, args, fold, splits)

    val_batches_d = [move_batch_to_device(b, device) for b in val_batches]
    sids: list[str] = []
    res_occ_parts: list[np.ndarray] = []
    res_perm_parts: list[np.ndarray] = []
    query_pb_parts: list[np.ndarray] = []
    true_parts: list[np.ndarray] = []
    for bd in val_batches_d:
        sids.extend(str(s) for s in bd["subject_ids"])
        res_occ_parts.append(per_gene_occlusion_deltas(model, bd))
        res_perm_parts.append(per_gene_permutation_deltas(model, bd, seed=fold))
        query_pb_parts.append(bd["pseudobulk"].detach().cpu().numpy())
        true_parts.append(bd["cognition"].detach().cpu().numpy().reshape(-1))

    res_occ = np.concatenate(res_occ_parts, axis=0)
    res_perm = np.concatenate(res_perm_parts, axis=0)
    query_pb = np.concatenate(query_pb_parts, axis=0)
    true_y = np.concatenate(true_parts, axis=0)

    # Occlusion base (feeds base/residual when occlusion is selected, and ALWAYS the
    # composite target, P11). With --check-base, its UNoccluded prediction is verified
    # against the deployed OOF cache before the heavy run (M3; ROSMAP-only invariant).
    if args.check_base:
        base_occ, unocc_base = base_per_gene_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            primitive="occlusion", seed=args.seed, perm_seed=fold, device=str(device),
            return_unoccluded=True,
            predict_chunk_size=args.predict_chunk_size,
        )
        _check_base_faithfulness(fold, sids, unocc_base, args.base_oof_dir)
    else:
        base_occ = base_per_gene_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            primitive="occlusion", seed=args.seed, perm_seed=fold, device=str(device),
            predict_chunk_size=args.predict_chunk_size,
        )
    base_perm = base_per_gene_deltas(
        query_pb, X_ctx_topk, y_ctx, top_k_indices,
        primitive="permutation", seed=args.seed, perm_seed=fold, device=str(device),
        predict_chunk_size=args.predict_chunk_size,
    )

    # P10 deletion-AUC: zero the top-fraction genes in EVERY val batch, forward f_hat_1
    # (head per batch, as reported), concatenate -> R2 vs the true cognition label.
    def predict_fn(genes_to_zero: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                deployed_residual_forward(model, zero_gene_in_batch(bd, genes_to_zero))
                for bd in val_batches_d
            ]
        )

    # The CURVES are kept, not discarded. The arm gap here is 0.0121 against a 0.02
    # tie tolerance, so the scalar AUCs alone cannot show whether the two arms separate
    # anywhere along the deletion path or merely integrate to nearby numbers, and
    # recomputing them costs a full multi-GPU-hour re-run.
    occ_auc, occ_fractions, occ_r2 = deletion_auc(
        predict_fn, per_gene_importance_from_deltas(res_occ), true_y, step=args.deletion_step
    )
    perm_auc, _perm_fractions, perm_r2 = deletion_auc(
        predict_fn, per_gene_importance_from_deltas(res_perm), true_y, step=args.deletion_step
    )
    logger.info(
        "fold %d bake-off: deletion-AUC occlusion=%.4f permutation=%.4f "
        "(scored %d subjects)",
        fold, occ_auc, perm_auc, len(sids),
    )
    del model
    return {
        "subject_ids": sids,
        "base_occ": base_occ,
        "occ_fractions": np.asarray(occ_fractions, dtype=np.float64),
        "occ_r2_curve": np.asarray(occ_r2, dtype=np.float64),
        "perm_r2_curve": np.asarray(perm_r2, dtype=np.float64),
        "base_perm": base_perm,
        "res_occ": res_occ,
        "res_perm": res_perm,
        "occ_auc": float(occ_auc),
        "perm_auc": float(perm_auc),
    }


def _assemble_rosmap_target_deltas(store: dict, primitive: str) -> dict:
    """base/residual = SELECTED primitive; composite = OCCLUSION prediction-change (P11).

    The base + residual targets carry the selected-primitive deltas (P1). The composite is
    ALWAYS ``base_occlusion + residual_occlusion`` (the valid single-perturbation
    Delta-y-hat, P11): when occlusion is selected these are the same deltas so composite ==
    base + residual, and when permutation is selected the composite still uses the occlusion
    deltas (a permutation composite would sum two uncoordinated donor shuffles). All four
    stored delta arrays share this fold's ``subject_ids`` order, so the sum is aligned.
    """
    sids = store["subject_ids"]
    base = store["base_occ"] if primitive == "occlusion" else store["base_perm"]
    residual = store["res_occ"] if primitive == "occlusion" else store["res_perm"]
    base_al, res_al, common = align_deltas_by_subject(base, sids, residual, sids)
    composite = composite_ct_deltas(store["base_occ"], store["res_occ"])  # P11: occlusion
    return {
        "subject_ids": list(common),
        "base": base_al,
        "residual": res_al,
        "composite": composite,
    }


# --------------------------------------------------------------------------- #
# SEA-AD: per-fold base + residual (selected primitive) via the chunked forward
# --------------------------------------------------------------------------- #
def seaad_fold_deltas(
    args: argparse.Namespace, cfg, fold: int, device: torch.device, splits: dict,
    primitive: str, scale_align_state: dict | None = None,
) -> dict:
    """Per-fold base / residual / composite per-gene deltas for a SEA-AD region roster.

    Every ROSMAP-trained fold scores the FULL region roster via a single full-cohort cached
    forward (the CellTransformer cell branch cached ONCE and reused across all genes, D20; the
    NPT head runs ONCE over the full cohort). ``_seaad_chunk_batches`` yields one full-cohort
    chunk by default, with encoder-split chunking held in reserve as an OOM lever
    (``--seaad-encoder-chunk``). The base + residual targets use the
    SELECTED primitive's chunked forward + P4 recompute; the composite target is ALWAYS the
    OCCLUSION prediction-change (P11). The occlusion deltas are computed FIRST (they feed the
    composite unconditionally, and the base/residual too when occlusion is selected, so the
    common occlusion path costs no extra forwards); only a permutation selection adds the
    permutation base + residual pass for the base/residual targets. Returns
    ``{subject_ids, base, residual, composite}`` for this fold.
    """
    model, fold_cfg, _val = _load_fold_model(args, cfg, fold, device, collect_val=False)
    X_ctx_topk, y_ctx, top_k_indices = _load_base_context(cfg, args, fold, splits)

    # P13 bracket seam: raw passes the CPU chunks through untouched; scale-align rescales
    # the ENCODER inputs onto the ROSMAP fold-train per-gene mean/std (EXP-074 transform,
    # applied on CPU before the device move) and hands back the RAW base query.
    cpu_chunks, raw_query_pb = prepare_seaad_batches(
        _seaad_chunk_batches(args, fold_cfg, fold, splits),
        args.bracket,
        precomputed_dir=args.precomputed_dir,
        train_ids=splits["folds"][int(fold)]["train"],
        stats_cache=scale_align_state,
    )
    chunk_batches = [move_batch_to_device(cb, device) for cb in cpu_chunks]
    # The base query stays RAW under every bracket (the EXP-074 bracket governs the
    # encoder inputs only; the deployed head residualizes against the raw-scale base).
    query_pb = (
        raw_query_pb
        if raw_query_pb is not None
        else np.concatenate(
            [cb["pseudobulk"].detach().cpu().numpy() for cb in chunk_batches], axis=0
        )
    )

    # OCCLUSION deltas are ALWAYS needed (the composite is the occlusion prediction-change,
    # P11); when occlusion is the selected primitive they ALSO serve base/residual.
    res_occ, sids = per_gene_occlusion_deltas_chunked(model, chunk_batches)
    base_occ = base_per_gene_deltas(
        query_pb, X_ctx_topk, y_ctx, top_k_indices,
        primitive="occlusion", seed=args.seed, perm_seed=fold, device=str(device),
        predict_chunk_size=args.predict_chunk_size,
    )
    if primitive == "occlusion":
        base_sel, res_sel = base_occ, res_occ
    else:  # permutation selected: base/residual use permutation, composite stays occlusion
        res_sel, _sids_perm = per_gene_permutation_deltas_chunked(
            model, chunk_batches, seed=fold
        )
        base_sel = base_per_gene_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            primitive="permutation", seed=args.seed, perm_seed=fold, device=str(device),
            predict_chunk_size=args.predict_chunk_size,
        )

    base_al, res_al, common = align_deltas_by_subject(base_sel, sids, res_sel, sids)
    composite = composite_ct_deltas(base_occ, res_occ)  # P11: occlusion prediction-change
    del model
    return {
        "subject_ids": list(common),
        "base": base_al,
        "residual": res_al,
        "composite": composite,
    }


# --------------------------------------------------------------------------- #
# Aggregation (identical policy to run_occlusion)
# --------------------------------------------------------------------------- #
def _aggregate_rosmap(per_fold: list[dict]) -> dict:
    """ROSMAP: the folds PARTITION the cohort -> concatenate (unique subjects)."""
    out = {"subject_ids": []}
    for t in _TARGETS:
        out[t] = np.concatenate([f[t] for f in per_fold], axis=0)
    fold_idx: list[int] = []
    for i, f in enumerate(per_fold):
        out["subject_ids"].extend(f["subject_ids"])
        fold_idx.extend([i] * len(f["subject_ids"]))
    out["fold"] = np.asarray(fold_idx, dtype=np.int32)
    return out


def _aggregate_seaad(per_fold: list[dict]) -> dict:
    """SEA-AD: every fold scores the FULL roster -> per-donor MEAN over folds."""
    ref_ids = per_fold[0]["subject_ids"]
    for i, f in enumerate(per_fold[1:], start=1):
        if f["subject_ids"] != ref_ids:
            raise ValueError(
                f"SEA-AD fold {i} roster differs from fold 0; cannot ensemble "
                "(the folds must score the identical donor roster in the same order)"
            )
    out = {"subject_ids": list(ref_ids)}
    for t in _TARGETS:
        out[t] = ensemble_mean_over_folds([f[t] for f in per_fold])
    return out


# --------------------------------------------------------------------------- #
# Primitive resolution
# --------------------------------------------------------------------------- #
def _run_rosmap_bake_off(per_fold: list[dict], args: argparse.Namespace) -> dict:
    """Aggregate the per-fold AUCs, select the primitive, and honor a --primitive override.

    Returns the bake-off record (both mean + per-fold deletion-AUCs, the auto choice, the
    CLI arg, and the primitive USED for the 3-target importance).
    """
    occ_per_fold = [float(f["occ_auc"]) for f in per_fold]
    perm_per_fold = [float(f["perm_auc"]) for f in per_fold]
    occ_mean = float(np.mean(occ_per_fold))
    perm_mean = float(np.mean(perm_per_fold))
    # M2: a non-finite deletion-AUC (NaN/Inf) signals a degenerate forward / R2 (e.g. a
    # constant prediction or a <2-donor scored fold). It must HALT, not pass silently as a
    # spurious ("occlusion", nan) win.
    if not np.all(np.isfinite(occ_per_fold + perm_per_fold + [occ_mean, perm_mean])):
        raise ValueError(
            "deletion-AUC has NON-FINITE values (NaN/Inf) -- a degenerate forward/R2 must "
            "HALT the bake-off, not resolve to a spurious occlusion win. "
            f"occlusion per-fold={occ_per_fold} (mean {occ_mean}); "
            f"permutation per-fold={perm_per_fold} (mean {perm_mean})."
        )
    auto_primitive, chosen_auc = select_primitive(occ_mean, perm_mean, tol=PRIMITIVE_TIE_TOL)
    used = auto_primitive if args.primitive == "auto" else args.primitive
    logger.info(
        "bake-off: mean deletion-AUC occlusion=%.4f permutation=%.4f -> auto=%s; using %s "
        "(--primitive %s)",
        occ_mean, perm_mean, auto_primitive, used, args.primitive,
    )
    return {
        "occlusion_deletion_auc_mean": occ_mean,
        "permutation_deletion_auc_mean": perm_mean,
        "occlusion_deletion_auc_per_fold": occ_per_fold,
        "permutation_deletion_auc_per_fold": perm_per_fold,
        "tie_tol": PRIMITIVE_TIE_TOL,
        "deletion_step": float(args.deletion_step),
        "auto_selected_primitive": auto_primitive,
        "auto_selected_deletion_auc": float(chosen_auc),
        "primitive_arg": args.primitive,
        "selected_primitive": used,
        # The CURVES, not only the integrals. Two arms can integrate to nearby AUCs while
        # separating cleanly somewhere along the deletion path, or while neither moves at
        # all, and the scalar cannot tell those apart. That distinction decides whether a
        # 0.0121 gap inside a 0.02 tolerance is a genuine tie or an instrument with no
        # dynamic range, and recomputing it costs a full multi-GPU-hour re-run.
        "deletion_fractions": [
            [float(x) for x in f["occ_fractions"]] for f in per_fold
        ],
        "occlusion_r2_curve_per_fold": [
            [float(x) for x in f["occ_r2_curve"]] for f in per_fold
        ],
        "permutation_r2_curve_per_fold": [
            [float(x) for x in f["perm_r2_curve"]] for f in per_fold
        ],
        "scoring": _DELETION_AUC_SCORING,
    }


def _resolve_seaad_primitive(args: argparse.Namespace) -> dict:
    """SEA-AD: read the selected primitive (bake-off is ROSMAP-only, not re-run here).

    ``--primitive auto`` reads ``selected_primitive`` from the ROSMAP bake-off output json
    (``--rosmap-bakeoff-json``); ``occlusion`` / ``permutation`` force the choice. A missing
    bake-off json under ``auto`` is a STOP (run the ROSMAP bake-off first).
    """
    if args.primitive != "auto":
        return {"selected_primitive": args.primitive, "source": "cli --primitive"}
    path = Path(args.rosmap_bakeoff_json)
    if not path.is_file():
        raise ValueError(
            f"--primitive auto on seaad requires the ROSMAP bake-off output at {path} "
            "(run --cohort rosmap first, or pass --primitive occlusion|permutation)."
        )
    record = json.loads(path.read_text()).get("bake_off", {})
    primitive = record.get("selected_primitive")
    if primitive not in ("occlusion", "permutation"):
        raise ValueError(
            f"ROSMAP bake-off json {path} has no valid bake_off.selected_primitive "
            f"(got {primitive!r})."
        )
    return {"selected_primitive": primitive, "source": str(path)}


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _write_outputs(
    out_dir: Path, agg: dict, bake_off: dict, args: argparse.Namespace,
    n_folds: int, elapsed_min: float, scale_align_provenance: dict | None = None,
) -> None:
    subject_ids = np.array(agg["subject_ids"], dtype=object)
    npz_payload = {
        "subject_ids": subject_ids,
        "base_delta": agg["base"].astype(np.float32),
        "residual_delta": agg["residual"].astype(np.float32),
        "composite_delta": agg["composite"].astype(np.float32),
    }
    # BOTH primitives' deltas, not only the selected one. The selection is a TIE-BREAK
    # inside a 0.02 tolerance (measured gap 0.0121), so "what would the result be under
    # the other primitive" is a live question, and without these arrays answering it
    # costs a full re-run of this producer rather than a re-read.
    for key in ("base_occ", "res_occ", "base_perm", "res_perm"):
        if key in agg:
            npz_payload[f"{key}_delta"] = agg[key].astype(np.float32)
    if "fold" in agg:  # per-subject fold provenance only exists for the ROSMAP partition
        npz_payload["fold"] = agg["fold"]
    np.savez(out_dir / "per_gene_deltas.npz", **npz_payload)

    n_genes = int(agg["base"].shape[1])
    per_gene_importance = {
        t: per_gene_importance_from_deltas(agg[t]).astype(float).tolist() for t in _TARGETS
    }
    summary = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "bracket": args.bracket,
        "bracket_note": BRACKET_NOTE,
        "targets": list(_TARGETS),
        "selected_primitive": bake_off["selected_primitive"],
        "n_subjects": int(subject_ids.shape[0]),
        "n_folds": n_folds,
        "n_genes": n_genes,
        "per_gene_importance": per_gene_importance,
        "bake_off": bake_off,
        "scoring": (
            "per-gene prediction-change attribution: Delta = pred(gene-g-perturbed) - "
            "pred(unperturbed) with the SELECTED primitive; per-gene importance = mean over "
            "subjects of |Delta_g|. The bake-off (P1) is ROSMAP-only; the selected primitive "
            "is used for all 3 targets on both cohorts."
        ),
        "caveat": _PSEUDOBULK_ONLY_CAVEAT,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "bracket": args.bracket,
            # Auditable scale-align parameters (donor / fold-train counts behind the two
            # per-gene stat sets, the ROSMAP source dir, the std floor); None on raw.
            "scale_align": scale_align_provenance,
            # HOW THE BASE ARM BATCHED ITS PREDICTS, stamped with path="per_gene"
            # EXPLICITLY. The per-cell-type table would report this run's drift as 0.005
            # per cent when it is about 2858: the two producers have different estimands
            # (one gene of 4785 here against a whole cell type there), so the same
            # absolute normalisation shift is five orders of magnitude larger relative to
            # this one. The stamp also carries `magnitudes_survive_chunking`, which is
            # False here at every size above 1 (D379).
            "base_predict_batching": occlusion_batching_provenance(
                args.predict_chunk_size, path="per_gene"
            ),
            "seed": int(args.seed),
            "top_k": int(args.top_k),
            "pred_root": str(args.pred_root),
            "splits_path": str(args.splits_path),
            "metadata_path": str(args.metadata_path),
            "precomputed_dir": str(args.precomputed_dir),
            "device": str(args.device),
            "elapsed_min": round(elapsed_min, 2),
            "aggregation": (
                "rosmap: out-of-fold partition (concatenate); "
                "seaad: per-donor fold ensemble (mean over 5 folds)"
            ),
        },
    }
    (out_dir / "per_gene_importance.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s + per_gene_importance.json (%d subjects, %d genes, primitive=%s, %.1f min)",
        out_dir / "per_gene_deltas.npz", subject_ids.shape[0], n_genes,
        bake_off["selected_primitive"], elapsed_min,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, default=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", type=Path, default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", type=Path, default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument(
        "--metadata-path", type=Path, default=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        help="Directory holding ROSMAP metadata.csv (REQUIRED: configs/default.yaml ships a "
             "placeholder). Feeds cfg.data.metadata_path (model-load + SEA-AD fold-train age "
             "stats) AND the base-context targets. Always ROSMAP.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (REQUIRED: config ships a placeholder). "
             "Feeds cfg.data.precomputed_dir + the ROSMAP base context.",
    )
    p.add_argument("--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument(
        "--base-oof-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical",
        help="Dir of the deployed OOF base cache (tabpfn_outer_fold{f}.npz) that the ROSMAP "
             "base self-check reproduces. Default data/canonical.",
    )
    p.add_argument(
        "--base-estimator", choices=list(BASE_ESTIMATORS), default="tabpfn",
        help="Which estimator the base-side arms recompute. 'tabpfn' (default) is the "
             "deployed arm's base. 'stacked' is the TabPFN+RandomForest average the "
             "cogn_residual panel arms deploy; against one of those, 'tabpfn' scores the "
             "occlusion with a different estimator than the arm's own cached base.",
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--predict-chunk-size", type=int, default=1,
        help="Perturbed queries per TabPFN predict call in the BASE arm. Default 1 "
             "is the deployed behaviour and reproduces every recorded number "
             "exactly. THIS PATH IS NOT THE PER-CELL-TYPE PATH: measured on real "
             "fold-0 data it gains 7.9x at chunk 2 and 11.6x at 4, but its "
             "MAGNITUDES do not survive chunking at any size (drift 1135 to 2858 "
             "per cent against mean|delta|, because a per-gene delta perturbs one "
             "gene of 4785) while its RANKING does (rho 1.000000 at 2, 0.999889 "
             "above). So raise it ONLY for a rank-only readout, never for a "
             "magnitude claim. Recorded in the artifact provenance (D379).",
    )
    p.add_argument(
        "--deletion-step", type=float, default=DELETION_STEP,
        help="P10 deletion-curve fraction step (default 0.05 -> 21 fractions 0.0..1.0). "
             "ROSMAP bake-off only.",
    )
    p.add_argument(
        "--check-base", action=argparse.BooleanOptionalAction, default=True,
        help="ROSMAP-only runtime self-check that the recomputed UNoccluded per-gene base "
             "reproduces the deployed OOF base (Spearman >= 0.999) BEFORE the heavy run; a "
             "drift RAISES. Default ON; --no-check-base disables. Ignored on --cohort seaad "
             "(the OOF cache is keyed by ROSMAP donors).",
    )
    p.add_argument(
        "--primitive", choices=["auto", "occlusion", "permutation"], default="auto",
        help="Per-gene perturbation primitive. 'auto' (default): on rosmap RUN the P1 "
             "bake-off and select the lower-deletion-AUC primitive (ties -> occlusion); on "
             "seaad READ the choice from the ROSMAP bake-off json (--rosmap-bakeoff-json). "
             "'occlusion'/'permutation' force the primitive (on rosmap the bake-off still "
             "runs and records both AUCs, but the forced primitive is used for the 3 "
             "targets).",
    )
    p.add_argument(
        "--rosmap-bakeoff-json", type=Path,
        default=_ROSMAP_DEFAULT_OUT / "per_gene_importance.json",
        help="ROSMAP bake-off output (per_gene_importance.json) read for the selected "
             "primitive when --cohort seaad --primitive auto. Default = the ROSMAP default "
             "out-dir. Ignored on --cohort rosmap.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir (fresh; never clobbers a deployed output). Default: "
             "outputs/canonical/interpretability/whole_model/per_gene for rosmap; "
             "outputs/replication/seaad/whole_model/per_gene/<region> for seaad.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to attribute. 'rosmap' (default) = the deployed val partition "
             "(out-of-fold) + the P1 bake-off. 'seaad' (requires --region) = the SEA-AD "
             "region roster, per-donor fold ensemble; the selected primitive is read, the "
             "bake-off is not re-run.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC). Required when --cohort=seaad.",
    )
    p.add_argument(
        "--bracket", choices=list(BRACKETS), default=RAW,
        help="Input bracket (P13). 'raw' (default, PRIMARY) attributes the native "
             "log1p(CP10k) encoder inputs. 'scale-align' (SEA-AD only) first rescales the "
             "SEA-AD encoder inputs onto the ROSMAP fold-train per-gene mean/std with the "
             "EXP-074 full-stack scale-align, and writes under <out-dir>/scale_align/ so it "
             "never overwrites the raw result. Rejected on --cohort rosmap (ROSMAP is the "
             "reference cohort).",
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=None,
        help="Donor-chunk size for the SEA-AD encoder sub-batching. Default None = a SINGLE "
             "full-cohort chunk (no encoder split): the D20 cached cell branch frees ~12 GiB "
             "of transient CellTransformer activations, so the full-cohort per-gene forward "
             "should fit even for MEC. Set a positive int to re-add encoder-split chunking "
             "(a memory lever; exact -- the NPT head still runs ONCE over the full cohort) "
             "ONLY if a real-GPU run OOMs. Ignored on --cohort rosmap.",
    )
    return p


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        base = Path(args.out_dir)
    elif args.cohort == "seaad":
        base = _SEAAD_OUT_ROOT / args.region
    else:
        base = _ROSMAP_DEFAULT_OUT
    # raw keeps the pre-bracket path; a bracket arm gets its own subdirectory.
    return bracket_out_dir(base, args.bracket)


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to attribute, "
            "e.g. DFC/MTG/MEC); got --region=None."
        )
    validate_bracket(args.bracket, args.cohort)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # base_per_gene_deltas builds a real TabPFN V2_6, which needs the model cache dir.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)

    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(args.metadata_path)
    cfg.data.precomputed_dir = str(args.precomputed_dir)
    # cfg.data.fold is set PER FOLD inside _load_fold_model (a fold_cfg copy).

    splits = load_splits(str(args.splits_path))

    t_start = time.time()
    # Threaded across folds: memoizes the fold-INDEPENDENT SEA-AD per-gene stats (only
    # the ROSMAP reference stats are per-fold) and collects the scale-align audit block.
    scale_align_state: dict = {}
    if args.cohort == "rosmap":
        stores = [
            rosmap_bake_off_fold(args, cfg, fold, device, splits)
            for fold in range(args.n_folds)
        ]
        bake_off = _run_rosmap_bake_off(stores, args)
        primitive = bake_off["selected_primitive"]
        per_fold = [_assemble_rosmap_target_deltas(s, primitive) for s in stores]
        agg = _aggregate_rosmap(per_fold)
    else:
        bake_off = _resolve_seaad_primitive(args)
        primitive = bake_off["selected_primitive"]
        per_fold = [
            seaad_fold_deltas(
                args, cfg, fold, device, splits, primitive, scale_align_state
            )
            for fold in range(args.n_folds)
        ]
        agg = _aggregate_seaad(per_fold)

    _write_outputs(
        out_dir, agg, bake_off, args, args.n_folds, (time.time() - t_start) / 60.0,
        scale_align_state.get("provenance"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
