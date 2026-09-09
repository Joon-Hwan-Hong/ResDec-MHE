"""Prediction-change occlusion driver (Delta y-hat), 3 targets, per-CT (Task 2.1, P4/P11).

For each of the 5 canonical CV folds, computes per-(subject, CT) occlusion deltas for
three targets and aggregates them into per-CT importance vectors:

  * base ``y_base``      -- fit the fold TabPFN V2_6 ONCE on the ROSMAP fold-train
                            context (top-2000 feature-set-"A", ``cogn_global``), then
                            predict the unoccluded query + 31 CT-occluded queries with
                            the ALREADY-FIT regressor (P4). Delta = occ - unocc.
  * residual ``f_hat_1``  -- the deployed encoder+head forward with the CT's pseudobulk +
                            region_pseudobulk row zeroed (all other inputs fixed).
  * composite ``y_hat``   -- base + residual, aligned by subject id.

Per-CT importance = mean over subjects of ``|Delta|``.

Cohort seam (``--cohort`` / ``--region``):
  * ``rosmap`` (default) -- the 5 folds PARTITION the cohort; each subject's deltas come
    from the ONE fold where it is validation (out-of-fold). Deltas are CONCATENATED
    across folds (one occurrence per subject).
  * ``seaad`` (``--region <R>``) -- every ROSMAP-trained fold scores the FULL SEA-AD
    region roster; the per-donor ensemble is the MEAN over the 5 folds (EXP-074 / D12).
    The residual batch comes from ``build_seaad_region_batch`` (real CCC edges); the
    base uses the ROSMAP-context -> SEA-AD-query path (EXP-074 base arm). The base
    context is ALWAYS the ROSMAP fold-train (P4) on BOTH cohorts.

Bracket seam (``--bracket``, P13): ``raw`` (default, PRIMARY) attributes the native
encoder inputs; ``scale-align`` (SEA-AD only) first rescales the SEA-AD encoder inputs
onto the ROSMAP fold-train per-gene mean/std with the REUSED EXP-074 full-stack
scale-align and writes under ``<out-dir>/scale_align/``. The base arm's TabPFN query
stays RAW under both brackets (the EXP-074 bracket governs the encoder inputs only).

The base query is read from the batch's ``pseudobulk`` tensor, which is byte-faithful to
the deployed base flatten (``src/data/tabpfn_input.flatten_pseudobulk`` = the same
``pt["pseudobulk"].float()`` the base flattens), so base + residual are on the SAME
subject order and the composite sum is exact.

PSEUDOBULK-ONLY CAVEAT (D14): "occlude CT c" zeros ONLY the pseudobulk row c (and the
region_pseudobulk row c), NOT cell_data / ccc_edge_* / cell_type_mask. The residual /
composite delta is an HGT-pathway prediction change, not a complete CT removal; this
caveat is stamped in the output json.

The deployed ``configs/default.yaml`` ships PLACEHOLDER data paths, so ``--metadata-path``
and ``--precomputed-dir`` are REQUIRED to reach the real ROSMAP data (both default to the
verified on-disk dirs here).

Outputs (fresh dir; never clobbers a deployed output):
  * ``<out-dir>/occlusion_deltas.npz``            -- subject_ids, base/residual/composite
    delta arrays [N, 31] (+ per-subject ``fold`` on rosmap).
  * ``<out-dir>/occlusion_per_ct_importance.json`` -- per-target per-CT importance vectors
    + ranked view + the D14 caveat + provenance.

Usage (ROSMAP real run; controller runs the heavy GPU job in tmux):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_occlusion.py \\
        --cohort rosmap \\
        --metadata-path data/metadata_ROSMAP \\
        --precomputed-dir data/precomputed
"""
from __future__ import annotations

import argparse
from functools import lru_cache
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
    base_ct_deltas,
    occlusion_batching_provenance,
    composite_ct_deltas,
    ensemble_mean_over_folds,
    per_ct_importance_from_deltas,
    residual_ct_deltas,
    residual_ct_deltas_chunked,
    residual_ct_deltas_per_subject,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER
from src.models.resdec_head.npt_stage import CANONICAL_NPT_INFERENCE_BATCH_SIZE
from src.data.feature_loaders import (
    compute_age_stats_from_training,
    load_flat_features,
    load_base_context_targets,
)
from src.data.splits import load_splits
from src.utils.provenance import git_sha, git_sha_and_dirty, pick_max_r2_ckpt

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

logger = logging.getLogger("run_occlusion")

# SEA-AD cohort config (relative to the repo-root cwd, matching the sibling seam'd
# scripts). Only read on the ``--cohort seaad`` path.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"
_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"

_TARGETS = ("base", "residual", "composite")

_ROSMAP_DEFAULT_OUT = _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/occlusion"
_SEAAD_OUT_ROOT = _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/occlusion"

# D14 pseudobulk-only faithfulness caveat, stamped in every output json.
_PSEUDOBULK_ONLY_CAVEAT = (
    "Pseudobulk-only occlusion (D14): 'occlude CT c' zeros ONLY the pseudobulk row c "
    "(and region_pseudobulk row c), NOT cell_data / cell_offsets / ccc_edge_* / "
    "cell_type_mask. CT c's cells persist in the cell-transformer branch and its CCC "
    "edges persist in the graph, so the residual/composite delta is an HGT-pathway "
    "prediction change, NOT a complete CT removal. This keeps the occlusion comparable "
    "to the gradient/IG methods (which attribute the pseudobulk only). LOCO (Task 2.2) "
    "is the necessity-side complement."
)


# ROSMAP base self-check thresholds (rank + loose value; NOT bitwise -- TabPFN GPU
# inference is not reproducible, so this mirrors the G1 fidelity anchor's
# Spearman-not-identity rule, run_fidelity_anchor.py).
_BASE_CHECK_SPEARMAN_MIN = 0.999
_BASE_CHECK_ATOL = 1e-2


# --------------------------------------------------------------------------- #
# ROSMAP base self-check (runtime invariant, before the multi-hour job)
# --------------------------------------------------------------------------- #
def _check_base_faithfulness(
    fold: int, sids: list[str], unocc_base: np.ndarray, base_oof_dir: Path | str
) -> None:
    """Assert the recomputed UNOCCLUDED base reproduces the deployed OOF base cache.

    Converts the inspection-time base faithfulness (base = compute_outer's OOF recipe)
    into a RUNTIME invariant: loads ``tabpfn_outer_fold{fold}.npz`` (deployed
    ``compute_outer`` OOF: keys ``val_subject_ids`` / ``y_tabpfn``), aligns on subject
    id, and checks that the recomputed unoccluded base tracks the cache.

    RANK + loose value, NOT bitwise: TabPFN GPU inference is not reproducible (the G1
    fidelity anchor uses Spearman, not identity, for exactly this reason). Requires
    ``Spearman(unocc_base, cached y_tabpfn) >= 0.999`` (else RAISE = a STOP: the base
    recipe drifted from ``compute_outer``); the ``np.allclose(atol=1e-2, rtol=0)`` value
    check is a SOFT warning only. Skips (warn) when the cache is absent or fewer than 3
    subjects overlap (Spearman ill-defined).

    **Call this ONCE PER FOLD over the pooled batches, never per batch.** Spearman is
    quantized by n: at a batch's n=24, ``n(n^2-1)=13800`` so one adjacent transposition
    costs 6/13800 and the statistic can only take 0.999130, 0.998261, and so on. A 0.999
    threshold then separates ONE transposition from TWO, which is GPU nondeterminism, not
    drift. At a fold's n~103 the same threshold spans ~182 adjacent transpositions while
    still catching the many-rank disturbance that real recipe drift produces.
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
            f"BASE SELF-CHECK FAILED (fold {fold}): Spearman(unoccluded base, cached "
            f"compute_outer y_tabpfn) = {rho:.6f} < {_BASE_CHECK_SPEARMAN_MIN} over "
            f"{n_shared} shared subjects. The base occlusion recipe has drifted from the "
            "deployed OOF base -- STOP and reconcile before the heavy run (use "
            "--no-check-base only after confirming the drift is benign)."
        )
    max_abs = float(np.max(np.abs(recomputed_arr - cached_arr)))
    if not np.allclose(recomputed_arr, cached_arr, atol=_BASE_CHECK_ATOL, rtol=0):
        logger.warning(
            "base self-check fold %d: Spearman %.6f PASS (rank preserved) but loose "
            "value check max|diff|=%.4f > %g (expected under GPU nondeterminism).",
            fold, rho, max_abs, _BASE_CHECK_ATOL,
        )
    else:
        logger.info(
            "base self-check fold %d: PASS (Spearman %.6f, max|diff|=%.4f <= %g).",
            fold, rho, max_abs, _BASE_CHECK_ATOL,
        )


# --------------------------------------------------------------------------- #
# Per-fold building blocks
# --------------------------------------------------------------------------- #
def _load_base_context(cfg, args: argparse.Namespace, fold: int, splits: dict):
    """ROSMAP fold-train base context (P4): (X_ctx_topk, y_ctx, top_k_indices).

    Identical prep to ``run_base_transport.transport_region``'s per-fold context: load
    the fold-train flat feature-set-"A" vectors + the arm's own labels, drop context ids
    missing either, then select the fold's top-2000 columns. The label column comes from
    ``load_base_context_targets``, which is ``cogn_global`` for every arm that does not
    declare ``data.residualize_against`` and the arm's cached residual for those that do. This is the ROSMAP
    context for BOTH cohorts (the SEA-AD base transport predicts the SEA-AD query from
    the ROSMAP context, EXP-074 base arm). ``splits`` is loaded once in ``main()`` and
    threaded through (no per-fold re-read).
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
    """SEA-AD region batches for THIS fold, one per donor-chunk (encoder memory only).

    Sources the FiLM ``age_mean`` / ``age_std`` from the ROSMAP fold-train split
    (``compute_age_stats_from_training`` on ``splits["folds"][fold]["train"]``, never a
    leaked SEA-AD statistic) and builds the region ``SeaadCohort`` exactly as the
    full-roster build would, then returns ONE ``build_seaad_region_batch`` batch PER
    donor-chunk (chunk size ``args.seaad_encoder_chunk``) instead of a single full-roster
    batch. The roster is ``seaad_region_roster(cohort)`` (== the donors
    ``build_seaad_region_batch`` batches when ``donors=None``, the shared single source of
    truth), split into CONTIGUOUS chunks, so the chunk-concatenated donor order is
    byte-identical to the full-roster batch. Chunking bounds ONLY the encoder's
    per-forward GPU memory (e.g. the HGT edge step); ``residual_ct_deltas_chunked`` still
    runs the NPT head ONCE over the full-cohort embeddings, so the deltas are identical to
    a single full-roster forward. ``splits`` is loaded once in ``main()`` and threaded
    through (no per-fold re-read).
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    roster = seaad_region_roster(cohort)
    chunk_size = max(1, int(args.seaad_encoder_chunk))
    chunks = [roster[i : i + chunk_size] for i in range(0, len(roster), chunk_size)]
    return [
        build_seaad_region_batch(
            args.region, cohort, donors=chunk, age_mean=age_mean, age_std=age_std,
        )
        for chunk in chunks
    ]


def process_fold(
    args: argparse.Namespace, cfg, fold: int, device: torch.device, splits: dict,
    scale_align_state: dict | None = None,
) -> dict:
    """Compute per-(subject, CT) base / residual / composite deltas for one fold.

    Loads the fold checkpoint (cohort-independent), selects the batch source (ROSMAP val
    dataloader; or, on SEA-AD, the full region roster split into donor-chunks so the
    encoder's memory stays bounded while the NPT head still attends over the whole
    cohort), computes the residual encoder-forward deltas and the base TabPFN occlusion
    deltas (fit-once-predict-many), aligns them by subject id, and sums for the composite.
    On the ROSMAP path with ``--check-base``, the
    recomputed unoccluded base is verified against the deployed OOF cache
    (:func:`_check_base_faithfulness`). Returns ``{"subject_ids", "base", "residual",
    "composite"}`` with each delta array shaped ``[n_fold_subjects, 31]``.
    """
    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # Per-fold cfg copy: the ResDec lightning module __init__ REQUIRES cfg.data.fold so
    # its TabPFN residual base loads the correct fold's .npz (resdec_lightning_module.py
    # raises "TabPFN residual base requires cfg.data.fold to be set" otherwise). The
    # DATAMODULE keys off the fold_idx arg, but the MODULE's TabPFN base keys off
    # cfg.data.fold. Mirror LOCO's per-fold cfg copy (run_loco_zero_out.py:261-263).
    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.data.fold = fold

    # F2: on seaad the ROSMAP val dataloader is discarded (the batch comes from
    # build_seaad_region_batch), so do not build it; on rosmap it IS the batch source.
    model, _dm, val_batches = load_fold_model_and_val_batches(
        fold_cfg, ckpt_path, args.splits_path, fold, device,
        assert_canonical_batching=True,
        collect_val_batches=(args.cohort == "rosmap"),
    )
    # Base context is ALWAYS the ROSMAP fold-train (P4), on both cohorts.
    X_ctx_topk, y_ctx, top_k_indices = _load_base_context(fold_cfg, args, fold, splits)

    if args.cohort == "seaad":
        # SEA-AD: score the FULL region roster, but compute the ENCODER per donor-chunk so
        # its HGT-edge GPU memory stays bounded (MEC OOMs at full roster). The NPT head
        # still attends over the FULL cohort -- residual_ct_deltas_chunked concatenates the
        # per-chunk embeddings before the single head call -- so the deltas are identical
        # (to float32 noise) to a single full-roster forward. There is NO base self-check
        # on seaad (the OOF cache is keyed by ROSMAP donors).
        # P13 bracket seam: on --bracket raw the CPU chunks pass through untouched; on
        # --bracket scale-align the ENCODER inputs are rescaled onto the ROSMAP
        # fold-train per-gene mean/std (EXP-074 transform, applied on CPU before the
        # device move) and the RAW pseudobulk is handed back for the base query.
        cpu_chunks, raw_query_pb = prepare_seaad_batches(
            _seaad_chunk_batches(args, fold_cfg, fold, splits),
            args.bracket,
            precomputed_dir=args.precomputed_dir,
            train_ids=splits["folds"][int(fold)]["train"],
            stats_cache=scale_align_state,
        )
        chunk_batches = [move_batch_to_device(cb, device) for cb in cpu_chunks]
        residual, sids = residual_ct_deltas_chunked(model, chunk_batches)  # [N, 31]
        # Base query = the per-chunk pseudobulk concatenated in the SAME roster order as
        # the residual (byte-faithful to the deployed base flatten), so align is identity.
        # It stays RAW under every bracket (the EXP-074 bracket governs the encoder
        # inputs only; the deployed head residualizes against the raw-scale base).
        query_pb = (
            raw_query_pb
            if raw_query_pb is not None
            else np.concatenate(
                [cb["pseudobulk"].detach().cpu().numpy() for cb in chunk_batches], axis=0
            )
        )
        base = base_ct_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            seed=args.seed, device=str(device),
            predict_chunk_size=args.predict_chunk_size,
        )  # [N, 31]
        base_al, res_al, common = align_deltas_by_subject(base, sids, residual, sids)
        composite = composite_ct_deltas(base_al, res_al)
        del model
        return {
            "subject_ids": list(common),
            "base": base_al,
            "residual": res_al,
            "composite": composite,
        }

    # The base self-check (unoccluded base vs the deployed OOF cache) is a ROSMAP-only
    # invariant: the OOF cache is keyed by ROSMAP donors (no SEA-AD equivalent).
    want_unocc = args.cohort == "rosmap" and args.check_base

    sids_all: list[str] = []
    base_all: list[np.ndarray] = []
    res_all: list[np.ndarray] = []
    comp_all: list[np.ndarray] = []
    # Accumulated for ONE fold-level base self-check after the batch loop. Checking each
    # batch separately compared about 24 subjects at a time, and at n=24 Spearman is
    # coarsely quantized: n(n^2-1)=13800, so one adjacent transposition costs 6/13800 and
    # lands on 0.999130 while two land on 0.998261. The >=0.999 threshold therefore sat
    # BETWEEN one and two transpositions and was measuring `scatter_add_` nondeterminism
    # rather than recipe drift, which is exactly how it failed fold 4 of an otherwise
    # clean run. Pooling the fold gives n~103, where the same threshold tolerates ~182
    # adjacent transpositions, so it is both quieter against GPU noise AND far more
    # sensitive to real drift, which moves many ranks at once rather than two.
    unocc_sids: list[str] = []
    unocc_vals: list[np.ndarray] = []
    for batch in val_batches:
        sids = [str(s) for s in batch["subject_ids"]]
        batch_d = move_batch_to_device(batch, device)

        if getattr(args, "residual_per_subject", False):
            # EXP-098 / #423 control: occlude ONE subject at a time so the residual arm's
            # reference population stays intact, matching the base arm's query-only
            # protocol. About n times the forwards.
            residual = residual_ct_deltas_per_subject(model, batch_d)
        else:
            residual = residual_ct_deltas(model, batch_d)  # [n, 31], deployed encoder forward

        # Base query = the batch pseudobulk (byte-faithful to the deployed base flatten,
        # src/data/tabpfn_input.flatten_pseudobulk = pt["pseudobulk"].float(); native
        # float32 kept, NOT upcast), so base + residual share this batch's subject order
        # (align is then identity).
        query_pb = batch_d["pseudobulk"].detach().cpu().numpy()
        if want_unocc:
            base, unocc_base = base_ct_deltas(
                query_pb, X_ctx_topk, y_ctx, top_k_indices,
                seed=args.seed, device=str(device), return_unoccluded=True,
                predict_chunk_size=args.predict_chunk_size,
            )
            unocc_sids.extend(sids)
            unocc_vals.append(np.asarray(unocc_base, dtype=np.float64).reshape(-1))
        else:
            base = base_ct_deltas(
                query_pb, X_ctx_topk, y_ctx, top_k_indices,
                seed=args.seed, device=str(device),
                predict_chunk_size=args.predict_chunk_size,
            )

        base_al, res_al, common = align_deltas_by_subject(base, sids, residual, sids)
        composite = composite_ct_deltas(base_al, res_al)

        sids_all.extend(common)
        base_all.append(base_al)
        res_all.append(res_al)
        comp_all.append(composite)

    if want_unocc and unocc_vals:
        _check_base_faithfulness(
            fold, unocc_sids, np.concatenate(unocc_vals), args.base_oof_dir
        )

    del model
    return {
        "subject_ids": sids_all,
        "base": np.concatenate(base_all, axis=0),
        "residual": np.concatenate(res_all, axis=0),
        "composite": np.concatenate(comp_all, axis=0),
    }


# --------------------------------------------------------------------------- #
# Aggregation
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
    """SEA-AD: every fold scores the FULL roster -> per-donor MEAN over folds.

    All folds must carry the same roster in the same order (the cohort roster from
    ``build_seaad_region_batch(donors=None)``); a mismatch is a hard error, not a silent
    mis-average.
    """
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
        # ALSO keep the per-fold stack. The ensembled array alone cannot answer "what
        # would `mean_subj |Delta|` have been", because the absolute value has to be
        # taken BEFORE the fold mean and that information is gone once folds are averaged.
        # Persisting it makes the alternative estimator a re-read rather than a re-run,
        # which is exactly what was NOT possible for the deployed artifacts.
        out[f"{t}__per_fold"] = np.stack([np.asarray(f[t]) for f in per_fold], axis=0)
    return out


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _git_provenance(root: str | Path) -> tuple[str, bool]:
    """Cached so the sha and the dirty flag come from ONE inspection of the tree.

    Calling the underlying helper twice could straddle an edit and stamp a sha from
    before it with a flag from after, which is a worse record than either alone.
    """
    return git_sha_and_dirty(root)


def _npt_head_context(args: argparse.Namespace, agg: dict) -> dict:
    """How many donors shared each residual-head forward, and under which rule.

    The head is an NPT attending across the batch axis, so this is not bookkeeping: it
    is part of the estimand. ROSMAP scores per canonical val batch
    (``CANONICAL_NPT_INFERENCE_BATCH_SIZE``); SEA-AD scores the whole region roster in a
    single head forward, which is 34 to 84 donors on the deployed regions.
    """
    if args.cohort == "seaad":
        return {
            "mode": "full_roster_single_forward",
            "n_donors_in_context": int(len(agg["subject_ids"])),
            "canonical_batch_size": int(CANONICAL_NPT_INFERENCE_BATCH_SIZE),
            "note": (
                "The head saw the ENTIRE region roster at once, not the canonical "
                f"{CANONICAL_NPT_INFERENCE_BATCH_SIZE}-donor context the ROSMAP numbers "
                "were produced under. `assert_canonical_batching=True` is still passed "
                "on this path, but it validates the DISCARDED ROSMAP dataloader, not the "
                "context the SEA-AD arm actually uses."
            ),
        }
    return {
        "mode": "canonical_val_batches",
        "n_donors_in_context": int(CANONICAL_NPT_INFERENCE_BATCH_SIZE),
        "canonical_batch_size": int(CANONICAL_NPT_INFERENCE_BATCH_SIZE),
        "note": "Scored per canonical val batch, the regime the deployed R2 was measured under.",
    }


def _scoring_string(cohort: str) -> str:
    """The scoring description, BRANCHED because the two cohorts compute different things.

    A single literal previously claimed "mean over subjects of |Delta|" and was carried
    verbatim by the deployed ROSMAP artifact AND all ten SEA-AD regions, while SEA-AD
    actually computes `mean_subj |mean_fold Delta|`. Both quantities are correct for
    their own cohort; labelling one as the other is what was wrong.
    """
    common = (
        "prediction-change occlusion: Delta = pred(CT-c-zeroed) - pred(unoccluded), "
        "scored against the UNOCCLUDED prediction (NOT the label). Per-CT importance "
    )
    if cohort == "seaad":
        return common + (
            "= mean over subjects of |mean over the 5 folds of Delta|. The fold mean "
            "comes FIRST because the deployed prediction for a SEA-AD donor IS the "
            "5-fold ensemble (EXP-074), so this is the change in the prediction the "
            "model actually makes. By Jensen it is <= the absolute-value-first "
            "quantity, and the gap scales with cross-fold SIGN DISAGREEMENT, so it is "
            "NOT a uniform shrink and it can move the per-CT ranking. DO NOT compare "
            "these magnitudes against ROSMAP's; compare RANKS, per EXP-074's "
            "rank-forward finding. The per-fold stacks are persisted in the npz so the "
            "absolute-value-first quantity can be computed without a re-run."
        )
    return common + (
        "= mean over subjects of |Delta|. The 5 folds PARTITION the cohort, so each "
        "subject carries exactly one out-of-fold Delta and there is no fold ensemble to "
        "take. This is not a choice; it is what the fold structure permits."
    )


def _write_outputs(
    out_dir: Path, agg: dict, args: argparse.Namespace, n_folds: int, elapsed_min: float,
    scale_align_provenance: dict | None = None,
) -> None:
    subject_ids = np.array(agg["subject_ids"], dtype=object)
    npz_payload = {
        "subject_ids": subject_ids,
        "base_delta": agg["base"].astype(np.float32),
        "residual_delta": agg["residual"].astype(np.float32),
        "composite_delta": agg["composite"].astype(np.float32),
    }
    if "fold" in agg:  # per-subject fold provenance only exists for the ROSMAP partition
        npz_payload["fold"] = agg["fold"]
    # SEA-AD only: the [n_folds, n_subjects, n_cell_types] stacks behind the ensemble.
    # Without these the deployed artifacts cannot answer what `mean_subj |Delta|` would
    # have been, because the absolute value must precede the fold mean and averaging
    # destroys it. Sizing that question previously required a full re-run.
    for t in _TARGETS:
        key = f"{t}__per_fold"
        if key in agg:
            npz_payload[f"{t}_delta_per_fold"] = np.asarray(agg[key]).astype(np.float32)
    np.savez(out_dir / "occlusion_deltas.npz", **npz_payload)

    n_cell_types = int(agg["base"].shape[1])
    ct_names = list(CELL_TYPE_ORDER[:n_cell_types])
    per_ct_importance = {
        t: per_ct_importance_from_deltas(agg[t]).astype(float).tolist() for t in _TARGETS
    }
    per_ct_ranked = {
        t: [
            {"cell_type": ct_names[c], "importance": float(per_ct_importance[t][c])}
            for c in np.argsort(-np.asarray(per_ct_importance[t]), kind="stable")
        ]
        for t in _TARGETS
    }
    summary = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "bracket": args.bracket,
        "bracket_note": BRACKET_NOTE,
        "targets": list(_TARGETS),
        "n_subjects": int(subject_ids.shape[0]),
        "n_folds": n_folds,
        "n_cell_types": n_cell_types,
        "cell_types": ct_names,
        "per_ct_importance": per_ct_importance,
        "cell_types_ranked_by_importance": per_ct_ranked,
        "scoring": _scoring_string(args.cohort),
        "caveat": _PSEUDOBULK_ONLY_CAVEAT,
        # WHICH residual protocol produced these numbers. The two are not comparable and
        # the artifacts are otherwise identical in shape and filename.
        "residual_occlusion_protocol": (
            "per_subject" if getattr(args, "residual_per_subject", False) else "batch_wide"
        ),
        "residual_protocol_note": (
            "batch_wide (the deployed default) zeroes the cell type for EVERY row of the "
            "batch, while the BASE arm zeroes only the query with the TabPFN context "
            "unchanged. The residual head is an NPT attending across the batch axis, "
            "which is by construction least sensitive to a shift applied uniformly to its "
            "whole set, so a batch_wide residual arm is attenuated relative to the base "
            "arm by protocol alone (EXP-098). per_subject occludes one subject at a time "
            "and is the matched control. Do NOT compare a batch_wide residual number "
            "against a base number without stating this."
        ),
        "provenance": {
            # The sha AND whether the tree it describes was clean. This artifact's
            # predecessor stamped a commit at which its own producer file did not exist,
            # because the run came from an uncommitted tree and the sha alone cannot say
            # so. `git_dirty: true` means the commit describes the run only
            # approximately and the artifact is NOT reconstructible from this stamp.
            "git_commit": _git_provenance(_WORKTREE_ROOT)[0],
            "git_dirty": _git_provenance(_WORKTREE_ROOT)[1],
            "bracket": args.bracket,
            # THE NPT ROW-ATTENTION CONTEXT SIZE, which differs by cohort and was
            # previously unrecorded in either artifact. The residual head attends ACROSS
            # the batch axis, so the number of donors sharing a forward is part of what
            # produced every residual and composite number here. ROSMAP runs per
            # canonical 24-donor val batch; SEA-AD runs the head ONCE over the whole
            # region roster (34 to 84 donors), which the codebase's own guard calls a
            # regime change. Residual and composite magnitudes are therefore not
            # comparable across cohorts on this axis either.
            "npt_head_context": _npt_head_context(args, agg),
            # Auditable scale-align parameters (donor / fold-train counts behind the two
            # per-gene stat sets, the ROSMAP source dir, the std floor); None on raw.
            "scale_align": scale_align_provenance,
            # HOW THE BASE ARM BATCHED ITS PREDICTS. Not a performance footnote:
            # TabPFN normalises across the query set, so batch composition is part
            # of the estimand and a 0.033 per cent magnitude shift is invisible in
            # a printed table. Without this an artifact produced at a different
            # chunk size is indistinguishable from a deployed one.
            # `path` stated explicitly rather than taken from the default: this driver
            # drives `base_ct_deltas`, and the per-gene producer's drift at the same chunk
            # size is five orders of magnitude larger. A value that matters this much is
            # not left to a default that could later change.
            "base_predict_batching": occlusion_batching_provenance(
                args.predict_chunk_size, path="per_cell_type"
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
    (out_dir / "occlusion_per_ct_importance.json").write_text(
        json.dumps(summary, indent=2)
    )
    logger.info(
        "wrote %s + occlusion_per_ct_importance.json (%d subjects, %.1f min)",
        out_dir / "occlusion_deltas.npz", subject_ids.shape[0], elapsed_min,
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
        help="Directory holding ROSMAP metadata.csv (REQUIRED: configs/default.yaml "
             "ships a placeholder). Feeds cfg.data.metadata_path (model-load + SEA-AD "
             "fold-train age stats) AND the base-context targets. Always ROSMAP.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (REQUIRED: config ships a "
             "placeholder). Feeds cfg.data.precomputed_dir + the ROSMAP base context.",
    )
    p.add_argument("--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument(
        "--base-oof-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical",
        help="Dir of the deployed OOF base cache (tabpfn_outer_fold{f}.npz) that the "
             "ROSMAP base self-check reproduces. Default data/canonical.",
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
        help="Occluded queries per TabPFN predict call in the BASE arm. Default 1 "
             "is the deployed behaviour and reproduces every recorded number "
             "exactly. Raising it is a real speedup (3.02x at 8, measured on real "
             "fold-0 data) that also MOVES THE MAGNITUDES by 0.033 per cent, "
             "because TabPFN normalises across the query set and the batch "
             "composition is part of that set. Ranks are exact through 8 and only "
             "approximate above it. The setting is recorded in the artifact's "
             "provenance, so two vintages are distinguishable on sight rather than "
             "differing invisibly in the fourth decimal (D354, D362, D366).",
    )
    p.add_argument(
        "--residual-per-subject", action="store_true",
        help=(
            "CONTROL ARM (EXP-098, #423). Occlude ONE subject at a time in the residual "
            "arm instead of the whole batch, so its reference population stays intact "
            "exactly as the base arm's TabPFN context does. The deployed default zeroes "
            "the cell type for EVERY row, and the residual head is an NPT attending "
            "across the batch axis, which is by construction least sensitive to a shift "
            "applied uniformly to its whole set. That asymmetry is a sufficient "
            "explanation for the reported base-vs-residual gap, so this arm decides "
            "whether the gap is real. Costs about n times the residual forwards, and it "
            "is part of the run identity so it cannot overwrite a deployed arm."
        ),
    )
    p.add_argument(
        "--check-base", action=argparse.BooleanOptionalAction, default=True,
        help="ROSMAP-only runtime self-check that the recomputed unoccluded base "
             "reproduces the deployed OOF base (Spearman >= 0.999) BEFORE the heavy run; "
             "a drift RAISES. Default ON; --no-check-base disables. Ignored on "
             "--cohort seaad (the OOF cache is keyed by ROSMAP donors).",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir (fresh; never clobbers a deployed output). Default: "
             "outputs/canonical/interpretability/whole_model/occlusion for rosmap; "
             "outputs/replication/seaad/whole_model/occlusion/<region> for seaad.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to occlude. 'rosmap' (default) = the deployed val partition "
             "(out-of-fold). 'seaad' (requires --region) = the SEA-AD region roster, "
             "per-donor fold ensemble; residual batch from build_seaad_region_batch, "
             "base from the ROSMAP-context -> SEA-AD-query path (EXP-074 base arm).",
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
        "--seaad-encoder-chunk", type=int, default=20,
        help="Donor-chunk size for the SEA-AD encoder sub-batching. The encoder is "
             "computed one donor-chunk at a time to bound its HGT-edge GPU memory (a "
             "large roster like MEC OOMs at full batch), then the NPT head runs ONCE over "
             "the full-cohort embeddings. Affects ONLY the SEA-AD encoder's peak memory, "
             "NOT the results (the encoder is per-sample-independent and the head still "
             "sees the full roster). Ignored on --cohort rosmap.",
    )
    return p


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        base = Path(args.out_dir)
    elif args.cohort == "seaad":
        base = _SEAAD_OUT_ROOT / args.region
    else:
        base = _ROSMAP_DEFAULT_OUT
    # The per-subject control is a DIFFERENT estimand under the same filenames, so it
    # gets its own directory rather than a stamp. A stamp alone would not help: every
    # deployed occlusion artifact predates the flag and so carries no opinion about it,
    # which is exactly how the counterfactual gate was found unable to protect its own
    # deployed arm (D190).
    if getattr(args, "residual_per_subject", False):
        base = base.with_name(base.name + "_residual_per_subject")
    # raw keeps the pre-bracket path; a bracket arm gets its own subdirectory.
    return bracket_out_dir(base, args.bracket)


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to occlude, "
            "e.g. DFC/MTG/MEC); got --region=None."
        )
    validate_bracket(args.bracket, args.cohort)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # base_ct_deltas builds a real TabPFN V2_6, which needs the model cache dir.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)

    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(args.metadata_path)
    cfg.data.precomputed_dir = str(args.precomputed_dir)
    # cfg.data.fold is set PER FOLD inside process_fold (a fold_cfg copy): the ResDec
    # lightning module __init__ requires it to load the correct fold's TabPFN base .npz.
    # (The shared cfg here has no fold; the per-fold copy sets it -- see process_fold.)

    # F3: read the splits ONCE and thread the dict through the per-fold helpers.
    splits = load_splits(str(args.splits_path))

    t_start = time.time()
    # Threaded across folds: memoizes the fold-INDEPENDENT SEA-AD per-gene stats (only
    # the ROSMAP reference stats are per-fold) and collects the scale-align audit block.
    scale_align_state: dict = {}
    per_fold = [
        process_fold(args, cfg, fold, device, splits, scale_align_state)
        for fold in range(args.n_folds)
    ]

    if args.cohort == "seaad":
        agg = _aggregate_seaad(per_fold)
    else:
        agg = _aggregate_rosmap(per_fold)

    _write_outputs(
        out_dir, agg, args, args.n_folds, (time.time() - t_start) / 60.0,
        scale_align_state.get("provenance"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
