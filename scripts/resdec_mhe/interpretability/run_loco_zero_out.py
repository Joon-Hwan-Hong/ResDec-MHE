"""Leave-One-Cell-type-Out (LOCO) ablation via zero-out at inference (3 targets).

For each cell type ``ct`` in ``[0, n_cell_types)`` LOCO zeroes that cell type's
pseudobulk in the model input and re-scores predictive accuracy against the TRUE label,
reported as BOTH ``delta_r2`` and ``delta_spearman`` at THREE SEPARATE targets (design
lines 83-93, decision D18; the three are separate characterizations, NOT an additive
split):

  * residual-LOCO  -- composite = f_hat_1(CT c zeroed) + the FIXED base. This is the
                      deployed behavior; its delta-R2 field keeps the name
                      ``delta_r2_vs_canonical`` (the P6 consensus reads it).
  * base-LOCO      -- composite = base(CT c zeroed, via the P4 ``base_ct_deltas``
                      recompute) + the UN-occluded f_hat_1.
  * true-composite -- composite = base(CT c zeroed) + f_hat_1(CT c zeroed).

KEY REUSE (D18): a per-CT composite = the canonical composite + the occlusion Delta for
that target, because "zero CT c and re-predict" IS the occlusion occ-prediction. So the
build reuses the Task-2.1 occlusion primitives: ``residual_ct_deltas``(``_chunked``) for
the residual Delta, ``base_ct_deltas(return_unoccluded=True)`` for the base Delta + the
un-occluded base, and ``deployed_residual_forward``(``_chunked``) for the un-occluded
f_hat_1.

Base source (D18):
  * ROSMAP residual-LOCO FIXED base = the deployed per-fold ``tabpfn_outer`` cache
    (``_load_tabpfn_outer_map``), UNCHANGED, so the ROSMAP residual-LOCO
    ``delta_r2_vs_canonical`` stays BYTE-IDENTICAL to the single-target script (it still
    runs through the same ``_zero_out_and_predict`` cache path). ROSMAP
    base-/true-composite use the P4 ``base_ct_deltas`` recompute (its un-occluded base
    reproduces the deployed OOF base, Task-2.1 self-check).
  * SEA-AD (all 3 targets) = the P4 ``base_ct_deltas`` recompute (fit the fold TabPFN on
    the ROSMAP fold-train context, predict the SEA-AD query); the residual-LOCO FIXED
    base is the P4 UN-occluded base. NO SEA-AD ``tabpfn_outer`` cache is loaded
    (``--tabpfn-dir`` is ROSMAP-only) -- this honors D18 (do NOT re-solve the deferred
    D12 SEA-AD tabpfn cache) and lets every region run without a missing cache.

Cohort seam (``--cohort`` / ``--region``): on ``--cohort rosmap`` (default) the 5 folds
PARTITION the ROSMAP cohort, so each fold's R2 is scored on that fold's held-out
validation split and the residual path is byte-unchanged. On ``--cohort seaad`` every
ROSMAP-trained fold scores the SAME full SEA-AD region roster (NOT a partition), so the
reported 5-fold aggregate is a fold-ensemble over the full external cohort. On SEA-AD the
residual/f_hat_1 forwards use the committed encoder-split
(``residual_ct_deltas_chunked`` / ``deployed_residual_forward_chunked``: the encoder runs
per donor-chunk of ``--seaad-encoder-chunk`` donors while the NPT head runs ONCE over the
full cohort) so a large roster (e.g. MEC) does not OOM.
``--splits-path`` / ``--metadata-path`` feed BOTH the fold model-load and the fold-train
``age_mean`` / ``age_std`` for faithful FiLM z-scoring; the ROSMAP fold-train is also the
base context on BOTH cohorts (the SEA-AD base transport predicts the SEA-AD query from
the ROSMAP context, EXP-074 base arm).

Bracket seam (``--bracket``, P13): ``raw`` (default, PRIMARY) scores the native encoder
inputs; ``scale-align`` (SEA-AD only) first rescales the SEA-AD encoder inputs onto the
ROSMAP fold-train per-gene mean/std with the REUSED EXP-074 full-stack scale-align and
writes under ``<out-dir>/scale_align/``. The base arm's TabPFN query stays RAW under both
brackets (the EXP-074 bracket governs the encoder inputs only).

Scoring subset (D19 = the EXP-074 estimand ``pseudobulk INTERSECT finite-outcome``): the
forward + occlusion deltas stay full-roster (the NPT head needs every donor), but both
delta_r2 and delta_spearman are scored on the FINITE-cognition subset only (the mask is
defined by ``true_y``, so the same donors are dropped for the canonical and every per-CT
composite of a fold). ROSMAP cognition is all-finite, so the mask is a no-op there; every
SEA-AD region drops its 3 NaN-cognition donors (the scored N per fold is logged + recorded
in ``scored_donors_per_fold``).

delta_spearman (per target, per CT): per fold ``spearman(true_y, comp_c) -
spearman(true_y, canonical)`` on that finite subset, aggregated as the mean over folds
(``nanmean``; a fold whose masked vector is constant / < 2 rows yields NaN and is EXCLUDED
from the mean, with the finite-fold count recorded, never silently dropped).

Outputs:
  ``<out-dir>/loco_per_celltype.{csv,json}`` -- per-CT ``delta_r2`` + ``delta_spearman``
  for the 3 targets (+ per-fold arrays), sorted by the residual ``delta_r2_vs_canonical``.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import r2_score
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
    base_ct_deltas,
    base_estimator_kwargs,
    cache_cell_branch,
    deployed_residual_forward,
    deployed_residual_forward_cached,
    deployed_residual_forward_chunked,
    occlude_ct_in_batch,
    residual_ct_deltas,
    residual_ct_deltas_chunked,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.feature_loaders import (
    compute_age_stats_from_training,
    load_flat_features,
    load_base_context_targets,
)
from src.data.splits import load_splits
from src.training.resdec_lightning_module import ResDecLightningModule
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.tabpfn._helpers import (
    filter_usable_subjects,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k
# Imported from the deployed occlusion producer rather than re-implemented, so the base
# arm is checked by the same code that checks it there.
from scripts.resdec_mhe.whole_model.run_occlusion import _check_base_faithfulness

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml") convention). Only
# read on the ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"
_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"

# The 3 LOCO targets (design D18). residual-LOCO keeps the deployed field names.
_TARGETS = ("residual", "base", "true_composite")

logger = logging.getLogger(__name__)


def _prepare_val_batches_cached(
    model: ResDecLightningModule, val_batches: list[dict], device: torch.device,
) -> list[tuple[dict, torch.Tensor, torch.Tensor]]:
    """Move each val batch to device and cache its cell branch + FiLM metadata ONCE.

    The cell branch (``model.encoder.compute_cell_emb_only``) and FiLM ``metadata``
    (``model._get_metadata``) depend only on ``cell_data``/``cell_offsets`` and the
    batch's metadata/cognition, all UNCHANGED across the canonical + 31 CT-zeroed
    forwards a fold runs (:func:`_zero_out_and_predict` is called 32x per fold on
    ROSMAP). Caching them here ONCE per val_batch (not per call) is the LOCO analogue of
    ``occlusion.cache_cell_branch`` / D20 (~5x faster, exact to float32 noise). Returns a
    list of ``(batch_d, cell_emb, meta_full)`` in ``val_batches`` order.
    """
    prepared = []
    with torch.no_grad():
        for batch in val_batches:
            batch_d = move_batch_to_device(batch, device)
            cell_embs, meta_full = cache_cell_branch(model, [batch_d])
            prepared.append((batch_d, cell_embs[0], meta_full))
    return prepared


def _zero_out_and_predict(
    model: ResDecLightningModule,
    prepared_batches: list[tuple[dict, torch.Tensor, torch.Tensor]],
    ct_to_zero: int | None,
    tabpfn_outer_map: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the cached forward over the prepared val batches with cell-type ct_to_zero zeroed.

    If ``ct_to_zero is None``, runs canonical (no zero). Returns
    (subject_ids, composite_preds, true_y). This is the deployed residual-LOCO cache
    path (composite = f_hat_1 + the FIXED ``tabpfn_outer`` base); reusing each batch's
    cached cell branch (:func:`_prepare_val_batches_cached`) keeps it byte-identical (to
    float32 noise, D20) to the pre-cache single-target script's per-call full forward.
    """
    sids_all: list[str] = []
    comp_all: list[float] = []
    true_all: list[float] = []
    with torch.no_grad():
        for batch_d, cell_emb, meta_full in prepared_batches:
            occ_batch = (
                occlude_ct_in_batch(batch_d, ct_to_zero)
                if ct_to_zero is not None
                else batch_d
            )
            residual = deployed_residual_forward_cached(model, occ_batch, cell_emb, meta_full)
            for i, sid in enumerate(batch_d["subject_ids"]):
                sid_str = str(sid)
                # NAME the missing subject rather than substituting NaN. The NaN did
                # not silently reach a number: sklearn's r2_score raises on a NaN
                # prediction, so the run hard-stopped anyway. It stopped in a DIFFERENT
                # module with a message that did not say which subject was absent from
                # the base cache, which is a diagnosability defect rather than a
                # correctness one. The sibling in run_structural_floor.py indexes
                # directly and raises KeyError for the same reason.
                if sid_str not in tabpfn_outer_map:
                    raise KeyError(
                        f"subject {sid_str!r} is absent from the TabPFN out-of-fold "
                        "base cache, so its composite cannot be formed. Check that the "
                        "cache covers this fold's roster."
                    )
                ytab = tabpfn_outer_map[sid_str]
                composite = float(residual[i]) + float(ytab)
                sids_all.append(sid_str)
                comp_all.append(composite)
                true_all.append(
                    float(batch_d["cognition"][i].item())
                    if "cognition" in batch_d else np.nan,
                )
    return (
        np.asarray(sids_all, dtype=object),
        np.asarray(comp_all, dtype=np.float64),
        np.asarray(true_all, dtype=np.float64),
    )


def _load_tabpfn_outer_map(tabpfn_dir: Path, fold: int) -> dict[str, float]:
    path = tabpfn_dir / f"tabpfn_outer_fold{fold}.npz"
    d = np.load(path, allow_pickle=True)
    return {
        str(s): float(v) for s, v in zip(d["val_subject_ids"], d["y_tabpfn"])
    }


def _load_base_context(cfg, args: argparse.Namespace, fold: int, splits: dict):
    """ROSMAP fold-train base context (P4): (X_ctx_topk, y_ctx, top_k_indices).

    Mirrors ``run_occlusion._load_base_context`` exactly (load_flat_features +
    load_base_context_targets + filter_usable_subjects + select_top_k on the fold's
    top-2000 columns, so the base context sits on the arm's own target rather than always
    on cogn_global),
    differing only in the path source: ``metadata_path`` / ``precomputed_dir`` come from
    ``cfg.data`` (after the ``--metadata-path`` / ``--precomputed-dir`` overrides, this
    script's convention), ``top_k_dir`` / ``top_k`` from the new base-target args. This is
    the ROSMAP context on BOTH cohorts (the SEA-AD base transport predicts the SEA-AD
    query from the ROSMAP context, EXP-074 base arm). ``splits`` is loaded once in
    ``main()`` and threaded through (no per-fold re-read).
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    precomputed_dir = Path(cfg.data.precomputed_dir)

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

    Mirrors ``run_occlusion._seaad_chunk_batches``: sources the FiLM ``age_mean`` /
    ``age_std`` from the ROSMAP fold-train split (``compute_age_stats_from_training`` on
    ``splits["folds"][fold]["train"]``, never a leaked SEA-AD statistic), builds the
    region ``SeaadCohort``, and returns ONE ``build_seaad_region_batch`` batch PER
    donor-chunk (chunk size ``args.seaad_encoder_chunk``) over the
    ``seaad_region_roster`` in CONTIGUOUS order. ``residual_ct_deltas_chunked`` /
    ``deployed_residual_forward_chunked`` then run the encoder per chunk (bounding its
    HGT-edge GPU memory) while the NPT head still attends over the FULL cohort, so the
    result is identical to a single full-roster forward. ``splits`` is loaded once in
    ``main()`` and threaded through (no per-fold re-read).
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


# --------------------------------------------------------------------------- #
# Scoring helpers (R2 / Spearman vs the TRUE label, NaN-guarded)
# --------------------------------------------------------------------------- #
def _masked_r2(true_y: np.ndarray, pred: np.ndarray) -> float:
    """R2 on the FINITE-cognition subset (decision D19 = the EXP-074 estimand: score the
    ``pseudobulk INTERSECT finite-outcome`` donors, the same N=77/81/78 the moderation +
    transport analyses use).

    The mask is defined by ``true_y`` finiteness (the OUTCOME) and applied to BOTH vectors,
    so within a fold every target's canonical + per-CT composites are scored on the SAME
    donor subset (``true_y`` is shared). The forward + deltas stay full-roster (the NPT head
    needs every donor); only scoring drops the NaN-cognition donors. ROSMAP cognition is
    all-finite, so the mask is a NO-OP there (byte-identical to a bare ``float(r2_score)``).
    Returns NaN when the masked subset has < 2 donors.
    """
    a = np.asarray(true_y, dtype=np.float64)
    b = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(a)
    if int(mask.sum()) < 2:
        return float("nan")
    return float(r2_score(a[mask], b[mask]))


def _masked_spearman(true_y: np.ndarray, pred: np.ndarray) -> float:
    """Spearman on the FINITE-cognition subset (D19 mask, see :func:`_masked_r2`), then the
    pinned fold-level NaN handling.

    Selects ``np.isfinite(true_y)`` first (dropping the NaN-cognition donors), then computes
    Spearman on the subset. Returns NaN when the masked subset is constant (``spearmanr``
    returns NaN with a warning, suppressed) or has < 2 donors; the caller propagates that
    fold-level NaN via ``nanmean`` + a finite-fold count. ROSMAP is all-finite (no-op).
    """
    a = np.asarray(true_y, dtype=np.float64)
    b = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(a)
    if int(mask.sum()) < 2:
        return float("nan")
    with warnings.catch_warnings():
        # Narrow: only the constant-input case (a[mask]/b[mask] constant -> undefined rho,
        # handled as a NaN fold downstream). Other spearmanr warnings still surface.
        warnings.filterwarnings("ignore", message=".*constant.*")
        rho, _ = spearmanr(a[mask], b[mask])
    return float(rho)


def _nanmean_delta(vals: list[float]) -> float:
    """Mean over folds ignoring NaN folds; NaN if EVERY fold is NaN (no warning)."""
    arr = np.asarray(vals, dtype=np.float64)
    if not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _append_target_scores(
    target: str,
    true_y: np.ndarray,
    canonical: np.ndarray,
    loco_comps: list[np.ndarray],
    canon_r2: dict,
    canon_sp: dict,
    loco_r2: dict,
    loco_sp: dict,
) -> None:
    """Score one target for one fold: canonical + per-CT R2/Spearman vs the true label.

    ``loco_comps`` is the per-CT list of composite predictions for this target; each is
    scored against ``true_y`` on the SHARED finite-cognition subset (D19 mask, defined by
    ``true_y`` so the same donors are dropped for the canonical and every per-CT composite),
    and the per-fold values are appended to the accumulators (``canon_*`` per fold,
    ``loco_*[target][ct]`` per fold per CT).
    """
    canon_r2[target].append(_masked_r2(true_y, canonical))
    canon_sp[target].append(_masked_spearman(true_y, canonical))
    for ct, comp_c in enumerate(loco_comps):
        loco_r2[target][ct].append(_masked_r2(true_y, comp_c))
        loco_sp[target][ct].append(_masked_spearman(true_y, comp_c))


def _rosmap_base_true_arrays(
    model: ResDecLightningModule,
    val_batches: list[dict],
    X_ctx_topk: np.ndarray,
    y_ctx: np.ndarray,
    top_k_indices,
    args: argparse.Namespace,
    device: torch.device,
):
    """Per-fold (sids, base_unocc, f1_unocc, base_delta, residual_delta, true_y) for ROSMAP.

    Feeds the base-/true-composite LOCO targets on the ROSMAP partition (the residual
    target is scored separately through the byte-identical ``_zero_out_and_predict`` cache
    path). Iterates the deployed val batches, and per batch computes: the base occlusion
    deltas + un-occluded base (``base_ct_deltas(return_unoccluded=True)``, P4), the
    residual occlusion deltas (``residual_ct_deltas``), and the un-occluded f_hat_1
    (``deployed_residual_forward``). ``base_ct_deltas`` reads the SAME batch pseudobulk the
    residual forward consumes, so base + residual + f_hat_1 + true_y share this batch's
    subject order (concatenation across batches keeps them aligned; no reorder needed).
    """
    sids_all: list[str] = []
    base_unocc_all: list[np.ndarray] = []
    f1_unocc_all: list[np.ndarray] = []
    base_delta_all: list[np.ndarray] = []
    residual_delta_all: list[np.ndarray] = []
    true_all: list[np.ndarray] = []
    for batch in val_batches:
        batch_d = move_batch_to_device(batch, device)
        query_pb = batch_d["pseudobulk"].detach().cpu().numpy()
        base_delta_b, base_unocc_b = base_ct_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            seed=args.seed, device=str(device), return_unoccluded=True,
            predict_chunk_size=args.predict_chunk_size,
            **base_estimator_kwargs(args.base_estimator),
        )
        residual_delta_b = residual_ct_deltas(model, batch_d)
        f1_unocc_b = deployed_residual_forward(model, batch_d)
        true_b = batch_d["cognition"].detach().cpu().numpy().reshape(-1)
        sids_all.extend(str(x) for x in batch_d["subject_ids"])
        base_unocc_all.append(np.asarray(base_unocc_b, dtype=np.float64))
        f1_unocc_all.append(np.asarray(f1_unocc_b, dtype=np.float64))
        base_delta_all.append(np.asarray(base_delta_b, dtype=np.float64))
        residual_delta_all.append(np.asarray(residual_delta_b, dtype=np.float64))
        true_all.append(np.asarray(true_b, dtype=np.float64))
    return (
        sids_all,
        np.concatenate(base_unocc_all),
        np.concatenate(f1_unocc_all),
        np.concatenate(base_delta_all, axis=0),
        np.concatenate(residual_delta_all, axis=0),
        np.concatenate(true_all),
    )


# --------------------------------------------------------------------------- #
# Per-CT output fields
# --------------------------------------------------------------------------- #
def _delta_r2_fields(prefix: str, loco_r2_ct: list[float], canon_r2_t: list[float]) -> dict:
    """``{prefix}`` (mean over folds of the per-fold delta) + ``{prefix}_per_fold``.

    Plain ``np.mean`` (NOT ``nanmean``, unlike :func:`_delta_spearman_fields`) is DELIBERATE:
    masked R2 is NaN only when a fold's finite-cognition subset has < 2 donors, which never occurs
    on the D19 rosters (every SEA-AD region has >= 31 finite-cognition donors; ROSMAP is all-finite).
    A NaN R2 here would signal a real degeneracy, so it should propagate, not be silently skipped.
    """
    per_fold = [
        float(loco_r2_ct[f] - canon_r2_t[f]) for f in range(len(loco_r2_ct))
    ]
    return {
        prefix: float(np.mean(loco_r2_ct)) - float(np.mean(canon_r2_t)),
        f"{prefix}_per_fold": per_fold,
    }


def _delta_spearman_fields(
    prefix: str, loco_sp_ct: list[float], canon_sp_t: list[float]
) -> dict:
    """``{prefix}`` (nanmean over folds) + ``{prefix}_per_fold`` + ``{prefix}_finite_folds``."""
    per_fold = [
        float(loco_sp_ct[f] - canon_sp_t[f]) for f in range(len(loco_sp_ct))
    ]
    return {
        prefix: _nanmean_delta(per_fold),
        f"{prefix}_per_fold": per_fold,
        f"{prefix}_finite_folds": int(np.sum(np.isfinite(per_fold))),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--config", type=Path,
        default=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
    )
    p.add_argument(
        "--canonical-dir", type=Path,
        default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
    )
    p.add_argument(
        "--tabpfn-dir", type=Path,
        default=_WORKTREE_ROOT / "data/canonical",
        help="Directory of per-fold tabpfn_outer_fold{fold}.npz maps = the FIXED base the "
             "ROSMAP residual-LOCO composes f_hat_1 with. ROSMAP-ONLY: on --cohort seaad "
             "the base for ALL 3 targets is the P4 base_ct_deltas recompute (D18), so this "
             "dir is NOT read on seaad (no SEA-AD tabpfn cache is loaded or required). "
             "Default is the ROSMAP data/canonical dir.",
    )
    p.add_argument(
        "--splits-path", type=Path,
        default=_WORKTREE_ROOT / "outputs/splits.json",
    )
    p.add_argument(
        "--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical",
        help="Directory of the fold top-k feature index files "
             "(top_{k}_features_fold{f}_A.json) for the P4 base context "
             "(base-/true-composite targets). Default ROSMAP data/canonical.",
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument(
        "--base-estimator", choices=list(BASE_ESTIMATORS), default="tabpfn",
        help="Which estimator the base-side targets recompute. 'tabpfn' (default) is the "
             "deployed arm's base. 'stacked' is the TabPFN+RandomForest average the "
             "cogn_residual panel arms deploy; using 'tabpfn' against one of those scores "
             "the occlusion against a different estimator than the arm's own base.",
    )
    p.add_argument(
        "--targets", nargs="+", choices=list(_TARGETS), default=list(_TARGETS),
        help="Which LOCO targets to score. Default all three, the deployed behaviour. "
             "ROSMAP ONLY: 'residual' alone skips the P4 base recompute entirely, which is "
             "required for an arm whose deployed base is not a plain TabPFN OOF, since the "
             "stacked TabPFN+RandomForest base the cogn_residual panel arms use is a "
             "different estimator and its base and true-composite occlusions would be "
             "scored against the wrong one. On --cohort seaad all three targets share one "
             "forward and are always computed; only the write is gated.",
    )
    p.add_argument(
        "--check-base", action=argparse.BooleanOptionalAction, default=True,
        help="ROSMAP-only runtime check that the recomputed unoccluded base reproduces "
             "the cached OOF base in --tabpfn-dir (Spearman >= 0.999); a drift RAISES. "
             "Default ON. It exists because a base context refitted on the wrong target "
             "produces a base arm that is wrong by orders of magnitude and still exits 0.",
    )
    p.add_argument("--seed", type=int, default=42)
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
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-cell-types", type=int, default=31)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--out-dir", type=Path,
        default=(
            _WORKTREE_ROOT
            / "outputs/canonical/interpretability/loco_zero_out"
        ),
    )
    p.add_argument(
        "--metadata-path", type=Path, default=None,
        help="Override cfg.data.metadata_path (the directory containing "
             "metadata.csv). Useful when configs/default.yaml ships placeholders. Also "
             "the source of the P4 base-context cogn_global labels + the SEA-AD "
             "fold-train FiLM age stats.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=None,
        help="Override cfg.data.precomputed_dir (PrecomputedDataset cache). Also the "
             "source of the P4 base-context flat features.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to score. 'rosmap' (default) is the deployed ROSMAP val partition; "
             "the residual-LOCO path is byte-unchanged. 'seaad' (requires --region) "
             "sources the roster from build_seaad_region_batch (donor-chunk encoder split "
             "via residual_ct_deltas_chunked so a large roster does not OOM); every fold "
             "scores the SAME full roster (a fold-ensemble over the full external cohort, "
             "NOT a partition). On seaad the base for all 3 targets is the P4 recompute "
             "(NO SEA-AD tabpfn cache); --splits-path/--metadata-path feed the fold "
             "model-load + the fold-train age stats. The ROSMAP defaults are unchanged.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to score (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--bracket", choices=list(BRACKETS), default=RAW,
        help="Input bracket (P13). 'raw' (default, PRIMARY) scores the native "
             "log1p(CP10k) encoder inputs. 'scale-align' (SEA-AD only) first rescales the "
             "SEA-AD encoder inputs onto the ROSMAP fold-train per-gene mean/std with the "
             "EXP-074 full-stack scale-align, and writes under <out-dir>/scale_align/ so it "
             "never overwrites the raw result. Rejected on --cohort rosmap (ROSMAP is the "
             "reference cohort).",
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=20,
        help="Donor-chunk size for the SEA-AD encoder sub-batching. The encoder is "
             "computed one donor-chunk at a time to bound its HGT-edge GPU memory (a large "
             "roster like MEC OOMs at full batch); the NPT head still runs ONCE over the "
             "full-cohort embeddings, so the result is unchanged. Ignored on "
             "--cohort rosmap.",
    )
    return p


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "score, e.g. DFC/MTG/MEC); got --region=None."
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    validate_bracket(args.bracket, args.cohort)
    # raw keeps the pre-bracket path; a bracket arm gets its own subdirectory.
    out_dir = bracket_out_dir(args.out_dir, args.bracket)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    if args.metadata_path is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if args.precomputed_dir is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)

    # base_ct_deltas (P4 base for base-/true-composite on both cohorts, and the SEA-AD
    # residual FIXED base) builds a real TabPFN V2_6, which needs the model cache dir.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)
    # Read splits ONCE and thread through the base context + seaad chunk builder.
    splits = load_splits(str(args.splits_path))

    C = args.n_cell_types
    # Per-target per-fold accumulators. canon_* are per fold; loco_* are per fold per CT.
    want_base = bool({"base", "true_composite"} & set(args.targets))
    canon_r2: dict[str, list[float]] = {t: [] for t in _TARGETS}
    canon_sp: dict[str, list[float]] = {t: [] for t in _TARGETS}
    loco_r2: dict[str, dict[int, list[float]]] = {
        t: {ct: [] for ct in range(C)} for t in _TARGETS
    }
    loco_sp: dict[str, dict[int, list[float]]] = {
        t: {ct: [] for ct in range(C)} for t in _TARGETS
    }
    # [n_finite_cognition, n_total] scored per fold (D19 mask provenance).
    scored_per_fold: list[list[int]] = []
    # Threaded across folds: memoizes the fold-INDEPENDENT SEA-AD per-gene stats (only
    # the ROSMAP reference stats are per-fold) and collects the scale-align audit block.
    scale_align_state: dict = {}

    t_start = time.time()
    for fold in range(args.n_folds):
        fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.set_struct(fold_cfg, False)
        fold_cfg.data.fold = fold

        fold_dir = Path(args.canonical_dir) / f"fold{fold}"
        ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
        logger.info("fold %d: loading %s", fold, ckpt_path.name)

        # The model-load is cohort-independent (ROSMAP checkpoint); on seaad we do NOT
        # materialise the discarded ROSMAP val dataloader (collect_val_batches=False).
        model, _dm, val_batches = load_fold_model_and_val_batches(
            fold_cfg, ckpt_path, args.splits_path, fold, device,
            assert_canonical_batching=True,
            collect_val_batches=(args.cohort == "rosmap"),
        )
        # Base context is ALWAYS the ROSMAP fold-train (P4), on both cohorts. Only the
        # base-side targets consume it, so a residual-only rosmap run does not build it.
        if want_base or args.cohort == "seaad":
            X_ctx_topk, y_ctx, top_k_indices = _load_base_context(
                fold_cfg, args, fold, splits
            )

        if args.cohort == "rosmap":
            # --- residual-LOCO: the deployed cache path, BYTE-IDENTICAL (D20-cached). ---
            tabpfn_map = _load_tabpfn_outer_map(Path(args.tabpfn_dir), fold)
            # Cache the cell branch + FiLM metadata ONCE per val_batch, reused across the
            # canonical + all C CT-zeroed forwards below (32 forwards/fold; ~5x faster,
            # exact to float32 noise, D20).
            prepared_batches = _prepare_val_batches_cached(model, val_batches, device)
            _, comp_canon, true_y = _zero_out_and_predict(
                model, prepared_batches, None, tabpfn_map,
            )
            # R2 stays the bare byte-identical expression (ROSMAP cognition is all-finite,
            # so the D19 mask is a no-op); Spearman is a new field routed through the
            # (no-op on ROSMAP) masked helper for uniformity with the base/true targets.
            canon_r2["residual"].append(float(r2_score(true_y, comp_canon)))
            canon_sp["residual"].append(_masked_spearman(true_y, comp_canon))
            for ct in range(C):
                _, comp_ct, true_ct = _zero_out_and_predict(
                    model, prepared_batches, ct, tabpfn_map,
                )
                loco_r2["residual"][ct].append(float(r2_score(true_ct, comp_ct)))
                loco_sp["residual"][ct].append(_masked_spearman(true_ct, comp_ct))
            n_finite = int(np.isfinite(true_y).sum())
            scored_per_fold.append([n_finite, int(true_y.size)])
            logger.info(
                "fold %d rosmap LOCO: residual canonical R2 = %+.4f "
                "(scored %d/%d finite-cognition donors)",
                fold, canon_r2["residual"][fold], n_finite, int(true_y.size),
            )

            # --- base-LOCO + true-composite: P4 recompute. ---
            if not want_base:
                del model
                continue
            base_sids, base_unocc, f1_unocc, base_delta, residual_delta, true_bt = (
                _rosmap_base_true_arrays(
                    model, val_batches, X_ctx_topk, y_ctx, top_k_indices, args, device,
                )
            )
            # The base arm is scored against the arm's own cached OOF base, so a recompute
            # that drifted from it must STOP here rather than reach the artifact. Without
            # this the decline arm wrote a base target R2 of -55 at rc 0, because the base
            # context had been refitted on cognition while the cache sits on a slope
            # residual; the sibling structural-floor producer caught the same drift only
            # because it already ran this check.
            if args.check_base:
                _check_base_faithfulness(
                    fold, base_sids, base_unocc, Path(args.tabpfn_dir),
                )
            canonical_bt = base_unocc + f1_unocc
            base_comps = [base_unocc + base_delta[:, c] + f1_unocc for c in range(C)]
            true_comps = [
                base_unocc + base_delta[:, c] + f1_unocc + residual_delta[:, c]
                for c in range(C)
            ]
            _append_target_scores(
                "base", true_bt, canonical_bt, base_comps,
                canon_r2, canon_sp, loco_r2, loco_sp,
            )
            _append_target_scores(
                "true_composite", true_bt, canonical_bt, true_comps,
                canon_r2, canon_sp, loco_r2, loco_sp,
            )
        else:  # seaad: all 3 targets via the P4 base + chunked encoder-split forward.
            # P13 bracket seam: raw passes the CPU chunks through untouched; scale-align
            # rescales the ENCODER inputs onto the ROSMAP fold-train per-gene mean/std
            # (EXP-074 transform, on CPU before the device move) and hands back the RAW
            # base query.
            cpu_chunks, raw_query_pb = prepare_seaad_batches(
                _seaad_chunk_batches(args, fold_cfg, fold, splits),
                args.bracket,
                precomputed_dir=fold_cfg.data.precomputed_dir,
                train_ids=splits["folds"][int(fold)]["train"],
                stats_cache=scale_align_state,
            )
            chunk_batches = [move_batch_to_device(cb, device) for cb in cpu_chunks]
            residual_delta, _sids = residual_ct_deltas_chunked(model, chunk_batches)
            f1_unocc = np.asarray(
                deployed_residual_forward_chunked(model, chunk_batches), dtype=np.float64
            )
            # The base query stays RAW under every bracket (the EXP-074 bracket governs
            # the encoder inputs only; the head residualizes against the raw-scale base).
            query_pb = (
                raw_query_pb
                if raw_query_pb is not None
                else np.concatenate(
                    [cb["pseudobulk"].detach().cpu().numpy() for cb in chunk_batches],
                    axis=0,
                )
            )
            base_delta, base_unocc = base_ct_deltas(
                query_pb, X_ctx_topk, y_ctx, top_k_indices,
                seed=args.seed, device=str(device), return_unoccluded=True,
                predict_chunk_size=args.predict_chunk_size,
                **base_estimator_kwargs(args.base_estimator),
            )
            base_unocc = np.asarray(base_unocc, dtype=np.float64)
            base_delta = np.asarray(base_delta, dtype=np.float64)
            residual_delta = np.asarray(residual_delta, dtype=np.float64)
            true_y = np.concatenate(
                [cb["cognition"].detach().cpu().numpy().reshape(-1) for cb in chunk_batches]
            ).astype(np.float64)
            # D19 mask provenance: forward/deltas stay full-roster, scoring drops the
            # NaN-cognition donors (every SEA-AD region has 3, e.g. DFC 77/80).
            n_finite = int(np.isfinite(true_y).sum())
            scored_per_fold.append([n_finite, int(true_y.size)])
            logger.info(
                "fold %d seaad LOCO %s: scored %d/%d finite-cognition donors",
                fold, args.region, n_finite, int(true_y.size),
            )

            # base_FIXED = the P4 un-occluded base (D18); the canonical is shared by all 3.
            canonical = base_unocc + f1_unocc
            resid_comps = [base_unocc + f1_unocc + residual_delta[:, c] for c in range(C)]
            base_comps = [base_unocc + base_delta[:, c] + f1_unocc for c in range(C)]
            true_comps = [
                base_unocc + base_delta[:, c] + f1_unocc + residual_delta[:, c]
                for c in range(C)
            ]
            _append_target_scores(
                "residual", true_y, canonical, resid_comps,
                canon_r2, canon_sp, loco_r2, loco_sp,
            )
            _append_target_scores(
                "base", true_y, canonical, base_comps,
                canon_r2, canon_sp, loco_r2, loco_sp,
            )
            _append_target_scores(
                "true_composite", true_y, canonical, true_comps,
                canon_r2, canon_sp, loco_r2, loco_sp,
            )
            logger.info(
                "fold %d seaad LOCO: residual canonical R2 = %+.4f",
                fold, canon_r2["residual"][fold],
            )
        del model

    # Axis-aligned CT names from CELL_TYPE_ORDER.
    from src.data.constants import CELL_TYPE_ORDER
    ct_names: list[str] = list(CELL_TYPE_ORDER[:C])

    # Residual canonical mean (byte-identical to the single-target script's canon_mean).
    canon_mean = float(np.mean(canon_r2["residual"]))
    per_ct_rows: list[dict] = []
    for ct in range(C):
        # --- residual-LOCO: EXISTING fields, unchanged (delta_r2_vs_canonical is P6). ---
        r2s = loco_r2["residual"][ct]
        mean_r2 = float(np.mean(r2s))
        std_r2 = float(np.std(r2s, ddof=1))
        delta_per_fold = [
            float(r2s[f] - canon_r2["residual"][f]) for f in range(len(r2s))
        ]
        row = {
            "cell_type_index": ct,
            "cell_type": ct_names[ct],
            "loco_mean_r2": mean_r2,
            "loco_std_r2": std_r2,
            "per_fold_r2": r2s,
            "delta_r2_vs_canonical": mean_r2 - canon_mean,
            "delta_r2_per_fold": delta_per_fold,
            "delta_r2_std": float(np.std(delta_per_fold, ddof=1)),
        }
        # --- NEW: residual delta_spearman + base / true_composite delta_r2 + delta_spearman. ---
        row.update(_delta_spearman_fields(
            "residual_delta_spearman", loco_sp["residual"][ct], canon_sp["residual"],
        ))
        if want_base:
            row.update(_delta_r2_fields(
                "base_delta_r2", loco_r2["base"][ct], canon_r2["base"],
            ))
            row.update(_delta_spearman_fields(
                "base_delta_spearman", loco_sp["base"][ct], canon_sp["base"],
            ))
            row.update(_delta_r2_fields(
                "true_composite_delta_r2", loco_r2["true_composite"][ct],
                canon_r2["true_composite"],
            ))
            row.update(_delta_spearman_fields(
                "true_composite_delta_spearman", loco_sp["true_composite"][ct],
                canon_sp["true_composite"],
            ))
        per_ct_rows.append(row)

    df = pd.DataFrame(per_ct_rows)
    df = df.sort_values("delta_r2_vs_canonical")
    (out_dir / "loco_per_celltype.csv").write_text(df.to_csv(index=False))
    provenance = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "bracket": args.bracket,
        "bracket_note": BRACKET_NOTE,
        # Auditable scale-align parameters (donor / fold-train counts behind the two
        # per-gene stat sets, the ROSMAP source dir, the std floor); None on raw.
        "scale_align": scale_align_state.get("provenance"),
        # What was WRITTEN, not what was asked. The residual arm is computed and written
        # unconditionally on rosmap, and the seaad branch computes all three regardless, so
        # echoing the request would let an artifact carry a field its provenance denies.
        # In _TARGETS order, not sorted: the deployed record's order is part of its schema.
        "targets": ([t for t in _TARGETS if t == "residual" or want_base]
                    if args.cohort == "rosmap" else list(_TARGETS)),
        "targets_note": (
            "3 SEPARATE LOCO targets (design D18, not an additive split): residual-LOCO "
            "(composite = f_hat_1(CT c zeroed) + FIXED base; its delta-R2 is "
            "delta_r2_vs_canonical, the P6 consensus field), base-LOCO (base(CT c zeroed, "
            "P4) + un-occluded f_hat_1), true-composite (both recomputed). Base source: "
            "rosmap residual FIXED base = deployed tabpfn_outer cache (byte-identical); "
            "rosmap base/true + ALL seaad targets = the P4 base_ct_deltas recompute (the "
            "seaad residual FIXED base is the P4 un-occluded base). delta_spearman aggregates "
            "as nanmean over folds with the finite-fold count recorded."
        ),
        # Residual canonical (byte-identical fields). On seaad this equals the base/true
        # canonical (all 3 targets share base_unocc + f_hat_1_unocc).
        "canonical_5fold_r2": canon_r2["residual"],
        "canonical_mean_r2": canon_mean,
        "canonical_std_r2": float(np.std(canon_r2["residual"], ddof=1)),
        "residual_canonical_5fold_spearman": canon_sp["residual"],
        # base-/true-composite canonical (base_unocc + f_hat_1_unocc); base == true.
        "base_true_canonical_5fold_r2": canon_r2["base"],
        "base_true_canonical_mean_r2": (float(np.mean(canon_r2["base"])) if want_base else None),
        "base_true_canonical_5fold_spearman": canon_sp["base"],
        "scored_donors_per_fold": scored_per_fold,
        "scored_donors_note": (
            "[n_finite_cognition, n_total] scored per fold. D19 estimand (EXP-074 "
            "'pseudobulk INTERSECT finite-outcome'): the forward + occlusion deltas stay "
            "full-roster (the NPT head needs every donor), but R2 / Spearman are scored on "
            "the finite-cognition subset only. ROSMAP cognition is all-finite (a no-op); "
            "every SEA-AD region drops its 3 NaN-cognition donors (e.g. DFC 77/80)."
        ),
        "n_folds": args.n_folds,
        "n_cell_types": args.n_cell_types,
        "device": str(device),
        "elapsed_min": round((time.time() - t_start) / 60, 2),
        "git_commit": git_sha(_WORKTREE_ROOT),
    }
    (out_dir / "loco_per_celltype.json").write_text(
        json.dumps({"per_cell_type": per_ct_rows, "provenance": provenance}, indent=2)
    )
    logger.info(
        "wrote %s (%.1f min; residual canonical mean R2 = %+.4f)",
        out_dir / "loco_per_celltype.csv",
        provenance["elapsed_min"], canon_mean,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
