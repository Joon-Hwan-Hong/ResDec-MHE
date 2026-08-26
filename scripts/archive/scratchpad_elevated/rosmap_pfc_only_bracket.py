"""D28 check: ROSMAP PFC-only routing bracket vs the deployed 6-region ROSMAP input.

Question this answers: does the deployed multi-region ROSMAP `region_pseudobulk` (all
6 slots populated from the donor's real per-region pseudobulk, via
collate_for_hgt_multiregion) vs a PFC-only-routed ROSMAP input (slot 0 = PFC pseudobulk,
slots 1-5 zeroed, region_mask True only at slot 0 -- structurally identical to how
build_seaad_region_batch routes every SEA-AD region) change the residual encoder's
per-CT sensitivity enough to matter for the ROSMAP-vs-SEA-AD transport comparison.

Base is NOT recomputed: base_ct_deltas consumes only batch["pseudobulk"] (the single
PFC-region pseudobulk, unaffected by region_pseudobulk/region_mask), so base is
provably identical between regimes; only the residual (and therefore composite, since
composite = base + residual with base fixed) can differ. This is checked by an
in-script assertion (batch["pseudobulk"] identical across the two regime views before
any masking) rather than assumed.

Reuses residual_ct_deltas / occlude_ct_in_batch (Task 2.1, committed) and
load_fold_model_and_val_batches (Phase 1, committed) UNCHANGED. Only the region-routing
transform (masking) is new, and it is applied to a batch COPY -- the original ROSMAP
val batch (and hence the deployed 6-region result) is never touched.

Output: per-CT importance vectors (mean over subjects of |Delta|) for both regimes, at
targets residual and composite (base skipped as proven invariant), + Spearman between
them, printed and written to a small json next to this script.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr

_WORKTREE_ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from src.analysis.whole_model.occlusion import residual_ct_deltas
from src.data.constants import CELL_TYPE_ORDER, N_REGIONS, PFC_REGION_IDX
from src.data.splits import load_splits
from src.utils.provenance import pick_max_r2_ckpt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

METADATA_PATH = _WORKTREE_ROOT / "data/metadata_ROSMAP"
PRECOMPUTED_DIR = _WORKTREE_ROOT / "data/precomputed"
SPLITS_PATH = _WORKTREE_ROOT / "outputs/splits.json"
PRED_ROOT = _WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42"
CONFIG_PATH = _WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml"
DEVICE = torch.device("cuda:0")
N_FOLDS = 5
CACHED_OCCLUSION_JSON = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/occlusion/occlusion_per_ct_importance.json"
)
OUT_JSON = Path(__file__).resolve().parent / "rosmap_pfc_only_bracket_result.json"


def pfc_only_batch(batch: dict) -> dict:
    """Return a batch copy routed PFC-only: region_pseudobulk zeroed outside slot PFC,
    region_mask True only at slot PFC. `pseudobulk` (the base query) is untouched --
    it already IS the PFC-only pseudobulk (collate.py: `pseudobulk` = this donor's
    own PFC-region data, independent of the multi-region region_pseudobulk)."""
    out = dict(batch)
    rpb = batch["region_pseudobulk"]
    assert torch.is_tensor(rpb) and rpb.shape[1] == N_REGIONS
    rpb_masked = torch.zeros_like(rpb)
    rpb_masked[:, PFC_REGION_IDX] = rpb[:, PFC_REGION_IDX]
    out["region_pseudobulk"] = rpb_masked
    mask_masked = torch.zeros(rpb.shape[0], N_REGIONS, dtype=torch.bool, device=rpb.device)
    mask_masked[:, PFC_REGION_IDX] = True
    out["region_mask"] = mask_masked
    return out


def main() -> int:
    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(CONFIG_PATH),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(METADATA_PATH)
    cfg.data.precomputed_dir = str(PRECOMPUTED_DIR)

    splits = load_splits(str(SPLITS_PATH))

    n_ct = len(CELL_TYPE_ORDER)
    sids_all: list[str] = []
    res_deployed_all: list[np.ndarray] = []
    res_pfc_only_all: list[np.ndarray] = []

    t0 = time.time()
    for fold in range(N_FOLDS):
        fold_dir = PRED_ROOT / f"fold{fold}"
        ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
        logger.info("fold %d: loading %s", fold, ckpt_path.name)

        fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.set_struct(fold_cfg, False)
        fold_cfg.data.fold = fold

        model, _dm, val_batches = load_fold_model_and_val_batches(
            fold_cfg, ckpt_path, SPLITS_PATH, fold, DEVICE,
            assert_canonical_batching=True, collect_val_batches=True,
        )

        for batch in val_batches:
            sids = [str(s) for s in batch["subject_ids"]]
            batch_d = move_batch_to_device(batch, DEVICE)
            masked_d = pfc_only_batch(batch_d)

            # Sanity: the base query (pseudobulk) is untouched by the region-routing mask.
            assert torch.equal(batch_d["pseudobulk"], masked_d["pseudobulk"])
            # Sanity: the mask actually changed something (deployed ROSMAP has >1 populated
            # region slot for at least some subjects in this batch), else the bracket would
            # be vacuous.
            n_active_deployed = batch_d["region_mask"].sum(dim=1)
            if not (n_active_deployed > 1).any():
                logger.warning(
                    "fold %d: no subject in this batch has >1 active region slot "
                    "(deployed region_mask sum > 1); bracket may be a no-op here.",
                    fold,
                )

            res_deployed = residual_ct_deltas(model, batch_d)
            res_pfc_only = residual_ct_deltas(model, masked_d)

            sids_all.extend(sids)
            res_deployed_all.append(res_deployed)
            res_pfc_only_all.append(res_pfc_only)

        del model
        logger.info("fold %d done (%.1f min elapsed)", fold, (time.time() - t0) / 60)

    res_deployed_full = np.concatenate(res_deployed_all, axis=0)  # [N, 31]
    res_pfc_only_full = np.concatenate(res_pfc_only_all, axis=0)

    imp_deployed = np.abs(res_deployed_full).mean(axis=0)  # [31]
    imp_pfc_only = np.abs(res_pfc_only_full).mean(axis=0)

    rho, p = spearmanr(imp_deployed, imp_pfc_only)
    logger.info(
        "residual per-CT importance, deployed(6-region) vs PFC-only routing: "
        "Spearman=%.4f (p=%.2e), n_subjects=%d",
        rho, p, len(sids_all),
    )

    # Cross-check against the already-committed Task-2.1 cached result (should closely
    # match imp_deployed -- both are the deployed 6-region residual occlusion importance,
    # just recomputed here instead of read from cache).
    cached = json.loads(CACHED_OCCLUSION_JSON.read_text())
    cached_residual = np.asarray(cached["per_ct_importance"]["residual"])
    rho_vs_cache, _ = spearmanr(imp_deployed, cached_residual)
    logger.info(
        "sanity: recomputed-deployed vs cached Task-2.1 residual importance: Spearman=%.4f",
        rho_vs_cache,
    )

    result = {
        "check": "D28 ROSMAP PFC-only routing bracket",
        "n_subjects": len(sids_all),
        "n_folds": N_FOLDS,
        "cell_types": CELL_TYPE_ORDER,
        "per_ct_importance_residual_deployed_6region": imp_deployed.tolist(),
        "per_ct_importance_residual_pfc_only_routing": imp_pfc_only.tolist(),
        "spearman_deployed_vs_pfc_only": float(rho),
        "spearman_p": float(p),
        "sanity_recomputed_vs_cached_task21": float(rho_vs_cache),
        "criterion_threshold": 0.95,
        "verdict": "routing_immaterial" if rho >= 0.95 else "routing_matters",
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    logger.info("wrote %s", OUT_JSON)
    logger.info("VERDICT: %s (rho=%.4f, threshold=0.95)", result["verdict"], rho)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
