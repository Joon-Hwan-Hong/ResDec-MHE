"""Leave-One-Cell-type-Out (LOCO) ablation via zero-out at inference.

For each cell type ``ct`` ∈ ``[0, n_cell_types)``, zero out that cell type's
pseudobulk in the **val** input of each fold, run the trained canonical
model forward, compose with the (fixed) TabPFN outer prediction, and
compute the per-fold + aggregate 5-fold R². The delta between canonical
5-fold R² and the LOCO R² is the per-CT sensitivity.

This is the *inference-only* LOCO (no retraining). Checkpoints
themselves are untouched — only the input cell type tensor is zeroed
per forward pass.

Cohort seam (``--cohort`` / ``--region``): on ``--cohort rosmap`` (default, byte
unchanged) the 5 folds PARTITION the ROSMAP cohort, so each fold's R² is scored on
that fold's held-out validation split. On ``--cohort seaad`` the val batches come
from ``build_seaad_region_batch`` instead of the ROSMAP val dataloader, and every
ROSMAP-trained fold model scores the SAME full SEA-AD region roster (NOT a
partition), so the per-fold R² are 5 evaluations of the full external cohort and the
reported 5-fold aggregate is a fold-ensemble mean over that full roster (not an
out-of-fold estimate). A real SEA-AD run must additionally pass the matching SEA-AD
``--tabpfn-dir`` (the SEA-AD base-transport ``tabpfn_outer_fold{fold}.npz`` from
EXP-074, keyed by SEA-AD donor ids -- see the ``--tabpfn-dir`` NOTE).
``--splits-path`` / ``--metadata-path`` feed BOTH the (cohort-independent) fold
model-load and the fold-train ``age_mean`` / ``age_std`` used for faithful FiLM
z-scoring; the validated transport path (``run_fullstack_transport``) sources those
age stats from the ROSMAP fold-train split ("never a leaked SEA-AD statistic"), so
the intended Phase-3 source of ``--splits-path`` / ``--metadata-path`` is a driver
decision to confirm. The ROSMAP defaults are left unchanged (see the seaad branch in
``main()``).

Outputs:
  ``<out-dir>/loco_per_celltype.{csv,json}`` — per-CT sensitivity table.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.batch_provider import build_seaad_region_batch
from src.data.cohorts.seaad import SeaadCohort
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.training.resdec_lightning_module import ResDecLightningModule
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml") convention). Only
# read on the ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

logger = logging.getLogger(__name__)


def _zero_out_and_predict(
    model: ResDecLightningModule,
    val_batches: list[dict],
    ct_to_zero: int | None,
    tabpfn_outer_map: dict[str, float],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run forward over val_batches with cell-type ct_to_zero zeroed.

    If ``ct_to_zero is None``, runs canonical (no zero). Returns
    (subject_ids, composite_preds, true_y).
    """
    sids_all: list[str] = []
    comp_all: list[float] = []
    true_all: list[float] = []
    with torch.no_grad():
        for batch in val_batches:
            batch_d = move_batch_to_device(batch, device)
            if ct_to_zero is not None:
                for key in ("pseudobulk", "region_pseudobulk"):
                    v = batch_d.get(key)
                    if v is None or not torch.is_tensor(v):
                        continue
                    v_mod = v.clone()
                    if key == "pseudobulk":
                        # shape [B, n_cell_types, n_genes]
                        v_mod[:, ct_to_zero, :] = 0.0
                    else:  # region_pseudobulk: [B, n_regions, n_cell_types, n_genes]
                        v_mod[:, :, ct_to_zero, :] = 0.0
                    batch_d[key] = v_mod
            out = model(batch_d)
            residual = out["prediction"].detach().cpu().numpy().reshape(-1)
            for i, sid in enumerate(batch["subject_ids"]):
                sid_str = str(sid)
                ytab = tabpfn_outer_map.get(sid_str, np.nan)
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


def _seaad_val_batches(args: argparse.Namespace, cfg, fold: int) -> list[dict]:
    """SEA-AD region batch that replaces the ROSMAP ``val_batches`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does
    (``compute_age_stats_from_training`` on ``splits["folds"][fold]["train"]``),
    reads the ROSMAP ``metadata.csv`` from the same ``cfg.data.metadata_path`` the
    shared model-load used, builds the region ``SeaadCohort``, and returns a
    one-element list holding the ``build_seaad_region_batch`` batch (a full-roster
    batch, matching the ROSMAP full-cohort NPT batching this LOCO run asserts, so the
    per-CT zero-out loop in ``main()`` iterates it unchanged). The batch carries
    ``cognition`` (the truth LOCO scores) and ``region_pseudobulk`` (which
    ``_zero_out_and_predict`` clones + zeros), so that function runs unchanged.

    Returns the FULL region roster for THIS fold (all donors). The ROSMAP
    ``splits`` / ``metadata.csv`` are re-read here (a small JSON + the same CSV the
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
        help="Directory of per-fold tabpfn_outer_fold{fold}.npz maps (the outer "
             "TabPFN predictions LOCO composes with f̂_1). Default is the ROSMAP "
             "data/canonical dir. NOTE (Phase-3): a --cohort seaad run MUST pass the "
             "matching SEA-AD tabpfn_outer dir (the base-transport predictions from "
             "EXP-074) keyed by SEA-AD donor ids; the default ROSMAP map has no "
             "SEA-AD subject ids, so _zero_out_and_predict's .get(sid, nan) would "
             "yield all-NaN composites (silent NaN R², not a crash) -- this is a "
             "real-run caller responsibility, not wired by the cohort seam.",
    )
    p.add_argument(
        "--splits-path", type=Path,
        default=_WORKTREE_ROOT / "outputs/splits.json",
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
             "metadata.csv). Useful when configs/default.yaml ships placeholders.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=None,
        help="Override cfg.data.precomputed_dir (PrecomputedDataset cache).",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to score. 'rosmap' (default) is the deployed ROSMAP val "
             "path, byte-unchanged. 'seaad' sources the val batches from "
             "build_seaad_region_batch instead of the ROSMAP val dataloader "
             "(requires --region); the zero-out forward, TabPFN composition, and "
             "ΔR² outputs are otherwise identical. NOTE: on seaad every fold scores "
             "the SAME full region roster (not a partition), so the 5-fold R² is a "
             "fold-ensemble over the full external cohort. A seaad run MUST also pass "
             "the matching SEA-AD --tabpfn-dir; --splits-path/--metadata-path feed the "
             "fold model-load + the fold-train age stats for FiLM z-scoring (the "
             "Phase-3 driver supplies the matching inputs). The ROSMAP defaults are "
             "left unchanged.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to score (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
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
    out_dir = Path(args.out_dir)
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

    # Per-fold canonical + LOCO R² tables.
    per_ct_rows: list[dict] = []
    canonical_per_fold: list[float] = []
    loco_per_ct_fold: dict[int, list[float]] = {ct: [] for ct in range(args.n_cell_types)}

    t_start = time.time()
    for fold in range(args.n_folds):
        fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.set_struct(fold_cfg, False)
        fold_cfg.data.fold = fold

        fold_dir = Path(args.canonical_dir) / f"fold{fold}"
        ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
        logger.info("fold %d: loading %s", fold, ckpt_path.name)

        # Collect val batches once (avoid re-loading per CT).
        model, dm, val_batches = load_fold_model_and_val_batches(
            fold_cfg, ckpt_path, args.splits_path, fold, device,
            assert_canonical_batching=True,
        )
        if args.cohort == "seaad":
            # Only the batch SOURCE changes: the model-load above is
            # cohort-independent (ROSMAP checkpoint), but on seaad we discard its
            # ROSMAP val_batches in favor of the SEA-AD region roster from
            # build_seaad_region_batch. The SEA-AD batch is structurally identical
            # to a ROSMAP val batch (carries cognition + region_pseudobulk), so
            # _zero_out_and_predict and the per-CT loop below run unchanged.
            # NOTE (seaad aggregation): every fold scores the SAME full roster (not a
            # partition), so the 5-fold R² is a fold-ensemble over the full external
            # cohort, and --tabpfn-dir must be the matching SEA-AD outer map (see the
            # --tabpfn-dir help); the ROSMAP default is left untouched here.
            val_batches = _seaad_val_batches(args, fold_cfg, fold)
        tabpfn_map = _load_tabpfn_outer_map(
            Path(args.tabpfn_dir), fold,
        )

        # Canonical (no zero).
        sids, comp, true_y = _zero_out_and_predict(
            model, val_batches, None, tabpfn_map, device,
        )
        r2_canon = float(r2_score(true_y, comp))
        canonical_per_fold.append(r2_canon)
        logger.info("fold %d canonical R² = %+.4f", fold, r2_canon)

        # Per-CT LOCO.
        for ct in range(args.n_cell_types):
            _, comp_ct, true_ct = _zero_out_and_predict(
                model, val_batches, ct, tabpfn_map, device,
            )
            r2_ct = float(r2_score(true_ct, comp_ct))
            loco_per_ct_fold[ct].append(r2_ct)
        logger.info(
            "fold %d: LOCO done over %d CTs (ΔR² range %+.4f…%+.4f)",
            fold, args.n_cell_types,
            min(loco_per_ct_fold[c][fold] - r2_canon for c in range(args.n_cell_types)),
            max(loco_per_ct_fold[c][fold] - r2_canon for c in range(args.n_cell_types)),
        )
        del model

    # Axis-aligned CT names from CELL_TYPE_ORDER.
    from src.data.constants import CELL_TYPE_ORDER
    ct_names: list[str] = list(CELL_TYPE_ORDER[:args.n_cell_types])

    canon_mean = float(np.mean(canonical_per_fold))
    for ct in range(args.n_cell_types):
        r2s = loco_per_ct_fold[ct]
        mean_r2 = float(np.mean(r2s))
        std_r2 = float(np.std(r2s, ddof=1))
        # Per-fold ΔR²: r2_ct[f] - r2_canon[f] for each fold f. Stored
        # alongside the cross-fold-averaged delta so callers can compute
        # variance / paired statistics across folds.
        delta_per_fold = [
            float(r2s[f] - canonical_per_fold[f]) for f in range(len(r2s))
        ]
        per_ct_rows.append({
            "cell_type_index": ct,
            "cell_type": ct_names[ct],
            "loco_mean_r2": mean_r2,
            "loco_std_r2": std_r2,
            "per_fold_r2": r2s,
            "delta_r2_vs_canonical": mean_r2 - canon_mean,
            "delta_r2_per_fold": delta_per_fold,
            "delta_r2_std": float(np.std(delta_per_fold, ddof=1)),
        })

    df = pd.DataFrame(per_ct_rows)
    df = df.sort_values("delta_r2_vs_canonical")
    (out_dir / "loco_per_celltype.csv").write_text(df.to_csv(index=False))
    provenance = {
        "canonical_5fold_r2": canonical_per_fold,
        "canonical_mean_r2": canon_mean,
        "canonical_std_r2": float(np.std(canonical_per_fold, ddof=1)),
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
        "wrote %s (%.1f min; canonical mean R² = %+.4f)",
        out_dir / "loco_per_celltype.csv",
        provenance["elapsed_min"], canon_mean,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
