"""Re-infer best-epoch predictions for a ResDec fold.

Rationale: the training loop's `val_predictions_final.npz` captures the FINAL
epoch, which can be post-overfit. `ModelCheckpoint` saves the best-by-val/r2
checkpoint at an earlier epoch — this script loads that checkpoint, runs
`trainer.validate()`, and dumps per-subject predictions to
`val_predictions_best.npz` alongside the existing final-epoch file.

Output layout per fold:
    fold{N}/
      val_predictions_final.npz   (unchanged — final epoch, kept for audit)
      val_predictions_best.npz    (NEW — best-by-val/r2 checkpoint)
      best_summary.json           (NEW — val/r2, val/mae, val/rmse, val/pearson_r,
                                   val/spearman_rho, ckpt_filename)

Uses a `reinfer_tmp/` sibling directory as `default_root_dir` so the existing
`val_predictions_final.npz` isn't clobbered; `reinfer_tmp/` is removed at end.

Usage:
    CUDA_VISIBLE_DEVICES=0 \\
    PYTHONPATH=<worktree-root> \\
    uv run python scripts/resdec_mhe/training/reinfer_best_ckpt.py \\
        --config configs/resdec_mhe/canonical.yaml \\
        --fold 0 \\
        --output-dir outputs/canonical/p5_phase2_residual
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from pathlib import Path

import lightning.pytorch as pl
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.datamodule import CognitiveResilienceDataModule
from src.data.splits import load_splits
from src.models.resdec_head.npt_stage import assert_canonical_npt_inference_batching
from src.training.resdec_lightning_module import ResDecLightningModule

logger = logging.getLogger(__name__)

# Allow optional sign on the R² value so degenerate folds with negative
# val/r2 (Lightning serializes as e.g. ``best-3--0.0521.ckpt``) match the
# pattern instead of falling through to FileNotFoundError. The leading sign
# is captured implicitly via ``-?``.
_BEST_CKPT_RE = re.compile(r"^best-(\d+)-(-?\d+\.\d+)\.ckpt$")


def _pick_max_r2_ckpt(ckpt_dir: Path) -> tuple[Path, int, float]:
    best: tuple[Path, int, float] | None = None
    for p in ckpt_dir.glob("best-*.ckpt"):
        m = _BEST_CKPT_RE.match(p.name)
        if not m:
            continue
        epoch = int(m.group(1))
        r2 = float(m.group(2))
        if best is None or r2 > best[2]:
            best = (p, epoch, r2)
    if best is None:
        raise FileNotFoundError(
            f"No best-*.ckpt files matching pattern in {ckpt_dir}"
        )
    return best


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO)

    default_cfg = OmegaConf.load("configs/default.yaml")
    override_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, override_cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(args.fold)

    # Optional CLI overrides for permutation tests / learning-curve runs that
    # need to swap in shuffled-labels metadata + TabPFN caches without
    # editing the config file. Mirrors the same overrides on train.py:268-275.
    if args.metadata_path is not None:
        cfg.data.metadata_path = args.metadata_path
    if args.tabpfn_oof_dir is not None:
        cfg.data.tabpfn_oof_dir = args.tabpfn_oof_dir
    if args.tabpfn_outer_dir is not None:
        cfg.data.tabpfn_outer_dir = args.tabpfn_outer_dir

    pl.seed_everything(int(cfg.experiment.seed), workers=True)
    torch.set_float32_matmul_precision("high")

    fold_dir = Path(args.output_dir) / f"fold{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"
    ckpt_path, best_epoch, ckpt_r2 = _pick_max_r2_ckpt(ckpt_dir)
    logger.info(
        "fold %d: selected %s (epoch %d, filename-R²=%.4f)",
        args.fold, ckpt_path.name, best_epoch, ckpt_r2,
    )

    splits_path = Path(args.splits_path)
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    splits = load_splits(str(splits_path))
    metadata = pd.read_csv(metadata_csv)

    precomputed_dir = args.precomputed_dir or cfg.data.get("precomputed_dir", None)
    if precomputed_dir is None:
        raise ValueError(
            "No precomputed_dir. Pass --precomputed-dir or set data.precomputed_dir."
        )

    dm = CognitiveResilienceDataModule(
        config=cfg,
        metadata=metadata,
        splits=splits,
        fold_idx=args.fold,
        precomputed_dir=precomputed_dir,
        adata=None,
    )
    # CognitiveResilienceDataModule.setup only creates _val_ds under
    # stage="fit" / stage is None — trainer.validate() passes stage="validate"
    # which hits neither branch, leaving _val_ds=None. Call setup("fit")
    # explicitly to materialise val_dataloader (train is cheap: index-only).
    # TODO: upstream into CognitiveResilienceDataModule.setup so future
    # callers don't need to know this gotcha.
    dm.setup(stage="fit")
    # Reported metrics assume the as-trained full-cohort NPT batching.
    assert_canonical_npt_inference_batching(dm.batch_size, shuffle=False)

    model = ResDecLightningModule.load_from_checkpoint(
        str(ckpt_path), config=cfg, map_location="cpu"
    )

    tmp_dir = fold_dir / "reinfer_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    final_best_npz = fold_dir / "val_predictions_best.npz"
    try:
        trainer = pl.Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            precision=str(cfg.training.get("precision", "bf16-mixed")),
            default_root_dir=str(tmp_dir),
        )
        val_results = trainer.validate(model, datamodule=dm, verbose=True)
        logger.info("fold %d: VAL_RESULTS_BEST=%s", args.fold, val_results)

        tmp_npz = tmp_dir / "val_predictions_final.npz"
        if not tmp_npz.exists():
            raise FileNotFoundError(
                f"Expected prediction dump not found at {tmp_npz}. The Lightning "
                f"module writes it via trainer.log_dir — check default_root_dir."
            )
        if final_best_npz.exists():
            final_best_npz.unlink()
        tmp_npz.rename(final_best_npz)
    finally:
        # Always attempt cleanup so a failure during validate / rename does
        # not leave reinfer_tmp/ orphaned. shutil.rmtree may itself fail under
        # disk-pressure / permission edge cases — log + continue rather than
        # mask the original exception.
        if tmp_dir.exists():
            try:
                shutil.rmtree(tmp_dir)
            except OSError as cleanup_exc:
                logger.warning(
                    "fold %d: failed to remove tmp dir %s: %s",
                    args.fold, tmp_dir, cleanup_exc,
                )

    summary = {
        "fold": args.fold,
        "config": args.config,
        "ckpt_filename": ckpt_path.name,
        "ckpt_epoch": best_epoch,
        "ckpt_filename_r2": ckpt_r2,
        "val_results": val_results,
        "val_predictions_best_npz": str(final_best_npz),
    }
    summary_path = fold_dir / "best_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("fold %d: wrote %s and %s", args.fold, final_best_npz, summary_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Re-infer best-epoch predictions.")
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--output-dir", default="outputs/canonical/p5_phase2_residual")
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--precomputed-dir", default=None)
    p.add_argument(
        "--metadata-path", default=None,
        help="Override cfg.data.metadata_path (the directory holding "
             "metadata.csv). Use for permutation tests that need a "
             "shuffled-labels metadata copy.",
    )
    p.add_argument(
        "--tabpfn-oof-dir", default=None,
        help="Override cfg.data.tabpfn_oof_dir (per-fold OOF cache).",
    )
    p.add_argument(
        "--tabpfn-outer-dir", default=None,
        help="Override cfg.data.tabpfn_outer_dir (per-fold outer cache).",
    )
    main(p.parse_args())
