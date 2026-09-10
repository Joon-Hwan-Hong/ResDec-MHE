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

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
)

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
    # THE RUN'S SEED HAS TO MATCH THE SEED IT WAS TRAINED AT, and until this flag existed it could
    # not. Re-inference is deterministic given the checkpoint for every arm whose DATA does not
    # depend on the seed, which is why the omission never showed. A content-shuffled control's data
    # does: its permutation is drawn from the run's seed, so a checkpoint trained at seed 21 and
    # re-inferred under the config's default 42 would be read against a DIFFERENT re-pairing of the
    # validation donors' blood than the one it was trained against, and nothing in the output would
    # say so.
    if args.seed is not None:
        cfg.experiment.seed = int(args.seed)

    pl.seed_everything(int(cfg.experiment.seed), workers=True)
    torch.set_float32_matmul_precision("high")

    fold_dir = Path(args.output_dir) / f"fold{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"
    if getattr(args, "ckpt_path", None):
        # An EXPLICIT checkpoint, for a run that kept every epoch instead of a monitored best.
        # `--save-every-epoch` writes `epoch-{N}.ckpt` and NO `best-*.ckpt`, so the filename carries
        # no metric and there is nothing for _pick_max_r2_ckpt to maximise. The caller has already
        # chosen the epoch, under a rule it has to name, and the rule is recorded in the summary
        # below rather than left to be inferred from a filename.
        ckpt_path = Path(args.ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"--ckpt-path does not exist: {ckpt_path}")
        m = re.search(r"epoch-(\d+)", ckpt_path.name)
        best_epoch = int(m.group(1)) if m else -1
        ckpt_r2 = float("nan")
        logger.info(
            "fold %d: using the caller's checkpoint %s (epoch %s, selection rule %r)",
            args.fold, ckpt_path.name,
            best_epoch if best_epoch >= 0 else "unknown",
            getattr(args, "selection_rule", None) or "unnamed",
        )
    else:
        ckpt_path, best_epoch, ckpt_r2 = _pick_max_r2_ckpt(ckpt_dir)
        logger.info(
            "fold %d: selected %s (epoch %d, filename-R²=%.4f)",
            args.fold, ckpt_path.name, best_epoch, ckpt_r2,
        )

    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    metadata = pd.read_csv(metadata_csv)

    precomputed_dir = args.precomputed_dir or cfg.data.get("precomputed_dir", None)
    if precomputed_dir is None:
        raise ValueError(
            "No precomputed_dir. Pass --precomputed-dir or set data.precomputed_dir."
        )

    # CognitiveResilienceDataModule.setup only creates _val_ds under
    # stage="fit" / stage is None — trainer.validate() passes stage="validate"
    # which hits neither branch, leaving _val_ds=None. The helper calls
    # setup("fit") explicitly to materialise val_dataloader (train is cheap:
    # index-only). The Lightning trainer (not this helper) places the model on
    # device, so move_eval is left off.
    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, args.fold, torch.device("cpu"),
        metadata=metadata,
        precomputed_dir=precomputed_dir,
        assert_canonical_batching=True,
        move_eval=False,
        collect_val_batches=False,
    )

    tmp_dir = fold_dir / "reinfer_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    final_best_npz = fold_dir / (getattr(args, "out_name", None) or "val_predictions_best.npz")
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
        # WHICH RULE PICKED THIS EPOCH. Absent means the default, the monitored best-by-filename,
        # exactly as every existing summary on disk records it. Named only when the caller chose
        # the epoch itself, because two summaries that differ only in the rule are otherwise
        # indistinguishable and this arm is deliberately read under two of them.
        **({"selection_rule": args.selection_rule}
           if getattr(args, "selection_rule", None) else {}),
        "val_results": val_results,
        "val_predictions_best_npz": str(final_best_npz),
    }
    summary_path = fold_dir / (
        f"best_summary_{args.selection_rule}.json"
        if getattr(args, "selection_rule", None) else "best_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("fold %d: wrote %s and %s", args.fold, final_best_npz, summary_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Re-infer best-epoch predictions.")
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=None,
                   help="Override cfg.experiment.seed. Must match the seed the checkpoint was "
                        "trained at for any arm whose input data is drawn from it, such as a "
                        "content-shuffled control.")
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
    p.add_argument(
        "--ckpt-path", default=None,
        help="Re-infer THIS checkpoint instead of the best-by-val/r2 one. Needed for a run made "
             "with --save-every-epoch, which writes epoch-{N}.ckpt and no best-*.ckpt, so the "
             "caller picks the epoch under a rule it names with --selection-rule.",
    )
    p.add_argument(
        "--selection-rule", default=None,
        help="Name of the rule that picked --ckpt-path, e.g. within_donor_r2 or pearson_rate. "
             "Recorded in the summary and used to name it, so two readings of one run under two "
             "rules cannot be confused for each other.",
    )
    p.add_argument(
        "--out-name", default=None,
        help="Filename for the prediction dump inside the fold directory. Defaults to "
             "val_predictions_best.npz, which is what every existing consumer reads.",
    )
    main(p.parse_args())
