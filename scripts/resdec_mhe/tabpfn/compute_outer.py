"""Pre-compute TabPFN-2.6 OUTER-fold predictions (standalone baseline + cached
residual-base at val time).

For each outer CV fold, fits TabPFN on the training subjects' top-k features and
predicts on the validation subjects. Writes per-fold .npz.

Complements compute_tabpfn_oof.py (inner-OOF predictions used for stage-1
training residual targets). The OUTER-fold predictions here are:
  - The apples-to-apples TabPFN-2.6 standalone baseline R² for the paper table
  - The cached ``y_tabpfn_val`` used by the ResDec Lightning module at
    validation time (so we don't re-fit TabPFN per validation epoch)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from src.analysis.tabpfn_preprocessing import apply_zscore_train_only
from src.data.enriched_features import (
    FEATURE_SETS,
    FEATURE_SET_SIZES,
)
from src.data.feature_loaders import load_features_by_set, load_targets
from src.data.splits import all_subject_ids, load_splits

# Shared TabPFN helpers (CC4: ``predict_with_sigma`` / ``build_regressor`` /
# ``filter_usable_subjects`` / ``top_k_filename`` / ``outer_output_filename`` /
# ``resolve_tabpfn_cache_dir`` previously duplicated across
# compute_top_k_features.py / compute_oof.py / compute_outer.py).
from scripts.resdec_mhe.tabpfn._helpers import (
    build_regressor,
    filter_usable_subjects,
    outer_output_filename,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
# Top-K provenance guard lives next to the OOF consumer (the canonical
# stage-1 target producer) so both consumers validate the cache identically
# without a separate shared module.
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k

logger = logging.getLogger(__name__)


def process_outer_fold(
    fold_idx: int,
    fold_split: dict,
    features: dict,
    targets: dict[str, float],
    args,
    device: str,
    output_dir: Path,
    top_k_dir: Path,
) -> dict:
    """Run outer-fold TabPFN on one fold.

    Reusable per-fold callable extracted from main() so variant pipelines
    (residualized targets) can inject a custom ``targets`` map per fold.
    Writes ``tabpfn_outer_fold{fold_idx}.npz`` and returns a summary dict.

    `args` may be either an argparse Namespace (canonical use) or a
    `TabPFNFoldArgs` dataclass (preferred for variant pipelines — see
    `scripts.resdec_mhe.tabpfn._helpers.TabPFNFoldArgs`). Both expose the
    same fields: top_k, feature_set, seed, zscore, ignore_pretraining_limits.
    """
    logger.info("=== Fold %d ===", fold_idx)
    n_train_raw = len(fold_split["train"])
    n_val_raw = len(fold_split["val"])
    train_ids, dropped_train_no_feat, dropped_train_no_tgt = filter_usable_subjects(
        fold_split["train"], features, targets,
    )
    # PREDICTING for a val subject needs their features, not their target. The trajectory arm's
    # rate is undefined for the donors with fewer than three dated visits, and a base with no
    # prediction for them would force a consumer to invent one. Off by default, so every existing
    # caller keeps today's behaviour and today's val guard below.
    predict_untargeted = bool(getattr(args, "predict_val_without_target", False))
    val_ids, dropped_val_no_feat, dropped_val_no_tgt = filter_usable_subjects(
        fold_split["val"], features, targets, require_target=not predict_untargeted,
    )
    logger.info(
        "fold %d: train usable=%d/%d (dropped no_features=%d, no_target=%d)"
        " | val usable=%d/%d (dropped no_features=%d, no_target=%d)",
        fold_idx,
        len(train_ids), n_train_raw, dropped_train_no_feat, dropped_train_no_tgt,
        len(val_ids), n_val_raw, dropped_val_no_feat, dropped_val_no_tgt,
    )
    # The per-fold R2 denominator is len(val_ids). Dropping val subjects would
    # change that denominator silently in the CSV, which only records the kept
    # counts. Fail loud if any val subject lacks features or targets so the
    # baseline R2 is always over the full intended fold val set; the canonical
    # cohort never drops, so this holds. Re-run with the dropped subjects
    # restored (or use a feature/target set that covers them) if it fires.
    if len(val_ids) != n_val_raw:
        raise ValueError(
            f"fold {fold_idx}: {n_val_raw - len(val_ids)} of {n_val_raw} val "
            f"subjects dropped (no_features={dropped_val_no_feat}, "
            f"no_target={dropped_val_no_tgt}); the per-fold R2 would be over a "
            "reduced val set. Restore the missing subjects before reporting."
        )
    top_k_path = top_k_filename(top_k_dir, args.top_k, fold_idx, args.feature_set)
    X_train_full = np.stack(
        [features[s] for s in train_ids]
    ).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_path, X_train_full.shape[1], args.feature_set,
    )

    X_train = X_train_full[:, top_k]
    y_train = np.array([targets[s] for s in train_ids], dtype=np.float32)
    X_val = np.stack(
        [features[s] for s in val_ids]
    )[:, top_k].astype(np.float32)
    # NaN where the subject has no target. It is written to `y_true` as NaN rather than filled,
    # so a consumer scoring against it sees the absence instead of a fabricated value.
    y_val = np.array(
        [targets.get(s, float("nan")) for s in val_ids], dtype=np.float32,
    )
    logger.info("  train %s, val %s", X_train.shape, X_val.shape)

    if args.zscore:
        # Per-feature z-score fit on OUTER-fold train ONLY; transform both
        # outer-train and outer-val with those train stats. No pooled stats.
        X_train, X_val = apply_zscore_train_only(X_train, X_val)

    reg = build_regressor(
        device=device,
        seed=args.seed,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
        model_version=getattr(args, "model_version", "V2_6"),
    )
    reg.fit(X_train, y_train)
    mean, sigma = predict_with_sigma(reg, X_val)

    out_path = outer_output_filename(output_dir, fold_idx, args.feature_set)
    np.savez(
        out_path,
        val_subject_ids=np.array(val_ids, dtype=object),
        y_true=y_val,
        y_tabpfn=mean.astype(np.float32),
        sigma_tabpfn=sigma.astype(np.float32),
        train_n=len(train_ids),
    )

    # Scored on the val subjects who HAVE a target. Their count travels with the number, because a
    # metric computed on a sub-cohort and read against the full-cohort denominator is a reading
    # error rather than a smaller sample.
    scored = np.isfinite(y_val)
    r2 = float(r2_score(y_val[scored], mean[scored])) if int(scored.sum()) >= 2 else float("nan")
    logger.info(
        "fold %d: R²=%+.4f over %d of %d val subjects with a target, mean σ=%.4f  (wrote %s)",
        fold_idx, r2, int(scored.sum()), len(val_ids), sigma.mean(), out_path,
    )
    return {"fold": fold_idx, "r2": r2, "n_val_scored": int(scored.sum()),
            "n_val": len(val_ids),
            "n_train": len(train_ids), "mean_sigma": float(sigma.mean()),
            "out_path": str(out_path)}


def main(args):
    # See ``build_regressor`` in _helpers.py for --ignore-pretraining-limits
    # override semantics.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # CC8: resolve TABPFN_MODEL_CACHE_DIR via the shared helper. Falls back to
    # a host-specific path with a logged warning rather than silent setdefault.
    resolve_tabpfn_cache_dir(
        default="/host/milan/tank/Joon/__external_programs/tabpfn",
    )
    splits = load_splits(args.splits_path)
    precomputed_dir = Path(args.precomputed_dir)
    meta_csv = Path(args.metadata_csv)
    top_k_dir = Path(args.top_k_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_ids = all_subject_ids(splits)
    logger.info(
        "Loading features for %d subjects... feature_set=%s (dim=%d)",
        len(all_ids), args.feature_set, FEATURE_SET_SIZES[args.feature_set],
    )
    features = load_features_by_set(
        precomputed_dir, meta_csv, all_ids, args.feature_set,
    )
    targets = load_targets(meta_csv, all_ids)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(
        "Device: %s  (TabPFN model_version=%s)",
        device, getattr(args, "model_version", "V2_6"),
    )
    if args.ignore_pretraining_limits:
        logger.warning(
            "ignore_pretraining_limits=True: TabPFN-2.6's 2000-feature safety "
            "check is DISABLED. User-approved override for ablation studies of "
            ">2000-feature behavior. TabPFN's prior was trained on ≤2000 features; "
            "predictions beyond that regime are distributional extrapolation."
        )

    # Canonical baseline CSV preserves the 5-column schema (fold/r2/n_val/
    # n_train/mean_sigma); strip the per-fold callable's `out_path` field
    # before append so downstream paper-table consumers see no schema drift.
    results = []
    for fold_idx, fold_split in enumerate(splits["folds"]):
        summary = process_outer_fold(
            fold_idx=fold_idx, fold_split=fold_split,
            features=features, targets=targets,
            args=args, device=device,
            output_dir=output_dir, top_k_dir=top_k_dir,
        )
        summary.pop("out_path", None)
        results.append(summary)

    # Summary
    r2s = [r["r2"] for r in results]
    logger.info("==============================")
    logger.info(
        "TabPFN (%s) OUTER-fold standalone baseline:",
        getattr(args, "model_version", "V2_6"),
    )
    logger.info(
        "  mean R² = %+.4f ± %.4f", np.mean(r2s), np.std(r2s)
    )
    logger.info("  per-fold R² = %s", [f"{r:+.4f}" for r in r2s])
    logger.info("==============================")

    # Write CSV for paper table. CC7: writable dir is configurable via
    # --csv-output-dir (defaults to outputs/pipeline alongside output-dir).
    csv_dir = Path(args.csv_output_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    if args.feature_set == "A":
        csv_path = csv_dir / "baseline_results_tabpfn.csv"
    else:
        csv_path = csv_dir / f"baseline_results_tabpfn_{args.feature_set}.csv"
    pd.DataFrame(results).to_csv(csv_path, index=False)
    logger.info("Wrote baseline CSV: %s", csv_path)


if __name__ == "__main__":
    # Anchor defaults to the worktree root so callers in arbitrary cwds get
    # consistent paths (mirrors run_clinical_baseline.py:54-65).
    REPO_ROOT = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument("--splits-path", default=str(REPO_ROOT / "outputs/splits.json"))
    p.add_argument("--precomputed-dir", default=str(REPO_ROOT / "data/precomputed"))
    p.add_argument(
        "--metadata-csv",
        default=str(REPO_ROOT / "data/metadata_ROSMAP/metadata.csv"),
    )
    p.add_argument("--top-k-dir", default=str(REPO_ROOT / "data/canonical"))
    p.add_argument("--output-dir", default=str(REPO_ROOT / "data/canonical"))
    p.add_argument(
        "--csv-output-dir",
        default=str(REPO_ROOT / "outputs/pipeline"),
        help=(
            "Directory for per-feature-set baseline CSV (paper table). "
            "Separate from --output-dir which holds per-fold .npz."
        ),
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument(
        "--feature-set",
        default="A",
        choices=list(FEATURE_SETS),
        help=(
            "Feature set consumed by TabPFN. Must match the --feature-set "
            "that compute_top_k_features.py used to produce the top-K JSON."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-version",
        default="V2_6",
        choices=["V2_6", "V3"],
        help=(
            "TabPFN model version. V2_6 (default) is the canonical paper "
            "baseline; V3 is the migration A/B arm. Under tabpfn package v8 a "
            "bare TabPFNRegressor() loads V3, so V2_6 is selected explicitly."
        ),
    )
    p.add_argument(
        "--ignore-pretraining-limits",
        action="store_true",
        default=False,
        help=(
            "Override TabPFN-2.6's 2000-feature safety check. Use ONLY when "
            "deliberately testing >2000-feature behavior (e.g., top-k > 2000 "
            "ablations). Accepts the distributional-extrapolation risk; "
            "TabPFN's prior was trained on ≤2000 features. Default: False."
        ),
    )
    p.add_argument(
        "--zscore",
        action="store_true",
        default=False,
        help=(
            "Per-feature z-score the TabPFN input. Stats computed from "
            "outer-fold TRAIN-ONLY subjects. Critical: no pooled stats. "
            "Default: False."
        ),
    )
    main(p.parse_args())
