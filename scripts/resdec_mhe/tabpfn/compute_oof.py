"""Pre-compute TabPFN-2.6 out-of-fold predictions on training subjects per CV fold.
Uses 5-fold-within-train OOF.

Outputs .npz files per CV fold with:
  subject_ids:      [N] str array of training subject IDs
  y_true:           [N] cognition target
  y_tabpfn_oof:     [N] TabPFN median prediction for each subject (OOF)
  sigma_tabpfn_oof: [N] TabPFN per-prediction std (derived from 0.16/0.84 quantiles)
  sigma_is_fallback:[N] bool, True where sigma fell back to 1.0 because the
                    quantile path raised (mean-only fallback)

These residuals (y_true - y_tabpfn_oof) become the stage-1 regression target in
the ResDec-MHE head during training. sigma_tabpfn_oof is used by aug-U to weight
the stage-k auxiliary loss by 1/σ².

Model version: TabPFN-2.6 by default (``--model-version V2_6``), explicitly
selected so the canonical baseline is unchanged under tabpfn package v8 (where a
bare ``TabPFNRegressor()`` would load V3). Pass ``--model-version V3`` for the
migration A/B arm.
Weights cache: set via TABPFN_MODEL_CACHE_DIR env var (resolved by
``scripts.resdec_mhe.tabpfn._helpers.resolve_tabpfn_cache_dir``).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from src.analysis.tabpfn_preprocessing import apply_zscore_train_only
from src.data.enriched_features import (
    FEATURE_SETS,
    FEATURE_SET_SIZES,
)
from src.data.feature_loaders import load_features_by_set, load_targets
from src.data.splits import all_subject_ids, load_splits

# Shared TabPFN helpers (CC4: ``predict_with_sigma`` / ``build_regressor`` /
# ``filter_usable_subjects`` / ``top_k_filename`` / ``resolve_tabpfn_cache_dir``
# previously duplicated across compute_top_k_features.py / compute_oof.py /
# compute_outer.py).
from scripts.resdec_mhe.tabpfn._helpers import (
    build_regressor,
    filter_usable_subjects,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)

logger = logging.getLogger(__name__)


def load_validated_top_k(
    top_k_path: Path, n_features_total: int, feature_set: str
) -> list[int]:
    """Load top-K indices from JSON, validating provenance before use.

    Guards against a stale top-K cache built on a different feature dimension
    or a different feature set silently selecting a wrong-but-valid subset of
    columns (which would corrupt the residual target). Checks that the JSON's
    recorded ``n_features_total`` matches the live full feature width and that
    its ``feature_set`` matches the requested one, then bounds-checks the
    indices against the feature width.

    Parameters
    ----------
    top_k_path : Path
        Path to the per-fold top-K JSON written by compute_top_k_features.
    n_features_total : int
        Live full feature dimension (columns of the pre-subset matrix).
    feature_set : str
        Feature-set tag the caller is computing for.

    Returns
    -------
    list[int]
        The validated top-K column indices.
    """
    meta = json.loads(top_k_path.read_text())
    json_n_total = meta.get("n_features_total")
    if json_n_total != n_features_total:
        raise ValueError(
            f"Top-K cache {top_k_path} was built on n_features_total="
            f"{json_n_total} but the live feature matrix has "
            f"{n_features_total} columns. Rebuild the top-K JSON with "
            f"compute_top_k_features for this feature dimension."
        )
    json_feature_set = meta.get("feature_set", "A")
    if json_feature_set != feature_set:
        raise ValueError(
            f"Top-K cache {top_k_path} was built for feature_set="
            f"{json_feature_set!r} but feature_set={feature_set!r} was "
            f"requested. Rebuild the top-K JSON for feature_set="
            f"{feature_set!r}."
        )
    top_k = meta["indices"]
    if top_k and max(top_k) >= n_features_total:
        raise ValueError(
            f"Top-K cache {top_k_path} (feature_set={feature_set!r}) holds "
            f"index {max(top_k)} which is out of bounds for a feature matrix "
            f"with {n_features_total} columns."
        )
    return top_k


def process_oof_fold(
    fold_idx: int,
    fold_split: dict,
    features: dict,
    targets: dict[str, float],
    args,
    device: str,
    output_dir: Path,
    top_k_dir: Path,
) -> dict:
    """Run inner-OOF TabPFN on one fold.

    Reusable per-fold callable extracted from main() so variant pipelines
    (residualized targets) can inject a custom ``targets`` map per fold.
    Writes ``tabpfn_oof_fold{fold_idx}.npz`` and returns a summary dict.

    `args` may be either an argparse Namespace (canonical use) or a
    `TabPFNFoldArgs` dataclass (preferred for variant pipelines — see
    `scripts.resdec_mhe.tabpfn._helpers.TabPFNFoldArgs`). Both expose the
    same fields: top_k, feature_set, seed, zscore, ignore_pretraining_limits,
    n_inner_folds.
    """
    logger.info("=== Fold %d ===", fold_idx)
    n_train_raw = len(fold_split["train"])
    train_ids, dropped_no_feat, dropped_no_tgt = filter_usable_subjects(
        fold_split["train"], features, targets,
    )
    logger.info(
        "fold %d: train usable=%d/%d (dropped no_features=%d, no_target=%d)",
        fold_idx, len(train_ids), n_train_raw,
        dropped_no_feat, dropped_no_tgt,
    )
    # TRAIN ROWS WHOSE TARGET IS UNDEFINED. They cannot be FITTED on and they can be PREDICTED for,
    # and a base that omits them leaves a consumer to invent their value. Each is assigned to one
    # inner fold and predicted by THAT fold's model, so their base comes from a regressor fitted on
    # the same 4/5 of the training donors as everyone else's: the same estimator, not a stronger
    # one fitted on all of it. Their own outcome is in no fit at all, so the inner holdout that
    # protects the others is vacuous for them and nothing leaks.
    # Off by default, so every existing arm writes exactly the cache it writes today.
    predict_untargeted = bool(getattr(args, "predict_train_without_target", False))
    untargeted_ids: list[str] = []
    if predict_untargeted:
        untargeted_ids = [
            s for s in fold_split["train"] if s in features and s not in targets
        ]
        logger.info(
            "fold %d: %d train subjects have features and no target; predicting for them from "
            "their assigned inner-fold model", fold_idx, len(untargeted_ids),
        )
    top_k_path = top_k_filename(
        top_k_dir, args.top_k, fold_idx, args.feature_set,
    )
    X_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_path, X_full.shape[1], args.feature_set,
    )

    X_train_full = X_full[:, top_k]
    y_train = np.array([targets[s] for s in train_ids], dtype=np.float32)
    logger.info(
        "  X shape: %s, y shape: %s", X_train_full.shape, y_train.shape
    )

    oof_mean = np.zeros_like(y_train, dtype=np.float32)
    oof_std = np.ones_like(y_train, dtype=np.float32)
    # Per-subject flag marking positions whose sigma came from the mean-only
    # fallback (sigma=1.0) because predict_with_sigma raised, rather than from
    # the TabPFN quantile spread. Persisted so any degradation of the aug-U
    # 1/sigma^2 uncertainty channel is auditable downstream.
    sigma_is_fallback = np.zeros_like(y_train, dtype=bool)

    # Round-robin assignment, so no inner model carries a disproportionate share of them.
    untargeted_X = (
        np.stack([features[s] for s in untargeted_ids])[:, top_k].astype(np.float32)
        if untargeted_ids else None
    )
    untargeted_fold = (
        np.arange(len(untargeted_ids)) % args.n_inner_folds if untargeted_ids else None
    )
    untargeted_mean = np.zeros(len(untargeted_ids), dtype=np.float32)
    untargeted_std = np.ones(len(untargeted_ids), dtype=np.float32)

    inner_kf = KFold(
        n_splits=args.n_inner_folds, shuffle=True, random_state=args.seed
    )
    for inner_fold, (tr_idx, va_idx) in enumerate(inner_kf.split(X_train_full)):
        X_tr = X_train_full[tr_idx]
        X_va = X_train_full[va_idx]
        # Ride along on this inner fold's val block so the z-score stats and the fitted regressor
        # are literally the same objects, rather than a second path that could drift from it.
        extra_rows = (
            np.nonzero(untargeted_fold == inner_fold)[0] if untargeted_ids else np.array([], int)
        )
        n_va = len(X_va)
        if len(extra_rows):
            X_va = np.concatenate([X_va, untargeted_X[extra_rows]], axis=0)
        if args.zscore:
            # Per-feature z-score fit on INNER-fold train ONLY; transform
            # both inner-train and inner-val with those train stats. No
            # pooled stats across inner splits.
            X_tr, X_va = apply_zscore_train_only(X_tr, X_va)
        reg = build_regressor(
            device=device,
            seed=args.seed,
            ignore_pretraining_limits=args.ignore_pretraining_limits,
            model_version=getattr(args, "model_version", "V2_6"),
        )
        reg.fit(X_tr, y_train[tr_idx])
        try:
            mean, sigma = predict_with_sigma(reg, X_va)
        except Exception as e:  # noqa: BLE001
            # ``predict_with_sigma`` wraps TabPFN's quantile-extension API,
            # which can raise a wide range of failures depending on the
            # installed TabPFN version (RuntimeError on small folds,
            # ValueError on degenerate quantile grids, AttributeError on
            # API drift, NotImplementedError on unsupported input dtype).
            # A bare ``Exception`` catch is intentional here to keep the
            # mean-only fallback robust across versions; the log includes
            # the exception class so failures are still diagnosable.
            logger.warning(
                "  inner %d: quantile path failed (%s: %s); fallback to mean-only",
                inner_fold, type(e).__name__, e,
            )
            mean = reg.predict(X_va)
            sigma = np.ones_like(mean, dtype=np.float32)
            sigma_is_fallback[va_idx] = True
        if len(extra_rows):
            untargeted_mean[extra_rows] = mean[n_va:].astype(np.float32)
            untargeted_std[extra_rows] = sigma[n_va:].astype(np.float32)
            mean, sigma = mean[:n_va], sigma[:n_va]
        oof_mean[va_idx] = mean.astype(np.float32)
        oof_std[va_idx] = sigma.astype(np.float32)
        logger.info("  inner %d: %d val preds done (+%d untargeted)",
                    inner_fold, len(va_idx), len(extra_rows))

    if args.feature_set == "A":
        out_path = output_dir / f"tabpfn_oof_fold{fold_idx}.npz"
    else:
        out_path = output_dir / f"tabpfn_oof_fold{fold_idx}_{args.feature_set}.npz"
    n_sigma_fallback = int(sigma_is_fallback.sum())
    if n_sigma_fallback:
        logger.warning(
            "fold %d: sigma fell back to 1.0 for %d/%d subjects "
            "(quantile path failed); aug-U 1/sigma^2 weights are degraded for "
            "those subjects.",
            fold_idx, n_sigma_fallback, len(train_ids),
        )
    # The untargeted rows are appended AFTER the targeted ones, with a NaN y_true, so a consumer
    # scoring against the cache sees the absence instead of a fabricated value and the R2 below is
    # over the subjects that have an outcome.
    out_ids = list(train_ids) + list(untargeted_ids)
    np.savez(
        out_path,
        subject_ids=np.array(out_ids, dtype=object),
        y_true=np.concatenate([y_train, np.full(len(untargeted_ids), np.nan, np.float32)]),
        y_tabpfn_oof=np.concatenate([oof_mean, untargeted_mean]),
        sigma_tabpfn_oof=np.concatenate([oof_std, untargeted_std]),
        sigma_is_fallback=np.concatenate([
            sigma_is_fallback, np.zeros(len(untargeted_ids), dtype=bool)]),
    )

    r2 = r2_score(y_train, oof_mean)
    logger.info(
        "fold %d: wrote %s  OOF R² = %.4f  mean σ = %.4f",
        fold_idx, out_path, r2, oof_std.mean(),
    )
    return {"fold": fold_idx, "out_path": str(out_path), "r2": float(r2),
            "n_train": len(train_ids), "n_untargeted": len(untargeted_ids),
            "mean_sigma": float(oof_std.mean()),
            "n_sigma_fallback": n_sigma_fallback}


def main(args):
    # See ``build_regressor`` in _helpers.py for --ignore-pretraining-limits
    # override semantics.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # TabPFN cache path must be set before any TabPFN calls. Falls back to a
    # host-specific path with a warning if TABPFN_MODEL_CACHE_DIR is unset
    # (CC8: avoids silent reliance on an absolute path that won't exist on
    # other machines).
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
    logger.info(
        "Features ready: %d with pseudobulk; %d with cogn_global.",
        len(features), len(targets),
    )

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

    for fold_idx, fold_split in enumerate(splits["folds"]):
        process_oof_fold(
            fold_idx=fold_idx, fold_split=fold_split,
            features=features, targets=targets,
            args=args, device=device,
            output_dir=output_dir, top_k_dir=top_k_dir,
        )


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
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-inner-folds", type=int, default=5)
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
        "--feature-set",
        default="A",
        choices=list(FEATURE_SETS),
        help=(
            "Feature set consumed by TabPFN. Must match the --feature-set "
            "that compute_top_k_features.py used to produce the top-K JSON. "
            "Default A=pseudobulk only (backwards-compatible with the "
            "canonical residual-base pipeline)."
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
            "TRAIN-ONLY subjects (inner-fold train for OOF; outer-fold train "
            "for outer). Critical: no pooled stats. Default: False."
        ),
    )
    main(p.parse_args())
