"""Shared helpers for the TabPFN compute scripts.

Single source of truth for:
- ``predict_with_sigma`` — TabPFN-2.6 quantile-based (median, std) extraction.
- ``build_regressor``: version-selectable TabPFNRegressor construction
  (V2_6 canonical default, V3 for the A/B) with the safety-override flag.
- ``filter_usable_subjects`` — drop subjects missing features or targets.
- ``top_k_filename`` — feature-set-aware top-K JSON filename.
- ``outer_output_filename`` — feature-set-aware outer-fold NPZ filename.
- ``build_xgb_regressor`` — XGBoost regressor with paper-canonical hyper-params.
- ``resolve_tabpfn_cache_dir`` — TABPFN_MODEL_CACHE_DIR resolution with a
  loud-fail when the env var is unset (instead of silently using a host-
  specific path that won't exist on other machines).

These functions previously lived as duplicate ``_predict_with_sigma`` /
``_build_regressor`` / inline subject-filter code blocks across
``compute_top_k_features.py`` / ``compute_oof.py`` / ``compute_outer.py``;
extracted per code-review CC4.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xgboost as xgb

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TabPFNFoldArgs:
    """Per-fold TabPFN-2.6 hyperparameters consumed by process_*_fold.

    Single source of truth for the duck-typed `args` object historically passed
    through subprocess.Popen-style argparse Namespaces. Build via
    `TabPFNFoldArgs.from_argparse(args)` at the entry point.

    Attributes
    ----------
    top_k : int
        Top-K HVG count used by both compute_top_k_features and the per-fold
        TabPFN feature selection. Default 2000 (canonical).
    feature_set : str
        Feature-set tag (canonical "A" = pseudobulk-only). Must match the tag
        used to produce the top-K JSON.
    seed : int
        RNG seed for KFold splits and TabPFN initializer.
    zscore : bool
        If True, per-feature z-score the TabPFN input fit on inner/outer-fold
        TRAIN ONLY (no leakage).
    ignore_pretraining_limits : bool
        Override TabPFN-2.6's 2000-feature safety check (only when explicitly
        testing >2000-feature behavior; distributional extrapolation risk).
    n_inner_folds : int
        Inner-OOF fold count for compute_oof's KFold (default 5).
    model_version : str
        TabPFN model version to construct ("V2_6" canonical, "V3" for the A/B).
        Default "V2_6" preserves the 2.6 baseline under tabpfn package v8.
    predict_val_without_target : bool
        Keep val subjects who have features but no target, and write a prediction for them with a
        NaN ``y_true``. Fitting still requires a target. Default False, which is every existing
        arm: the field exists because a cache built for a target that is undefined for part of the
        cohort otherwise carries no prediction for those subjects at all.
    """
    top_k: int = 2000
    feature_set: str = "A"
    seed: int = 42
    zscore: bool = False
    ignore_pretraining_limits: bool = False
    n_inner_folds: int = 5
    model_version: str = "V2_6"
    predict_val_without_target: bool = False
    predict_train_without_target: bool = False

    @classmethod
    def from_argparse(cls, args) -> "TabPFNFoldArgs":
        """Build from an argparse Namespace, picking up only the relevant fields."""
        return cls(
            top_k=int(getattr(args, "top_k", 2000)),
            feature_set=str(getattr(args, "feature_set", "A")),
            seed=int(getattr(args, "seed", 42)),
            zscore=bool(getattr(args, "zscore", False)),
            predict_val_without_target=bool(
                getattr(args, "predict_val_without_target", False)),
            predict_train_without_target=bool(
                getattr(args, "predict_train_without_target", False)),
            ignore_pretraining_limits=bool(
                getattr(args, "ignore_pretraining_limits", False)
            ),
            n_inner_folds=int(getattr(args, "n_inner_folds", 5)),
            model_version=str(getattr(args, "model_version", "V2_6")),
        )


# Default XGBoost hyper-params used by compute_top_k_features. Centralised so
# ablation studies can override via CLI without re-deriving the canonical
# baseline values from inline literals.
DEFAULT_XGB_N_ESTIMATORS = 200
DEFAULT_XGB_MAX_DEPTH = 6
DEFAULT_XGB_LEARNING_RATE = 0.1


def predict_with_sigma(
    reg: TabPFNRegressor, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (median, std) per row via a SINGLE TabPFN.predict() call.

    Uses ``output_type="full"`` with ``quantiles=[0.16, 0.84]`` to retrieve
    the median and both quantiles in one forward pass; std = (q84 - q16) / 2.

    Falls back to a two-call path only if the dict schema differs from the
    tabpfn 7.1.1 contract (mean/median/mode/quantiles/criterion/logits).
    """
    result = reg.predict(X, output_type="full", quantiles=[0.16, 0.84])
    if isinstance(result, dict) and "median" in result and "quantiles" in result:
        median = np.asarray(result["median"])
        q = result["quantiles"]  # list[np.ndarray], length 2 -> [q16, q84]
        lower = np.asarray(q[0])
        upper = np.asarray(q[1])
        sigma = np.clip((upper - lower) / 2.0, a_min=1e-3, a_max=None)
        return median, sigma

    logger.warning(
        "TabPFN predict(output_type='full') returned unexpected schema; "
        "falling back to two-call path."
    )
    median = np.asarray(reg.predict(X, output_type="median"))
    q_arr = reg.predict(X, output_type="quantiles", quantiles=[0.16, 0.84])
    lower = np.asarray(q_arr[0])
    upper = np.asarray(q_arr[1])
    sigma = np.clip((upper - lower) / 2.0, a_min=1e-3, a_max=None)
    return median, sigma


def build_regressor(
    device: str,
    seed: int,
    ignore_pretraining_limits: bool,
    model_version: str = "V2_6",
) -> TabPFNRegressor:
    """Construct a version-selectable TabPFNRegressor with the safety-override.

    ``model_version`` selects which TabPFN model the regressor loads, via
    ``TabPFNRegressor.create_default_for_version(ModelVersion[model_version],
    ...)``. This is REQUIRED under tabpfn package v8: a bare
    ``TabPFNRegressor()`` loads V3 by default, so the canonical 2.6 baseline
    MUST explicitly request ``"V2_6"`` (the default here). The A/B swaps only
    this argument (``"V2_6"`` vs ``"V3"``) under the single v8 package.

    The factory sets the version-specific defaults (``model_path``,
    ``n_estimators``, ``softmax_temperature``) and forwards the remaining kwargs
    (``device``, ``random_state``, ``ignore_pretraining_limits``) to the
    constructor as overrides. ``random_state`` is pinned to ``seed`` (the
    seed-42 behavior, fixed for BOTH arms) rather than v3's constructor default
    of 0.

    ``ignore_pretraining_limits=True`` is a DELIBERATE override of TabPFN's
    2000-feature safety check, needed for our 2000-4000 feature regime. Use ONLY
    when deliberately testing >2000-feature behavior. Accepts the
    distributional-extrapolation risk; TabPFN's prior was trained on ≤2000
    features. Default MUST be False everywhere upstream.
    """
    return TabPFNRegressor.create_default_for_version(
        ModelVersion[model_version],
        device=device,
        random_state=seed,
        ignore_pretraining_limits=ignore_pretraining_limits,
    )


def build_xgb_regressor(
    *,
    n_estimators: int = DEFAULT_XGB_N_ESTIMATORS,
    max_depth: int = DEFAULT_XGB_MAX_DEPTH,
    learning_rate: float = DEFAULT_XGB_LEARNING_RATE,
    n_jobs: int = -1,
    seed: int = 42,
) -> "xgb.XGBRegressor":
    """Construct the XGBoost regressor used by compute_top_k_features.

    Hyperparameters mirror the canonical paper baseline; pass overrides via
    CLI flags (compute_top_k_features.py --xgb-n-estimators / --xgb-max-depth /
    --xgb-learning-rate).

    ``xgboost`` is imported lazily so the TabPFN construction path
    (``build_regressor``) stays importable in environments that install only
    the TabPFN stack (e.g. the v3-migration worktree venv).
    """
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=n_jobs,
        tree_method="hist",
        random_state=seed,
    )


def filter_usable_subjects(
    fold_subject_ids: list[str],
    features: dict,
    targets: dict,
    *,
    require_target: bool = True,
) -> tuple[list[str], int, int]:
    """Drop subjects missing features, and by default subjects missing targets.

    TRAINABLE AND PREDICTABLE ARE NOT THE SAME ROLE, which is what ``require_target`` separates.
    Fitting on a subject needs their target; PREDICTING for a subject needs only their features. A
    target that is undefined for part of the cohort therefore bars those subjects from the fit and
    not from the prediction, and collapsing the two silently shrinks a cache to the subjects whose
    outcome happens to exist.

    The concrete case: the cognitive RATE is undefined for the 48 donors with fewer than three
    dated visits, so a rate base built with ``require_target=True`` on every role carries no
    prediction for them at all, and a consumer then has to invent one.

    ``require_target`` DEFAULTS TO TRUE, so every existing caller keeps exactly the behaviour it
    has: this argument was added for one new caller and changes nothing for the rest.

    Returns
    -------
    kept_ids : list[str]
        Subjects with feature vectors, and with targets when ``require_target``, preserving the
        input order.
    dropped_no_feat : int
    dropped_no_tgt : int
        How many were dropped for a missing target. Zero by construction when
        ``require_target=False``, since none is dropped for that reason.
    """
    if require_target:
        kept = [s for s in fold_subject_ids if s in features and s in targets]
    else:
        kept = [s for s in fold_subject_ids if s in features]
    dropped_no_feat = sum(1 for s in fold_subject_ids if s not in features)
    dropped_no_tgt = (
        sum(1 for s in fold_subject_ids if s in features and s not in targets)
        if require_target else 0
    )
    return kept, dropped_no_feat, dropped_no_tgt


def top_k_filename(
    top_k_dir: Path, top_k: int, fold_idx: int, feature_set: str
) -> Path:
    """Return the per-fold top-K JSON filename, branching on feature set.

    The ``A`` default keeps the original ``top_{k}_features_fold{f}.json``
    layout for backwards compatibility; non-A sets append ``_<feature_set>``.
    """
    if feature_set == "A":
        return top_k_dir / f"top_{top_k}_features_fold{fold_idx}.json"
    return top_k_dir / f"top_{top_k}_features_fold{fold_idx}_{feature_set}.json"


def outer_output_filename(
    output_dir: Path, fold_idx: int, feature_set: str
) -> Path:
    """Return the per-fold outer-prediction NPZ filename, by feature set."""
    if feature_set == "A":
        return output_dir / f"tabpfn_outer_fold{fold_idx}.npz"
    return output_dir / f"tabpfn_outer_fold{fold_idx}_{feature_set}.npz"


def resolve_tabpfn_cache_dir(default: str | None = None) -> str:
    """Return ``$TABPFN_MODEL_CACHE_DIR`` or apply ``default`` (with a warn).

    If ``default`` is None and the env var is unset, raises EnvironmentError
    with an actionable message. Avoids silently falling back to a host-
    specific path that won't exist on other machines.
    """
    cur = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if cur:
        return cur
    if default is not None:
        logger.warning(
            "TABPFN_MODEL_CACHE_DIR unset; falling back to host-specific "
            "default %r. Set TABPFN_MODEL_CACHE_DIR explicitly to silence "
            "this warning.", default,
        )
        os.environ["TABPFN_MODEL_CACHE_DIR"] = default
        return default
    raise EnvironmentError(
        "TABPFN_MODEL_CACHE_DIR is not set and no default was provided. "
        "Export TABPFN_MODEL_CACHE_DIR to a directory holding the TabPFN "
        "model weights before running this script."
    )
