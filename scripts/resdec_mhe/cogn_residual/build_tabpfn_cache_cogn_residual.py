"""Build TabPFN OOF + outer caches on a per-fold residualized target.

Wraps the canonical TabPFN per-fold callables (process_oof_fold + process_outer_fold)
exposed by Task 5's refactor of compute_oof.py / compute_outer.py. For each fold,
loads the residualized target NPZ produced by compute_residual_target.py and injects
it as the targets dict, so TabPFN trains on the residualized target rather than raw
cogn_global.

USAGE
-----
uv run python scripts/resdec_mhe/cogn_residual/build_tabpfn_cache_cogn_residual.py \\
    --variant-name gpath_only \\
    --residual-cache-dir outputs/canonical/cogn_residual/gpath_only/cache \\
    --out-dir outputs/canonical/cogn_residual/gpath_only/tabpfn_cache \\
    --folds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Allow `uv run python scripts/...` invocation by ensuring repo root is on
# sys.path before importing src.* (mirrors sibling scripts/resdec_mhe/).
_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

# Only the parser's own dependency stays at module level. FEATURE_SETS is needed to build
# `--feature-set`'s choices, and since src.data.enriched_features stopped importing torch and
# pandas it costs +111 modules rather than +1339.
#
# EVERYTHING ELSE IS IMPORTED INSIDE THE FUNCTION THAT USES IT, so `--help` does not pay for a
# run it is not going to do. MEASURED with fresh-subprocess module counts, which unlike wall
# clock do not move with this shared box's load:
#
#     module-level cost of this script:  7693  ->  2901 (after enriched_features)  ->  see the
#     import-light guard for the current figure
#
# This matters beyond tidiness: `test_build_tabpfn_cache_cogn_residual_help_works` runs this
# script's `--help` in a subprocess with a timeout, and it has been failing intermittently since
# at least 2026-08-05 because printing a help string was importing torch, pandas and sklearn. A
# `--help` that costs 744 s is a broken CLI, not a slow box.
#
# Relocating an import is INERT: it changes WHEN the module is executed, never what any function
# computes.
from src.data.enriched_features import (  # noqa: E402
    FEATURE_SETS,
    FEATURE_SET_SIZES,
)

logger = logging.getLogger(__name__)


def _load_full_fold_targets(
    cache_dir: Path, fold_idx: int,
) -> dict[str, float]:
    """Load all per-subject residualized targets for a fold (NaN-skipped).

    Thin wrapper around load_residualized_targets that requests every subject
    in the NPZ. The variant builder needs the full cohort map because
    filter_usable_subjects (called inside process_*_fold) trims to fold splits.

    Residualization note (variant gpath_only / multi_axis only, NOT canonical
    raw-cogn): the loaded target was produced by compute_residual_target.py with
    a single OLS fit (cogn ~ pathology) on the OUTER-train subjects, then applied
    to the whole cohort. When process_oof_fold splits the outer-train rows into
    inner folds, every inner-validation subject was therefore in the OLS fit that
    defined its own residual, so the inner-OOF residual is NOT strictly nested
    residualization (each inner-val subject carries ~1/n_outer_train self-leverage
    in the regression that residualized it). This self-leverage is accepted: it
    enters the stage-1 TRAINING residual, not a reported validation metric, and
    the canonical raw-cogn pipeline does not residualize and is unaffected.
    """
    from src.data.feature_loaders import load_residualized_targets
    npz = np.load(
        cache_dir / f"residual_target_fold{fold_idx}.npz", allow_pickle=True,
    )
    all_sids = npz["subject_ids"].tolist()
    return load_residualized_targets(
        subject_ids=all_sids, cache_dir=cache_dir, fold_idx=fold_idx,
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description="Build variant TabPFN OOF + outer caches on residualized target."
    )
    p.add_argument("--variant-name", required=True)
    p.add_argument("--residual-cache-dir", type=Path, required=True,
                   help="Output of compute_residual_target.py "
                        "(per-fold residual_target_fold{F}.npz files).")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Where to write variant tabpfn_oof_fold{F}.npz + "
                        "tabpfn_outer_fold{F}.npz files.")
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--predict-train-without-target", action="store_true",
        help=(
            "Also write a base prediction for TRAIN subjects whose target is undefined, from the "
            "inner-fold model they are assigned to. Fitting still uses only the subjects who have "
            "a target."
        ),
    )
    p.add_argument(
        "--predict-val-without-target", action="store_true",
        help=(
            "Write a prediction for every val subject that has features, including those whose "
            "target is undefined. Fitting still needs a target. Use for a target defined on part "
            "of the cohort, such as the cognitive rate, where a base missing those subjects would "
            "force the consumer to invent one."
        ),
    )

    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--precomputed-dir", type=Path,
                   default=_ROOT / "data/precomputed")
    p.add_argument("--metadata-csv", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--top-k-dir", type=Path,
                   default=_ROOT / "data/canonical")

    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-inner-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--feature-set", default="A", choices=list(FEATURE_SETS))
    p.add_argument(
        "--model-version",
        default="V2_6",
        choices=["V2_6", "V3"],
        help=(
            "TabPFN model version forwarded to process_*_fold via "
            "TabPFNFoldArgs.model_version. V2_6 (default) is the canonical "
            "paper baseline; V3 is the migration A/B arm. Under tabpfn package "
            "v8 a bare TabPFNRegressor() loads V3, so V2_6 is selected "
            "explicitly."
        ),
    )
    p.add_argument("--ignore-pretraining-limits",
                   action="store_true", default=False)
    p.add_argument("--zscore", action="store_true", default=False)
    p.add_argument(
        "--device", default=None,
        help=("Device override for TabPFN. Default: 'cuda' if available else "
              "'cpu'. Use e.g. 'cuda:1' for explicit second-GPU pinning."),
    )

    args = p.parse_args()

    # Heavy imports deferred to here: --help and argument errors exit above without paying
    # for torch, sklearn and the feature loaders. See the module docstring for the numbers.
    import torch
    from src.data.feature_loaders import load_features_by_set
    from src.data.splits import all_subject_ids, load_splits
    from scripts.resdec_mhe.tabpfn._helpers import (
        TabPFNFoldArgs,
        resolve_tabpfn_cache_dir,
    )
    from scripts.resdec_mhe.tabpfn.compute_oof import process_oof_fold
    from scripts.resdec_mhe.tabpfn.compute_outer import process_outer_fold

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    resolve_tabpfn_cache_dir(
        default="/host/milan/tank/Joon/__external_programs/tabpfn",
    )

    splits = load_splits(str(args.splits_path))
    all_ids = all_subject_ids(splits)
    logger.info(
        "variant=%s: loading features for %d subjects (feature_set=%s, dim=%d)",
        args.variant_name, len(all_ids),
        args.feature_set, FEATURE_SET_SIZES[args.feature_set],
    )

    features = load_features_by_set(
        args.precomputed_dir, args.metadata_csv, all_ids, args.feature_set,
    )
    logger.info(
        "variant=%s: features ready: %d subjects",
        args.variant_name, len(features),
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("variant=%s: device=%s", args.variant_name, device)

    # Wrap argparse args in TabPFNFoldArgs for explicit-contract documentation
    # of the fields the per-fold callables read (top_k, feature_set, seed,
    # zscore, ignore_pretraining_limits, n_inner_folds).
    fold_args = TabPFNFoldArgs.from_argparse(args)
    for fold_idx in args.folds:
        targets = _load_full_fold_targets(args.residual_cache_dir, fold_idx)
        logger.info(
            "variant=%s fold=%d: loaded %d residualized targets",
            args.variant_name, fold_idx, len(targets),
        )
        fold_split = splits["folds"][fold_idx]

        # targets here are residualized with an outer-train OLS fit (see
        # _load_full_fold_targets); process_oof_fold's inner-CV therefore does
        # NOT re-residualize per inner fold (small accepted self-leverage,
        # variant-only, training residual not a val metric).
        process_oof_fold(
            fold_idx=fold_idx, fold_split=fold_split,
            features=features, targets=targets,
            args=fold_args, device=device,
            output_dir=args.out_dir, top_k_dir=args.top_k_dir,
        )
        process_outer_fold(
            fold_idx=fold_idx, fold_split=fold_split,
            features=features, targets=targets,
            args=fold_args, device=device,
            output_dir=args.out_dir, top_k_dir=args.top_k_dir,
        )
        logger.info(
            "variant=%s fold=%d: oof + outer caches written",
            args.variant_name, fold_idx,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
