"""BASE in-context efficacy-transport driver (Analysis 2, Phase 2; PRIMARY arm).

Transports the ROSMAP-trained snRNA->cognition signal to the independent SEA-AD
cohort WITHOUT any SEA-AD refit: for each of the 5 ROSMAP CV folds, TabPFN V2_6
fits on that fold's ROSMAP training subjects (context) on the fold's top-2000
feature-set-"A" columns, then predicts the SEA-AD query donors; the 5 fold
predictions are ensemble-averaged per donor. This mirrors
``scripts/resdec_mhe/tabpfn/compute_outer.py:process_outer_fold`` with the query
swapped from ROSMAP-val to SEA-AD.

Scored-donor estimand (NOT a simplification). The query is restricted to SEA-AD
donors that have BOTH a pseudobulk row AND a FINITE transported outcome. A
zero-shot transport can only be SCORED on donors with an observed label;
predicting unlabeled donors adds nothing to the rank-forward metrics and risks
NaN propagation. The scored-donor count is logged (expected DFC 77 / MTG 81 /
MEC 78 for ``harmonized_composite``).

Brackets (base arm only): ``raw`` (structural + distributional transfer, the
assay-scale offset left in place) and ``light`` (per-cohort z-score with SEPARATE
scalers, isolating structural transfer). Each bracket writes a separate output
tree. Per-fold NPZs use the ``compute_outer`` schema so Phase 4's ResDec module
can consume them directly as the SEA-AD base cache.

BUILD-ONLY: the TabPFN fits are the heavy step and are guarded by
``if __name__ == "__main__"``; the core (``transport_region``) is unit-testable
with a monkeypatched regressor factory + ``predict_with_sigma`` (no GPU).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.resdec_mhe.tabpfn._helpers import (
    build_regressor,
    filter_usable_subjects,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k
from src.analysis.replication.base_transport import (
    flatten_to_feature_set_A,
    select_top_k,
    transport_one_fold,
)
from src.analysis.replication.seaad_model_inputs import (
    align_outcome,
    load_seaad_pseudobulk_matrix,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.feature_loaders import load_flat_features, load_targets
from src.data.splits import load_splits

logger = logging.getLogger("run_base_transport")

# run_base_transport.py lives at scripts/resdec_mhe/resilience_ops/; parents[3] is
# the repo root (mirrors the anchoring in run_seaad_replication.py:49).
_REPO_ROOT = Path(__file__).resolve().parents[3]

_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"

DEFAULT_CONFIG = _REPO_ROOT / "configs" / "cohorts" / "seaad.yaml"
DEFAULT_SPLITS = _REPO_ROOT / "outputs" / "splits.json"
DEFAULT_ROSMAP_PRECOMPUTED = _REPO_ROOT / "data" / "precomputed"
DEFAULT_ROSMAP_METADATA = _REPO_ROOT / "data" / "metadata_ROSMAP" / "metadata.csv"
DEFAULT_TOP_K_DIR = _REPO_ROOT / "data" / "canonical"
DEFAULT_OUT_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "efficacy_transport" / "base"
)
DEFAULT_BRACKETS = ["raw", "light"]


def _resolve_seaad_pseudobulk_paths(
    config_path: str | Path, region: str, root: Path | None = None
) -> tuple[Path, Path]:
    """Resolve the region's pseudobulk dir + gene-names npy from the cohort config.

    Mirrors ``SeaadCohort.from_config`` path resolution
    (``src/data/cohorts/seaad.py``): ``paths.pseudobulk_root`` is relative to the
    repo root, the region's per-donor ``.pt`` directory is
    ``<pseudobulk_root>/<region>``, and ``paths.gene_names_npy`` is relative to
    ``pseudobulk_root`` (the gene panel is shared across regions).
    """
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = _REPO_ROOT if root is None else Path(root)
    paths = cfg["paths"]
    pseudobulk_root = root / paths["pseudobulk_root"]
    pseudobulk_dir = pseudobulk_root / region
    gene_names_npy = pseudobulk_root / paths["gene_names_npy"]
    return pseudobulk_dir, gene_names_npy


def build_seaad_query(
    config_path: str | Path,
    region: str,
    outcome: str,
    root: Path | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Assemble the SEA-AD query = (flat features, donor ids, scored outcome).

    Loads every donor with a pseudobulk ``.pt`` in the region, verifies them on
    the 4785 checkpoint panel (Phase-1 loader build-gate), aligns the transported
    ``outcome`` via the ``SeaadCohort`` adapter, and keeps ONLY donors with a
    finite outcome (the scored estimand; see the module docstring). Returns the
    flattened feature-set-"A" query matrix for the scored donors, their ids, and
    the aligned outcome.

    Raises
    ------
    FileNotFoundError
        If the region pseudobulk directory holds no ``.pt`` files.
    ValueError
        If NO donor has a finite outcome (nothing to score).
    """
    cohort = SeaadCohort.from_config(config_path, region=region)
    pseudobulk_dir, gene_names_npy = _resolve_seaad_pseudobulk_paths(
        config_path, region, root=root
    )
    donor_ids = sorted(p.stem for p in Path(pseudobulk_dir).glob("*.pt"))
    if not donor_ids:
        raise FileNotFoundError(f"no per-donor .pt files in {pseudobulk_dir}")

    array, donor_ids, _cell_types, _genes = load_seaad_pseudobulk_matrix(
        pseudobulk_dir, gene_names_npy, donor_ids
    )
    y_all = align_outcome(cohort, outcome, donor_ids)
    finite = np.isfinite(y_all)
    n_scored = int(finite.sum())
    logger.info(
        "SEA-AD %s query: %d/%d donors carry a finite %s outcome (scored set)",
        region, n_scored, len(donor_ids), outcome,
    )
    if n_scored == 0:
        raise ValueError(
            f"no SEA-AD donor in {region} has a finite {outcome!r} outcome; "
            "nothing to score"
        )

    query_donor_ids = [d for d, keep in zip(donor_ids, finite) if keep]
    query_flat = flatten_to_feature_set_A(array[finite])
    y_true = y_all[finite]
    return query_flat, query_donor_ids, y_true


def _write_fold_npz(
    path: Path,
    donor_ids: list[str],
    y_true: np.ndarray,
    pred: np.ndarray,
    sigma: np.ndarray,
    train_n: int,
) -> None:
    """Write one fold's transport in the ``compute_outer`` npz schema.

    Keyed by SEA-AD donor id (``val_subject_ids``) so the ResDec module (Phase 4)
    consumes it as the SEA-AD base cache exactly as it does the ROSMAP outer npz.
    """
    np.savez(
        path,
        val_subject_ids=np.array(donor_ids, dtype=object),
        y_true=np.asarray(y_true, dtype=np.float32),
        y_tabpfn=np.asarray(pred, dtype=np.float32),
        sigma_tabpfn=np.asarray(sigma, dtype=np.float32),
        train_n=int(train_n),
    )


def transport_region(
    *,
    splits: dict,
    rosmap_precomputed_dir: Path,
    rosmap_metadata_csv: Path,
    top_k_dir: Path,
    top_k: int,
    query_flat: np.ndarray,
    query_donor_ids: list[str],
    y_true: np.ndarray,
    brackets: list[str],
    out_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    target_col: str = "cogn_global",
    feature_set: str = _FEATURE_SET,
    regressor_factory=None,
    negative_control: bool = False,
) -> dict:
    """Run the 5-fold base transport for a region over the requested brackets.

    Per fold ``f``: read ``splits["folds"][f]["train"]`` (ROSMAP context ids),
    load their flat features + ``cogn_global`` targets, drop context ids missing
    either (``filter_usable_subjects``), and select the fold's top-2000 columns on
    BOTH the context and the fixed SEA-AD query. This ROSMAP ``.pt`` load + stack +
    top-k select is bracket-INDEPENDENT, so it runs ONCE per fold and is cached;
    each bracket then only re-runs ``transport_one_fold`` (standardize + fit +
    predict) on the cached arrays. The 5 fold predictions are averaged per donor
    for the ensemble.

    Ensemble sigma pooled rule: ``sqrt(mean(sigma_f^2) + var(pred_f))`` per donor,
    the mean within-fold predictive variance PLUS the between-fold prediction
    variance, so ensemble disagreement is not dropped. This pooled sigma lives
    only in ``ensemble.npz`` (reporting); the per-fold ``sigma_tabpfn`` that Phase
    4's ResDec module consumes is unchanged.

    ``regressor_factory`` resolves to the module-level ``build_regressor`` when
    None; it is looked up at call time so tests can monkeypatch it (with a
    monkeypatched ``base_transport.predict_with_sigma``) to avoid a real TabPFN /
    GPU. Writes per-fold + ensemble NPZs under ``out_dir/<bracket>/`` and returns
    a per-bracket summary dict.

    ``negative_control`` (design v3 section 5.3; BASE ARM ONLY) shuffles each fold's
    ROSMAP context labels ``y_ctx`` with a FIXED seed BEFORE the TabPFN fit, breaking
    the expression -> cognition map. A pipeline that is not leaking must then read
    ~0 on SEA-AD, confirming pipeline sanity. When True the output tree is nested
    under ``out_dir/negative_control/<bracket>/`` so the control never overwrites the
    real transport, and the real (``negative_control=False``) path is byte-unchanged.
    A deep negative control is out of scope: the frozen encoder never saw SEA-AD (so
    it cannot leak SEA-AD labels) and a shuffled-cognition deep control would need a
    GPU retrain (a different model).
    """
    factory = build_regressor if regressor_factory is None else regressor_factory
    n_folds = len(splits["folds"])
    n_query = len(query_donor_ids)
    if negative_control:
        out_dir = Path(out_dir) / "negative_control"

    # Bracket-independent per-fold prep (ROSMAP .pt load + stack + top-k select),
    # cached once so the raw and light brackets do not each redo it.
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    for fold_idx in range(n_folds):
        train_ids_raw = splits["folds"][fold_idx]["train"]
        features = load_flat_features(rosmap_precomputed_dir, train_ids_raw)
        targets = load_targets(
            rosmap_metadata_csv, train_ids_raw, target_col=target_col
        )
        kept_ids, dropped_no_feat, dropped_no_tgt = filter_usable_subjects(
            train_ids_raw, features, targets
        )
        logger.info(
            "fold %d: context usable=%d/%d (dropped no_features=%d, no_target=%d)",
            fold_idx, len(kept_ids), len(train_ids_raw),
            dropped_no_feat, dropped_no_tgt,
        )
        X_ctx_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
        y_ctx = np.array([targets[s] for s in kept_ids], dtype=np.float32)
        if negative_control:
            # Shuffle the context labels (fixed seed) so the fitted map is broken;
            # the transported prediction must then be ~0 on SEA-AD. Same seed each
            # fold: in the real 5-fold run the fold train sets differ, so the
            # realized permutation still varies per fold.
            y_ctx = np.random.default_rng(seed).permutation(y_ctx)

        top_k_path = top_k_filename(Path(top_k_dir), top_k, fold_idx, feature_set)
        indices = load_validated_top_k(top_k_path, X_ctx_full.shape[1], feature_set)
        X_ctx_topk = select_top_k(X_ctx_full, indices)
        X_query_topk = select_top_k(query_flat, indices)
        fold_cache.append((X_ctx_topk, y_ctx, X_query_topk, len(kept_ids)))

    summary: dict[str, dict] = {}
    for bracket in brackets:
        bracket_dir = Path(out_dir) / bracket
        bracket_dir.mkdir(parents=True, exist_ok=True)

        fold_preds = np.empty((n_folds, n_query), dtype=np.float64)
        fold_sigmas = np.empty((n_folds, n_query), dtype=np.float64)
        fold_train_n: list[int] = []

        for fold_idx, (X_ctx_topk, y_ctx, X_query_topk, train_n) in enumerate(
            fold_cache
        ):
            pred, sigma = transport_one_fold(
                X_ctx_topk, y_ctx, X_query_topk,
                seed=seed, bracket=bracket, device=device,
                regressor_factory=factory,
            )
            fold_preds[fold_idx] = pred
            fold_sigmas[fold_idx] = sigma
            fold_train_n.append(train_n)

            _write_fold_npz(
                bracket_dir / f"tabpfn_outer_fold{fold_idx}.npz",
                query_donor_ids, y_true, pred, sigma, train_n,
            )

        ens_pred = fold_preds.mean(axis=0)
        # Honest pooled uncertainty: mean within-fold predictive variance PLUS the
        # between-fold prediction variance (ensemble disagreement not dropped).
        ens_sigma = np.sqrt((fold_sigmas ** 2).mean(axis=0) + fold_preds.var(axis=0))
        np.savez(
            bracket_dir / "ensemble.npz",
            val_subject_ids=np.array(query_donor_ids, dtype=object),
            y_true=np.asarray(y_true, dtype=np.float32),
            y_tabpfn=ens_pred.astype(np.float32),
            sigma_tabpfn=ens_sigma.astype(np.float32),
            fold_preds=fold_preds.astype(np.float32),
            fold_sigmas=fold_sigmas.astype(np.float32),
            fold_train_n=np.array(fold_train_n, dtype=np.int64),
        )
        logger.info(
            "[%s] wrote %d per-fold NPZs + ensemble.npz (%d scored donors) -> %s",
            bracket, n_folds, n_query, bracket_dir,
        )
        summary[bracket] = {
            "n_query": n_query,
            "n_folds": n_folds,
            "fold_train_n": fold_train_n,
            "out_dir": str(bracket_dir),
        }

    return summary


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=["DFC", "MTG", "MEC"], default="DFC")
    parser.add_argument("--outcome", default="harmonized_composite")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--precomputed-dir", type=Path, default=DEFAULT_ROSMAP_PRECOMPUTED
    )
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_ROSMAP_METADATA)
    parser.add_argument("--top-k-dir", type=Path, default=DEFAULT_TOP_K_DIR)
    parser.add_argument("--top-k", type=int, default=2000)
    parser.add_argument(
        "--brackets", nargs="+", choices=["raw", "light"], default=DEFAULT_BRACKETS
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--negative-control",
        action="store_true",
        default=False,
        help=(
            "Pipeline-sanity control (design v3 section 5.3, BASE ARM ONLY): shuffle "
            "the ROSMAP context labels before the TabPFN fit; the transport must read "
            "~0 on SEA-AD. Writes under out-dir/negative_control/<bracket>/."
        ),
    )
    args = parser.parse_args(argv)

    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s (TabPFN model_version=V2_6)", device)

    query_flat, query_donor_ids, y_true = build_seaad_query(
        args.config, args.region, args.outcome
    )
    splits = load_splits(args.splits_path)

    summary = transport_region(
        splits=splits,
        rosmap_precomputed_dir=args.precomputed_dir,
        rosmap_metadata_csv=args.metadata_csv,
        top_k_dir=args.top_k_dir,
        top_k=args.top_k,
        query_flat=query_flat,
        query_donor_ids=query_donor_ids,
        y_true=y_true,
        brackets=args.brackets,
        out_dir=args.out_dir,
        seed=args.seed,
        device=device,
        negative_control=args.negative_control,
    )
    logger.info(
        "Base transport done (region=%s, negative_control=%s): %s",
        args.region, args.negative_control, summary,
    )
    return summary


if __name__ == "__main__":
    main()
