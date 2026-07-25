"""Base-SAE driver: a sparse autoencoder over the TabPFN base's query embedding (B2).

Opens the frozen in-context base of the deployed composite ``y_hat = y_base + f_hat_1``
from a second direction. Task B1 asked which ROSMAP context donors a query attends to;
this asks whether the 192-dim vector the base reads its prediction out of decomposes
into sparse, re-findable, causally load-bearing features. The encoder-SAE dissolved
under these criteria in v8, so a base-SAE that also dissolves is a characterized result
and is reported as one, neither talked up nor talked down.

The maths and the aggregation live in ``src/analysis/whole_model/base_sae.py``; the SAE
itself is the deployed ``src/analysis/sparse_autoencoder.py`` implementation, reused
rather than re-derived. The context assembly mirrors the base arm's
(``run_base_transport`` / ``run_donor_attention``) and is built from the same shared
primitives, so the two base-internal drivers stay independent of each other.

FOUR STAGES, each its own subcommand so the two GPU stages can be serialized against
other heavy jobs and the CPU stages can run beside them:

``extract``  (GPU) Fit the fold-train ROSMAP context ONCE per fold, take the fold's
             out-of-fold query embeddings through ``get_embeddings``, and write the
             pooled ``(n_estimators, n_queries, 192)`` tensor with per-query subject
             ids, folds and outcome. ``--negative-control`` permutes the fold's CONTEXT
             OUTCOME LABELS before the fit (``np.random.default_rng(seed + fold)``, the
             EXP-074 shuffled-context base and the rule Task B1-NC uses) and writes to
             its own root, giving the random-null arm its activations.
``sweep``    (GPU) The 30-cell grid, 2 architectures x 3 expansions x 5 K values
             (D30/D-open-2). Each cell trains on the TRAIN queries only, so its FVE is
             reported on held-out rows as well as in-sample. Cells whose
             ``reconstruction_metrics.json`` exists are skipped, and ``--n-shards`` /
             ``--shard-index`` split the grid round-robin across the two cards exactly
             as ``run_sae_sweep.sh`` shards the encoder sweep.
``patch``    (GPU) The causal-patch criterion. The SAE round trip is applied to the
             embedding INSIDE the live forward, via a pre-hook on the architecture's
             ``output_projection`` (``tabpfn_v2_6.py:726``), so the package's own decode
             path from logits to prediction runs untouched.
``dissolve`` (CPU) Aggregates the sweep, computes cross-seed stability, and contrasts
             the trained SAE against the shape-matched random-null.

Usage (the controller runs the GPU stages in tmux, one heavy job per card):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_base_sae.py extract \\
        --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.replication.base_transport import select_top_k, standardize_bracket
from src.analysis.sae_io import save_sae_model
from src.analysis.sparse_autoencoder import (
    SAEConfig,
    SAEModel,
    _encode_numpy,
    cross_seed_stability,
    evaluate_reconstruction_with_cached_codes,
    reconstruction_metrics_from_slice,
    train_sae_batch_topk,
    train_sae_topk,
)
from src.analysis.whole_model.base_sae import (
    BASE_SAE_ARCHITECTURES,
    BASE_SAE_EXPANSIONS,
    BASE_SAE_K_VALUES,
    DEFAULT_EVAL_FOLD,
    DEFAULT_N_PATCH_FEATURES,
    DEFAULT_SAE_SEED,
    DISSOLUTION_CRITERIA,
    QUERY_EMBEDDING_DIM,
    BaseSAEArchitecture,
    assert_null_matches_trained,
    extract_query_embeddings,
    grid_provenance,
    held_out_fold_split,
    held_out_reconstruction,
    patch_embedding_tensor,
    per_query_feature_mean,
    pool_estimator_embeddings,
    sweep_grid,
    top_features_by_held_out_activation,
)
from src.data.feature_loaders import load_flat_features, load_targets
from src.data.splits import load_splits
from src.utils.provenance import git_sha

from scripts.resdec_mhe.interpretability.aggregate_sae_sweep import (
    select_best_per_arch_layer,
)
from scripts.resdec_mhe.interpretability.compare_trained_vs_random_sae import (
    _top10_decoder_cos_sim,
)
from scripts.resdec_mhe.interpretability.run_cross_seed_stability import (
    _off_diagonal_summary,
)
from scripts.resdec_mhe.interpretability.run_sae_causal_patching import load_sae_from_dir
from scripts.resdec_mhe.tabpfn._helpers import (
    build_regressor,
    filter_usable_subjects,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k

logger = logging.getLogger("run_base_sae")

_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"
_TARGET_COLUMN = "cogn_global"

# BASE-arm brackets (``standardize_bracket``), NOT the P13 encoder brackets. ``raw`` is
# PRIMARY; the bracket is a PATH component so the two arms cannot overwrite each other.
_BASE_BRACKETS = ("raw", "light")

_OUT_ROOT = _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/base_sae"

# The control writes to a sibling root, never an extra column inside an observed run, so
# a control number can never be read as an observed one.
_NEGATIVE_CONTROL_DIR = "negative_control"

_EMBEDDINGS_FILE = "base_query_embeddings.npz"
_METRICS_FILE = "reconstruction_metrics.json"
_MODEL_FILE = "sae_model.npz"
_PATCH_REPORT_FILE = "base_sae_causal_patching.json"
_PATCH_FOLD_DIR = "_patch_folds"
_PER_QUERY_CODES_FILE = "base_sae_per_query_codes.npz"

# Paulo & Belrose 2025 / Orlov section 8.4, the threshold cross_seed_stability
# itself defaults to. Bound once so the value used and the value reported cannot
# drift apart.
CROSS_SEED_COSINE_THRESHOLD = 0.7

# The base-SAE cell layout carries no ``layer`` segment: see
# ``base_sae.grid_provenance()["layer_axis"]``.
_CELL_TEMPLATE = "{architecture}/exp{expansion}_k{k}_seed{seed}"

# ``select_best_per_arch_layer`` groups by (architecture, layer). The base sweep has one
# layer by construction, so a constant keeps the inherited selection rule usable
# verbatim and reduces it to best-per-architecture.
_SINGLE_LAYER = "base_query"

_SCORING = (
    "Sparse autoencoder over the frozen TabPFN V2_6 base's per-query embedding "
    "(get_embeddings, the last feature-group column of the final block's test rows, "
    "tabpfn_v2_6.py:724). Ensemble aggregation is POOLED-SAMPLES: one 192-dim SAE over "
    "the n_estimators x n_queries pooled embeddings with (query, estimator) provenance "
    "tracked, and the per-query readout is the mean of that query's estimator "
    "activations. Dissolution is judged on held-out FVE, cross-seed feature stability, "
    "a shape-matched random-null, and a causal patch at the embedding bottleneck."
)

_G1_EXEMPTION = (
    "G1-EXEMPT: the base-SAE is a NEW method with no cached reference output, so there "
    "is no >=0.99 reproduction anchor to meet and none should be manufactured. "
    "Validation is the unit-tested pooling/provenance/readout invariants, the held-out "
    "split, and the random-null."
)

# Emitted on every branch of the random-null criterion; the single home for what the
# base cannot inherit from the encoder comparison and what is deferred instead.
_RANDOM_NULL_SCOPE = (
    "The encoder comparison's interpretable_candidate_fraction criterion and its 1.5x "
    "rule are encoder-COUPLED and are NOT computed for the base: interpret_features "
    "re-encodes raw activations internally, so it cannot consume the pinned per-query "
    "mean-of-estimators codes, and its cell-type decomposition has no base analog. No "
    "replacement statistic was invented. Base-native per-feature interpretability is "
    "DEFERRED, not dropped: the dissolution criteria are the admission gate, so "
    "interpretability is built after the gate and informed by whatever survives it. "
    "Reported here: held-out FVE trained vs null, and the Hungarian-aligned "
    "top-feature decoder cosine."
)


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _resolve(path: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else _WORKTREE_ROOT / path


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via ``<path>.tmp`` + ``os.replace`` so no reader sees a partial file.

    ``os.replace`` rather than ``Path.replace`` deliberately, against the project's
    pathlib preference: it is the canonical atomic-rename idiom and the guarantee, not
    the path handling, is the point here.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_savez(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".npz.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def resolve_root(args: argparse.Namespace) -> Path:
    """The bracket (and, for the control arm, control) scoped output root."""
    root = Path(args.out_dir) if args.out_dir is not None else _OUT_ROOT / args.base_bracket
    if args.negative_control:
        if root.name == _NEGATIVE_CONTROL_DIR:
            raise ValueError(
                f"--out-dir {root} already ends in {_NEGATIVE_CONTROL_DIR!r} and "
                "--negative-control would append a second segment. Pass the parent."
            )
        root = root / _NEGATIVE_CONTROL_DIR
    return _resolve(root)


def cell_run_dir(root: Path, architecture: str, expansion: int, k: int, seed: int) -> Path:
    """One sweep cell's directory. Cell identity lives in the PATH, never a filename."""
    return root / _CELL_TEMPLATE.format(
        architecture=architecture, expansion=expansion, k=k, seed=seed
    )


def filter_cells(
    cells: list[tuple[BaseSAEArchitecture, int, int]],
    *,
    architectures: list[str] | None = None,
    expansions: list[int] | None = None,
    ks: list[int] | None = None,
) -> list[tuple[BaseSAEArchitecture, int, int]]:
    """The grid narrowed to the named axis values, order preserved.

    Exists so a single cell can be re-trained at another seed. Without it the
    cross-seed criterion, which needs one config at two or three seeds, would cost a
    full 30-cell sweep per extra seed, and the machinery this driver builds on already
    trains exactly one cell per invocation (``run_sae_train.py`` takes
    ``--architecture --expansion --k --seed``).

    An empty result RAISES rather than sweeping nothing: a mistyped axis value would
    otherwise complete instantly and report success.
    """
    selected = [
        cell for cell in cells
        if (architectures is None or cell[0] in architectures)
        and (expansions is None or cell[1] in expansions)
        and (ks is None or cell[2] in ks)
    ]
    if not selected:
        raise ValueError(
            f"the cell filter (architectures={architectures}, expansions={expansions}, "
            f"k={ks}) matches no cell of the {len(cells)}-cell grid"
        )
    return selected


def shard_cells(
    cells: list[tuple[BaseSAEArchitecture, int, int]],
    *,
    shard_index: int,
    n_shards: int,
) -> list[tuple[BaseSAEArchitecture, int, int]]:
    """Round-robin shard of the grid, matching ``run_sae_sweep.sh``'s index rule.

    Every cell lands in exactly one shard, so the union of all shards is the full grid
    and no cell is computed twice.
    """
    if n_shards < 1:
        raise ValueError(f"--n-shards must be >= 1; got {n_shards}")
    if not 0 <= shard_index < n_shards:
        raise ValueError(
            f"--shard-index must lie in [0, {n_shards}); got {shard_index}"
        )
    return [cell for i, cell in enumerate(cells) if i % n_shards == shard_index]


def _single_hook_target(reg):
    """The one architecture instance the hooked forward will actually execute.

    ``_PerDeviceModelCache.get`` returns the object in ``models_`` itself when a single
    device is configured; a second device triggers a deepcopy, and the hook would then
    be installed on a model that never runs.
    """
    if len(reg.devices_) != 1:
        raise ValueError(
            f"the base-SAE patch requires exactly ONE device so the hooked model is the "
            f"executed one; the regressor holds {reg.devices_}."
        )
    if len(reg.models_) != 1:
        raise ValueError(
            f"expected a single TabPFN architecture instance to hook; got "
            f"{len(reg.models_)}."
        )
    return reg.models_[0]


# --------------------------------------------------------------------------- #
# stage: extract
# --------------------------------------------------------------------------- #
def load_fold_context(args: argparse.Namespace, fold: int, splits: dict) -> dict:
    """The fold-train ROSMAP TabPFN context (P4), prepared as the base arm prepares it."""
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = _resolve(args.metadata_path) / "metadata.csv"
    features = load_flat_features(_resolve(args.precomputed_dir), train_ids)
    targets = load_targets(metadata_csv, train_ids, target_col=_TARGET_COLUMN)
    kept_ids, dropped_no_feat, dropped_no_tgt = filter_usable_subjects(
        train_ids, features, targets
    )
    logger.info(
        "fold %d: context usable=%d/%d (dropped no_features=%d, no_target=%d)",
        fold, len(kept_ids), len(train_ids), dropped_no_feat, dropped_no_tgt,
    )
    X_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
    indices = load_validated_top_k(
        top_k_filename(_resolve(args.top_k_dir), args.top_k, fold, _FEATURE_SET),
        X_full.shape[1],
        _FEATURE_SET,
    )
    return {
        "X_topk": select_top_k(X_full, indices),
        "y": np.array([targets[s] for s in kept_ids], dtype=np.float32),
        "ids": kept_ids,
        "top_k_indices": indices,
    }


def load_fold_query(args: argparse.Namespace, fold: int, splits: dict, indices) -> dict:
    """The fold's out-of-fold query donors, reduced to the fold's top-K columns."""
    val_ids = splits["folds"][int(fold)]["val"]
    metadata_csv = _resolve(args.metadata_path) / "metadata.csv"
    features = load_flat_features(_resolve(args.precomputed_dir), val_ids)
    kept_ids = [s for s in val_ids if s in features]
    if len(kept_ids) < len(val_ids):
        logger.warning(
            "fold %d: %d/%d val subjects have no flat features and are dropped",
            fold, len(val_ids) - len(kept_ids), len(val_ids),
        )
    X_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
    outcomes = load_targets(metadata_csv, kept_ids, target_col=_TARGET_COLUMN)
    return {
        "X_topk": select_top_k(X_full, indices),
        "ids": kept_ids,
        "y": np.array([float(outcomes.get(s, np.nan)) for s in kept_ids], dtype=np.float64),
    }


def context_labels_for_fit(
    args: argparse.Namespace, context: dict, fold: int
) -> np.ndarray:
    """The outcome labels this fold's context is fitted on.

    Under ``--negative-control`` they are permuted across the context donors, seeded
    ``np.random.default_rng(seed + fold)``: the EXP-074 shuffled-context rule that
    ``run_structural_floor.py`` and Task B1-NC also use for the y-permutation control.
    The feature matrix and the label multiset are both untouched, so only the
    row-wise feature-to-outcome correspondence is destroyed.
    """
    if not args.negative_control:
        return context["y"]
    return np.random.default_rng(args.seed + fold).permutation(context["y"])


def stage_extract(args: argparse.Namespace) -> int:
    root = resolve_root(args)
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / _EMBEDDINGS_FILE
    if out_path.exists() and not args.overwrite:
        raise ValueError(
            f"{out_path} already exists. Prior outputs are never overwritten; pass "
            "--overwrite or choose a fresh --out-dir."
        )
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)
    splits = load_splits(str(_resolve(args.splits_path)))
    if args.n_folds > len(splits["folds"]):
        raise ValueError(
            f"--n-folds={args.n_folds} but {args.splits_path} defines only "
            f"{len(splits['folds'])} fold(s)."
        )

    t_start = time.time()
    per_fold_embeddings: list[np.ndarray] = []
    subject_ids: list[str] = []
    fold_indices: list[int] = []
    y_true: list[float] = []
    n_context_per_fold: list[int] = []

    for fold in range(args.n_folds):
        context = load_fold_context(args, fold, splits)
        query = load_fold_query(args, fold, splits, context["top_k_indices"])
        X_ctx, X_query = standardize_bracket(
            context["X_topk"], query["X_topk"], mode=args.base_bracket
        )
        reg = build_regressor(
            device=args.device,
            seed=args.seed,
            ignore_pretraining_limits=False,
            model_version="V2_6",
        )
        reg.fit(X_ctx, context_labels_for_fit(args, context, fold))
        logger.info(
            "fold %d: fit on %d context donors x %d features%s; embedding %d queries",
            fold, X_ctx.shape[0], X_ctx.shape[1],
            " with PERMUTED context labels (negative control)"
            if args.negative_control else "",
            X_query.shape[0],
        )
        embeddings = extract_query_embeddings(reg, X_query)
        per_fold_embeddings.append(embeddings)
        subject_ids.extend(query["ids"])
        fold_indices.extend([fold] * len(query["ids"]))
        y_true.extend(query["y"].tolist())
        n_context_per_fold.append(int(X_ctx.shape[0]))
        del reg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    estimator_counts = {int(e.shape[0]) for e in per_fold_embeddings}
    if len(estimator_counts) != 1:
        raise ValueError(
            f"folds disagree on the estimator count {sorted(estimator_counts)}; the "
            "pooled tensor's estimator axis would not be a single axis."
        )
    embeddings = np.concatenate(per_fold_embeddings, axis=1)
    elapsed_min = (time.time() - t_start) / 60.0
    logger.info(
        "extracted %s embeddings (%d estimators x %d queries x %d dims) in %.1f min",
        embeddings.shape, embeddings.shape[0], embeddings.shape[1], embeddings.shape[2],
        elapsed_min,
    )
    _atomic_savez(
        out_path,
        {
            "embeddings": embeddings,
            "subject_ids": np.array(subject_ids, dtype=object),
            "fold_indices": np.array(fold_indices, dtype=np.int64),
            "y_true": np.array(y_true, dtype=np.float64),
            "n_estimators": np.array(embeddings.shape[0]),
            "embedding_dim": np.array(embeddings.shape[2]),
            "provenance_json": np.array(
                json.dumps(
                    {
                        "cohort": "rosmap",
                        "base_bracket": args.base_bracket,
                        "negative_control": bool(args.negative_control),
                        "n_folds": int(args.n_folds),
                        "n_context_donors_per_fold": n_context_per_fold,
                        "top_k": int(args.top_k),
                        "seed": int(args.seed),
                        "target": _TARGET_COLUMN,
                        "tabpfn_model_version": "V2_6",
                        "scoring": _SCORING,
                        "g1": _G1_EXEMPTION,
                        "elapsed_min": round(elapsed_min, 2),
                        "written_utc": datetime.now(timezone.utc).isoformat(),
                        "git_commit": git_sha(_WORKTREE_ROOT),
                    },
                    indent=2,
                ),
                dtype=object,
            ),
        },
    )
    logger.info("wrote %s", out_path)
    return 0


# --------------------------------------------------------------------------- #
# stage: sweep
# --------------------------------------------------------------------------- #
def load_embedding_bundle(path: Path) -> dict:
    """The extracted embeddings plus the pooled matrix and its provenance."""
    if not path.is_file():
        raise FileNotFoundError(
            f"embeddings not found at {path}; run the 'extract' stage first."
        )
    npz = np.load(path, allow_pickle=True)
    embeddings = np.asarray(npz["embeddings"])
    if embeddings.shape[2] != QUERY_EMBEDDING_DIM:
        raise ValueError(
            f"{path} carries {embeddings.shape[2]}-dim embeddings; the deployed V2_6 "
            f"emsize is {QUERY_EMBEDDING_DIM}."
        )
    pooled, provenance = pool_estimator_embeddings(embeddings)
    return {
        "pooled": pooled,
        "provenance": provenance,
        "subject_ids": np.asarray(npz["subject_ids"]),
        "fold_indices": np.asarray(npz["fold_indices"]),
        "extract_provenance": json.loads(npz["provenance_json"].item()),
    }


def train_cell(
    pooled: np.ndarray, train_rows: np.ndarray, config: SAEConfig
) -> SAEModel:
    if config.architecture == "topk":
        return train_sae_topk(pooled[train_rows], config)
    if config.architecture == "batch_topk":
        return train_sae_batch_topk(pooled[train_rows], config)
    raise ValueError(f"unsupported architecture: {config.architecture!r}")


def stage_sweep(args: argparse.Namespace) -> int:
    root = resolve_root(args)
    bundle = load_embedding_bundle(root / _EMBEDDINGS_FILE)
    pooled = bundle["pooled"]
    provenance = bundle["provenance"]

    query_folds = np.asarray(bundle["fold_indices"])
    train_queries, eval_queries = held_out_fold_split(
        query_folds, eval_fold=args.eval_fold
    )
    train_rows = provenance.rows_of_queries(train_queries)
    eval_rows = provenance.rows_of_queries(eval_queries)
    logger.info(
        "held-out split: ROSMAP fold %d, %d train / %d held-out queries -> %d / %d "
        "pooled rows",
        args.eval_fold, train_queries.size, eval_queries.size,
        train_rows.size, eval_rows.size,
    )

    # The pooled row's fold is its QUERY's fold, so the per-fold slice stays a slice of
    # whole queries and mirrors the encoder sweep's cross-fold stability read. The
    # held-out fold's per-fold entry is therefore the out-of-sample one.
    row_folds = query_folds[provenance.query_index]

    selected = filter_cells(
        list(sweep_grid()),
        architectures=args.only_architecture,
        expansions=args.only_expansion,
        ks=args.only_k,
    )
    cells = shard_cells(
        selected, shard_index=args.shard_index, n_shards=args.n_shards
    )
    logger.info(
        "shard %d/%d covers %d of %d selected cells (grid holds %d)",
        args.shard_index, args.n_shards, len(cells), len(selected), len(sweep_grid()),
    )
    n_ran = n_skipped = n_failed = 0
    for architecture, expansion, k in cells:
        run_dir = cell_run_dir(root, architecture, expansion, k, args.seed)
        metrics_path = run_dir / _METRICS_FILE
        tag = f"{architecture}/exp{expansion}_k{k}_seed{args.seed}"
        if metrics_path.is_file() and not args.overwrite:
            logger.info("SKIP existing: %s", tag)
            n_skipped += 1
            continue
        config = SAEConfig(
            architecture=architecture,
            expansion=int(expansion),
            k=int(k),
            aux_lambda=float(args.aux_lambda),
            aux_k=int(args.aux_k),
            decoder_unit_norm=bool(args.decoder_unit_norm),
            learning_rate=float(args.learning_rate),
            batch_size=int(args.batch_size),
            n_steps=int(args.n_steps),
            seed=int(args.seed),
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info("RUN %s -> %s", tag, run_dir)
        t0 = time.time()
        try:
            sae = train_cell(pooled, train_rows, config)
        except Exception:
            # One cell failing must not abandon the other 29, which each cost their own
            # training run (the encoder sweep makes the same trade at the shell level,
            # run_sae_sweep.sh:158-184). The traceback is logged, the cell writes no
            # metrics file so a re-run retries it, and the stage exits non-zero.
            logger.exception("cell %s FAILED", tag)
            n_failed += 1
            continue
        train_minutes = (time.time() - t0) / 60.0

        save_sae_model(sae, run_dir / _MODEL_FILE)
        full_metrics, h_full, x_hat_full = evaluate_reconstruction_with_cached_codes(
            sae, pooled
        )
        split_metrics = held_out_reconstruction(
            sae, pooled, train_rows=train_rows, eval_rows=eval_rows,
            codes=h_full, reconstruction=x_hat_full,
        )
        per_fold = {
            f"fold{f}": reconstruction_metrics_from_slice(
                pooled, h_full, x_hat_full, row_folds == f
            )
            for f in sorted(set(row_folds.tolist()))
        }
        _atomic_write_text(
            metrics_path,
            json.dumps(
                {
                    "config": {
                        "architecture": config.architecture,
                        "expansion": config.expansion,
                        "k": config.k,
                        "aux_lambda": config.aux_lambda,
                        "aux_k": config.aux_k,
                        "decoder_unit_norm": config.decoder_unit_norm,
                        "learning_rate": config.learning_rate,
                        "batch_size": config.batch_size,
                        "n_steps": config.n_steps,
                        "seed": config.seed,
                    },
                    "layer": _SINGLE_LAYER,
                    "grid": grid_provenance(),
                    "n_input": int(pooled.shape[1]),
                    "n_pooled_rows": int(pooled.shape[0]),
                    "n_train_rows": int(train_rows.size),
                    "full": full_metrics,
                    "train": split_metrics["train"],
                    "held_out": split_metrics["held_out"],
                    "per_fold": per_fold,
                    "held_out_split": {
                        "unit": "query",
                        "scheme": "rosmap_fold",
                        "eval_fold": int(args.eval_fold),
                        "splits_source": "outputs/splits.json",
                        "n_train_queries": int(train_queries.size),
                        "n_held_out_queries": int(eval_queries.size),
                        "held_out_subject_ids": [
                            str(s) for s in np.asarray(bundle["subject_ids"])[eval_queries]
                        ],
                        "rationale": (
                            "the held-out set is one ROSMAP fold of the partition this "
                            "program already runs on, so no fraction or seed is "
                            "introduced. Queries move whole: a query's estimator rows "
                            "are near duplicates, so a row-level split would leave "
                            "siblings of every held-out row in training."
                        ),
                    },
                    "train_minutes": round(train_minutes, 3),
                    "negative_control": bool(
                        bundle["extract_provenance"].get("negative_control", False)
                    ),
                    "extract_provenance": bundle["extract_provenance"],
                    "scoring": _SCORING,
                    "g1": _G1_EXEMPTION,
                    "git_commit": git_sha(_WORKTREE_ROOT),
                },
                indent=2,
                default=str,
            ),
        )
        logger.info(
            "%s: full FVE=%.4f held-out FVE=%.4f L0=%.2f dead=%.3f (%.1f min)",
            tag, full_metrics["fve"], split_metrics["held_out"]["fve"],
            full_metrics["l0_mean"], full_metrics["dead_fraction"], train_minutes,
        )
        n_ran += 1

    logger.info(
        "shard %d/%d done: ran=%d skipped=%d failed=%d",
        args.shard_index, args.n_shards, n_ran, n_skipped, n_failed,
    )
    return 1 if n_failed else 0


# --------------------------------------------------------------------------- #
# stage: dissolve
# --------------------------------------------------------------------------- #
def gather_cells(root: Path) -> list[dict]:
    """Every completed cell under ``root``, as flat records.

    Enumerated from the architecture axis rather than by globbing the first path
    segment, so a sibling directory under the same root (the control arm's) can never
    be gathered as if it were one of this root's cells.
    """
    rows: list[dict] = []
    candidates = sorted(
        path
        for architecture in BASE_SAE_ARCHITECTURES
        for path in (root / architecture).glob(f"exp*_k*_seed*/{_METRICS_FILE}")
    )
    for metrics_path in candidates:
        payload = json.loads(metrics_path.read_text())
        config = payload["config"]
        rows.append({
            "architecture": config["architecture"],
            "layer": payload.get("layer", _SINGLE_LAYER),
            "expansion": config["expansion"],
            "k": config["k"],
            "seed": config["seed"],
            "n_input": payload["n_input"],
            "fve_full": payload["full"]["fve"],
            "fve_held_out": payload["held_out"]["fve"],
            "l0_mean_full": payload["full"]["l0_mean"],
            "dead_fraction_full": payload["full"]["dead_fraction"],
            "eval_fold": payload["held_out_split"]["eval_fold"],
            # Surfaced so the random-null contrast can establish which ARM each side
            # is, rather than trusting the root it was found under.
            "negative_control": payload.get("negative_control"),
            "run_dir": str(metrics_path.parent),
        })
    return rows


def _best_by(rows: list[dict], fve_column: str, *, reference_seed: int) -> list[dict]:
    """The inherited best-config rule over the grid axes, at the REFERENCE seed only.

    ``select_best_per_arch_layer`` (``aggregate_sae_sweep.py:118``) is used verbatim:
    max FVE subject to ``dead_fraction < 0.5`` and ``L0 / dictionary_size < 0.5``,
    falling back to max FVE when nothing passes. Only WHICH FVE feeds it differs
    between the two calls, and the caller records that.

    The seed is filtered out of the competition rather than left to the rule, because
    the sweep grid is (architecture, expansion, k) and the extra seeds exist ONLY to
    measure cross-seed stability of the chosen config. Letting a replicate win does
    three things, all bad: it selects on seed noise, it inflates the reported FVE by
    seed-max in the same direction as the gate is testing, and it de-pairs the primary
    from the null cell and the causal-patch report, which are built at the reference
    seed. ``reference_seed`` is keyword-only and required so no caller can select
    across seeds by omission.
    """
    import pandas as pd

    frame = pd.DataFrame(
        [r for r in rows if int(r["seed"]) == int(reference_seed)]
    )
    if frame.empty:
        return []
    frame = frame.assign(fve_full=frame[fve_column])
    best = select_best_per_arch_layer(frame)
    keep = ["architecture", "expansion", "k", "seed", "run_dir", "fve_full", "fve_held_out",
            "l0_mean_full", "dead_fraction_full", "eval_fold", "negative_control"]
    return [
        {("selection_fve" if c == "fve_full" else c): record[c] for c in keep}
        for record in best.to_dict(orient="records")
    ]


def _cross_seed(root: Path, cell: dict, seeds: list[int]) -> dict:
    """Feature stability of one config across SAE training seeds."""
    available: list[int] = []
    models: list[SAEModel] = []
    # The primary cell's OWN seed is always a candidate: a sweep run at --seed 42
    # would otherwise be told the criterion is unavailable while sitting on one of
    # the models it needs.
    for seed in sorted({int(cell["seed"]), *(int(s) for s in seeds)}):
        run_dir = cell_run_dir(
            root, cell["architecture"], int(cell["expansion"]), int(cell["k"]), seed
        )
        if (run_dir / _MODEL_FILE).is_file():
            models.append(load_sae_from_dir(run_dir))
            available.append(seed)
    if len(models) < 2:
        return {
            "available_seeds": available,
            "status": "unavailable",
            "reason": (
                "cross-seed stability needs at least 2 seeds of the same config; re-run "
                "the sweep stage with a different --seed to produce them."
            ),
        }
    result = cross_seed_stability(
        models, cosine_threshold=CROSS_SEED_COSINE_THRESHOLD
    )
    matrices = np.asarray(result["cosine_matrices"])
    # Per-pair off-diagonal summary via run_cross_seed_stability's own helper, so the
    # two reports define the statistic identically. Its companion
    # decoder_cosine_matrices.npz is deliberately NOT written: the base dictionary
    # reaches 32 x 192 = 6144 features, so the [S, S, m, m] stack is ~1.4 GB at S=3
    # against the encoder's ~150 MB, and nothing downstream consumes it.
    pair_stats = {
        f"seed{available[s]}_vs_seed{available[sp]}": _off_diagonal_summary(
            matrices[s, sp]
        )
        for s in range(len(models))
        for sp in range(s + 1, len(models))
    }
    return {
        "available_seeds": available,
        "status": "computed",
        "cosine_threshold": CROSS_SEED_COSINE_THRESHOLD,
        "stable_fraction": float(result["stable_fraction"]),
        "stable_fraction_argmax": float(result["stable_fraction_argmax"]),
        "n_features": int(np.asarray(result["per_feature_stability"]).size),
        "pair_offdiag_stats": pair_stats,
    }


def _random_null(root: Path, null_root: Path | None, cell: dict) -> dict:
    """Trained versus shape-matched random-null SAE at the same config."""
    if null_root is None:
        return {
            "status": "unavailable",
            "reason": (
                "no --null-root given. The random-null arm is 'extract "
                "--negative-control', which writes to the "
                f"{_NEGATIVE_CONTROL_DIR}/ sibling root, then 'sweep --out-dir "
                f"<root>/{_NEGATIVE_CONTROL_DIR}' at the same --eval-fold (sweep has no "
                "--negative-control flag: the arm is identified by its root)."
            ),
            "scope": _RANDOM_NULL_SCOPE,
        }
    # The correct --null-root is the observed root plus ONE segment, so passing the
    # observed root is a near miss rather than an exotic mistake. Accepted, it would
    # compare the trained cell against ITSELF and return a zero FVE difference and a
    # unit decoder cosine, which reads as a textbook dissolution verdict. This
    # criterion's failure direction MANUFACTURES a conclusion, so it fails closed.
    if _resolve(null_root).resolve() == _resolve(root).resolve():
        raise ValueError(
            f"--null-root and the observed root are the same root ({root}). The "
            "random-null would compare the trained cell against itself. The control "
            f"arm lives at <root>/{_NEGATIVE_CONTROL_DIR}."
        )
    trained_dir = Path(cell["run_dir"])
    null_dir = cell_run_dir(
        null_root, cell["architecture"], int(cell["expansion"]), int(cell["k"]),
        int(cell["seed"]),
    )
    # BOTH files, not just the model: the sweep writes the model before the metrics and
    # keys resumability on the metrics, so "model present, metrics absent" is the
    # ordinary state an interrupted sweep leaves. Reading the metrics unguarded would
    # abort stage_dissolve and discard the other three criteria with it.
    missing = [
        name for name in (_MODEL_FILE, _METRICS_FILE)
        if not (null_dir / name).is_file()
    ]
    if missing:
        return {
            "status": "unavailable",
            "reason": f"the null cell at {null_dir} is missing {', '.join(missing)}",
            "scope": _RANDOM_NULL_SCOPE,
        }
    null_metrics = json.loads((null_dir / _METRICS_FILE).read_text())
    # ARM identity, the check without which this whole contrast can be run against the
    # wrong tree. ``is not True`` so a cell with no stamp fails closed: an arm that
    # cannot be shown to be the shuffled-context control is not one.
    if null_metrics.get("negative_control") is not True:
        raise ValueError(
            f"the cell at {null_dir} is not stamped negative_control=True, so it is "
            "not the shuffled-context arm and cannot serve as the random-null. Build "
            "it with 'extract --negative-control' followed by 'sweep' on that root."
        )
    if cell["negative_control"] is not False:
        raise ValueError(
            f"the trained cell at {trained_dir} carries "
            f"negative_control={cell['negative_control']!r}; the random-null contrasts "
            "the OBSERVED arm against the control, so the trained side must be the "
            "observed arm."
        )
    # A held-out fold mismatch is a REFUSAL, not an unavailable input: the two FVEs
    # would be computed on different query sets, so their difference is a
    # non-contrast that would read as a clean criterion.
    null_fold = null_metrics.get("held_out_split", {}).get("eval_fold")
    if null_fold is None or int(null_fold) != int(cell["eval_fold"]):
        raise ValueError(
            f"the null cell at {null_dir} was swept holding out fold {null_fold} but "
            f"the trained cell held out fold {cell['eval_fold']}. Their held-out FVEs "
            "cover different queries, so the trained-minus-null difference would not "
            "be a contrast. Re-sweep the control arm at the same --eval-fold."
        )
    trained = load_sae_from_dir(trained_dir)
    null = load_sae_from_dir(null_dir)
    assert_null_matches_trained(trained, null)
    cosine = _top10_decoder_cos_sim(
        trained.W_dec, np.asarray(trained.activation_stats["fraction_active"]), [],
        null.W_dec, np.asarray(null.activation_stats["fraction_active"]), [],
    )
    return {
        "status": "computed",
        "trained_run": str(trained_dir),
        "null_run": str(null_dir),
        "eval_fold": int(cell["eval_fold"]),
        "fve_held_out_trained": float(cell["fve_held_out"]),
        "fve_held_out_null": float(null_metrics["held_out"]["fve"]),
        "fve_held_out_difference": float(
            cell["fve_held_out"] - null_metrics["held_out"]["fve"]
        ),
        "decoder_hungarian_mean_diagonal_cosine": cosine[
            "hungarian_mean_diagonal_cosine"
        ],
        "decoder_mean_abs_cosine_off_diag": cosine["mean_abs_cosine_off_diag"],
        "top_features_trained": cosine["top_features_trained"],
        # The shared helper names its second run "random"; here that run is the
        # shuffled-context null, which is the base's form of the same control.
        "top_features_null": cosine["top_features_random"],
        "scope": _RANDOM_NULL_SCOPE,
    }


def _causal_patch_status(patch_path: Path, primary: dict | None) -> dict:
    """Whether the causal-patch report on disk is THIS config's.

    There is one report per root, so patching a second cell overwrites the first and a
    file's mere existence cannot establish which cell it describes. The report records
    the SAE directory and the held-out fold it ran under, so both are compared and a
    disagreement is reported as ``mismatched`` with the two values, never as
    ``computed``.
    """
    if not patch_path.is_file():
        return {
            "status": "unavailable",
            "reason": f"no causal-patch report at {patch_path}; run the 'patch' stage.",
        }
    report = json.loads(patch_path.read_text())
    if primary is None:
        # An absence, not a wrong report: with no primary there is nothing to disagree
        # with, and calling that "mismatched" would invent a defect in the report.
        return {
            "status": "unavailable",
            "reason": "no primary config to compare the report against",
            "report": str(patch_path),
            "report_sae_dir": report.get("sae_dir"),
            "report_eval_fold": report.get("eval_fold"),
        }
    disagreements = []
    # Resolved both sides: the report stores the path the patch stage resolved and the
    # primary stores the path the dissolve stage globbed, and the same directory can
    # reach them spelled differently.
    if Path(str(report.get("sae_dir"))).resolve() != Path(primary["run_dir"]).resolve():
        disagreements.append("sae_dir")
    if report.get("eval_fold") != primary["eval_fold"]:
        disagreements.append("eval_fold")
    if disagreements:
        return {
            "status": "mismatched",
            "reason": (
                f"the report describes another run ({', '.join(disagreements)} differ), "
                "so it cannot be read as this config's causal-patch criterion"
            ),
            "report": str(patch_path),
            "report_sae_dir": report.get("sae_dir"),
            "report_eval_fold": report.get("eval_fold"),
            "primary_run_dir": str(primary["run_dir"]),
            "primary_eval_fold": primary["eval_fold"],
        }
    return {
        "status": "computed",
        "report": str(patch_path),
        "report_sae_dir": report.get("sae_dir"),
        "report_eval_fold": report.get("eval_fold"),
    }


def stage_dissolve(args: argparse.Namespace) -> int:
    root = resolve_root(args)
    rows = gather_cells(root)
    if not rows:
        raise FileNotFoundError(
            f"no completed sweep cells under {root}; run the 'sweep' stage first."
        )
    # A non-finite cell is reported as its own count rather than folded into the range:
    # a NaN reaching min/max would make the whole FVE summary unreadable.
    finite = [r for r in rows if np.isfinite(r["fve_held_out"])]
    non_finite = [r for r in rows if not np.isfinite(r["fve_held_out"])]
    reference_seed = int(args.reference_seed)
    seeds_present = sorted({int(r["seed"]) for r in rows})
    best_held_out = _best_by(rows, "fve_held_out", reference_seed=reference_seed)
    best_full = _best_by(rows, "fve_full", reference_seed=reference_seed)
    finite_best = [r for r in best_held_out if np.isfinite(r["selection_fve"])]
    # Cells split under different folds are not comparable, which is why the fold is
    # reported as a set. Naming a best config across them would rank FVEs measured on
    # different query sets, so the flag and the refusal go together.
    eval_folds = sorted({int(r["eval_fold"]) for r in rows})
    mixed_eval_folds = len(eval_folds) > 1
    primary = (
        None if mixed_eval_folds or not finite_best
        else max(finite_best, key=lambda r: r["selection_fve"])
    )
    if mixed_eval_folds:
        primary_absent_reason = (
            f"cells were swept under mixed held-out folds {eval_folds}; their held-out "
            "FVEs cover different queries and cannot be ranked against each other"
        )
    elif reference_seed not in seeds_present:
        # An explicit unavailability, never a fallback to a max over whatever seeds
        # happen to be present: that fallback IS the replicate-competes-for-best bug.
        primary_absent_reason = (
            f"no cell was swept at reference seed {reference_seed}; the seeds present "
            f"are {seeds_present}, and those are replicates that inform cross-seed "
            "stability rather than candidates for best config"
        )
    else:
        primary_absent_reason = "no cell at the reference seed has a finite held-out FVE"

    null_root = _resolve(args.null_root) if args.null_root else None
    patch_path = root / _PATCH_REPORT_FILE
    payload = {
        "root": str(root),
        "n_cells_completed": len(rows),
        "n_cells_expected": len(sweep_grid()),
        "grid": grid_provenance(),
        "held_out_split": {
            "scheme": "rosmap_fold",
            "splits_source": "outputs/splits.json",
            # A set, not a scalar: cells swept under different held-out folds are not
            # comparable, and a silent scalar would hide that they had been mixed.
            "eval_folds_across_cells": eval_folds,
            "mixed_eval_folds": mixed_eval_folds,
        },
        "cells": rows,
        "best_config": {
            "selected_on": "fve_held_out",
            "reference_seed": reference_seed,
            "replicate_seeds_present": [s for s in seeds_present if s != reference_seed],
            "selected_over": (
                f"architecture x expansion x k at seed {reference_seed}; additional "
                "seeds are replicates that inform cross-seed stability only"
            ),
            "per_architecture": best_held_out,
            "primary": primary,
            "per_architecture_selected_on_full_fve": best_full,
            "primary_absent_reason": None if primary else primary_absent_reason,
            "rule": (
                "aggregate_sae_sweep.select_best_per_arch_layer, i.e. max FVE subject "
                "to dead_fraction < 0.5 and L0 / dictionary_size < 0.5. Reported under "
                "BOTH the held-out and the in-sample FVE so the selection basis is "
                "visible rather than assumed."
            ),
        },
        "dissolution_criteria": {
            "criteria": list(DISSOLUTION_CRITERIA),
            "fve": {
                "status": "computed" if finite else "unavailable",
                "n_finite_cells": len(finite),
                "held_out_fve_min": (
                    float(min(r["fve_held_out"] for r in finite)) if finite else None
                ),
                "held_out_fve_max": (
                    float(max(r["fve_held_out"] for r in finite)) if finite else None
                ),
                "n_non_finite_cells": len(non_finite),
                "non_finite_cells": [r["run_dir"] for r in non_finite],
            },
            "cross_seed_stability": (
                _cross_seed(root, primary, list(args.seeds)) if primary
                else {"status": "unavailable", "reason": primary_absent_reason}
            ),
            "random_null": (
                _random_null(root, null_root, primary) if primary
                else {
                    "status": "unavailable",
                    "reason": primary_absent_reason,
                    # Carried on EVERY branch: this is the only artifact record of the
                    # interpretability deferral, and the branch that most needs it is
                    # the one where nothing survived.
                    "scope": _RANDOM_NULL_SCOPE,
                }
            ),
            "causal_patch": _causal_patch_status(patch_path, primary),
        },
        "reporting": (
            "Report straight. The encoder SAE dissolved under these criteria in v8; a "
            "base-SAE that also dissolves is a characterized result, not a failure, and "
            "a base-SAE that survives is not evidence the encoder one should have."
        ),
        "scoring": _SCORING,
        "g1": _G1_EXEMPTION,
        "git_commit": git_sha(_WORKTREE_ROOT),
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = root / "base_sae_dissolution.json"
    _atomic_write_text(out_path, json.dumps(payload, indent=2, default=str))
    logger.info("wrote %s (%d cells)", out_path, len(rows))
    return 0


# --------------------------------------------------------------------------- #
# stage: patch
# --------------------------------------------------------------------------- #
def patched_base_prediction(
    reg, X_query: np.ndarray, sae: SAEModel | None, *, feature_idx, patch_value
) -> np.ndarray:
    """The base's own prediction with the SAE round trip spliced into the forward.

    The pre-hook replaces ``output_projection``'s input, which is exactly the tensor
    ``get_embeddings`` returns (``tabpfn_v2_6.py:724-726``), so the SAE edit lands on
    the vector the prediction is read out of and everything downstream (logits, bar
    distribution, target de-normalisation) is the package's own code path.

    ``predict_with_sigma`` supplies the MEDIAN, which is what the deployed base cache
    stores; a bare ``predict`` would return the MEAN and would not be comparable.
    """
    if sae is None:
        median, _sigma = predict_with_sigma(reg, X_query)
        return np.asarray(median, dtype=np.float64)
    model = _single_hook_target(reg)

    def _pre_hook(_module, inputs):
        return (
            patch_embedding_tensor(
                inputs[0], sae, feature_idx=feature_idx, patch_value=patch_value
            ),
        )

    handle = model.output_projection.register_forward_pre_hook(_pre_hook)
    try:
        median, _sigma = predict_with_sigma(reg, X_query)
    finally:
        handle.remove()
    return np.asarray(median, dtype=np.float64)


def assert_cell_matches_eval_fold(sae_dir: Path, eval_fold: int) -> None:
    """Refuse an SAE cell that was trained under a different held-out fold.

    The patch ranks its default feature set on the held-out queries. If the SAE in
    ``sae_dir`` trained on those very queries, the ranking is in sample and the patch
    reports an inflated causal effect while failing nowhere, which is the failure shape
    a criterion serving as an admission gate cannot afford.

    Fails CLOSED. A cell with no metrics file, or one whose metrics predate the recorded
    split, cannot be SHOWN to match, and an unprovable match is refused rather than
    assumed.
    """
    metrics_path = sae_dir / _METRICS_FILE
    if not metrics_path.is_file():
        raise ValueError(
            f"{sae_dir} holds no {_METRICS_FILE}, so the fold its SAE was trained "
            f"under cannot be established. --eval-fold {eval_fold} cannot be shown to "
            "match and the patch would risk ranking features on trained-on queries."
        )
    recorded = json.loads(metrics_path.read_text()).get("held_out_split", {}).get(
        "eval_fold"
    )
    if recorded is None:
        raise ValueError(
            f"{metrics_path} records no held-out fold, so it predates the recorded "
            f"split and cannot be shown to match --eval-fold {eval_fold}. Re-run the "
            "sweep cell."
        )
    if int(recorded) != int(eval_fold):
        raise ValueError(
            f"{sae_dir} was trained holding out fold {int(recorded)} but --eval-fold "
            f"is {int(eval_fold)}. The patch would rank its features on queries that "
            "SAE trained on. Pass the same fold to 'patch' as to 'sweep'."
        )


def _r2_on_scored(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R2 over the donors carrying a finite outcome.

    A single donor without a cognition value would otherwise turn the whole fold's R2
    into NaN, which reads as a broken run rather than as a missing label.
    """
    from sklearn.metrics import r2_score

    scored = np.isfinite(np.asarray(y_true, dtype=np.float64))
    if scored.sum() < 2:
        return float("nan")
    return float(r2_score(np.asarray(y_true)[scored], np.asarray(y_pred)[scored]))


def _spearman_or_nan(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho, or NaN when either side is constant.

    Patching a feature that never fires leaves every prediction unchanged, so the
    degenerate case is expected rather than exceptional and must not raise.
    """
    from scipy.stats import spearmanr

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def prepare_patch_plan(args: argparse.Namespace) -> dict:
    """Everything the causal patch decides BEFORE the first model forward.

    Separated from :func:`stage_patch` so the guards and the feature selection are
    exercisable on an on-disk fixture without a GPU. The loop that follows composes
    these decisions and makes no further ones, so a wiring error that a library test
    cannot see is visible here.
    """
    root = resolve_root(args)
    bundle = load_embedding_bundle(root / _EMBEDDINGS_FILE)
    provenance = bundle["extract_provenance"]
    if provenance.get("negative_control", False):
        raise ValueError(
            f"the embeddings under {root} were extracted with negative_control, whose "
            "context labels were permuted, but this stage fits on TRUE labels "
            "(context['y']) so the patched forward would not match the arm the "
            "dictionary was trained on. The causal patch is defined on the observed "
            "arm only; point --out-dir at the observed root."
        )
    # The forward this stage runs must be the one the embeddings came from. The bracket
    # is normally protected by its path segment, but an explicit --out-dir removes that
    # segment, and the per-fold roster check compares donor IDS, so a differently
    # bracketed or differently selected forward passes it unchanged.
    for flag in ("base_bracket", "top_k", "seed"):
        recorded = provenance.get(flag)
        current = getattr(args, flag)
        if recorded is None:
            raise ValueError(
                f"the embeddings under {root} record no {flag}, so the forward this "
                "stage would run cannot be shown to match the one they came from."
            )
        if recorded != current:
            raise ValueError(
                f"the embeddings under {root} were extracted with {flag}={recorded!r} "
                f"but this run passes {current!r}. The patched forward would not "
                "reproduce the one the SAE was trained on."
            )
    sae_dir = _resolve(args.sae_dir)
    assert_cell_matches_eval_fold(sae_dir, args.eval_fold)
    sae = load_sae_from_dir(sae_dir)
    # Checked before the first fold's fit rather than inside the patch hook, so a
    # mismatched --sae-dir costs a startup error and not a GPU forward.
    if sae.W_dec.shape[0] != bundle["pooled"].shape[1]:
        raise ValueError(
            f"{sae_dir} was trained on {sae.W_dec.shape[0]}-dim inputs but the "
            f"embeddings under {root} are {bundle['pooled'].shape[1]}-dim."
        )

    codes = _encode_numpy(sae, bundle["pooled"])
    per_query_codes = per_query_feature_mean(codes, bundle["provenance"])
    _train_queries, eval_queries = held_out_fold_split(
        np.asarray(bundle["fold_indices"]), eval_fold=args.eval_fold
    )
    if args.patch_features is None:
        selection_rule = (
            f"top {DEFAULT_N_PATCH_FEATURES} features by mean absolute activation over "
            f"the {eval_queries.size} held-out queries (ROSMAP fold {args.eval_fold}), "
            "on the pinned per-query mean-of-estimators codes"
        )
        # Kept ORDERED: the rank is the finding, and a set would discard it.
        patch_features = top_features_by_held_out_activation(
            per_query_codes, eval_queries, n_features=DEFAULT_N_PATCH_FEATURES
        )
    else:
        selection_rule = "caller-supplied via --patch-features"
        patch_features = [int(j) for j in args.patch_features]
        n_features = int(per_query_codes.shape[1])
        outside = [j for j in patch_features if not 0 <= j < n_features]
        if outside:
            # Range-checked here rather than at the patch call: a negative index would
            # wrap to a valid column and only surface after the first fold's context
            # load, having produced a plausible number for the wrong feature.
            raise ValueError(
                f"--patch-features {outside} lie outside [0, {n_features}) for the SAE "
                f"at {sae_dir}"
            )
    targets = set(patch_features)
    if args.n_random_controls:
        rng = np.random.default_rng(args.random_seed)
        eligible = np.setdiff1d(
            np.flatnonzero(~np.asarray(sae.activation_stats["is_dead"], dtype=bool)),
            np.asarray(sorted(targets), dtype=np.int64),
        )
        if eligible.size < args.n_random_controls:
            raise ValueError(
                f"only {eligible.size} non-dead control feature(s) available for "
                f"--n-random-controls {args.n_random_controls}"
            )
        controls = rng.choice(eligible, size=int(args.n_random_controls), replace=False)
    else:
        controls = np.empty(0, dtype=np.int64)
    all_features = sorted(targets | {int(j) for j in controls.tolist()})
    return {
        "root": root,
        "sae": sae,
        "sae_dir": sae_dir,
        "eval_fold": int(args.eval_fold),
        "patch_features": patch_features,
        "control_features": [int(j) for j in controls.tolist()],
        "targets": targets,
        "all_features": all_features,
        "selection_rule": selection_rule,
        "eval_queries": eval_queries,
        "per_query_codes": per_query_codes,
        "subject_ids": np.asarray(bundle["subject_ids"]),
        "fold_indices": np.asarray(bundle["fold_indices"]),
        "percentiles": {
            int(j): {
                "p1": float(np.percentile(codes[:, int(j)], 1.0)),
                "p99": float(np.percentile(codes[:, int(j)], 99.0)),
                "fraction_active": float((codes[:, int(j)] > 0).mean()),
            }
            for j in all_features
        },
    }


def selection_note(plan: dict) -> str:
    """The patch report's caption, built from what the run actually did.

    A static caption would claim the set is data-driven when ``--patch-features``
    overrode the rule, and claim the sizes are symmetric when they are not, in an
    artifact a report writer quotes.
    """
    return (
        f"{plan['selection_rule']}: {len(plan['patch_features'])} patched feature(s) "
        f"against {len(plan['control_features'])} random control(s). Ranking on "
        "held-out queries is what makes the default rule evidence: a feature fitted to "
        "the training queries and not reused would otherwise lead. The encoder "
        "precedent selected on a prior cell-type finding with no base analog and is "
        "deliberately not borrowed. DIVERGENCE from run_sae_causal_patching.py:668, "
        "which patches every control to the TARGET feature's p99: each control here is "
        "patched to its OWN p99, so a control's perturbation is on the scale that "
        "control actually reaches. The single saturate-only control mode is unchanged."
    )


def write_per_query_codes(out_path: Path, plan: dict) -> None:
    """Persist the design's named per-query readout beside the patch report.

    ``per_query_feature_mean`` is design section 3c's readout for this method and the
    natural input to the deferred base-native interpretability pass, so it is an
    artifact rather than an intermediate the patch happens to compute. Stamped with the
    run that produced it for the reason ``_causal_patch_status`` states: one file per
    root, so existence alone cannot say which cell it describes.
    """
    codes = np.asarray(plan["per_query_codes"])
    subject_ids = np.asarray(plan["subject_ids"], dtype=object)
    fold_indices = np.asarray(plan["fold_indices"])
    lengths = {
        "per_query_codes": codes.shape[0],
        "subject_ids": subject_ids.shape[0],
        "fold_indices": fold_indices.shape[0],
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"the per-query arrays disagree in length: {lengths}. They are read "
            "positionally, so a mismatch would attach codes to the wrong donors."
        )
    _atomic_savez(
        out_path,
        {
            "per_query_codes": codes,
            "subject_ids": subject_ids,
            "fold_indices": fold_indices,
            "eval_queries": np.asarray(plan["eval_queries"]),
            "sae_dir": np.array(str(plan["sae_dir"]), dtype=object),
            "eval_fold": np.array(int(plan["eval_fold"])),
        },
    )


def stage_patch(args: argparse.Namespace) -> int:
    plan = prepare_patch_plan(args)
    root, sae = plan["root"], plan["sae"]
    targets, all_features = plan["targets"], plan["all_features"]
    controls, percentiles = plan["control_features"], plan["percentiles"]
    per_query_codes = plan["per_query_codes"]
    logger.info(
        "patching features %s (%s) against %d random control(s)",
        plan["patch_features"], plan["selection_rule"], len(controls),
    )

    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)
    splits = load_splits(str(_resolve(args.splits_path)))
    if not 1 <= args.n_folds <= len(splits["folds"]):
        raise ValueError(
            f"--n-folds={args.n_folds} must lie in [1, {len(splits['folds'])}], the "
            f"number of folds {args.splits_path} defines"
        )

    per_fold: list[dict] = []
    all_subject_ids = plan["subject_ids"]
    all_fold_indices = plan["fold_indices"]
    # Each fold costs one fit plus a forward per patched feature per mode, so a late
    # failure must not discard the folds already paid for. Mirrors the sweep's
    # skip-if-written resumability, keyed on the run identity a stale record could
    # otherwise be silently reused across.
    checkpoint_dir = root / _PATCH_FOLD_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    identity = {"sae_dir": str(plan["sae_dir"]), "eval_fold": plan["eval_fold"],
                "all_features": all_features}
    for fold in range(args.n_folds):
        checkpoint = checkpoint_dir / f"fold{fold}.json"
        if checkpoint.is_file():
            cached = json.loads(checkpoint.read_text())
            if cached.get("identity") == identity:
                logger.info("fold %d: resuming from %s", fold, checkpoint)
                per_fold.append(cached["record"])
                continue
            logger.warning(
                "fold %d: %s was written under different settings and is recomputed",
                fold, checkpoint,
            )
        context = load_fold_context(args, fold, splits)
        query = load_fold_query(args, fold, splits, context["top_k_indices"])
        # The per-query activation rows are indexed by the EXTRACT stage's roster, and
        # the Spearman below pairs them with this stage's per-donor prediction deltas.
        # A roster that drifted between the two runs would pair the wrong donors while
        # every length check still passed.
        fold_mask = all_fold_indices == fold
        extracted_ids = [str(s) for s in all_subject_ids[fold_mask]]
        if extracted_ids != [str(s) for s in query["ids"]]:
            raise ValueError(
                f"fold {fold}: the extracted roster ({len(extracted_ids)} donors) does "
                f"not match this run's query roster ({len(query['ids'])} donors) in "
                "order or membership; the per-feature activation pairing would be wrong."
            )
        X_ctx, X_query = standardize_bracket(
            context["X_topk"], query["X_topk"], mode=args.base_bracket
        )
        reg = build_regressor(
            device=args.device, seed=args.seed, ignore_pretraining_limits=False,
            model_version="V2_6",
        )
        reg.fit(X_ctx, context["y"])
        raw = patched_base_prediction(
            reg, X_query, None, feature_idx=None, patch_value=None
        )
        sae_baseline = patched_base_prediction(
            reg, X_query, sae, feature_idx=None, patch_value=None
        )
        record = {
            "fold": int(fold),
            "n_queries": int(X_query.shape[0]),
            "n_scored": int(np.isfinite(query["y"]).sum()),
            "subject_ids": list(query["ids"]),
            "r2_unpatched": _r2_on_scored(query["y"], raw),
            "r2_sae_round_trip": _r2_on_scored(query["y"], sae_baseline),
            "features": {},
        }
        for feature in all_features:
            modes = {
                "zero": 0.0,
                "saturate": percentiles[feature]["p99"],
                "push_down": percentiles[feature]["p1"],
            }
            is_control = feature not in targets
            if is_control:
                # Controls run the single most information-bearing perturbation, the
                # convention run_sae_causal_patching.py:757-766 uses for the same reason.
                modes = {"saturate": modes["saturate"]}
            record["features"][str(feature)] = {
                "is_control": is_control,
                "per_mode": {},
            }
            for mode, value in modes.items():
                predicted = patched_base_prediction(
                    reg, X_query, sae, feature_idx=feature, patch_value=value
                )
                delta = predicted - sae_baseline
                r2 = _r2_on_scored(query["y"], predicted)
                record["features"][str(feature)]["per_mode"][mode] = {
                    "patch_value": float(value),
                    "r2": r2,
                    "delta_r2_vs_sae_round_trip": r2 - record["r2_sae_round_trip"],
                    "delta_prediction_mean": float(delta.mean()),
                    "delta_prediction_std": float(delta.std(ddof=1))
                    if delta.size > 1 else 0.0,
                    "spearman_delta_vs_feature_activation": _spearman_or_nan(
                        delta, per_query_codes[fold_mask, feature]
                    ),
                }
        _atomic_write_text(
            checkpoint, json.dumps({"identity": identity, "record": record}, default=str)
        )
        per_fold.append(record)
        del reg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Written after the loop: a run that dies partway must not replace a good file
    # with one describing a run that never completed.
    write_per_query_codes(root / _PER_QUERY_CODES_FILE, plan)
    out_path = root / _PATCH_REPORT_FILE
    _atomic_write_text(
        out_path,
        json.dumps(
            {
                "sae_dir": str(plan["sae_dir"]),
                # Rank order, not sorted: position 0 is the feature the dictionary
                # leans on hardest out of sample.
                "patch_features": plan["patch_features"],
                "control_features": controls,
                "eval_fold": int(args.eval_fold),
                "per_query_codes": str(root / _PER_QUERY_CODES_FILE),
                "feature_percentiles": percentiles,
                "selection_rule": plan["selection_rule"],
                "selection_note": selection_note(plan),
                "per_fold": per_fold,
                "scoring": _SCORING,
                "g1": _G1_EXEMPTION,
                "git_commit": git_sha(_WORKTREE_ROOT),
                "written_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
            default=str,
        ),
    )
    logger.info("wrote %s", out_path)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--base-bracket", choices=list(_BASE_BRACKETS), default="raw",
        help="BASE-arm bracket (standardize_bracket), NOT the P13 encoder bracket. "
             "'raw' (default) is PRIMARY. The bracket is a PATH component, so the arms "
             "never overwrite each other.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output ROOT. Default outputs/canonical/interpretability/whole_model/"
             f"base_sae/<bracket>, with a {_NEGATIVE_CONTROL_DIR}/ segment appended "
             "under --negative-control.",
    )


def _add_eval_fold(p: argparse.ArgumentParser) -> None:
    """The held-out fold, shared by the stage that trains and the one that patches."""
    p.add_argument(
        "--eval-fold", type=int, default=DEFAULT_EVAL_FOLD,
        help=f"ROSMAP fold (outputs/splits.json) held out of SAE training, default "
             f"{DEFAULT_EVAL_FOLD}. Pass the SAME fold to 'patch' as to 'sweep'; a "
             "disagreement is refused. What the split does and does not isolate is in "
             "base_sae.py's HELD-OUT SPLIT section.",
    )


def _add_forward(p: argparse.ArgumentParser) -> None:
    """Arguments shared by the two stages that fit a TabPFN context."""
    p.add_argument("--splits-path", type=Path, default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument(
        "--metadata-path", type=Path, default=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        help="Directory holding ROSMAP metadata.csv (configs/default.yaml ships a "
             "placeholder). Supplies the context labels and the query outcome.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (the config ships a placeholder).",
    )
    p.add_argument("--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument(
        "--device", default="cuda:0",
        help="A SINGLE device: a second device deepcopies the architecture, and the "
             "patch hook would then be installed on a model that never runs.",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="stage", required=True)

    extract = sub.add_parser("extract", help="Fit each fold's context and embed its queries.")
    _add_common(extract)
    _add_forward(extract)
    extract.add_argument("--seed", type=int, default=42, help="TabPFN random_state.")
    extract.add_argument(
        "--negative-control", action="store_true",
        help="Permute each fold's CONTEXT OUTCOME LABELS before the fit "
             "(np.random.default_rng(seed + fold), the EXP-074 shuffled-context base). "
             "Supplies the random-null arm's activations and writes to its own root.",
    )
    extract.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing embeddings file. Off by default so a deployed "
             "extraction is never clobbered.",
    )
    extract.set_defaults(func=stage_extract, negative_control=False)

    sweep = sub.add_parser("sweep", help="Train the 30-cell grid on the extracted embeddings.")
    _add_common(sweep)
    _add_eval_fold(sweep)
    sweep.add_argument(
        "--seed", type=int, default=DEFAULT_SAE_SEED,
        help=f"SAE optimiser seed, default {DEFAULT_SAE_SEED}. This is the "
             "REFERENCE seed the best config is selected at and every downstream "
             "artifact is built against. Other seeds are replicates: sweep one "
             "cell at each via the --only-* filters to feed cross-seed stability.",
    )
    sweep.add_argument("--n-steps", type=int, default=50_000)
    sweep.add_argument("--batch-size", type=int, default=64)
    sweep.add_argument("--learning-rate", type=float, default=1e-4)
    sweep.add_argument("--aux-lambda", type=float, default=1.0 / 32.0)
    sweep.add_argument("--aux-k", type=int, default=256)
    sweep.add_argument(
        "--decoder-unit-norm", action=argparse.BooleanOptionalAction, default=True,
        help="Unit-norm decoder columns (Bussmann 2024 standard).",
    )
    sweep.add_argument(
        "--only-architecture", nargs="+", choices=list(BASE_SAE_ARCHITECTURES),
        default=None,
        help="Restrict the sweep to these architectures. The three --only-* filters "
             "exist so ONE cell can be re-trained at another seed for the cross-seed "
             "criterion, instead of re-running all 30. A filter matching no cell is "
             "refused rather than sweeping nothing.",
    )
    sweep.add_argument(
        "--only-expansion", nargs="+", type=int, choices=list(BASE_SAE_EXPANSIONS),
        default=None, help="Restrict the sweep to these expansions.",
    )
    sweep.add_argument(
        "--only-k", nargs="+", type=int, choices=list(BASE_SAE_K_VALUES),
        default=None, help="Restrict the sweep to these K values.",
    )
    sweep.add_argument("--shard-index", type=int, default=0)
    sweep.add_argument(
        "--n-shards", type=int, default=1,
        help="Round-robin shards of the 30-cell grid, one per GPU, as "
             "run_sae_sweep.sh shards the encoder sweep.",
    )
    sweep.add_argument(
        "--overwrite", action="store_true",
        help="Retrain cells whose reconstruction_metrics.json exists. Off by default, "
             "which is what makes the sweep resumable.",
    )
    sweep.set_defaults(func=stage_sweep, negative_control=False)

    dissolve = sub.add_parser("dissolve", help="Aggregate the sweep and the four criteria.")
    _add_common(dissolve)
    dissolve.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2],
        help="SAE optimiser seeds to look for when computing cross-seed stability.",
    )
    dissolve.add_argument(
        "--reference-seed", type=int, default=DEFAULT_SAE_SEED,
        help=f"The seed best-config selection runs over, default {DEFAULT_SAE_SEED}, "
             "bound to the sweep's --seed default so the two cannot drift. Replicate "
             "seeds inform cross-seed stability and never compete for best config: a "
             "replicate winning on seed noise would de-pair the primary from the null "
             "cell and the causal-patch report built at this seed.",
    )
    dissolve.add_argument(
        "--null-root", type=Path, default=None,
        help=f"Root of the swept random-null arm (the {_NEGATIVE_CONTROL_DIR}/ sibling). "
             "Absent, the random-null criterion is reported as unavailable rather than "
             "silently omitted.",
    )
    dissolve.set_defaults(func=stage_dissolve, negative_control=False)

    patch = sub.add_parser("patch", help="Causal patch at the embedding bottleneck.")
    _add_common(patch)
    _add_forward(patch)
    _add_eval_fold(patch)
    patch.add_argument("--seed", type=int, default=42, help="TabPFN random_state.")
    patch.add_argument(
        "--sae-dir", type=Path, required=True,
        help="The sweep cell directory holding sae_model.npz.",
    )
    patch.add_argument(
        "--patch-features", type=int, nargs="+", default=None,
        help=f"OVERRIDE. By default the criterion patches the top "
             f"{DEFAULT_N_PATCH_FEATURES} features by mean absolute activation over the "
             "held-out queries, sized to match the random controls. Pass explicit "
             "indices only to probe a specific feature; the rule that produced the set "
             "is recorded either way.",
    )
    patch.add_argument(
        "--n-random-controls", type=int, default=DEFAULT_N_PATCH_FEATURES,
        help="Non-dead control features patched under the saturate mode only, matching "
             "run_sae_causal_patching.py's default and its single-mode convention.",
    )
    patch.add_argument("--random-seed", type=int, default=42)
    patch.set_defaults(func=stage_patch, negative_control=False)

    return p


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
