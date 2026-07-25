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

Whole-model base map (``--whole-model-base``). The whole-model attribution code
batches a region's FULL donor roster (``seaad_region_roster`` = every donor with a
pseudobulk ``.pt``), so a map restricted to the EXP-074 scored subset is short by
every donor without a cognitive label (3 of 80 in DFC). A short map is NOT uniformly
loud downstream, which is why this writes the roster whole or refuses to write:

- ``run_loco_zero_out`` defaults a missing donor to NaN
  (``tabpfn_outer_map.get(sid, np.nan)``): silent. ``run_lmo_zero_out`` and
  ``run_coverage_stratified_loco`` carry the identical ``.get(sid, np.nan)``
  composition and are silent the same way.
- ``run_structural_floor`` subscripts ``tabpfn_map[str(s)]``: KeyError.
- the CCC composite path (``src/analysis/resdec_ccc_importance.py``, the
  ``effective_map[sid][0]`` subscript) raises only when the map is non-empty, since
  it is guarded by ``if effective_map:``; the map is populated only when
  ``ResDecLightningModule._tabpfn_enabled``, which requires BOTH
  ``cfg.data.tabpfn_oof_dir`` and ``cfg.data.tabpfn_outer_dir``. With TabPFN
  disabled the composite quietly degrades to residual-only instead of raising.

Every consumer addresses ``tabpfn_outer_fold{f}.npz`` by EXACT filename, so this
region-scoped tree is reachable only through an explicit ``--tabpfn-dir`` /
``--base-oof-dir`` override; no consumer's default path resolves into it.

That exact-filename addressing is also why the sweep marks completeness out of band,
with a ``bracket_status.json`` stamp and an ``.incomplete`` sentinel (see
:func:`transport_regions`): a consumer loading fold 0 through fold 4 by name cannot
tell a complete set from one a dead run left mixed with an earlier run's folds. NO
consumer machine-reads either marker today, so the precedence rule (a sentinel
present means do not trust the directory, whatever else is in it) lives with the
writer. If a consumer is ever taught to gate on the stamp, move that rule up HERE
beside this survey: a reader reaching for the stamp will not think to read
``transport_regions``.

This mode therefore drops the scored-donor filter (``scored_only=False``, labels
may be NaN, which is inert because the TabPFN context is ROSMAP-only) and writes
one map per region under
``<out-dir>/<bracket>/<region>/tabpfn_outer_fold{f}.npz``. The bracket is a PATH
component, so a consumer pointed at one arm cannot silently mix in the other. The
unscoped EXP-074 tree is not written by this mode at all. Passing several regions to
one run shares a single ``build_rosmap_fold_contexts`` build across them: the ROSMAP
context is region-independent, and its ``.pt`` load dominates the non-TabPFN cost.

BUILD-ONLY: the TabPFN fits are the heavy step and are guarded by
``if __name__ == "__main__"``; the core (``transport_region``) is unit-testable
with a monkeypatched regressor factory + ``predict_with_sigma`` (no GPU).
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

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
from src.analysis.replication.transport_metrics import (
    HOME_R2_BASE,
    ceiling,
    report_bracket,
)
from src.analysis.replication.transport_permutation_null import permutation_null
from src.analysis.replication.within_seaad_ceiling import within_seaad_ceiling
from src.analysis.whole_model.inputs import SEAAD_REGIONS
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
DEFAULT_WHOLE_MODEL_OUT_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "whole_model" / "tabpfn_outer"
)
DEFAULT_BRACKETS = ["raw", "light"]

# The ten SEA-AD regions with a built pseudobulk substrate (same set as
# reannotate_seaad.py / build_seaad_pseudobulk.py) now come from the shared roster.
# Used here only as argparse ``choices``, so nothing positional depends on the order.


class FoldContext(NamedTuple):
    """One fold's region-independent TabPFN context.

    ``negative_control`` records whether ``y_ctx`` was scrambled when this context was
    built. It is carried on the context rather than inferred because the scramble
    happens at BUILD time while the output tree is chosen at TRANSPORT time: a
    context and a ``transport_region(negative_control=...)`` that disagree would file
    real-label predictions under ``negative_control/`` (reading as a leak) or
    scrambled ones under the real tree. :func:`transport_region` refuses that pairing.

    ``X_ctx`` / ``y_ctx`` / ``top_k_indices`` are returned read-only (see
    :func:`build_rosmap_fold_contexts`).
    """

    X_ctx: np.ndarray
    y_ctx: np.ndarray
    top_k_indices: np.ndarray
    train_n: int
    negative_control: bool


# The EXP-074 efficacy-transport tree has NO region path component, so two regions
# written there overwrite each other. Only the regions that arm already accepted
# stay addressable without the region-scoped --whole-model-base layout.
_EFFICACY_TRANSPORT_REGIONS = ("DFC", "MTG", "MEC")
# Both base brackets are produced: raw is the primary arm and light the sensitivity
# arm. Stamped beside the maps so that status travels with the artifact instead of
# living only in the run log.
BRACKET_STATUS: dict[str, dict[str, str]] = {
    "raw": {
        "status": "PRIMARY",
        "definition": (
            "structural + distributional transfer; the cross-cohort assay-scale "
            "offset is left in place"
        ),
    },
    "light": {
        "status": "SENSITIVITY",
        "definition": (
            "per-cohort z-score with SEPARATE scalers; isolates the structural "
            "transfer by removing the cross-cohort assay-scale offset"
        ),
    },
}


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
    scored_only: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Assemble the SEA-AD query = (flat features, donor ids, aligned outcome).

    Loads every donor with a pseudobulk ``.pt`` in the region, verifies them on
    the 4785 checkpoint panel (Phase-1 loader build-gate), and aligns the
    transported ``outcome`` via the ``SeaadCohort`` adapter.

    ``scored_only=True`` (default) keeps ONLY donors with a finite outcome, the
    scored estimand of the efficacy-transport arm (see the module docstring).
    ``scored_only=False`` keeps the FULL region roster (the whole-model base map;
    the returned outcome then carries NaN for unlabelled donors). The transport
    itself is label-free on the SEA-AD side (the TabPFN context is ROSMAP-only),
    so an unlabelled donor still receives a well-defined base prediction.

    Raises
    ------
    FileNotFoundError
        If the region pseudobulk directory holds no ``.pt`` files.
    ValueError
        If ``scored_only`` and NO donor has a finite outcome (nothing to score).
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
        "SEA-AD %s query: %d/%d donors carry a finite %s outcome%s",
        region, n_scored, len(donor_ids), outcome,
        " (scored set: the rest are dropped)" if scored_only
        else " (full roster: unlabelled donors are kept)",
    )
    if not scored_only:
        return flatten_to_feature_set_A(array), list(donor_ids), y_all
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


def bracket_output_dir(
    out_dir: Path, bracket: str, region: str | None, negative_control: bool
) -> Path:
    """The directory one bracket's maps are written to.

    Single source of truth for the layout, so the sentinel/stamp writer in
    :func:`transport_regions` cannot drift from the map writer in
    :func:`transport_region`. ``region=None`` gives the unscoped
    ``out_dir/<bracket>/`` that the EXP-074 arm reads; a region appends
    ``/<region>``; the negative control nests the whole tree under
    ``negative_control/`` so it can never overwrite the real transport.
    """
    root = Path(out_dir) / "negative_control" if negative_control else Path(out_dir)
    return root / bracket if region is None else root / bracket / region


def assert_context_control_matches(
    fold_contexts: list[FoldContext], negative_control: bool
) -> None:
    """Raise unless the contexts' scramble state matches the requested output tree.

    The scramble is baked in at BUILD time while the tree is chosen at TRANSPORT
    time, so a mismatch would file real-label predictions under ``negative_control/``
    (where they read as a leak) or scrambled ones under the real tree. Callers that
    create directories before transporting must call this FIRST, so a mismatch does
    not leave empty sentinelled directories behind.

    An EMPTY context carries no scramble state to disagree about, so this returns
    quietly rather than reporting the empty set as a control mismatch. The emptiness
    is :func:`transport_region`'s to report, which it does with the accurate "no fold
    to transport" message; a caller debugging a truncated ``splits.json`` must not be
    pointed at the negative control instead.
    """
    if not fold_contexts:
        return
    ctx_control = {c.negative_control for c in fold_contexts}
    if ctx_control != {negative_control}:
        raise ValueError(
            f"fold_contexts were built with negative_control={sorted(ctx_control)} "
            f"but the transport was requested with negative_control={negative_control}; "
            "the label scramble and the output tree must agree"
        )


def build_rosmap_fold_contexts(
    *,
    splits: dict,
    rosmap_precomputed_dir: Path,
    rosmap_metadata_csv: Path,
    top_k_dir: Path,
    top_k: int,
    seed: int = 42,
    target_col: str = "cogn_global",
    feature_set: str = _FEATURE_SET,
    negative_control: bool = False,
) -> list[FoldContext]:
    """Build the per-fold ROSMAP TabPFN context, ONCE, for any number of regions.

    Per fold ``f``: read ``splits["folds"][f]["train"]`` (ROSMAP context ids), load
    their flat features + ``target_col`` targets, drop context ids missing either
    (``filter_usable_subjects``), and select the fold's top-k columns. Returns one
    five-field :class:`FoldContext` per fold (``X_ctx``, ``y_ctx``,
    ``top_k_indices``, ``train_n``, ``negative_control``). Construct that class
    rather than a bare tuple: :func:`transport_region` reads ``negative_control``
    off it to check the scramble against the output tree.

    Nothing here depends on the SEA-AD query, so a multi-region sweep builds this
    once and reuses it: the ROSMAP ``.pt`` load is the dominant non-TabPFN cost and
    rebuilding it per region is pure waste.

    ``negative_control`` shuffles ``y_ctx`` with ``seed + fold_idx`` here rather than
    downstream, so the control's scramble is a property of the context, identical for
    every region that shares it, and is recorded on the returned
    :class:`FoldContext`.
    """
    contexts: list[FoldContext] = []
    for fold_idx in range(len(splits["folds"])):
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
            # Shuffle the context labels so the fitted map is broken; the transported
            # prediction must then be ~0 on SEA-AD. Seed = seed + fold_idx so the five
            # folds get INDEPENDENT scrambles (deterministic, but not the identical
            # permutation pattern each fold).
            y_ctx = np.random.default_rng(seed + fold_idx).permutation(y_ctx)

        top_k_path = top_k_filename(Path(top_k_dir), top_k, fold_idx, feature_set)
        indices = np.asarray(
            load_validated_top_k(top_k_path, X_ctx_full.shape[1], feature_set)
        )
        X_ctx_topk = select_top_k(X_ctx_full, indices)
        # A multi-region sweep hands these SAME arrays to every region, so an
        # in-place write would corrupt the later regions without a trace. Freezing
        # them is a NUMPY-LEVEL tripwire: it makes such a write raise immediately.
        # It is NOT a hardware guarantee, because torch.from_numpy / torch.as_tensor
        # do not honour the flag (they return a writable tensor over the same
        # buffer, with a UserWarning). What actually rules out aliasing is that
        # TabPFN copies both arrays before any transform (tabpfn
        # preprocessing/transform.py `X_train.copy()` / `y_train.copy()`,
        # preprocessing/pipeline_interface.py `X.copy()`, preprocessing/clean.py
        # `astype`), so our buffers are never handed to a tensor at all.
        X_ctx_topk.flags.writeable = False
        y_ctx.flags.writeable = False
        indices.flags.writeable = False
        contexts.append(
            FoldContext(
                X_ctx=X_ctx_topk,
                y_ctx=y_ctx,
                top_k_indices=indices,
                train_n=len(kept_ids),
                negative_control=negative_control,
            )
        )
    return contexts


def transport_region(
    *,
    splits: dict | None = None,
    rosmap_precomputed_dir: Path | None = None,
    rosmap_metadata_csv: Path | None = None,
    top_k_dir: Path | None = None,
    top_k: int | None = None,
    fold_contexts: list[FoldContext] | None = None,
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
    region: str | None = None,
) -> dict:
    """Run the 5-fold base transport for a region over the requested brackets.

    The ROSMAP context is built by :func:`build_rosmap_fold_contexts` (per fold: the
    fold's train ids, their flat features + ``target_col`` targets, the usable-subject
    drop, and the fold's top-k column select). It is both bracket- and
    region-INDEPENDENT. Supply ``fold_contexts`` to reuse one build across regions;
    leave it None and this builds its own from ``splits`` + the ROSMAP paths, which is
    the single-region behaviour. Either way each fold's context is selected once and
    every bracket re-runs only ``transport_one_fold`` (standardize + fit + predict) on
    it. The fold's top-k indices then select the SAME columns on the fixed SEA-AD
    query, once per fold. The 5 fold predictions are averaged per donor for the
    ensemble.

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
    real transport; with ``negative_control=False`` the tree carries no
    ``negative_control/`` level at all.
    A deep negative control is out of scope: the frozen encoder never saw SEA-AD (so
    it cannot leak SEA-AD labels) and a shuffled-cognition deep control would need a
    GPU retrain (a different model).

    ``region`` (whole-model base map) appends a region component INSIDE the bracket
    directory, ``out_dir/<bracket>/<region>/``, so the ten regions do not overwrite
    one another and a consumer pointed at one bracket cannot mix in the other. When
    None the layout is the unscoped ``out_dir/<bracket>/`` that the EXP-074
    efficacy-transport arm reads.
    """
    factory = build_regressor if regressor_factory is None else regressor_factory
    n_query = len(query_donor_ids)
    supplied_contexts = fold_contexts is not None
    if n_query == 0:
        # A consumer looks the base up per donor and defaults a miss to NaN, so an
        # empty map poisons its scores silently. Refuse before anything is written.
        raise ValueError(
            "no query donor to transport; refusing to write an empty base map"
        )
    if fold_contexts is None:
        if (
            splits is None
            or rosmap_precomputed_dir is None
            or rosmap_metadata_csv is None
            or top_k_dir is None
            or top_k is None
        ):
            raise ValueError(
                "transport_region needs `splits` plus the ROSMAP context sources "
                "(precomputed dir, metadata csv, top-k dir, top-k) to build the fold "
                "context, or a prebuilt `fold_contexts`"
            )
        fold_contexts = build_rosmap_fold_contexts(
            splits=splits,
            rosmap_precomputed_dir=rosmap_precomputed_dir,
            rosmap_metadata_csv=rosmap_metadata_csv,
            top_k_dir=top_k_dir,
            top_k=top_k,
            seed=seed,
            target_col=target_col,
            feature_set=feature_set,
            negative_control=negative_control,
        )
    n_folds = len(fold_contexts)
    if n_folds == 0:
        raise ValueError(
            "fold context is empty; there is no fold to transport (an empty context "
            "would write an all-NaN ensemble)"
        )
    if supplied_contexts and splits is not None and len(splits["folds"]) != n_folds:
        raise ValueError(
            f"splits carries {len(splits['folds'])} folds but fold_contexts carries "
            f"{n_folds}; they describe different fold sets"
        )
    assert_context_control_matches(fold_contexts, negative_control)

    # Region-dependent, bracket-independent: the fold's top-k columns on THIS
    # region's query, selected once per fold and reused by every bracket.
    fold_cache = [
        (c.X_ctx, c.y_ctx, select_top_k(query_flat, c.top_k_indices), c.train_n)
        for c in fold_contexts
    ]

    summary: dict[str, dict] = {}
    for bracket in brackets:
        bracket_dir = bracket_output_dir(out_dir, bracket, region, negative_control)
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
            "[%s] wrote %d per-fold NPZs + ensemble.npz (%d query donors) -> %s",
            bracket, n_folds, n_query, bracket_dir,
        )
        summary[bracket] = {
            "n_query": n_query,
            "n_folds": n_folds,
            "fold_train_n": fold_train_n,
            "out_dir": str(bracket_dir),
        }

    return summary


def preflight_region_rosters(
    config_path: str | Path, regions: list[str], root: Path | None = None
) -> dict[str, list[str]]:
    """Resolve every requested region's donor roster BEFORE the first write.

    A multi-region sweep writes region by region, so a region with no pseudobulk
    would otherwise surface only after the earlier regions were already on disk,
    leaving a part-written tree with no record of where it stopped. This globs each
    roster up front and raises on the first empty one.

    Returns ``{region: sorted donor ids}``. The IDENTITIES, not just the counts: the
    real SEA-AD rosters collide on size (43/43/43/84/81/34/40/43/41), so a
    count-only check would pass a sweep that wrote one region's donors into every
    region's map.
    """
    rosters: dict[str, list[str]] = {}
    for region in regions:
        pseudobulk_dir, _gene_names_npy = _resolve_seaad_pseudobulk_paths(
            config_path, region, root=root
        )
        donor_ids = sorted(p.stem for p in Path(pseudobulk_dir).glob("*.pt"))
        if not donor_ids:
            raise FileNotFoundError(
                f"no per-donor .pt files for region {region!r} in {pseudobulk_dir}; "
                "refusing to start a sweep that would stop part-written"
            )
        rosters[region] = donor_ids
    logger.info(
        "pre-flight rosters (donors per region): %s",
        {r: len(ids) for r, ids in rosters.items()},
    )
    return rosters


def _write_bracket_status(
    bracket_dir: Path,
    bracket: str,
    region: str,
    *,
    outcome: str,
    n_donors: int,
    n_folds: int,
) -> None:
    """Stamp what this bracket directory holds, beside its maps.

    Carries run identity (a UTC completion timestamp) and the shape of the map set
    (donors, folds, outcome) as well as the arm's status. Without the run identity a
    region completed by an earlier run is indistinguishable from one a later run
    left half-written, since every consumer addresses ``tabpfn_outer_fold{f}.npz`` by
    exact filename and a mixed-run fold set would read as valid. Written after the
    maps and immediately BEFORE :func:`transport_regions` removes the
    ``.incomplete`` sentinel it dropped ahead of the first write, so the stamp
    appearing without a sentinel beside it is what marks the set complete.
    """
    payload = {
        "region": region,
        "bracket": bracket,
        **BRACKET_STATUS[bracket],
        "outcome": outcome,
        "n_donors": n_donors,
        "n_folds": n_folds,
        "completed_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
    }
    (bracket_dir / "bracket_status.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )


def transport_regions(
    *,
    regions: list[str],
    config_path: str | Path,
    outcome: str,
    fold_contexts: list[FoldContext],
    brackets: list[str],
    out_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    regressor_factory=None,
    negative_control: bool = False,
    rosters: dict[str, list[str]] | None = None,
    root: Path | None = None,
) -> dict[str, dict]:
    """Transport ONE shared ROSMAP fold context onto several SEA-AD regions.

    The whole-model base-map driver. Each region contributes only its own query
    (``build_seaad_query(..., scored_only=False)``, the FULL donor roster) and its own
    ``out_dir/<bracket>/<region>/`` tree; the ROSMAP context that ``fold_contexts``
    carries is identical for all of them, which is the point of taking it as an
    argument rather than rebuilding it per region.

    Every roster is resolved up front (:func:`preflight_region_rosters`, or supplied
    via ``rosters`` when the caller hoisted it) so a missing region stops the sweep
    before anything is written. Each region's realised query is then checked back
    against that roster BY DONOR ID, not by count: the real SEA-AD rosters collide on
    size, so a count-only check would accept a sweep that wrote one region's donors
    into every region's map.

    Each region's bracket directories get a ``.incomplete`` sentinel before the first
    write, removed only once that region's maps and its status stamp are complete, so
    a sweep that dies part-way cannot leave a region that reads as finished. A
    sentinel present means DO NOT TRUST this directory, whatever else it holds. Two
    sweeps writing the SAME tree concurrently are not supported: they would race on
    that sentinel.

    Sentinel granularity is per REGION, not per bracket, despite living in the bracket
    directories. All of a region's brackets are sentinelled up front and unsentinelled
    together, while ``transport_region`` fills raw completely before starting light. So
    a death during light leaves raw holding a complete, correct, single-run set that
    still reads INCOMPLETE. That is the conservative direction and it costs ~5
    redundant fits on the re-run; do NOT read it as raw being independently resumable.

    Returns ``{region: per-bracket summary}``.
    """
    # Both checks run before ANY directory is created, so a rejected sweep leaves no
    # empty sentinelled region behind.
    assert_context_control_matches(fold_contexts, negative_control)
    if rosters is None:
        rosters = preflight_region_rosters(config_path, regions, root=root)
    missing_rosters = [r for r in regions if r not in rosters]
    if missing_rosters:
        raise ValueError(f"no pre-flight roster for region(s) {missing_rosters}")

    summaries: dict[str, dict] = {}
    for region in regions:
        query_flat, query_donor_ids, y_true = build_seaad_query(
            config_path, region, outcome, root=root, scored_only=False
        )
        roster = rosters[region]
        if len(query_donor_ids) != len(roster) or set(query_donor_ids) != set(roster):
            raise ValueError(
                f"region {region!r} query does not cover its pseudobulk roster "
                f"({len(query_donor_ids)} query donors vs {len(roster)} on disk; "
                f"missing={sorted(set(roster) - set(query_donor_ids))[:5]}, "
                f"unexpected={sorted(set(query_donor_ids) - set(roster))[:5]}); the "
                "whole-model base map must cover the FULL roster"
            )

        bracket_dirs = {
            b: bracket_output_dir(out_dir, b, region, negative_control)
            for b in brackets
        }
        started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        for bracket_dir in bracket_dirs.values():
            bracket_dir.mkdir(parents=True, exist_ok=True)
            # Drop any earlier run's completion stamp as the sentinel goes down, so a
            # directory can never assert both "completed at T1" and "in progress
            # since T2" with no stated precedence between them.
            (bracket_dir / "bracket_status.json").unlink(missing_ok=True)
            (bracket_dir / ".incomplete").write_text(f"started {started}\n")

        summaries[region] = transport_region(
            fold_contexts=fold_contexts,
            query_flat=query_flat,
            query_donor_ids=query_donor_ids,
            y_true=y_true,
            brackets=brackets,
            out_dir=out_dir,
            seed=seed,
            device=device,
            regressor_factory=regressor_factory,
            negative_control=negative_control,
            region=region,
        )

        for bracket, block in summaries[region].items():
            bracket_dir = bracket_dirs[bracket]
            _write_bracket_status(
                bracket_dir, bracket, region,
                outcome=outcome,
                n_donors=int(block["n_query"]),
                n_folds=int(block["n_folds"]),
            )
            # missing_ok: losing the sentinel to an operator cleanup must not abort
            # the regions still queued behind this one, when this one just succeeded.
            (bracket_dir / ".incomplete").unlink(missing_ok=True)
    return summaries


def _json_default(o):
    """JSON encoder shim for numpy scalars/arrays (mirrors make_replication_report)."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)!r}")


def run_within_seaad_ceiling_reference(
    *,
    query_flat: np.ndarray,
    y_true: np.ndarray,
    top_k_dir: Path,
    top_k: int,
    out_path: Path,
    feature_set: str = _FEATURE_SET,
    k: int = 5,
    seed: int = 0,
    device: str = "cpu",
    regressor_factory=None,
) -> dict:
    """Produce the within-SEA-AD predictability ceiling json (Task 3.5 reference).

    Loads the ROSMAP fold-0 top-2000 flat indices (fixed panel for panel-consistency
    with the base transport, design v3 section 5.4) and runs
    :func:`within_seaad_ceiling` on the SEA-AD query, writing the result json that the
    base-arm report READS. Heavy TabPFN step (run in tmux by the operator).
    """
    top_k_path = top_k_filename(Path(top_k_dir), top_k, 0, feature_set)
    indices = load_validated_top_k(top_k_path, query_flat.shape[1], feature_set)
    result = within_seaad_ceiling(
        query_flat, y_true, indices,
        k=k, seed=seed, device=device, regressor_factory=regressor_factory,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, allow_nan=True, default=_json_default) + "\n"
    )
    logger.info(
        "Wrote within-SEA-AD ceiling -> %s (k=%d, n_donors=%d)",
        out_path, k, result["n_donors"],
    )
    return result


def build_base_report(
    *,
    base_dir: Path,
    home_r2: float = HOME_R2_BASE,
    brackets: list[str] | tuple[str, ...] = ("raw", "light"),
    within_seaad_ceiling_path: Path | None = None,
    n_perm: int = 2000,
    perm_seed: int = 0,
    n_boot: int = 2000,
    boot_seed: int = 0,
    out_path: Path | None = None,
) -> dict:
    """Assemble the base-arm transport report over the ensembles + the 4 references.

    PURE AGGREGATION over separately-produced artifacts: it READS the per-bracket
    ensemble (``base_dir/<bracket>/ensemble.npz``), the negative-control ensemble
    (``base_dir/negative_control/<bracket>/ensemble.npz``), and the within-SEA-AD
    ceiling json, and computes the permutation null on the ensemble pred/y on CPU. It
    does NOT recompute the heavy TabPFN references (negative control, within-SEA-AD
    ceiling); those are produced upstream (Task 3.3, Task 3.5).

    Per bracket in ``brackets`` it emits, ordered to encode the design's reporting
    priority (Spearman PRIMARY, design section 4):
      - ``metrics``: the Task-2.4 ``report_bracket`` block (n, Spearman + CI,
        CV-recalibrated R^2 + CI, zero-shot R^2, ceiling fraction).
      - ``ceiling``: the soft ceiling reference on the zero-shot R^2 (Task 3.1); its
        fraction is NaN unless zero-shot R^2 > 0 (straight reporting).
      - ``permutation_null``: the add-one p-values on Spearman + zero-shot R^2 +
        CV-recalibrated R^2 (Task 3.2), computed on the ensemble here.
      - ``negative_control``: the ``report_bracket`` block on the shuffled-label
        control ensemble (Task 3.3), or null when that ensemble is absent.
      - ``within_seaad_ceiling``: the SEA-AD-native ceiling json (Task 3.5), or null.

    Straight reporting: no naked single R^2, both brackets present, NO pass/fail
    verdict field (CI-first).
    """
    base_dir = Path(base_dir)
    if within_seaad_ceiling_path is None:
        within_seaad_ceiling_path = base_dir / "within_seaad_ceiling.json"
    wsc_path = Path(within_seaad_ceiling_path)
    within_ceiling = None
    if wsc_path.exists():
        within_ceiling = json.loads(wsc_path.read_text())
    else:
        logger.warning(
            "within-SEA-AD ceiling json not found at %s; recorded as null", wsc_path
        )

    bracket_blocks: "OrderedDict[str, object]" = OrderedDict()
    for bracket in brackets:
        bracket_dir = bracket_output_dir(base_dir, bracket, None, False)
        ens = np.load(bracket_dir / "ensemble.npz", allow_pickle=True)
        pred, y = ens["y_tabpfn"], ens["y_true"]

        metrics = report_bracket(pred, y, home_r2=home_r2, n_boot=n_boot, seed=boot_seed)
        soft_ceiling = ceiling(metrics["zero_shot_r2"], home_r2)
        pn = permutation_null(pred, y, n=n_perm, seed=perm_seed)
        perm_block = OrderedDict(
            [
                ("spearman_obs", pn["spearman_obs"]),
                ("spearman_p", pn["spearman_p"]),
                ("cv_recal_r2_obs", pn["cv_recal_r2_obs"]),
                ("cv_recal_r2_p", pn["cv_recal_r2_p"]),
                ("zero_shot_r2_obs", pn["zero_shot_r2_obs"]),
                ("zero_shot_r2_p", pn["zero_shot_r2_p"]),
                ("n_perm", pn["n_perm"]),
            ]
        )

        nc_path = (
            bracket_output_dir(base_dir, bracket, None, True) / "ensemble.npz"
        )
        negative_control = None
        if nc_path.exists():
            nc = np.load(nc_path, allow_pickle=True)
            negative_control = report_bracket(
                nc["y_tabpfn"], nc["y_true"], home_r2=home_r2,
                n_boot=n_boot, seed=boot_seed,
            )
        else:
            logger.warning(
                "negative-control ensemble not found at %s; recorded as null", nc_path
            )

        bracket_blocks[bracket] = OrderedDict(
            [
                ("metrics", metrics),
                ("ceiling", soft_ceiling),
                ("permutation_null", perm_block),
                ("negative_control", negative_control),
                ("within_seaad_ceiling", within_ceiling),
            ]
        )

    report: "OrderedDict[str, object]" = OrderedDict(
        [
            ("arm", "base"),
            ("primary_metric", "spearman"),
            ("home_r2", home_r2),
            ("brackets", bracket_blocks),
        ]
    )
    out_path = base_dir / "report.json" if out_path is None else Path(out_path)
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=True, default=_json_default) + "\n"
    )
    logger.info(
        "Wrote base-arm transport report -> %s (%d brackets)",
        out_path, len(bracket_blocks),
    )
    return report


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--region",
        nargs="+",
        choices=list(SEAAD_REGIONS),
        default=["DFC"],
        help=(
            "SEA-AD region(s) to transport. Regions outside "
            f"{list(_EFFICACY_TRANSPORT_REGIONS)}, and more than one region per run, "
            "require --whole-model-base, whose output tree is region-scoped (the "
            "efficacy-transport tree is not). Several regions in ONE run share a "
            "single ROSMAP fold-context build."
        ),
    )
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
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            f"Output root. Defaults to {DEFAULT_OUT_DIR}, or "
            f"{DEFAULT_WHOLE_MODEL_OUT_DIR} under --whole-model-base."
        ),
    )
    parser.add_argument(
        "--whole-model-base",
        action="store_true",
        default=False,
        help=(
            "Produce the whole-model per-region base map instead of the "
            "efficacy-transport artifact: score the region's FULL donor roster (no "
            "scored-donor filter, so every donor the attribution drivers batch is "
            "keyed) and write to <out-dir>/<bracket>/<region>/. Transport only; "
            "incompatible with --within-seaad-ceiling / --report."
        ),
    )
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
    parser.add_argument(
        "--within-seaad-ceiling",
        action="store_true",
        default=False,
        help=(
            "Produce the within-SEA-AD predictability ceiling json (Task 3.5 "
            "reference), a heavy within-SEA-AD k-fold TabPFN run on the ROSMAP fold-0 "
            "top-2000 panel. Writes out-dir/within_seaad_ceiling.json."
        ),
    )
    parser.add_argument(
        "--report",
        action="store_true",
        default=False,
        help=(
            "Assemble the base-arm report.json by aggregating the ensembles + the four "
            "references (reads artifacts; computes the permutation null on CPU). Run "
            "after the transport, negative control, and within-SEA-AD ceiling exist."
        ),
    )
    parser.add_argument("--k", type=int, default=5, help="within-SEA-AD ceiling folds")
    parser.add_argument(
        "--n-perm", type=int, default=2000, help="report permutation-null draws"
    )
    parser.add_argument(
        "--n-boot", type=int, default=2000, help="report bootstrap draws"
    )
    args = parser.parse_args(argv)

    if args.whole_model_base and (args.within_seaad_ceiling or args.report):
        parser.error(
            "--whole-model-base is transport-only: its full-roster query carries NaN "
            "labels for unscored donors, which --within-seaad-ceiling / --report "
            "would silently propagate into their metrics"
        )
    if not args.whole_model_base:
        unscoped = [r for r in args.region if r not in _EFFICACY_TRANSPORT_REGIONS]
        if unscoped or len(args.region) > 1:
            parser.error(
                f"--region {args.region} needs --whole-model-base: the "
                "efficacy-transport tree has no region path component, so this run "
                f"would overwrite the {list(_EFFICACY_TRANSPORT_REGIONS)} artifacts"
            )
    if args.out_dir is None:
        args.out_dir = (
            DEFAULT_WHOLE_MODEL_OUT_DIR if args.whole_model_base else DEFAULT_OUT_DIR
        )

    # --report is pure aggregation over existing artifacts: no TabPFN, no query build.
    if args.report:
        report = build_base_report(
            base_dir=args.out_dir,
            home_r2=HOME_R2_BASE,
            brackets=list(args.brackets),
            n_perm=args.n_perm,
            n_boot=args.n_boot,
        )
        logger.info("Base-arm report done: %d brackets", len(report["brackets"]))
        return report

    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s (TabPFN model_version=V2_6)", device)

    if args.whole_model_base:
        # Pre-flight FIRST: a mistyped or unbuilt region fails in milliseconds
        # instead of after the ~75 s fold-context build. Nothing is written either
        # way, so hoisting it costs nothing and only moves the failure earlier.
        rosters = preflight_region_rosters(args.config, list(args.region))
        # One ROSMAP fold-context build shared by every region in this run.
        summaries = transport_regions(
            regions=list(args.region),
            config_path=args.config,
            outcome=args.outcome,
            rosters=rosters,
            fold_contexts=build_rosmap_fold_contexts(
                splits=load_splits(args.splits_path),
                rosmap_precomputed_dir=args.precomputed_dir,
                rosmap_metadata_csv=args.metadata_csv,
                top_k_dir=args.top_k_dir,
                top_k=args.top_k,
                seed=args.seed,
                negative_control=args.negative_control,
            ),
            brackets=args.brackets,
            out_dir=args.out_dir,
            seed=args.seed,
            device=device,
            negative_control=args.negative_control,
        )
        logger.info(
            "Whole-model base map done (regions=%s, negative_control=%s): %s",
            list(args.region), args.negative_control, summaries,
        )
        return summaries

    # Single-region arm: writes the unscoped EXP-074 efficacy-transport tree.
    region = args.region[0]
    query_flat, query_donor_ids, y_true = build_seaad_query(
        args.config, region, args.outcome
    )

    if args.within_seaad_ceiling:
        result = run_within_seaad_ceiling_reference(
            query_flat=query_flat,
            y_true=y_true,
            top_k_dir=args.top_k_dir,
            top_k=args.top_k,
            out_path=args.out_dir / "within_seaad_ceiling.json",
            k=args.k,
            seed=args.seed,
            device=device,
        )
        logger.info(
            "Within-SEA-AD ceiling done (region=%s, k=%d, n=%d)",
            region, args.k, result["n_donors"],
        )
        return result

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
        region, args.negative_control, summary,
    )
    return summary


if __name__ == "__main__":
    main()
