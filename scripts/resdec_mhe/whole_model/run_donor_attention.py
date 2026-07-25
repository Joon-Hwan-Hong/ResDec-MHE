"""In-context donor attention driver (base-internal native space, Task B1, P3).

Opens up the TabPFN base of the deployed composite ``y_hat = y_base + f_hat_1``. Every
other attribution layer in this package attributes ``f_hat_1``; this one recovers which
ROSMAP CONTEXT donors the frozen in-context model attends to when it predicts a query
donor, by recomputing ``softmax(QK^T / sqrt(d))`` from the hooked sample-axis attention
(``tabpfn_v2_6.py:403 per_column_attention_between_cells``) of the deployed ``V2_6``
architecture. The maths, the mask and the aggregation live in
``src/analysis/whole_model/donor_attention.py``.

Per fold the ROSMAP fold-train is the TabPFN context on BOTH cohorts (P4, matching the
EXP-074 base arm), the regressor is fit ONCE, and the query is scored twice: once
observed and once on the query-shuffle STRUCTURAL FLOOR. Both are reported side by side,
never the observed value alone -- Phase 2's per-CT transport concordance read +0.951 and
dissolved to ~0 once its floor was subtracted.

``--negative-control`` runs the design's RANDOM-MODEL CONTROL (section 6, the
shuffled-ROSMAP-context base clause) instead: the fold's context OUTCOME LABELS are
permuted before the fit and the identical downstream chain then runs, so no context
donor's features correspond to its own outcome while the feature matrix and the label
multiset are both unchanged. It is a SEPARATE invocation writing under its own
``negative_control/`` root, never an extra column inside an observed run, so a control
number can never be read as an observed one. It does not replace the structural floor,
which every run still computes: the floor destroys the QUERY's feature identity, the
control destroys the CONTEXT's feature-to-outcome correspondence. How to read the pair
is stated once, in the ``negative_control_note`` the outputs carry.

Cohort seam (``--cohort`` / ``--region``), matching run_occlusion / run_pathway_gsea:
  * ``rosmap`` (default) -- the 5 folds PARTITION the cohort; each subject is queried in
    the ONE fold where it is validation (out-of-fold), and the per-query readouts are
    CONCATENATED across folds.
  * ``seaad`` (``--region <R>``) -- every ROSMAP-trained fold scores the FULL SEA-AD
    region roster and the per-donor readout is the MEAN over the 5 folds (D12a /
    EXP-074).

Bracket seam (``--base-bracket``, D30/D-open-1): this is the BASE-arm bracket
(``standardize_bracket``: ``raw`` passthrough vs ``light`` per-cohort z-score), NOT the
P13 encoder bracket. ``raw`` is PRIMARY and ``light`` the sensitivity arm; the bracket is
a PATH component so the two arms can never overwrite each other.

ARM SWEEP (D32). Three sub-choices are not pinned by the design and each changes the
reported number, so EVERY value of each is computed and the primary is named, matching
how this project has resolved every other unpinned axis (region-shuffle scheme, base
bracket):
  * ``--column-reduction`` -- TabPFN attends per feature-group COLUMN. ``target``
    (PRIMARY) takes the last column, the one the prediction is read out of
    (``tabpfn_v2_6.py:724``); ``mean`` averages over all columns.
  * ``--donor-mass`` -- the context axis also carries 64 non-donor "thinking rows".
    ``renormalize`` (PRIMARY) rescales the donor block to a distribution, which is what
    makes ``C_q`` a genuine covariate-matched retrieval average; ``raw`` keeps its
    sub-unit mass. The discarded thinking-row mass is reported under BOTH.
  * ``--rollout-alpha`` -- residual ratio of the ROLLOUT view, ``A_hat = A + alpha*I``
    applied per layer (the Abnar-Zuidema product of augmented terms; this is NOT the
    house accumulator recursion at ``attention_attribution.py:23``, which adds alpha*I to
    the running product once per step -- see the ROLLOUT_ALPHAS note in
    ``donor_attention.py``). ``1.0`` (PRIMARY) is the equal-weight point: ``tabpfn_v2_6
    .py:483`` adds the residual UNWEIGHTED (``x + Attn(x)``), so attention and residual
    enter the sum equally, which is ``A + I``, row-normalising to 0.5A + 0.5I. That is
    the STANDARD ROLLOUT SIMPLIFICATION rather than an exact architectural consequence,
    because the add is immediately followed by post-norm RMSNorm (``:489-495``) which
    rescales the sum. ``0.0`` (no residual) and ``0.5`` are sensitivity arms. Affects the
    ROLLOUT view ONLY -- the last-layer view is alpha-invariant by construction.

All three flags are REQUIRED with no default (so no one runs an arm unknowingly) and all
accept SEVERAL values, so one invocation sweeps the full 2 x 2 x 3 = 12-arm grid. The
sweep is free in model compute: the column reductions are two reads of one streamed
accumulator, the alphas share the streamed per-layer matrices (only the cheap [N, N]
composition repeats) and the donor-mass modes are pure post-processing, so 12 arms cost
the same two forwards per fold as 1. Each arm writes to its OWN directory
``<root>/column_<reduction>/donor_mass_<mode>/alpha_<alpha>/``, so two arms can never
overwrite each other (D30's bracket-in-path rule), and every payload carries its own
``arm``, the ``primary_arm``, and an ``is_primary_arm`` flag. The PRIMARY arm path is
``column_target/donor_mass_renormalize/alpha_1.0``.

These methods have no cached reference and are G1-EXEMPT: correctness rests on the
recompute invariants (softmax normalisation, causal mask, multi-query key head, rollout
order) unit-tested in ``tests/unit/analysis/whole_model/test_donor_attention.py``, on
the runtime roster invariants asserted here, and on the structural floor. Do NOT expect
a >= 0.99 reproduction anchor.

Outputs, PER ARM. Written atomically (``.tmp`` + ``os.replace``) and guarded by a
``sweep_manifest.json`` that is written LAST, so a partial run is detectable rather than
silently mixed with an earlier one; per-fold checkpoints under ``_fold_checkpoints/``
let a re-run resume instead of repeating completed folds. A root whose manifest lists
arms outside the current sweep is refused unless ``--overwrite``.
  * ``<root>/column_<reduction>/donor_mass_<mode>/alpha_<alpha>/donor_attention.npz``
    -- subject_ids,
    y_q, the hooked base prediction, and per-view per-query C_q (observed AND floor),
    entropy, effective #donors and donor mass.
  * ``<root>/column_<reduction>/donor_mass_<mode>/alpha_<alpha>/donor_attention.json``
    -- the
    Spearman(C_q, y_q) readout beside its query-shuffle floor and their difference, the
    supporting per-donor influence and peakedness, the per-estimator consistency
    diagnostic, the arm identity + primary-arm marker, and provenance.

Usage (ROSMAP, full 12-arm sweep; the controller runs the heavy GPU job in tmux):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_donor_attention.py \\
        --cohort rosmap \\
        --column-reduction target mean --donor-mass renormalize raw \\
        --rollout-alpha 0.0 0.5 1.0 \\
        --metadata-path data/metadata_ROSMAP \\
        --precomputed-dir data/precomputed
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.replication.base_transport import select_top_k, standardize_bracket
from src.analysis.whole_model.donor_attention import (
    ATTENTION_VIEWS,
    COLUMN_REDUCTIONS,
    DONOR_MASS_MODES,
    LAST_LAYER,
    PRIMARY_ARM,
    ROLLOUT,
    ROLLOUT_ALPHAS,
    attention_peakedness,
    average_over_estimators,
    covariate_matched_retrieval,
    donor_influence,
    estimator_consistency,
    extract_donor_attention,
    permute_context_labels,
    query_row_dispersion,
    shuffle_query_features,
    slice_donor_block,
)
from src.analysis.whole_model.fold_ensemble import average_over_folds
from src.analysis.whole_model.transport_concordance import concordance_detail, input_driven
from src.data.feature_loaders import load_flat_features, load_targets
from src.data.splits import load_splits
from src.utils.provenance import git_sha

from scripts.resdec_mhe.resilience_ops.run_base_transport import build_seaad_query
from scripts.resdec_mhe.tabpfn._helpers import (
    build_regressor,
    filter_usable_subjects,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k

logger = logging.getLogger("run_donor_attention")

_FEATURE_SET = "A"
_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# BASE-arm brackets (standardize_bracket), NOT the P13 encoder brackets. raw = PRIMARY.
_BASE_BRACKETS = ("raw", "light")

# Context covariates the retrieval estimand is computed against, PINNED by design
# section 5.5 and not user-extensible: cogn_global is the PRIMARY ("does the model
# retrieve cognition-similar exemplars") and gpath is the supporting pathology-side
# readout named in the same section. Both are CONTEXT-side (ROSMAP) covariates under
# either cohort, because the TabPFN context is always the ROSMAP fold-train.
#
# The PRIMARY is a named constant, NOT the first entry of the CLI list: reading it off
# list order would let a user silently redefine the pinned estimand by reordering
# --context-covariates.
_PINNED_CONTEXT_COVARIATES = ("cogn_global", "gpath")
_PRIMARY_CONTEXT_COVARIATE = "cogn_global"

_ROSMAP_OUT_ROOT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/donor_attention"
)
_SEAAD_OUT_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/donor_attention"
)

# The random-model control is a PATH component, like the bracket and the arm: a control
# run and an observed run of the same cohort/bracket must be able to coexist, and
# neither may land where the other's consumer looks for it.
_NEGATIVE_CONTROL_DIR = "negative_control"

_SCORING = (
    "In-context donor attention of the frozen TabPFN V2_6 base. The sample-axis "
    "AlongColumnAttention is hooked per layer and softmax(QK^T/sqrt(d)) is recomputed "
    "from the q/k projections, mirroring the train/test causal mask (a query row can "
    "place no mass on another query row) and the test-row multi-query optimisation "
    "(every query head attends to key head 0). Heads are MEAN-reduced; BOTH the "
    "last-layer attention and the attention-rollout (ordered product of the per-layer "
    "head-averaged matrices, later layer on the left) are reported. The per-donor "
    "attention is averaged over the 8 estimators, with a per-estimator-pair consistency "
    "diagnostic alongside. PRIMARY estimand: covariate-matched retrieval "
    "C_q = sum_d a_q(d) cogn(d), read out as Spearman(C_q, y_q). SUPPORTING: per-donor "
    "influence (attention received, meaned over queries) and retrieval peakedness "
    "(entropy / effective #donors). Every observed value is reported against its "
    "query-shuffle STRUCTURAL FLOOR (the query feature axis permuted within each donor "
    "row, value multiset preserved, donor axis untouched) and their difference."
)

_FLOOR_CAVEAT = (
    "Report C_q ONLY against its floor. In Phase 2 the per-CT transport concordance read "
    "Spearman +0.951 and its input-driven residual (observed minus structural floor) was "
    "-0.012, i.e. the apparent signal was structural bias of the frozen model rather than "
    "input-driven. A bare Spearman(C_q, y_q) is therefore not interpretable; "
    "input_driven = observed - floor is the reportable quantity. SECOND, specific to the "
    "ROLLOUT view: it is a product of up to 24 row-stochastic matrices with no "
    "renormalisation between layers, so it contracts toward a rank-1 matrix whose rows "
    "are identical across queries. When that happens C_q carries no across-query signal, "
    "yet the rows are not EXACTLY equal, so the Spearman is computed on round-off and is "
    "reported as an ordinary number -- and the floor degenerates the same way, so "
    "input_driven does not rescue it either. The per-view rollout_degeneracy block is the "
    "check: read the MIN over folds of query_row_dispersion, and when it is at round-off "
    "scale (~1e-12 or below) treat that view's number as undefined rather than as a "
    "result. That statistic is measured per fold on the RENORMALISED attention rows, so "
    "it is invariant to both the (1+alpha)^L rollout scale and each fold's own stationary "
    "vector; an absolute deviation, or one pooled across folds, would read healthy on a "
    "fully collapsed PRIMARY arm. The rollout is accumulated in float64 to push the onset "
    "back, which mitigates but cannot remove the contraction."
)

# Emitted INSIDE the peakedness and donor_mass blocks, which behave DIFFERENTLY across
# the two donor_mass arms, so a reader diffing the arms needs both halves stated.
_DONOR_MASS_INVARIANT_NOTE = (
    "donor_mass block: IDENTICAL across the two donor_mass arms BY CONSTRUCTION, so a "
    "diff between the renormalize and raw arms showing no change THERE is expected and is "
    "not evidence the arm flag failed to take effect. slice_donor_block returns the SAME "
    "pre-renormalisation donor_mass under both modes by design, since the discarded "
    "thinking-row mass must be reportable either way. peakedness block: NOT identical "
    "across the arms. attention_peakedness renormalises the donor block to a distribution "
    "internally (entropy is only defined on one), so it is mode-invariant when applied to "
    "a SINGLE matrix; but this driver applies the mode in slice_donor_block PER ESTIMATOR, "
    "before average_over_estimators, and mean-then-normalise is not normalise-then-mean. "
    "entropy / effective_n_donors and their floors therefore differ between the arms, "
    "small in absolute terms but far above float64 round-off, and the same ordering makes "
    "donor_influence arm-dependent as well. The donor_mass axis moves C_q and the "
    "primary_retrieval block most, but donor_mass is the only block it leaves untouched."
)

# Emitted beside the floor caveat in EVERY payload, control or not. The control arm's
# reader needs it because the flag alone would leave a non-zero control looking like a
# failure; the observed arm's reader needs it because it is what tells them the
# subtraction exists and which run to pair this one with. Written from the observed
# side, since that payload is the one a consumer reaches first.
_NEGATIVE_CONTROL_NOTE = (
    "A negative_control run permutes the fold's CONTEXT OUTCOME LABELS across the "
    "context donors before the fit (np.random.default_rng(seed + fold)), so no donor's "
    "features carry that donor's own outcome; the context feature matrix, the label "
    "multiset and the C_q covariates are all left UNCHANGED. A control C_q can "
    "therefore still track y_q through feature-similarity retrieval alone, so a "
    "NON-ZERO control is EXPECTED and is not a bug. The reportable quantity is observed "
    "minus control, which isolates the context-label channel. That is a DIFFERENT "
    "subtraction from observed minus the query-shuffle floor, which isolates the "
    "query-input channel, and neither substitutes for the other."
)

# Emitted on the LAST_LAYER view, which is byte-identical across the rollout_alpha arms.
_ALPHA_INVARIANT_NOTE = (
    "The last-layer view is IDENTICAL across the rollout_alpha arms BY CONSTRUCTION, so a "
    "diff between alpha arms showing no change in this view is expected and is not "
    "evidence the alpha flag failed to take effect. alpha is the residual ratio of the "
    "ROLLOUT composition (A_hat = A + alpha*I applied to each earlier layer before the "
    "ordered product); the last-layer view is a SINGLE layer's attention, never a "
    "product, so no residual term enters it. Compare alpha arms on the rollout view."
)

# Two design section 5.5 SUPPORTING readouts are cross-run comparisons and cannot be
# produced by a single-cohort run; flagged in the artifact so the omission is explicit.
_DEFERRED_READOUTS_NOTE = (
    "Two design section 5.5 SUPPORTING readouts are NOT in this file and are computed "
    "downstream by the Task B1b comparator once both cohorts' outputs exist: (1) the "
    "per-donor influence CONCORDANCE (Spearman of the attention each ROSMAP context "
    "donor receives, ROSMAP-queries vs SEA-AD-queries, in the shared donor space) and "
    "(2) the retrieval-peakedness DISTRIBUTION comparison (ROSMAP-query vs SEA-AD-query, "
    "the domain-shift signature). This file carries the per-run inputs both need "
    "(views.<view>.donor_influence and views.<view>.peakedness); it does not carry the "
    "cross-run comparison itself."
)

_G1_EXEMPTION = (
    "G1-EXEMPT: donor attention is a NEW method with no cached reference output, so "
    "there is no >=0.99 reproduction anchor to meet and none should be manufactured. "
    "Validation is the unit-tested recompute invariants (softmax normalisation, causal "
    "mask, multi-query key head, rollout order), the runtime roster invariants checked "
    "in this driver, and the structural floor."
)


# --------------------------------------------------------------------------- #
# context / query assembly
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _load_all_rosmap_features(precomputed_dir: Path, subject_ids: tuple[str, ...]) -> dict:
    """Every ROSMAP flat feature vector this run needs, read ONCE.

    The five folds' train/val sets together cover the whole cohort, so reading per fold
    re-loads essentially the same ~1.5 GB five times. The SEA-AD side already hoists its
    roster out of the fold loop; this removes the asymmetry.

    COST: the cache is held for the PROCESS LIFETIME (~300 MB of flat feature vectors at
    the deployed panel), traded against roughly 1.2 GB of redundant reads. ``maxsize=1``
    keeps exactly one roster alive, so a second roster evicts the first rather than
    accumulating.
    """
    return load_flat_features(precomputed_dir, list(subject_ids))


def _rosmap_features(precomputed_dir: Path, subject_ids: list[str]) -> dict:
    """The cached slice for ``subject_ids`` (see :func:`_load_all_rosmap_features`)."""
    cached = _load_all_rosmap_features(precomputed_dir, _ALL_ROSMAP_IDS.get("ids", ()))
    missing = [s for s in subject_ids if s not in cached]
    if missing:
        # A subject outside the pre-warmed roster: fall back rather than silently drop.
        cached = {**cached, **load_flat_features(precomputed_dir, missing)}
    return {s: cached[s] for s in subject_ids if s in cached}


# Populated once in main() with every id the run will touch, so the cache above is warmed
# with a single pass over the .pt files.
_ALL_ROSMAP_IDS: dict[str, tuple[str, ...]] = {}


def load_base_context(args: argparse.Namespace, fold: int, splits: dict) -> dict:
    """ROSMAP fold-train TabPFN context (P4), identical prep to run_occlusion's.

    Loads the fold-train flat feature-set-"A" vectors plus ``cogn_global``, drops
    context ids missing either (``filter_usable_subjects``), selects the fold's top-K
    columns, and reads the remaining ``--context-covariates`` for the SAME kept ids
    (missing values become NaN and stay visible in the readout's ``n_used``).
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(args.metadata_path) / "metadata.csv"

    features = _rosmap_features(Path(args.precomputed_dir), train_ids)
    targets = load_targets(metadata_csv, train_ids, target_col="cogn_global")
    kept_ids, dropped_no_feat, dropped_no_tgt = filter_usable_subjects(
        train_ids, features, targets
    )
    logger.info(
        "fold %d: base context usable=%d/%d (dropped no_features=%d, no_target=%d)",
        fold, len(kept_ids), len(train_ids), dropped_no_feat, dropped_no_tgt,
    )
    X_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
    indices = load_validated_top_k(
        top_k_filename(Path(args.top_k_dir), args.top_k, fold, _FEATURE_SET),
        X_full.shape[1],
        _FEATURE_SET,
    )
    covariates = {
        col: _covariate_vector(metadata_csv, kept_ids, col)
        for col in args.context_covariates
    }
    return {
        "X_topk": select_top_k(X_full, indices),
        "y": np.array([targets[s] for s in kept_ids], dtype=np.float32),
        "ids": kept_ids,
        "top_k_indices": indices,
        "covariates": covariates,
        "covariate_n_missing": {
            col: int(np.count_nonzero(~np.isfinite(vec))) for col, vec in covariates.items()
        },
    }


def _covariate_vector(metadata_csv: Path, ids: list[str], column: str) -> np.ndarray:
    """Context covariate aligned to ``ids``, NaN where the metadata has no value.

    A NaN here propagates through ``C_q = sum_d a_q(d) cov(d)`` to EVERY query, because
    the sum runs over all context donors. That is deliberate: dropping the missing donors
    and renormalising would silently change the estimand. The per-covariate missing count
    is carried into the output json so an all-NaN readout is explainable rather than
    mysterious.
    """
    values = load_targets(metadata_csv, ids, target_col=column)
    missing = [s for s in ids if s not in values]
    if missing:
        logger.warning(
            "context covariate %r missing for %d/%d context donors; C_q for this "
            "covariate will be NaN for every query (the sum runs over all donors)",
            column, len(missing), len(ids),
        )
    return np.array([float(values.get(s, np.nan)) for s in ids], dtype=np.float64)


def load_rosmap_query(args: argparse.Namespace, fold: int, splits: dict, indices) -> dict:
    """ROSMAP out-of-fold query: this fold's validation subjects."""
    val_ids = splits["folds"][int(fold)]["val"]
    metadata_csv = Path(args.metadata_path) / "metadata.csv"
    features = _rosmap_features(Path(args.precomputed_dir), val_ids)
    kept_ids = [s for s in val_ids if s in features]
    if len(kept_ids) < len(val_ids):
        logger.warning(
            "fold %d: %d/%d val subjects have no flat features and are dropped",
            fold, len(val_ids) - len(kept_ids), len(val_ids),
        )
    X_full = np.stack([features[s] for s in kept_ids]).astype(np.float32)
    outcomes = load_targets(metadata_csv, kept_ids, target_col="cogn_global")
    return {
        "X_topk": select_top_k(X_full, indices),
        "ids": kept_ids,
        "y": np.array([float(outcomes.get(s, np.nan)) for s in kept_ids], dtype=np.float64),
    }


def seaad_fold_query(
    flat: np.ndarray, donor_ids: list[str], y_all: np.ndarray, indices
) -> dict:
    """This fold's SEA-AD query = the FULL roster reduced to the fold's top-K columns.

    The roster itself (features, donor ids, outcome) is fold-INDEPENDENT and is loaded
    ONCE in :func:`main`; only the top-K column selection is per fold, so the per-donor
    ``.pt`` files are never re-read. ``scored_only=False``, so a donor with no finite
    outcome still receives a well-defined attention row (the transport is label-free on
    the SEA-AD side) and simply drops out of the Spearman readout's ``n_used``.
    """
    return {
        "X_topk": select_top_k(flat, indices),
        "ids": list(donor_ids),
        "y": np.asarray(y_all, dtype=np.float64),
    }


# --------------------------------------------------------------------------- #
# per-fold attention
# --------------------------------------------------------------------------- #
def _hook_target_model(reg):
    """The single architecture instance the hooked forward will actually execute.

    Two runtime invariants make the per-estimator attribution well defined and are hard
    errors rather than silent degradations:

      * ONE device -- ``parallel_execute`` runs the estimator forwards in the CURRENT
        thread only when a single device is given (``parallel_execute.py:84-86``);
        with several devices they run in worker threads and their hook calls interleave,
        which would scramble which attention belongs to which estimator.
      * ONE model -- with a single device ``_PerDeviceModelCache.get`` returns the very
        object in ``models_`` (a deepcopy happens only when a new device needs a copy),
        so hooking ``models_[0]`` hooks the executed model. More than one entry means
        the ensemble spans several architectures and the single hook target is wrong.
    """
    if len(reg.devices_) != 1:
        raise ValueError(
            f"donor attention requires exactly ONE device so the 8 estimator forwards "
            f"run sequentially in this thread; the regressor holds {reg.devices_}. "
            "Pass a concrete --device (e.g. cuda:0)."
        )
    if len(reg.models_) != 1:
        raise ValueError(
            f"expected a single TabPFN architecture instance to hook; got "
            f"{len(reg.models_)}. The per-estimator hook target would be ambiguous."
        )
    return reg.models_[0]


def attention_per_estimator(
    reg, X_query: np.ndarray, n_context: int, args: argparse.Namespace
) -> tuple[list[dict], np.ndarray]:
    """Hook the regressor's own ``predict`` and split it into per-estimator attention.

    Uses the PUBLIC ``predict`` rather than the private inference engine, so its
    dtype/NA preamble and inference-mode handling are never reimplemented here (and
    cannot silently drift out of sync with the installed package). ``predict`` runs the
    ensemble as sequential forwards on a single device, which is what
    :func:`extract_donor_attention` splits on.

    The prediction is taken through ``predict_with_sigma``, i.e. the MEDIAN, because that
    is what the deployed base cache stores (``tabpfn_outer_fold{f}.npz`` ``y_tabpfn``
    comes from the same helper). A bare ``reg.predict(X)`` returns the MEAN, which is a
    different statistic and would not be comparable to the cache.
    """
    model = _hook_target_model(reg)
    captured: dict = {}

    def _run() -> None:
        median, _sigma = predict_with_sigma(reg, X_query)
        captured["prediction"] = np.asarray(median, dtype=np.float64)

    per_estimator = extract_donor_attention(
        model,
        _run,
        column_reductions=args.column_reduction,
        # Every swept alpha must be requested here: the extractor only builds the alpha
        # keys it is told about, and the arm loop looks up each swept alpha by key.
        rollout_alphas=args.rollout_alpha,
        column_chunk=args.column_chunk,
        # The folded (batch x column) hook axis makes batch size invisible downstream;
        # every non-batched TabPFN engine feeds 1 (inference.py:1355).
        expect_batch_size=1,
    )
    if len(per_estimator) != int(reg.n_estimators_):
        raise ValueError(
            f"hooked {len(per_estimator)} estimator forwards but the regressor holds "
            f"{int(reg.n_estimators_)}; the per-estimator split is unreliable"
        )
    for est, result in enumerate(per_estimator):
        _check_roster(result, est, n_queries=X_query.shape[0], n_context=n_context)
    return per_estimator, captured["prediction"]


def _assert_context_rows_are_stable(reg) -> None:
    """The donor AXIS ORDER invariant every positional alignment downstream relies on.

    ``covariate_matched_retrieval`` aligns the attention's donor columns to
    ``context["covariates"]`` POSITIONALLY, and :func:`pool_donor_influence` zips
    ``context_ids`` against the influence vector POSITIONALLY. Both are only valid
    because no estimator subsamples or reorders the context rows, which holds when
    ``SUBSAMPLE_SAMPLES`` is None (``preprocessing/ensemble.py:545-546`` returns None, so
    no per-estimator row index is drawn). That is an EXTERNAL package fact, not something
    this driver controls, so it is asserted at runtime rather than assumed: a non-None
    value would silently attach every donor id to the wrong attention column.
    ``_check_roster`` guards row COUNTS; this guards row ORDER.
    """
    if not hasattr(reg.inference_config_, "SUBSAMPLE_SAMPLES"):
        raise ValueError(
            "the fitted regressor's inference config has no SUBSAMPLE_SAMPLES attribute, "
            "so the donor-axis-order precondition cannot be checked. Reading it through "
            "getattr(..., None) would FAIL OPEN here -- an upstream rename would look "
            "exactly like the safe value. Re-verify the tabpfn contract before running."
        )
    subsample = reg.inference_config_.SUBSAMPLE_SAMPLES
    if subsample is not None:
        raise ValueError(
            f"the fitted regressor's inference config has SUBSAMPLE_SAMPLES="
            f"{subsample!r}, so estimators draw their own subset of CONTEXT ROWS. The "
            "donor axis would then differ per estimator and every positional donor-id "
            "alignment in this driver (C_q covariates, per-donor influence) would be "
            "silently wrong. Donor attention requires SUBSAMPLE_SAMPLES=None."
        )


def _check_roster(result: dict, est: int, *, n_queries: int, n_context: int) -> None:
    """Runtime invariant: the hooked forward saw the roster we handed it.

    A mismatch means TabPFN's preprocessing added, dropped or reordered rows, which
    would silently misalign every donor id in the output. Given the G1 exemption this
    check is the standing guard, so it raises rather than warns.
    """
    if result["n_queries"] != n_queries:
        raise ValueError(
            f"estimator {est}: hooked attention carries {result['n_queries']} query rows "
            f"but {n_queries} queries were submitted; the row roster changed inside the "
            "forward and every donor id would be misaligned"
        )
    expected = n_context + result["n_thinking_rows"]
    if result["n_context_rows"] != expected:
        raise ValueError(
            f"estimator {est}: hooked context axis is {result['n_context_rows']} rows "
            f"but the context holds {n_context} donors plus "
            f"{result['n_thinking_rows']} thinking rows = {expected}"
        )


_CHECKPOINT_DIR = "_fold_checkpoints"
_MANIFEST = "sweep_manifest.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via ``<path>.tmp`` + ``os.replace`` so no reader ever sees a partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_savez(path: Path, payload: dict) -> None:
    """``np.savez`` via a temp file + ``os.replace`` (see :func:`_atomic_write_text`)."""
    tmp = path.with_suffix(".npz.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_fingerprint(args: argparse.Namespace) -> dict:
    """Every setting that changes what a fold record MEANS.

    A resumed fold is only reusable if it was computed under the same settings. Without
    this, a checkpoint made at ``--top-k 2000 --seed 42 --base-bracket raw`` reloads
    silently under ``--top-k 500 --seed 7 --base-bracket light`` and the provenance block
    -- which stamps the CURRENT args -- then actively misreports what produced the
    numbers. Only ``base_bracket``/``cohort``/``region`` are implicitly protected, and
    only while the DEFAULT root is used; ``--out-dir`` defeats even that.
    """
    return {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "base_bracket": args.base_bracket,
        # THIRD line of defence, not the only one. The path segment (resolve_out_dir)
        # keeps a control run's outputs out of the observed tree; the manifest guard
        # refuses a root already holding the other arm; this refuses a cross-loaded
        # CHECKPOINT, which is the one case a path cannot catch because a pickle can be
        # copied. Each covers what the others do not, so none is redundant.
        "negative_control": bool(args.negative_control),
        "arms": [list(a) for a in _manifest_arms(args)],
        "context_covariates": list(args.context_covariates),
        "top_k": int(args.top_k),
        "seed": int(args.seed),
        "column_chunk": int(args.column_chunk),
        "n_folds": int(args.n_folds),
        "splits_path": str(args.splits_path),
        "metadata_path": str(args.metadata_path),
        "precomputed_dir": str(args.precomputed_dir),
        "top_k_dir": str(args.top_k_dir),
        "seaad_outcome": args.outcome if args.cohort == "seaad" else None,
        "git_commit": git_sha(_WORKTREE_ROOT),
    }


def fingerprint_mismatch(previous: dict, current: dict) -> list[str]:
    """Field names that differ between two fingerprints (sorted, both directions)."""
    return sorted(
        k for k in set(previous) | set(current) if previous.get(k) != current.get(k)
    )


def fold_checkpoint_path(root: Path, fold: int) -> Path:
    return root / _CHECKPOINT_DIR / f"fold{fold}.pkl"


def save_fold_checkpoint(
    root: Path, fold: int, record: dict, fingerprint: dict
) -> None:
    """Persist one fold's record as soon as it is computed.

    Each fold costs two GPU forwards per estimator, so losing folds 0-3 because fold 4
    OOMed is expensive and entirely avoidable. Written atomically; :func:`load_fold_
    checkpoint` lets a re-run skip folds that already completed.
    """
    path = fold_checkpoint_path(root, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump({"fingerprint": fingerprint, "record": record}, fh)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_fold_checkpoint(root: Path, fold: int, fingerprint: dict) -> dict | None:
    """The cached record, or None when there is none or its settings differ.

    A fingerprint mismatch is a REFUSAL, not a silent recompute-and-overwrite: the
    operator asked to resume a run that no longer matches, and which field moved is the
    information they need.
    """
    path = fold_checkpoint_path(root, fold)
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        payload = pickle.load(fh)
    if not isinstance(payload, dict) or "record" not in payload:
        raise ValueError(
            f"{path} predates the fingerprinted checkpoint format and cannot be verified "
            "against the current settings; delete it or pass --ignore-checkpoints."
        )
    changed = fingerprint_mismatch(payload.get("fingerprint", {}), fingerprint)
    if changed:
        raise ValueError(
            f"{path} was computed under different settings; these field(s) changed: "
            f"{changed}. Reusing it would make the provenance block (which stamps the "
            "CURRENT args) misreport what produced the numbers. Use a fresh --out-dir or "
            "pass --ignore-checkpoints to recompute."
        )
    return payload["record"]


def read_manifest(root: Path) -> dict | None:
    path = root / _MANIFEST
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


# Read for a manifest identity field the marker does not carry. A manifest with no
# negative_control key cannot have come from a control run, so treating its absence as a
# difference would refuse every plain re-run into an existing root.
#
# Deliberately MANIFEST-ONLY: fingerprint_mismatch stays a bare comparison, so a
# key-less CHECKPOINT still reads as changed. Nothing is lost by that, because the
# fingerprint also carries git_commit, which already invalidates every retained
# checkpoint the moment this file is committed. Manifests carry no commit and would
# otherwise refuse re-runs forever.
_IDENTITY_DEFAULTS = {"negative_control": False}


def check_manifest_compatible(root: Path, args: argparse.Namespace) -> None:
    """Refuse to write into a root whose previous sweep covered arms this one does not.

    ``arm_dir.mkdir(exist_ok=True)`` plus overwrite means a re-run with a NARROWER sweep
    leaves the other arms' directories populated from the earlier run, silently mixing
    two sweeps under one root while the docstring promises fresh, never-clobbered output.
    """
    previous = read_manifest(root)
    if previous is None:
        # No marker at all. If arm directories are already populated the previous run
        # died before writing one, which is precisely the case a completion-only marker
        # would miss.
        if args.overwrite:
            return
        stale = sorted(
            str(d.relative_to(root))
            for d in root.glob("column_*/donor_mass_*/alpha_*")
            if (d / "donor_attention.json").is_file()
        )
        if stale:
            raise ValueError(
                f"{root} already holds output for arm(s) {stale} but has no "
                f"{_MANIFEST}, so a previous run died partway. Its arm directories would "
                "sit alongside this run's. Choose a fresh --out-dir or pass --overwrite."
            )
        return
    if args.overwrite:
        return
    if previous.get("completed_utc") is None:
        raise ValueError(
            f"{root / _MANIFEST} records an INCOMPLETE previous sweep (no completed_utc), "
            "so that run died partway and its arm directories may be partial. Choose a "
            "fresh --out-dir or pass --overwrite."
        )
    identity = {"cohort", "region", "base_bracket", "n_folds", "negative_control"}
    fingerprint = run_fingerprint(args)
    differing = sorted(
        k for k in identity
        if previous.get(k, _IDENTITY_DEFAULTS.get(k)) != fingerprint.get(k)
    )
    if differing:
        raise ValueError(
            f"{root / _MANIFEST} records a sweep with different {differing}; writing this "
            "run into the same root would mix two cohorts/brackets under one path."
        )
    prior = {tuple(a) for a in previous.get("arms", [])}
    current = {tuple(map(str, arm)) for arm in _manifest_arms(args)}
    orphaned = sorted(prior - current)
    if orphaned:
        raise ValueError(
            f"{root / _MANIFEST} records a previous sweep covering arm(s) {orphaned} that "
            "this invocation does not compute, so those directories would be left holding "
            "stale results alongside the new ones. Re-run with the full sweep, choose a "
            "fresh --out-dir, or pass --overwrite to accept the mixed root."
        )


def _manifest_arms(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    return [(cr, dm, str(a)) for cr, dm, a in sweep_arms(args)]


def write_manifest(
    root: Path,
    args: argparse.Namespace,
    *,
    elapsed_min: float | None = None,
    n_folds_resumed: int = 0,
) -> None:
    """Write the sweep marker. ``elapsed_min=None`` marks it INCOMPLETE.

    Written once BEFORE the outputs with ``completed_utc: null`` and replaced afterwards
    with the completion stamp. A marker that only appeared on success would be absent
    exactly when a run CRASHED -- the likelier accident -- leaving populated arm
    directories that the next invocation happily accepts. An incomplete marker beside
    populated directories is detectable; nothing is not.
    """
    _atomic_write_text(
        root / _MANIFEST,
        json.dumps(
            {
                "cohort": args.cohort,
                "region": args.region if args.cohort == "seaad" else None,
                "base_bracket": args.base_bracket,
                "negative_control": bool(args.negative_control),
                "arms": [list(a) for a in _manifest_arms(args)],
                "primary_arm": dict(PRIMARY_ARM),
                "n_folds": int(args.n_folds),
                "n_folds_resumed": int(n_folds_resumed),
                "fingerprint": run_fingerprint(args),
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "completed_utc": (
                    None if elapsed_min is None else datetime.now(timezone.utc).isoformat()
                ),
                "elapsed_min": None if elapsed_min is None else round(elapsed_min, 2),
            },
            indent=2,
        ),
    )


def arm_dir_name(
    column_reduction: str, donor_mass: str, rollout_alpha: float
) -> tuple[str, str, str]:
    """The three PATH components that identify an arm.

    Arm identity lives in the PATH, not in a filename, so two arms can never overwrite
    each other (the same rule D30 applied to the bracket).
    """
    return (
        f"column_{column_reduction}",
        f"donor_mass_{donor_mass}",
        f"alpha_{rollout_alpha}",
    )


def arm_out_dir(
    root: Path, column_reduction: str, donor_mass: str, rollout_alpha: float
) -> Path:
    """This arm's output directory under the cohort/region/bracket ``root``."""
    return root.joinpath(*arm_dir_name(column_reduction, donor_mass, rollout_alpha))


def sweep_arms(args: argparse.Namespace) -> list[tuple[str, str, float]]:
    """Every (column_reduction, donor_mass, rollout_alpha) arm this invocation computes."""
    return [
        (cr, dm, a)
        for cr in args.column_reduction
        for dm in args.donor_mass
        for a in args.rollout_alpha
    ]


def _view_matrix(result: dict, column_reduction: str, view: str, rollout_alpha: float):
    """The one ``[n_queries, n_context]`` matrix an arm's view selects.

    Only ROLLOUT has an alpha axis; LAST_LAYER is a single layer's attention rather than
    a product, so it is alpha-INVARIANT and the alpha is deliberately not applied to it.
    """
    reduced = result["reductions"][column_reduction]
    if view == ROLLOUT:
        return reduced[ROLLOUT][rollout_alpha]
    return reduced[view]


def _donor_blocks(
    per_estimator: list[dict],
    column_reduction: str,
    view: str,
    donor_mass_mode: str,
    rollout_alpha: float,
) -> tuple:
    """Per-estimator ``(a_q over donors, donor_mass)`` for one arm's view."""
    blocks, masses = [], []
    for result in per_estimator:
        donors, mass = slice_donor_block(
            _view_matrix(result, column_reduction, view, rollout_alpha),
            n_thinking_rows=result["n_thinking_rows"],
            mode=donor_mass_mode,
        )
        blocks.append(donors)
        masses.append(mass)
    return blocks, masses


def context_labels_for_fit(
    args: argparse.Namespace, context: dict, fold: int
) -> np.ndarray:
    """The outcome labels this fold's TabPFN context is fitted on.

    Under ``--negative-control`` they are permuted across the context donors, seeded
    ``np.random.default_rng(args.seed + fold)``. That is the sibling's rule for the
    y-permutation control (``run_structural_floor.py``, EXP-074), and it is deliberately
    NOT the query-shuffle floor's ``default_rng(fold)``: the two are different objects
    and sharing one stream would tie the control's draw to the floor's.

    ``context["covariates"]`` is left alone, so ``C_q`` keeps measuring retrieval against
    the donors' TRUE cognition under both arms. Permuting the covariates too would make
    ``C_q = sum_d a_q(d) cov(pi(d))`` collapse toward the covariate mean by arithmetic,
    whatever the model did, giving a control that can never bite.
    """
    if not args.negative_control:
        return context["y"]
    return permute_context_labels(
        context["y"], np.random.default_rng(args.seed + fold)
    )


def process_fold(args: argparse.Namespace, fold: int, splits: dict, query: dict | None) -> dict:
    """Fit the fold's TabPFN context ONCE, then score the query observed and shuffled.

    The structural floor reuses the SAME fitted regressor: only the QUERY input is
    replaced (the context and therefore the fit are identical), so the floor costs one
    extra predict pass, not a second fit.
    """
    context = load_base_context(args, fold, splits)
    if query is None:
        query = load_rosmap_query(args, fold, splits, context["top_k_indices"])

    # The floor shuffles the RAW top-k query, BEFORE the bracket, so the shuffle acts on
    # the model's input as submitted rather than on a post-standardisation artefact. The
    # bracket is then applied to each query separately, which the 'light' arm requires:
    # it z-scores a query to ITS OWN per-column stats, and the shuffle changes those.
    #
    # Seeded with the FOLD INDEX ALONE, the pinned P-floor rule for an INPUT shuffle
    # (structural_floor.py:23; run_structural_floor.py records the same
    # "np.random.default_rng(fold_index) per shuffle (P-floor)"). Deliberately NOT
    # seed+fold: that is the y-permutation NEGATIVE CONTROL's rule, a different object,
    # applied in context_labels_for_fit above (and in run_structural_floor.py:427).
    shuffled_raw = shuffle_query_features(
        query["X_topk"], np.random.default_rng(fold)
    ).astype(np.float32)
    X_ctx, X_query = standardize_bracket(
        context["X_topk"], query["X_topk"], mode=args.base_bracket
    )
    # The context result of this second call is discarded: under 'light' the helper
    # z-scores each matrix to ITS OWN stats, so the two queries cannot be bracketed in
    # one call (concatenating them would change those stats and alter the result), and
    # standardizing the query alone would mean reimplementing the pinned bracket
    # semantics here. One redundant scaler fit per fold is the cheaper trade.
    _, X_query_floor = standardize_bracket(
        context["X_topk"], shuffled_raw, mode=args.base_bracket
    )

    reg = build_regressor(
        device=args.device,
        seed=args.seed,
        ignore_pretraining_limits=False,
        model_version="V2_6",
    )
    reg.fit(X_ctx, context_labels_for_fit(args, context, fold))
    _assert_context_rows_are_stable(reg)
    logger.info(
        "fold %d: fit on %d context donors x %d features%s; scoring %d queries "
        "(observed + query-shuffle floor) over %d estimators",
        fold, X_ctx.shape[0], X_ctx.shape[1],
        " with PERMUTED context labels (negative control)" if args.negative_control
        else "",
        X_query.shape[0], int(reg.n_estimators_),
    )
    n_context = int(X_ctx.shape[0])
    observed, base_prediction = attention_per_estimator(reg, X_query, n_context, args)
    floor, _ = attention_per_estimator(reg, X_query_floor, n_context, args)

    out = {
        "fold": int(fold),
        "query_ids": query["ids"],
        "y": query["y"],
        "context_ids": context["ids"],
        "n_estimators": int(reg.n_estimators_),
        # The base prediction the hooked forward actually produced. Free (predict drives
        # the hooks anyway) and the cheapest cross-check against the deployed OOF cache,
        # EXCEPT under --negative-control, where the fit saw permuted labels: that run's
        # predictions are not expected to match the cache and a mismatch is the control
        # working, not a fault.
        "base_prediction": base_prediction,
        "covariate_n_missing": context["covariate_n_missing"],
        "batch_size": observed[0].get("batch_size") if observed else None,
        # Stamped so the donor-axis-order invariant is auditable from the output alone
        # rather than only enforced at runtime (see _assert_context_rows_are_stable).
        "subsample_samples": reg.inference_config_.SUBSAMPLE_SAMPLES,
        # Keyed by the (column_reduction, donor_mass) arm. Every arm is derived from the
        # SAME two forwards (observed + floor): the column reductions are two reads of
        # one streamed accumulator and the donor-mass modes are pure post-processing, so
        # the full arm sweep costs no extra model compute.
        "arms": {},
    }
    for column_reduction, donor_mass, rollout_alpha in sweep_arms(args):
        arm_views = {}
        for view in ATTENTION_VIEWS:
            obs_blocks, obs_mass = _donor_blocks(
                observed, column_reduction, view, donor_mass, rollout_alpha
            )
            flr_blocks, flr_mass = _donor_blocks(
                floor, column_reduction, view, donor_mass, rollout_alpha
            )
            attn = average_over_estimators(obs_blocks)
            attn_floor = average_over_estimators(flr_blocks)
            metrics = {
                "donor_mass": np.mean(obs_mass, axis=0),
                "donor_mass_floor": np.mean(flr_mass, axis=0),
            }
            for suffix, block in (("", attn), ("_floor", attn_floor)):
                peak = attention_peakedness(block)
                metrics[f"entropy{suffix}"] = peak["entropy"]
                metrics[f"effective_n_donors{suffix}"] = peak["effective_n_donors"]
            for col, cov in context["covariates"].items():
                # The floor is computed for EVERY covariate under EVERY arm: a bare C_q
                # is never emitted anywhere.
                metrics[f"c_q_{col}"] = covariate_matched_retrieval(attn, cov)
                metrics[f"c_q_{col}_floor"] = covariate_matched_retrieval(attn_floor, cov)
            arm_views[view] = {
                "metrics": metrics,
                # Computed HERE, per fold, on the attention matrix itself. Pooling folds
                # first would let disagreement between folds' stationary vectors read as
                # across-query signal (the ROSMAP path concatenates folds), and measuring
                # on donor_mass instead would inherit the (1+alpha)^L scale.
                "degeneracy": {
                    "query_row_dispersion": query_row_dispersion(attn),
                    "query_row_dispersion_floor": query_row_dispersion(attn_floor),
                    "c_q_relative_spread": {
                        col: _relative_spread(metrics[f"c_q_{col}"])
                        for col in context["covariates"]
                    },
                },
                "donor_influence": donor_influence(attn),
                "donor_influence_floor": donor_influence(attn_floor),
                "estimator_consistency": estimator_consistency(obs_blocks),
            }
        out["arms"][(column_reduction, donor_mass, rollout_alpha)] = arm_views
    # Drop the fitted regressor's device tensors before the next fold allocates its own.
    # ``del reg`` alone only unbinds the local, so the cache is emptied explicitly.
    del reg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def aggregate_per_query(
    per_fold: list[dict],
    arm: tuple[str, str, float],
    view: str,
    cohort: str,
    expected_n_folds: int | None = None,
) -> tuple[list[str], dict]:
    """Collapse one arm's per-fold per-query metrics to one row per subject.

    ``rosmap``: the folds PARTITION the cohort, so each subject appears in exactly one
    fold and the folds are CONCATENATED. ``seaad``: every fold scores the FULL roster,
    so the per-donor value is the MEAN over folds (``fold_ensemble.average_over_folds``,
    which hard-fails on a partial roster and propagates NaN rather than hiding a
    degenerate fold).
    """
    names = sorted(per_fold[0]["arms"][arm][view]["metrics"])
    if cohort == "rosmap":
        ids = [sid for f in per_fold for sid in f["query_ids"]]
        stacked = {
            name: np.concatenate([f["arms"][arm][view]["metrics"][name] for f in per_fold])
            for name in names
        }
        return ids, stacked

    packed = {
        f["fold"]: {
            sid: np.array(
                [f["arms"][arm][view]["metrics"][n][i] for n in names], dtype=np.float64
            )
            for i, sid in enumerate(f["query_ids"])
        }
        for f in per_fold
    }
    averaged = average_over_folds(packed, expected_n_folds=expected_n_folds)
    ids = sorted(averaged)
    matrix = np.stack([averaged[sid] for sid in ids], axis=0)
    return ids, {name: matrix[:, j] for j, name in enumerate(names)}


def aggregate_query_outcome(per_fold: list[dict], ids: list[str], cohort: str) -> np.ndarray:
    """The query outcome ``y_q`` aligned to the aggregated subject order.

    On ``seaad`` every fold scores the identical roster with the identical outcome (the
    folds differ only in the ROSMAP context they were fit on), so fold 0's lookup is the
    outcome, not a fold-specific value to be averaged.
    """
    if cohort == "rosmap":
        return np.concatenate([np.asarray(f["y"], dtype=np.float64) for f in per_fold])
    lookup = {sid: float(y) for sid, y in zip(per_fold[0]["query_ids"], per_fold[0]["y"])}
    return np.array([lookup[sid] for sid in ids], dtype=np.float64)


def aggregate_base_prediction(
    per_fold: list[dict],
    ids: list[str],
    cohort: str,
    expected_n_folds: int | None = None,
) -> np.ndarray:
    """The hooked base prediction, aligned and ensembled like the per-query metrics.

    Unlike the outcome, this IS fold-specific (each fold fits a different ROSMAP
    context), so ``seaad`` takes the per-donor mean over folds rather than fold 0.
    """
    if cohort == "rosmap":
        return np.concatenate(
            [np.asarray(f["base_prediction"], dtype=np.float64) for f in per_fold]
        )
    packed = {
        f["fold"]: {
            sid: np.asarray([f["base_prediction"][i]], dtype=np.float64)
            for i, sid in enumerate(f["query_ids"])
        }
        for f in per_fold
    }
    averaged = average_over_folds(packed, expected_n_folds=expected_n_folds)
    return np.array([averaged[sid][0] for sid in ids], dtype=np.float64)


def pool_donor_influence(
    per_fold: list[dict], arm: tuple[str, str, float], view: str, key: str
) -> dict:
    """Per-donor influence pooled over the folds in which that donor was IN CONTEXT.

    The ROSMAP folds carry DIFFERENT training sets, so a context donor is present in
    some folds and absent from others; ``fold_ensemble.average_over_folds`` deliberately
    rejects a partial roster, so it cannot be used here. The pooled value is the mean
    over the folds where the donor was in context and ``n_folds_present`` records that
    denominator explicitly rather than leaving it implicit.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for f in per_fold:
        for sid, value in zip(f["context_ids"], f["arms"][arm][view][key], strict=True):
            sums[sid] = sums.get(sid, 0.0) + float(value)
            counts[sid] = counts.get(sid, 0) + 1
    return {
        sid: {"influence": sums[sid] / counts[sid], "n_folds_present": counts[sid]}
        for sid in sorted(sums)
    }


def readouts_for_view(
    metrics: dict, y_q: np.ndarray, covariates: list[str]
) -> dict:
    """PRIMARY Spearman(C_q, y_q) per covariate, its floor, and observed minus floor.

    The floor's own support (``n_units`` / ``n_used``) is reported separately from the
    observed one: a floor computed on fewer usable pairs would otherwise be invisible,
    and the two supports must agree for ``input_driven`` to be a like-for-like difference.
    """
    out = {}
    for col in covariates:
        observed = concordance_detail(metrics[f"c_q_{col}"], y_q)
        floor = concordance_detail(metrics[f"c_q_{col}_floor"], y_q)
        out[col] = {
            "spearman_c_q_vs_y": observed["spearman"],
            "floor_spearman_c_q_vs_y": floor["spearman"],
            "input_driven": input_driven(observed["spearman"], floor["spearman"]),
            "n_units": observed["n_units"],
            "n_used": observed["n_used"],
            "floor_n_units": floor["n_units"],
            "floor_n_used": floor["n_used"],
            "support_matches_floor": (
                observed["n_units"] == floor["n_units"]
                and observed["n_used"] == floor["n_used"]
            ),
        }
    return out


def _jsonable_consistency(fold: int, consistency: dict) -> dict:
    """``estimator_consistency`` with its tuple pair keys rendered json-safe."""
    out = {"fold": int(fold), **consistency}
    out["pairs"] = [list(p) for p in consistency["pairs"]]
    return out


def _relative_spread(values) -> float | None:
    """``std / mean|x|`` over the finite entries, or None when it is undefined."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return None
    mean_abs = float(np.mean(np.abs(finite)))
    return float(np.std(finite) / mean_abs) if mean_abs > 0 else None


def _min_median(values: list) -> dict:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return {"min": None, "median": None, "n_folds": 0}
    return {
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "n_folds": len(finite),
    }


def aggregate_degeneracy(
    per_fold: list[dict], arm: tuple[str, str, float], view: str, covariates: list[str]
) -> dict:
    """Collapse the PER-FOLD degeneracy readouts into a reportable block.

    Both readouts are computed inside ``process_fold``, per fold, because that is the
    only place they are well defined: each fold has its own context and so its own
    stationary vector, and the ROSMAP path CONCATENATES folds, so a pooled statistic
    turns between-fold differences into apparent across-query signal. The MINIMUM across
    folds is the one to read -- a single collapsed fold is a collapsed result for that
    fold, and the median would hide it.

    ``query_row_dispersion`` is the primary readout (scale-free, bounded, and invariant
    to both the alpha factor and the fold's stationary vector, see its docstring).
    ``c_q_relative_spread`` rides along per covariate as a corroborating view.
    """
    folds = [f["arms"][arm][view]["degeneracy"] for f in per_fold]
    return {
        "query_row_dispersion": _min_median([d["query_row_dispersion"] for d in folds]),
        "query_row_dispersion_floor": _min_median(
            [d["query_row_dispersion_floor"] for d in folds]
        ),
        "query_row_dispersion_per_fold": [d["query_row_dispersion"] for d in folds],
        "c_q_relative_spread": {
            col: _min_median([d["c_q_relative_spread"][col] for d in folds])
            for col in covariates
        },
        "note": (
            "Degeneracy check for the rollout contraction described in 'caveat', computed "
            "PER FOLD and reported as min/median over folds. Read the MIN of "
            "query_row_dispersion: it is the mean L1 distance of each query's "
            "RENORMALISED donor row from the across-query mean row, bounded in [0, 2], "
            "and invariant to both the (1+alpha)^L rollout scale and the fold's own "
            "stationary vector. A value at round-off scale (~1e-12 or below) means the "
            "query rows are identical, so this view's C_q carries no across-query signal "
            "and its Spearman is ranking noise even though it is finite. Healthy "
            "attention is O(0.1-1). Compare against the last_layer view, which is a "
            "single softmax and cannot degenerate this way. c_q_relative_spread is a "
            "corroborating readout on the same per-fold basis; it is NOT independent of "
            "the covariate's own scale, so query_row_dispersion is the primary."
        ),
    }


def _summary_stats(values: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": None, "median": None, "min": None, "max": None, "n_finite": 0}
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "n_finite": int(finite.size),
    }


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def write_outputs(
    out_root: Path, per_fold: list[dict], args: argparse.Namespace, elapsed_min: float
) -> list[Path]:
    """Write EVERY swept arm, each into its own directory under ``out_root``.

    Returns the per-arm directories in sweep order. Arm identity is a PATH component
    (``column_<reduction>/donor_mass_<mode>``), so two arms can never overwrite each
    other, mirroring D30's bracket-in-path rule.
    """
    written = []
    for column_reduction, donor_mass, rollout_alpha in sweep_arms(args):
        arm_dir = arm_out_dir(out_root, column_reduction, donor_mass, rollout_alpha)
        arm_dir.mkdir(parents=True, exist_ok=True)
        write_arm_outputs(
            arm_dir, per_fold, args, column_reduction, donor_mass, rollout_alpha,
            elapsed_min,
        )
        written.append(arm_dir)
    return written


def write_arm_outputs(
    out_dir: Path,
    per_fold: list[dict],
    args: argparse.Namespace,
    column_reduction: str,
    donor_mass: str,
    rollout_alpha: float,
    elapsed_min: float,
) -> None:
    """Write one arm's ``donor_attention.{npz,json}``."""
    arm = (column_reduction, donor_mass, rollout_alpha)
    is_primary = arm == (
        PRIMARY_ARM["column_reduction"],
        PRIMARY_ARM["donor_mass"],
        PRIMARY_ARM["rollout_alpha"],
    )
    covariates = list(args.context_covariates)
    npz_payload: dict = {}
    views: dict = {}
    subject_ids: list[str] = []
    y_q = np.empty(0)

    for i, view in enumerate(ATTENTION_VIEWS):
        ids, metrics = aggregate_per_query(
            per_fold, arm, view, args.cohort, expected_n_folds=args.n_folds
        )
        if i == 0:
            subject_ids = ids
            y_q = aggregate_query_outcome(per_fold, ids, args.cohort)
        elif ids != subject_ids:
            raise ValueError(
                f"view {view!r} aggregated to a different subject order than "
                f"{ATTENTION_VIEWS[0]!r}; the views must share one query roster"
            )
        for name, vector in metrics.items():
            npz_payload[f"{view}__{name}"] = np.asarray(vector, dtype=np.float64)

        views[view] = {
            "primary_retrieval": readouts_for_view(metrics, y_q, covariates),
            **({"rollout_alpha_invariant": _ALPHA_INVARIANT_NOTE}
               if view == LAST_LAYER else {}),
            "rollout_degeneracy": aggregate_degeneracy(per_fold, arm, view, covariates),
            "peakedness": {
                "observed": _summary_stats(metrics["effective_n_donors"]),
                "floor": _summary_stats(metrics["effective_n_donors_floor"]),
                "entropy_observed": _summary_stats(metrics["entropy"]),
                "entropy_floor": _summary_stats(metrics["entropy_floor"]),
                "donor_mass_invariant": _DONOR_MASS_INVARIANT_NOTE,
            },
            # Reported under BOTH donor-mass modes: how much of the query's attention
            # landed on real donors rather than on TabPFN's own thinking rows.
            "donor_mass": {
                "observed": _summary_stats(metrics["donor_mass"]),
                "floor": _summary_stats(metrics["donor_mass_floor"]),
                "donor_mass_invariant": _DONOR_MASS_INVARIANT_NOTE,
            },
            "donor_influence": pool_donor_influence(
                per_fold, arm, view, "donor_influence"
            ),
            "donor_influence_floor": pool_donor_influence(
                per_fold, arm, view, "donor_influence_floor"
            ),
            "estimator_consistency_per_fold": [
                _jsonable_consistency(
                    f["fold"], f["arms"][arm][view]["estimator_consistency"]
                )
                for f in per_fold
            ],
        }

    npz_payload["subject_ids"] = np.array(subject_ids, dtype=object)
    npz_payload["y_q"] = y_q
    npz_payload["base_prediction"] = aggregate_base_prediction(
        per_fold, subject_ids, args.cohort, expected_n_folds=args.n_folds
    )
    # A detached npz must self-identify exactly like the json does. (run_occlusion.py's
    # npz has this gap; carrying the keys here makes this output strictly better rather
    # than inconsistent with the sibling.)
    npz_payload["cohort"] = np.array(args.cohort)
    npz_payload["region"] = np.array(
        args.region if args.cohort == "seaad" else "", dtype=object
    )
    npz_payload["base_bracket"] = np.array(args.base_bracket)
    npz_payload["negative_control"] = np.array(bool(args.negative_control))
    npz_payload["column_reduction"] = np.array(column_reduction)
    npz_payload["donor_mass"] = np.array(donor_mass)
    npz_payload["rollout_alpha"] = np.array(rollout_alpha)
    npz_payload["is_primary_arm"] = np.array(is_primary)
    _atomic_savez(out_dir / "donor_attention.npz", npz_payload)

    payload = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "base_bracket": args.base_bracket,
        # True = the context labels were permuted before the fit, so every readout below
        # is the random-model control rather than the observed result.
        "negative_control": bool(args.negative_control),
        # This payload's OWN arm, then the sweep's primary arm, then whether they match.
        # A consumer must never have to infer the arm from the path.
        "arm": {
            "column_reduction": column_reduction,
            "donor_mass": donor_mass,
            "rollout_alpha": rollout_alpha,
        },
        "primary_arm": dict(PRIMARY_ARM),
        "is_primary_arm": is_primary,
        "swept_arms": [
            {"column_reduction": cr, "donor_mass": dm, "rollout_alpha": a}
            for cr, dm, a in sweep_arms(args)
        ],
        "views": views,
        "attention_views": list(ATTENTION_VIEWS),
        "context_covariates": covariates,
        # A named constant, never covariates[0]: list order must not redefine the pinned
        # estimand (design section 5.5).
        "primary_covariate": _PRIMARY_CONTEXT_COVARIATE,
        "n_subjects": len(subject_ids),
        "n_folds": len(per_fold),
        "n_estimators": per_fold[0]["n_estimators"],
        "n_context_donors_per_fold": [len(f["context_ids"]) for f in per_fold],
        # The folded-axis precondition, auditable from the artifact rather than only
        # enforced at runtime (see donor_attention._register_batch_size_guard).
        "model_batch_size_per_fold": [f.get("batch_size") for f in per_fold],
        # A context donor with no value for a covariate makes that covariate's C_q NaN
        # for every query in that fold (the retrieval sum runs over all donors).
        "context_covariate_n_missing_per_fold": [
            {"fold": f["fold"], **f["covariate_n_missing"]} for f in per_fold
        ],
        "scoring": _SCORING,
        "caveat": _FLOOR_CAVEAT,
        "negative_control_note": _NEGATIVE_CONTROL_NOTE,
        "deferred_readouts": _DEFERRED_READOUTS_NOTE,
        "fidelity_note": _G1_EXEMPTION,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "tabpfn_model_version": "V2_6",
            "seed": int(args.seed),
            "shuffle_seed_rule": (
                "np.random.default_rng(fold_index) per query-shuffle (P-floor), the "
                "FOLD INDEX alone; the --negative-control context-label permutation "
                "uses default_rng(seed + fold). See negative_control_note."
            ),
            # The donor-axis-order precondition, asserted at runtime per fold by
            # _assert_context_rows_are_stable and stamped here so it is auditable from
            # the output alone.
            "subsample_samples": sorted(
                {repr(f["subsample_samples"]) for f in per_fold}
            ),
            "top_k": int(args.top_k),
            "column_chunk": int(args.column_chunk),
            "splits_path": str(args.splits_path),
            "metadata_path": str(args.metadata_path),
            "precomputed_dir": str(args.precomputed_dir),
            "top_k_dir": str(args.top_k_dir),
            "seaad_config": str(args.config) if args.cohort == "seaad" else None,
            "seaad_outcome": args.outcome if args.cohort == "seaad" else None,
            "device": str(args.device),
            "elapsed_min": round(elapsed_min, 2),
            "aggregation": (
                "rosmap: out-of-fold partition (concatenate); "
                "seaad: per-donor fold ensemble (mean over folds). Per-donor influence "
                "is pooled over the folds in which that donor was in context, with "
                "n_folds_present recorded."
            ),
        },
    }
    _atomic_write_text(
        out_dir / "donor_attention.json", json.dumps(payload, indent=2, default=str)
    )
    logger.info(
        "wrote arm column_reduction=%s donor_mass=%s rollout_alpha=%s%s -> %s "
        "(%d subjects, %d views)",
        column_reduction, donor_mass, rollout_alpha,
        " [PRIMARY]" if is_primary else "", out_dir,
        len(subject_ids), len(ATTENTION_VIEWS),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort supplying the QUERY donors. The TabPFN context is ALWAYS the "
             "ROSMAP fold-train (P4). 'seaad' requires --region.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC). Required when --cohort=seaad.",
    )
    p.add_argument(
        "--column-reduction", choices=list(COLUMN_REDUCTIONS), nargs="+", required=True,
        help="REQUIRED, no default (the choice changes the number, so no one runs an "
             "arm unknowingly). Accepts SEVERAL: 'target' (PRIMARY) takes the last "
             "column, the target column the prediction is read out of; 'mean' averages "
             "over every feature-group column. Sweeping both costs no extra model "
             "compute (one forward serves both).",
    )
    p.add_argument(
        "--donor-mass", choices=list(DONOR_MASS_MODES), nargs="+", required=True,
        help="REQUIRED, no default. Accepts SEVERAL: how the 64 non-donor thinking rows "
             "sharing the context axis are handled. 'renormalize' (PRIMARY) rescales the "
             "donor block to a distribution, making C_q a genuine retrieval average; "
             "'raw' keeps its sub-unit mass. The discarded mass is reported under both.",
    )
    p.add_argument(
        "--rollout-alpha", type=float, choices=list(ROLLOUT_ALPHAS), nargs="+",
        required=True,
        help="REQUIRED, no default. Residual ratio of the ROLLOUT view: A_hat = A + "
             "alpha*I applied per layer, i.e. the Abnar-Zuidema product of augmented "
             "terms (NOT the house accumulator recursion at attention_attribution.py:23, "
             "which adds alpha*I to the running product once per step). Accepts SEVERAL. "
             "1.0 (PRIMARY) = the equal-weight point: tabpfn_v2_6.py:483 adds the "
             "residual unweighted, so attention and residual enter the sum equally = "
             "A + I, row-normalising to canonical Abnar-Zuidema 0.5A+0.5I; that is the "
             "standard rollout simplification, not an exact architectural consequence, "
             "since post-norm RMSNorm (:489-495) rescales the sum. 0.0 = no residual and "
             "0.5 = intermediate are SENSITIVITY arms; note 0.5 is the additive "
             "coefficient, NOT the equal-weight point. Affects the ROLLOUT view ONLY: "
             "the last-layer view is alpha-invariant by construction.",
    )
    p.add_argument(
        "--base-bracket", choices=list(_BASE_BRACKETS), default="raw",
        help="BASE-arm bracket (standardize_bracket), NOT the P13 encoder bracket. "
             "'raw' (default) is PRIMARY; 'light' is the per-cohort z-score sensitivity "
             "arm (D30/D-open-1). The bracket is a PATH component, so the arms never "
             "overwrite each other.",
    )
    p.add_argument(
        "--negative-control", action="store_true",
        help="Run the design section 6 RANDOM-MODEL CONTROL: permute the fold's CONTEXT "
             "OUTCOME LABELS before the fit (np.random.default_rng(seed + fold), the "
             "EXP-074 shuffled-ROSMAP-context base), then run the identical downstream "
             "chain. Off by default. A control run is a separate invocation writing "
             f"under its own {_NEGATIVE_CONTROL_DIR}/ root, and its arm outputs are "
             "structurally identical to an observed run's, so the pair is comparable "
             "readout for readout. Independent of the query-shuffle structural floor, "
             "which every run computes.",
    )
    p.add_argument(
        "--context-covariates", nargs="+", choices=list(_PINNED_CONTEXT_COVARIATES),
        default=list(_PINNED_CONTEXT_COVARIATES),
        help="ROSMAP metadata columns used as the context-donor covariate in "
             f"C_q = sum_d a_q(d) cov(d). Restricted to the design-pinned set "
             f"{list(_PINNED_CONTEXT_COVARIATES)}. The PRIMARY readout is always "
             f"{_PRIMARY_CONTEXT_COVARIATE!r} regardless of the order given, and it "
             "cannot be dropped.",
    )
    p.add_argument("--splits-path", type=Path, default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument(
        "--metadata-path", type=Path, default=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        help="Directory holding ROSMAP metadata.csv (REQUIRED: configs/default.yaml "
             "ships a placeholder). Supplies the context labels and covariates, and the "
             "ROSMAP query outcome. Always ROSMAP.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (REQUIRED: config ships a "
             "placeholder). Supplies the context and the ROSMAP query features.",
    )
    p.add_argument("--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device", default="cuda:0",
        help="A SINGLE device. Several devices would run the estimator forwards in "
             "worker threads and interleave their hook calls.",
    )
    p.add_argument(
        "--column-chunk", type=int, default=32,
        help="Feature-group columns per attention recompute. Bounds peak memory "
             "(the [chunk, n_queries, n_heads, n_context] tensor) and does not change "
             "the result.",
    )
    p.add_argument(
        "--config", type=Path, default=_WORKTREE_ROOT / _SEAAD_COHORT_CONFIG,
        help="SEA-AD cohort config. Only read on --cohort seaad.",
    )
    p.add_argument(
        "--outcome", default="harmonized_composite",
        help="SEA-AD query outcome (y_q). Only read on --cohort seaad.",
    )
    p.add_argument(
        "--overwrite", action="store_true",
        help="Accept a root that already holds output from a different or incomplete "
             "sweep. Off by default so a narrower or crashed re-run cannot silently "
             "leave stale arm directories behind. Does NOT discard checkpoints -- that "
             "is --ignore-checkpoints, so resuming after a crash stays cheap.",
    )
    p.add_argument(
        "--ignore-checkpoints", action="store_true",
        help="Recompute every fold even when a matching per-fold checkpoint exists. "
             "Separate from --overwrite so accepting a dirty root does not force a full "
             "recompute of folds that already succeeded.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output ROOT (fresh; never clobbers a deployed output). Each swept arm "
             "lands in <root>/column_<reduction>/donor_mass_<mode>/alpha_<alpha>/. "
             "Default root: "
             "outputs/canonical/interpretability/whole_model/donor_attention/<bracket> "
             "for rosmap; outputs/replication/seaad/whole_model/donor_attention/"
             "<bracket>/<region> for seaad. --negative-control appends a "
             f"{_NEGATIVE_CONTROL_DIR}/ segment to whichever root applies, including "
             "this one.",
    )
    return p


def validate_seed(args: argparse.Namespace) -> None:
    """Reject the two seeds that make the run's RNG rules wrong rather than merely odd.

    Checked up front because both otherwise surface deep inside fold 0, after the
    context load has already been paid for.
    """
    if args.seed < 0:
        raise ValueError(
            f"--seed must be >= 0; got {args.seed}. np.random.default_rng rejects a "
            "negative seed, so this run would fail inside the first fold."
        )
    if args.negative_control and args.seed == 0:
        raise ValueError(
            "--seed 0 with --negative-control: the control permutation is seeded "
            "default_rng(seed + fold) and the query-shuffle floor is seeded "
            "default_rng(fold), so at seed 0 the two nulls draw from the SAME stream "
            "in every fold. They are different objects and must not share a draw. Use "
            "a non-zero seed (the deployed runs use 42)."
        )


def resolve_out_dir(args: argparse.Namespace) -> Path:
    """The cohort/region/bracket ROOT; the arm subdirectories hang off it.

    The control segment is appended to an explicit ``--out-dir`` as well, so a control
    run and an observed run pointed at the same root still cannot collide.
    """
    if args.out_dir is not None:
        root = Path(args.out_dir)
        if args.negative_control and root.name == _NEGATIVE_CONTROL_DIR:
            # main() logs the RESOLVED root, which for a control run already carries the
            # segment. Pasting it back with the flag still set is the likely operator
            # round-trip, and nesting a second segment would quietly recompute the run
            # into a new directory instead of resuming the one they meant.
            raise ValueError(
                f"--out-dir {root} already ends in {_NEGATIVE_CONTROL_DIR!r} and "
                "--negative-control would append a second segment. Pass the parent "
                f"({root.parent}) with --negative-control, or drop the flag to write "
                "into this directory as given."
            )
    elif args.cohort == "seaad":
        root = _SEAAD_OUT_ROOT / args.base_bracket / args.region
    else:
        root = _ROSMAP_OUT_ROOT / args.base_bracket
    return root / _NEGATIVE_CONTROL_DIR if args.negative_control else root


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region whose donors "
            "are the query, e.g. DFC/MTG/MEC); got --region=None."
        )
    if _PRIMARY_CONTEXT_COVARIATE not in args.context_covariates:
        raise ValueError(
            f"--context-covariates must include the pinned PRIMARY covariate "
            f"{_PRIMARY_CONTEXT_COVARIATE!r} (design section 5.5); got "
            f"{args.context_covariates}."
        )
    if args.column_chunk < 1:
        raise ValueError(f"--column-chunk must be >= 1; got {args.column_chunk}")
    validate_seed(args)
    for flag, values in (
        ("--column-reduction", args.column_reduction),
        ("--donor-mass", args.donor_mass),
        ("--rollout-alpha", args.rollout_alpha),
        ("--context-covariates", args.context_covariates),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{flag} lists a duplicate: {values}")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    out_root = resolve_out_dir(args)
    out_root.mkdir(parents=True, exist_ok=True)
    arms = sweep_arms(args)
    logger.info(
        "sweeping %d arm(s) under %s: %s (primary = %s)",
        len(arms), out_root, arms, tuple(PRIMARY_ARM.values()),
    )
    if tuple(PRIMARY_ARM.values()) not in arms:
        logger.warning(
            "the PRIMARY arm %s is NOT in this sweep; only sensitivity arms will be "
            "produced and no headline number can be read off this run",
            tuple(PRIMARY_ARM.values()),
        )

    # build_regressor loads a real TabPFN V2_6, which needs the model cache dir.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)

    splits = load_splits(str(args.splits_path))
    # Warm the ROSMAP feature cache once with every id any fold will touch.
    _ALL_ROSMAP_IDS["ids"] = tuple(
        sorted({sid for f in splits["folds"] for sid in f["train"] + f["val"]})
    )
    n_available = len(splits["folds"])
    if args.n_folds > n_available:
        raise ValueError(
            f"--n-folds={args.n_folds} but {args.splits_path} defines only "
            f"{n_available} fold(s); the run would fail deep inside the per-fold context "
            "load with a bare KeyError."
        )
    if args.n_folds < n_available:
        logger.warning(
            "--n-folds=%d uses only the first %d of %d folds in %s; the cohort "
            "aggregation assumes the folds it is given are the whole design",
            args.n_folds, args.n_folds, n_available, args.splits_path,
        )
    # The SEA-AD roster (features / ids / outcome) is fold-INDEPENDENT, so the per-donor
    # .pt files are read ONCE here; only the top-K column selection is per fold.
    roster: tuple[np.ndarray, list[str], np.ndarray] | None = None
    if args.cohort == "seaad":
        roster = build_seaad_query(
            args.config, args.region, args.outcome, scored_only=False
        )

    check_manifest_compatible(out_root, args)
    fingerprint = run_fingerprint(args)
    # Written INCOMPLETE up front: a crash then leaves a detectable marker beside the
    # partially populated arm directories (see write_manifest).
    write_manifest(out_root, args)

    t_start = time.time()
    per_fold = []
    n_resumed = 0
    for fold in range(args.n_folds):
        cached = (
            None
            if args.ignore_checkpoints
            else load_fold_checkpoint(out_root, fold, fingerprint)
        )
        if cached is not None:
            logger.info("fold %d: resuming from checkpoint (skipping both forwards)", fold)
            per_fold.append(cached)
            n_resumed += 1
            continue
        query = None
        if roster is not None:
            flat, donor_ids, y_all = roster
            indices = load_validated_top_k(
                top_k_filename(Path(args.top_k_dir), args.top_k, fold, _FEATURE_SET),
                flat.shape[1],
                _FEATURE_SET,
            )
            query = seaad_fold_query(flat, donor_ids, y_all, indices)
        record = process_fold(args, fold, splits, query)
        # Persisted immediately: each fold costs two GPU forwards per estimator, so a
        # later fold failing must not discard the ones already paid for.
        save_fold_checkpoint(out_root, fold, record, fingerprint)
        per_fold.append(record)

    elapsed_min = (time.time() - t_start) / 60.0
    if n_resumed:
        logger.info(
            "%d/%d folds were resumed from checkpoints, so elapsed_min covers only the "
            "recomputed folds", n_resumed, args.n_folds,
        )
    write_outputs(out_root, per_fold, args, elapsed_min)
    # LAST: replaces the incomplete marker written before the run with the completion
    # stamp, so completed_utc is the signal that the whole sweep landed.
    write_manifest(out_root, args, elapsed_min=elapsed_min, n_folds_resumed=n_resumed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
