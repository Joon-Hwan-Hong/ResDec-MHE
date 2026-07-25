"""Sparse autoencoder over the TabPFN base's own query embedding (Task B2).

The deployed prediction is ``y_hat = y_base + f_hat_1``. The encoder-SAE
(``src/analysis/sparse_autoencoder.py``) decomposes ``f_hat_1``'s hidden states and
DISSOLVED under the v8 dissolution criteria. This module is the clean re-test on the
BASE: one 192-dim SAE over the frozen in-context model's per-query embedding. A
base-SAE that also dissolves is a characterized result, not a failure.

WHERE THE EMBEDDING COMES FROM
    ``TabPFNRegressor.get_embeddings(X, data_source="test")``
    (``tabpfn/regressor.py:1273`` -> ``tabpfn/base.py:445``) returns
    ``(n_estimators, n_queries, emsize)``. ``emsize`` is 192 for the deployed ``V2_6``
    architecture (``tabpfn/architectures/tabpfn_v2_6.py:51``,
    ``architectures/base/config.py:28``), and the tensor is the LAST feature-group
    column of the final block's output for the test rows
    (``tabpfn_v2_6.py:724 x_BRCD[:, num_train_and_thinking_rows:, -1]``), i.e. exactly
    the vector ``output_projection`` reads the prediction out of. That identity is what
    makes :func:`patch_embedding_tensor` a prediction-changing intervention rather than
    an edit to a side channel.

ENSEMBLE AGGREGATION: POOLED-SAMPLES, pinned by design section 3c
    ONE 192-dim SAE is trained on the ``n_estimators * n_queries`` POOLED embeddings
    while ``(query, estimator)`` provenance is tracked (:class:`PooledProvenance`), and
    the per-query readout is the MEAN of that query's ``n_estimators`` feature
    activations (:func:`per_query_feature_mean`). The design chose this over averaging
    the embeddings first (which collapses the per-estimator spread the pooling is there
    to expose) and over concatenating to 1536 (which mixes non-aligned per-estimator
    subspaces). Neither alternative may be substituted.

    Provenance is carried as explicit index arrays rather than left implicit in the row
    order, because every consumer here (the per-query mean, the held-out split) groups
    by query, and a transposed or reordered layout would silently average the wrong
    eight rows while every shape check still passed.

HELD-OUT SPLIT
    :func:`held_out_fold_split` partitions QUERIES by the ROSMAP fold this program
    already treats as authoritative (``outputs/splits.json``), holding out
    :data:`DEFAULT_EVAL_FOLD`. Never rows: a query's ``n_estimators`` rows are eight
    near-duplicates of one another, so a row-level split would leave siblings of every
    held-out row in the training set and the "held-out" FVE would not be held out.
    Reusing the pinned partition rather than drawing a fresh random split avoids adding
    a fraction and a seed where a justified partition already exists.

    WHAT IS AND IS NOT HELD OUT, measured against ``outputs/splits.json`` rather than
    reasoned about. Held out: the eight embedding rows of each held-out donor, which
    never enter SAE training, which is what the reported FVE requires. NOT held out:
    the held-out donors themselves, whose features and labels sat in the TabPFN context
    of every training query's forward (``val(0)`` is a subset of ``train(i)`` for all
    four other folds), and the held-out fold's own context, which is exactly the set of
    training queries (``train(0)`` equals ``union(val(1..4))``, 412 donors either way).
    Both couplings are inherent to an out-of-fold design and cannot be removed without
    refitting the base with the held-out donors excluded from context, which is out of
    scope here. So this is a held-out RECONSTRUCTION, not an independent sample.

SWEEP GRID (D30/D-open-2)
    2 architectures x 3 expansions x 5 K values = 30 cells, inherited from the encoder
    sweep (``scripts/resdec_mhe/run_sae_sweep.sh:101-104``). The encoder's fourth axis,
    ``layer in {attended, fused}``, is NOT APPLICABLE by construction: the base-SAE
    trains on ONE ``get_embeddings`` output, so there is no attended/fused distinction
    to sweep. :func:`grid_provenance` records that so a reader meeting 30 cells where
    the encoder had 60 does not read it as a dropped axis.

The SAE itself is NOT reimplemented here: training, encoding, reconstruction metrics and
cross-seed stability all come from ``src/analysis/sparse_autoencoder.py``, and
persistence from ``src/analysis/sae_io.py``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import torch

from src.analysis.sparse_autoencoder import (
    SAEModel,
    _decode_numpy,
    _encode_numpy,
    evaluate_reconstruction,
    reconstruction_metrics_from_slice,
)

__all__ = [
    "BASE_SAE_ARCHITECTURES",
    "BASE_SAE_EXPANSIONS",
    "BASE_SAE_K_VALUES",
    "DEFAULT_EVAL_FOLD",
    "DEFAULT_N_PATCH_FEATURES",
    "DEFAULT_SAE_SEED",
    "DISSOLUTION_CRITERIA",
    "QUERY_EMBEDDING_DIM",
    "BaseSAEArchitecture",
    "PooledProvenance",
    "assert_null_matches_trained",
    "extract_query_embeddings",
    "grid_provenance",
    "held_out_fold_split",
    "held_out_reconstruction",
    "patch_embedding_tensor",
    "per_query_feature_mean",
    "pool_estimator_embeddings",
    "sweep_grid",
    "top_features_by_held_out_activation",
]

# ``emsize`` of the deployed V2_6 architecture. Asserted against the extracted tensor
# rather than assumed, because a silently different width would still train an SAE.
QUERY_EMBEDDING_DIM = 192

# The three axes that transfer from the encoder sweep unchanged. The architecture axis
# carries SAEConfig's own Literal so a swept cell can be handed to it directly.
BaseSAEArchitecture = Literal["topk", "batch_topk"]
BASE_SAE_ARCHITECTURES: tuple[BaseSAEArchitecture, ...] = ("topk", "batch_topk")
BASE_SAE_EXPANSIONS = (8, 16, 32)
BASE_SAE_K_VALUES = (4, 8, 16, 32, 64)

# The encoder sweep's fourth axis, kept only to state what does NOT transfer.
_ENCODER_LAYERS = ("attended", "fused")
_ENCODER_SWEEP_SCRIPT = "scripts/resdec_mhe/run_sae_sweep.sh"

DISSOLUTION_CRITERIA = ("fve", "cross_seed_stability", "random_null", "causal_patch")

# The ROSMAP fold whose queries are held out of SAE training. One fold, not a rotation:
# a rotation would cost five sweeps for a held-out reconstruction number.
DEFAULT_EVAL_FOLD = 0

# The REFERENCE optimiser seed. The sweep grid is (architecture, expansion, k); the seed
# is a REPLICATION axis, and every downstream artifact (the null cell, the causal-patch
# report) is built against this seed. Bound once so the sweep's default and the
# dissolve stage's reference cannot drift apart and de-pair those artifacts.
DEFAULT_SAE_SEED = 0

# How many features the causal patch intervenes on by default. Matched to
# ``run_sae_causal_patching.py``'s inherited control count so the patched set and the
# random controls are the same size and the contrast is symmetric.
DEFAULT_N_PATCH_FEATURES = 10


def sweep_grid() -> tuple[tuple[BaseSAEArchitecture, int, int], ...]:
    """Every ``(architecture, expansion, k)`` cell of the 30-run base sweep."""
    return tuple(
        product(BASE_SAE_ARCHITECTURES, BASE_SAE_EXPANSIONS, BASE_SAE_K_VALUES)
    )


def grid_provenance() -> dict:
    """The grid, beside the encoder grid it inherits from and the axis it drops.

    Emitted into the sweep output so 30-versus-60 is legible as an axis that does not
    exist here, not as an axis someone chose to stop sweeping.
    """
    return {
        "n_cells": len(sweep_grid()),
        "axes": {
            "architecture": list(BASE_SAE_ARCHITECTURES),
            "expansion": list(BASE_SAE_EXPANSIONS),
            "k": list(BASE_SAE_K_VALUES),
        },
        "encoder_sweep_reference": {
            "script": _ENCODER_SWEEP_SCRIPT,
            "n_cells": (
                len(BASE_SAE_ARCHITECTURES)
                * len(_ENCODER_LAYERS)
                * len(BASE_SAE_EXPANSIONS)
                * len(BASE_SAE_K_VALUES)
            ),
            "axes": {
                "architecture": list(BASE_SAE_ARCHITECTURES),
                "layer": list(_ENCODER_LAYERS),
                "expansion": list(BASE_SAE_EXPANSIONS),
                "k": list(BASE_SAE_K_VALUES),
            },
        },
        "layer_axis": {
            "applicable": False,
            "dropped_axis": "layer",
            "reason": (
                "not applicable by construction: the base-SAE trains on ONE 192-dim "
                "get_embeddings output, so there is no attended/fused distinction to "
                "sweep. The three remaining axes are inherited from the encoder sweep "
                "unchanged (D30/D-open-2)."
            ),
        },
    }


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def extract_query_embeddings(
    regressor,
    X_query: np.ndarray,
    *,
    expected_dim: int = QUERY_EMBEDDING_DIM,
) -> np.ndarray:
    """The fitted base's per-query embedding, ``(n_estimators, n_queries, dim)``.

    Every axis is checked against something known independently of the returned tensor
    (the regressor's own ``n_estimators_``, the query matrix's row count, the deployed
    architecture's ``emsize``), because each axis confusion trains a perfectly healthy
    SAE on the wrong object.

    The estimator axis is COMPARED, never assumed to be 8, and must not be "simplified"
    back to a literal. 8 is the V2_6 constructor default, but
    ``tabpfn/preprocessing/ensemble.py:1210 scale_n_estimators_for_feature_coverage``
    raises it at fit time whenever
    ``n_estimators * max_features_per_estimator < n_total_features``, so the ensemble
    width is a runtime outcome of the feature count, not a structural guarantee. It is
    8 at the deployed top-2000 settings (Task B1's committed payloads record
    ``n_estimators: 8``), and a literal would silently mis-shape the pooled tensor the
    day that stops holding.

    The collapsed-axis case is real rather than defensive: ``tabpfn/base.py`` squeezes
    each per-estimator tensor before stacking, so a SINGLE query returns
    ``(n_estimators, dim)`` and pooling it would read the estimator axis as the query
    axis.

    Row order is assumed to match ``X_query``; tabpfn subsamples FEATURES per estimator
    but not test rows, and the row count check is what would catch a change to that.
    """
    embeddings = np.asarray(regressor.get_embeddings(X_query, data_source="test"))
    if embeddings.ndim != 3:
        raise ValueError(
            f"expected a 3-D (n_estimators, n_queries, {expected_dim}) embedding "
            f"tensor; got shape {embeddings.shape}. A 2-D result is the single-query "
            "squeeze in tabpfn/base.py, whose estimator axis would be read as the "
            "query axis."
        )
    n_estimators, n_queries, dim = embeddings.shape
    if dim != expected_dim:
        raise ValueError(
            f"query embedding width {dim} != the deployed architecture's emsize "
            f"{expected_dim}; the SAE input dimension is not what this analysis pins."
        )
    expected_estimators = int(regressor.n_estimators_)
    if n_estimators != expected_estimators:
        raise ValueError(
            f"embedding carries {n_estimators} estimator(s) but the regressor holds "
            f"{expected_estimators}; the per-estimator provenance would be wrong."
        )
    expected_queries = int(np.asarray(X_query).shape[0])
    if n_queries != expected_queries:
        raise ValueError(
            f"embedding carries {n_queries} queries but {expected_queries} were "
            "submitted; the per-query alignment would be wrong."
        )
    return embeddings.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
# pooling + provenance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PooledProvenance:
    """Which ``(query, estimator)`` pair each pooled row came from.

    ``query_index`` and ``estimator_index`` are parallel to the pooled row axis. They
    are the authority, not the row order: :meth:`reindex` lets rows be permuted or
    subset and every consumer here follows the arrays.
    """

    query_index: np.ndarray
    estimator_index: np.ndarray
    n_queries: int
    n_estimators: int

    @property
    def n_rows(self) -> int:
        return int(self.query_index.shape[0])

    def row_of(self, *, query: int, estimator: int) -> int:
        """The single pooled row holding ``(query, estimator)``."""
        matches = np.flatnonzero(
            (self.query_index == int(query)) & (self.estimator_index == int(estimator))
        )
        if matches.size != 1:
            raise ValueError(
                f"(query={query}, estimator={estimator}) maps to {matches.size} pooled "
                "row(s); exactly one is required."
            )
        return int(matches[0])

    def rows_of_queries(self, queries: Iterable[int]) -> np.ndarray:
        """Every pooled row belonging to ``queries``, ascending.

        Whole queries only: this is what keeps a held-out split from separating a
        query's near-duplicate estimator rows across the train/eval boundary.
        """
        wanted = np.asarray(list(queries), dtype=np.int64)
        if wanted.size and (wanted.min() < 0 or wanted.max() >= self.n_queries):
            raise ValueError(
                f"query index out of range [0, {self.n_queries}): "
                f"min={wanted.min()}, max={wanted.max()}"
            )
        return np.flatnonzero(np.isin(self.query_index, wanted))

    def reindex(self, rows: np.ndarray) -> PooledProvenance:
        """The provenance of a permuted or subset row selection."""
        rows = np.asarray(rows, dtype=np.int64)
        return PooledProvenance(
            query_index=self.query_index[rows],
            estimator_index=self.estimator_index[rows],
            n_queries=self.n_queries,
            n_estimators=self.n_estimators,
        )


def pool_estimator_embeddings(
    embeddings: np.ndarray,
) -> tuple[np.ndarray, PooledProvenance]:
    """Flatten ``(E, n, D)`` to ``(E * n, D)`` and record each row's origin.

    Rows are estimator-major (all of estimator 0's queries, then estimator 1's), the
    C-order flatten of the extracted tensor. The layout matters only in that the
    provenance must describe it exactly, which is what
    ``pooled[prov.row_of(query=q, estimator=e)] == embeddings[e, q]`` pins.
    """
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 3:
        raise ValueError(
            f"expected a 3-D (n_estimators, n_queries, dim) tensor; got "
            f"{embeddings.shape}"
        )
    n_estimators, n_queries, dim = embeddings.shape
    pooled = embeddings.reshape(n_estimators * n_queries, dim)
    provenance = PooledProvenance(
        query_index=np.tile(np.arange(n_queries, dtype=np.int64), n_estimators),
        estimator_index=np.repeat(np.arange(n_estimators, dtype=np.int64), n_queries),
        n_queries=int(n_queries),
        n_estimators=int(n_estimators),
    )
    return pooled, provenance


def per_query_feature_mean(
    activations: np.ndarray, provenance: PooledProvenance
) -> np.ndarray:
    """The pinned per-query readout: the mean of that query's estimator activations.

    Grouping is by ``provenance.query_index``, so the result is invariant to the pooled
    row order. Every query must contribute exactly ``provenance.n_estimators`` rows: a
    short query would otherwise be averaged over a smaller denominator and read as a
    weaker feature, which is a wiring error dressed as a result.
    """
    activations = np.asarray(activations, dtype=np.float64)
    if activations.ndim != 2:
        raise ValueError(
            f"activations must be a 2-D [n_pooled_rows, n_features] matrix; got "
            f"{activations.shape}"
        )
    if activations.shape[0] != provenance.n_rows:
        raise ValueError(
            f"activations carry {activations.shape[0]} row(s) but the provenance "
            f"describes {provenance.n_rows}"
        )
    counts = np.bincount(provenance.query_index, minlength=provenance.n_queries)
    if not np.all(counts == provenance.n_estimators):
        offenders = np.flatnonzero(counts != provenance.n_estimators)
        raise ValueError(
            f"every query must contribute exactly {provenance.n_estimators} activation "
            f"rows; {offenders.size} query/queries do not (first offenders "
            f"{offenders[:5].tolist()} with counts "
            f"{counts[offenders[:5]].tolist()})"
        )
    # Stable sort groups each query's rows contiguously in query order, so the reshape
    # below is driven by the provenance rather than by the incoming row order.
    order = np.argsort(provenance.query_index, kind="stable")
    grouped = activations[order].reshape(
        provenance.n_queries, provenance.n_estimators, activations.shape[1]
    )
    return grouped.mean(axis=1)


# --------------------------------------------------------------------------- #
# held-out split + FVE
# --------------------------------------------------------------------------- #
def held_out_fold_split(
    fold_indices: np.ndarray, *, eval_fold: int = DEFAULT_EVAL_FOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Partition QUERY indices into (train, held-out) by the pinned ROSMAP fold.

    ``fold_indices`` is the per-query fold from ``outputs/splits.json``, one entry per
    query in the extracted order. See this module's HELD-OUT SPLIT section for what the
    split does and does not isolate.
    """
    folds = np.asarray(fold_indices, dtype=np.int64)
    if folds.ndim != 1:
        raise ValueError(
            f"fold_indices must be a 1-D per-query vector; got shape {folds.shape}"
        )
    present = np.unique(folds)
    if int(eval_fold) not in present.tolist():
        raise ValueError(
            f"eval_fold={eval_fold} matches no query; the extracted folds are "
            f"{present.tolist()}"
        )
    eval_queries = np.flatnonzero(folds == int(eval_fold))
    train_queries = np.flatnonzero(folds != int(eval_fold))
    if train_queries.size == 0:
        raise ValueError(
            f"holding out fold {eval_fold} leaves no training queries: every one of "
            f"the {folds.size} queries belongs to it"
        )
    return train_queries, eval_queries


def held_out_reconstruction(
    sae: SAEModel,
    pooled: np.ndarray,
    *,
    train_rows: np.ndarray,
    eval_rows: np.ndarray,
    codes: np.ndarray | None = None,
    reconstruction: np.ndarray | None = None,
) -> dict:
    """Reconstruction metrics on the training rows and, separately, on held-out rows.

    Both are reported: the in-sample number alone cannot distinguish a dictionary that
    generalizes from one that memorised ``n_estimators * n_queries`` rows, and the
    held-out number alone hides how much was lost between the two.

    ``codes`` and ``reconstruction`` are the union-level arrays from
    ``evaluate_reconstruction_with_cached_codes``. Supplying them skips a second
    encode/decode of the whole matrix; the result is identical rather than merely
    close, because the encoder is row-wise, so a slice of the union codes IS the
    slice's codes (``reconstruction_metrics_from_slice``).
    """
    train_rows = np.asarray(train_rows, dtype=np.int64)
    eval_rows = np.asarray(eval_rows, dtype=np.int64)
    overlap = np.intersect1d(train_rows, eval_rows)
    if overlap.size:
        raise ValueError(
            f"train and eval rows overlap in {overlap.size} row(s) (first "
            f"{overlap[:5].tolist()}); the held-out metrics would not be held out"
        )
    if train_rows.size == 0 or eval_rows.size == 0:
        raise ValueError(
            f"both sides must be non-empty; got {train_rows.size} train row(s) and "
            f"{eval_rows.size} held-out row(s)"
        )
    if codes is None or reconstruction is None:
        metrics = {
            "train": evaluate_reconstruction(sae, pooled[train_rows]),
            "held_out": evaluate_reconstruction(sae, pooled[eval_rows]),
        }
    else:
        metrics = {
            "train": reconstruction_metrics_from_slice(
                pooled, codes, reconstruction, train_rows
            ),
            "held_out": reconstruction_metrics_from_slice(
                pooled, codes, reconstruction, eval_rows
            ),
        }
    return {
        **metrics,
        "n_train_rows": int(train_rows.size),
        "n_held_out_rows": int(eval_rows.size),
    }


# --------------------------------------------------------------------------- #
# random-null matching
# --------------------------------------------------------------------------- #
def assert_null_matches_trained(trained: SAEModel, null: SAEModel) -> None:
    """Refuse a random-null SAE that is not the trained SAE's structural twin.

    ``compare_trained_vs_random_sae.py:295-308`` already refuses a CONFIG mismatch
    between the two runs. This is the shape-level statement of the same requirement,
    which is what the comparison actually depends on: a decoder-direction comparison
    across different dictionary sizes or input widths is not a null, it is a different
    experiment.
    """
    mismatches: list[str] = []
    for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
        trained_shape = np.asarray(getattr(trained, name)).shape
        null_shape = np.asarray(getattr(null, name)).shape
        if trained_shape != null_shape:
            mismatches.append(f"{name}: trained {trained_shape} vs null {null_shape}")
    for field in ("architecture", "expansion", "k"):
        trained_value = getattr(trained.config, field)
        null_value = getattr(null.config, field)
        if trained_value != null_value:
            mismatches.append(f"{field}: trained {trained_value!r} vs null {null_value!r}")
    if mismatches:
        raise ValueError(
            "random-null SAE is not matched to the trained SAE: " + "; ".join(mismatches)
        )


# --------------------------------------------------------------------------- #
# causal patch
# --------------------------------------------------------------------------- #
def patch_embedding_tensor(
    embedding: torch.Tensor,
    sae: SAEModel,
    *,
    feature_idx: int | None,
    patch_value: float | None = None,
) -> torch.Tensor:
    """SAE encode -> optionally overwrite one feature -> decode, shape preserved.

    Mirrors ``run_sae_causal_patching.patch_fused_with_sae`` at the base's bottleneck.
    The hook site hands over ``[n_queries, batch, 192]``
    (``tabpfn_v2_6.py:725-726``), so any leading layout is accepted and restored; only
    the trailing axis, the SAE's input width, is constrained.

    ``feature_idx=None`` performs the round trip WITHOUT a patch. That is the baseline
    the patch effect must be read against, so the SAE's own reconstruction error is not
    counted as a causal effect.
    """
    # Index and value travel together, resolved before any work: a named feature with
    # no value is a caller error worth surfacing ahead of the encode, not after it.
    patch: tuple[int, float] | None = None
    if feature_idx is not None:
        if patch_value is None:
            raise ValueError("patch_value is required when feature_idx is not None")
        patch = (int(feature_idx), float(patch_value))
    width = int(np.asarray(sae.W_dec).shape[0])
    if embedding.shape[-1] != width:
        raise ValueError(
            f"embedding width {embedding.shape[-1]} != the SAE input width {width}"
        )
    flat = embedding.detach().cpu().numpy().reshape(-1, width)
    codes = _encode_numpy(sae, flat)
    if patch is not None:
        index, value = patch
        n_features = codes.shape[1]
        if not 0 <= index < n_features:
            raise ValueError(f"feature_idx {index} is outside [0, {n_features})")
        codes[:, index] = value
    reconstructed = _decode_numpy(sae, codes)
    return (
        torch.from_numpy(reconstructed.astype(np.float32))
        .to(embedding.device, dtype=embedding.dtype)
        .view(embedding.shape)
    )


def top_features_by_held_out_activation(
    per_query_codes: np.ndarray,
    eval_queries: np.ndarray,
    *,
    n_features: int = DEFAULT_N_PATCH_FEATURES,
) -> list[int]:
    """The features the SAE leans on hardest OUT OF SAMPLE, ties broken by index.

    Ranked by mean absolute activation over the held-out queries of the pinned
    mean-of-estimators per-query codes. This is the base-native selection rule for the
    causal patch: the encoder pipeline chose its patch target from a prior cell-type
    finding, which has no analog here, so the question asked instead is whether the
    features the dictionary most uses are the ones that move the prediction.

    Held-out rather than pooled deliberately: a feature that the dictionary fitted to
    the training queries and does not reuse is not evidence of anything, and ranking
    over all queries would let exactly that feature lead.

    ``argsort(-x, kind="stable")`` matches
    ``compare_trained_vs_random_sae._top10_decoder_cos_sim``, so the two reports order
    tied features the same way.
    """
    codes = np.asarray(per_query_codes, dtype=np.float64)
    if codes.ndim != 2:
        raise ValueError(
            f"per_query_codes must be a 2-D [n_queries, n_features] matrix; got "
            f"{codes.shape}"
        )
    queries = np.asarray(eval_queries, dtype=np.int64)
    if queries.size == 0:
        raise ValueError(
            "the held-out query set is empty, so no out-of-sample ranking exists"
        )
    if queries.min() < 0 or queries.max() >= codes.shape[0]:
        raise ValueError(
            f"held-out query index out of range [0, {codes.shape[0]}): "
            f"min={queries.min()}, max={queries.max()}"
        )
    if not 1 <= int(n_features) <= codes.shape[1]:
        raise ValueError(
            f"n_features must lie in [1, {codes.shape[1]}]; got {n_features}"
        )
    strength = np.abs(codes[queries]).mean(axis=0)
    return [int(i) for i in np.argsort(-strength, kind="stable")[: int(n_features)]]
