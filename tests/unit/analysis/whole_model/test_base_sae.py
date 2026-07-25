"""Tests for the base-SAE primitives (whole-model Task B2).

They pin, by MEASURING the behaviour rather than by constructing the object:

  * ``get_embeddings`` extraction returns ``(n_estimators, n_queries, 192)`` and
    rejects every shape that would silently mis-attribute (collapsed sample axis,
    wrong embedding width, estimator-count disagreement);
  * pooling produces ``n_estimators * n_queries`` rows with a provenance that
    ROUND-TRIPS: every ``(query, estimator)`` pair maps to the pooled row holding
    exactly that embedding, so a transposed provenance or an F-order reshape fails
    here rather than silently averaging the wrong eight rows;
  * the per-query readout is the mean of EXACTLY ``n_estimators`` activations and
    follows the provenance, not row position (a row permutation must not move it);
  * FVE is computed on HELD-OUT rows, held out by the pinned ROSMAP fold partition,
    with train/eval overlap refused and no random-fraction path left to reach;
  * the causal patch's default feature set is ranked on the HELD-OUT queries;
  * the random-null SAE is matched in shape;
  * the grid is the 30-cell inheritance with the layer axis recorded as
    not-applicable-by-construction;
  * the causal patch writes the named feature and otherwise round-trips.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.sae_io import save_sae_model
from src.analysis.sparse_autoencoder import (
    SAEConfig,
    SAEModel,
    evaluate_reconstruction,
    evaluate_reconstruction_with_cached_codes,
)
from src.analysis.whole_model.base_sae import (
    BASE_SAE_ARCHITECTURES,
    BASE_SAE_EXPANSIONS,
    BASE_SAE_K_VALUES,
    DEFAULT_EVAL_FOLD,
    DEFAULT_N_PATCH_FEATURES,
    DEFAULT_SAE_SEED,
    QUERY_EMBEDDING_DIM,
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

from scripts.resdec_mhe.whole_model.run_base_sae import (
    CROSS_SEED_COSINE_THRESHOLD,
    _EMBEDDINGS_FILE,
    _best_by,
    _causal_patch_status,
    _cross_seed,
    _random_null,
    _single_hook_target,
    assert_cell_matches_eval_fold,
    build_parser,
    cell_run_dir,
    filter_cells,
    gather_cells,
    load_embedding_bundle,
    prepare_patch_plan,
    resolve_root,
    selection_note,
    shard_cells,
    stage_dissolve,
    stage_extract,
    stage_sweep,
    write_per_query_codes,
)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
class _FakeRegressor:
    """Minimal stand-in for a fitted ``TabPFNRegressor``.

    Only the two attributes :func:`extract_query_embeddings` reads are provided,
    so the test exercises the contract the driver depends on without a GPU, a
    model download or a fit.
    """

    def __init__(self, embeddings: np.ndarray, n_estimators: int):
        self._embeddings = np.asarray(embeddings)
        self.n_estimators_ = int(n_estimators)
        self.calls: list[str] = []
        self.query_rows: list[int] = []

    def get_embeddings(self, X, data_source="test"):
        self.calls.append(data_source)
        self.query_rows.append(int(np.asarray(X).shape[0]))
        return self._embeddings


def _distinct_embeddings(n_estimators: int, n_queries: int, dim: int) -> np.ndarray:
    """``emb[e, q]`` is a vector unique to that ``(query, estimator)`` pair."""
    out = np.zeros((n_estimators, n_queries, dim), dtype=np.float32)
    for e in range(n_estimators):
        for q in range(n_queries):
            out[e, q] = np.arange(dim, dtype=np.float32) + 1000.0 * e + q
    return out


def _lossy_sae() -> SAEModel:
    """A 3-in / 2-feature SAE that can never reconstruct the third coordinate.

    ``W_dec`` spans coordinates 0 and 1 only, and the encoder is its transpose, so
    a row whose signal sits in coordinate 2 reconstructs badly while a row confined
    to the first two positive coordinates reconstructs exactly. That contrast is
    what makes "which rows was FVE computed on" measurable.
    """
    W_dec = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    return SAEModel(
        W_enc=W_dec.T.copy(),
        b_enc=np.zeros(2, dtype=np.float32),
        W_dec=W_dec,
        b_dec=np.zeros(3, dtype=np.float32),
        config=SAEConfig(architecture="topk", expansion=1, k=2),
    )


# --------------------------------------------------------------------------- #
# embedding extraction
# --------------------------------------------------------------------------- #
def test_extraction_returns_estimators_by_queries_by_192():
    emb = _distinct_embeddings(8, 5, QUERY_EMBEDDING_DIM)
    reg = _FakeRegressor(emb, n_estimators=8)

    out = extract_query_embeddings(reg, np.zeros((5, 7), dtype=np.float32))

    assert out.shape == (8, 5, QUERY_EMBEDDING_DIM)
    np.testing.assert_array_equal(out, emb)
    assert reg.calls == ["test"], "the QUERY embedding is the test-token output"
    assert reg.query_rows == [5], "the submitted query matrix reaches the regressor"


def test_extraction_rejects_wrong_embedding_width():
    reg = _FakeRegressor(_distinct_embeddings(8, 5, 64), n_estimators=8)
    with pytest.raises(ValueError, match="192"):
        extract_query_embeddings(reg, np.zeros((5, 7), dtype=np.float32))


def test_extraction_rejects_estimator_count_disagreement():
    reg = _FakeRegressor(_distinct_embeddings(4, 5, QUERY_EMBEDDING_DIM), n_estimators=8)
    with pytest.raises(ValueError, match="estimator"):
        extract_query_embeddings(reg, np.zeros((5, 7), dtype=np.float32))


def test_extraction_rejects_collapsed_sample_axis():
    """A single query makes tabpfn's ``embed.squeeze()`` drop the sample axis.

    ``base.get_embeddings`` squeezes each per-estimator tensor, so ``n_queries == 1``
    returns ``(n_estimators, dim)``. Pooling that would treat the estimator axis as
    the query axis, so it must raise rather than reshape.
    """
    reg = _FakeRegressor(np.zeros((8, QUERY_EMBEDDING_DIM), dtype=np.float32), n_estimators=8)
    with pytest.raises(ValueError, match="3-D"):
        extract_query_embeddings(reg, np.zeros((1, 7), dtype=np.float32))


def test_extraction_rejects_query_row_count_disagreement():
    reg = _FakeRegressor(_distinct_embeddings(8, 5, QUERY_EMBEDDING_DIM), n_estimators=8)
    with pytest.raises(ValueError, match="quer"):
        extract_query_embeddings(reg, np.zeros((6, 7), dtype=np.float32))


# --------------------------------------------------------------------------- #
# pooling + provenance
# --------------------------------------------------------------------------- #
def test_pooling_produces_8n_rows_of_the_embedding_width():
    emb = _distinct_embeddings(8, 12, QUERY_EMBEDDING_DIM)
    pooled, prov = pool_estimator_embeddings(emb)
    assert pooled.shape == (8 * 12, QUERY_EMBEDDING_DIM)
    assert (prov.n_queries, prov.n_estimators) == (12, 8)
    assert prov.query_index.shape == (96,)
    assert prov.estimator_index.shape == (96,)


def test_provenance_round_trips_every_query_estimator_pair():
    """The row a ``(query, estimator)`` pair claims must hold THAT embedding.

    Asymmetric on purpose (3 estimators, 5 queries) so a transposed provenance is
    not accidentally consistent, and every pair's vector is distinct so an F-order
    reshape cannot pass either.
    """
    emb = _distinct_embeddings(3, 5, 4)
    pooled, prov = pool_estimator_embeddings(emb)

    for e, q in product(range(3), range(5)):
        row = prov.row_of(query=q, estimator=e)
        np.testing.assert_array_equal(pooled[row], emb[e, q])


def test_provenance_axes_are_not_interchangeable():
    """``(q=0, e=1)`` and ``(q=1, e=0)`` are different rows holding different data.

    A provenance built with ``repeat``/``tile`` swapped satisfies the shape and the
    count checks and fails only here.
    """
    emb = _distinct_embeddings(3, 5, 4)
    pooled, prov = pool_estimator_embeddings(emb)

    row_q0_e1 = prov.row_of(query=0, estimator=1)
    row_q1_e0 = prov.row_of(query=1, estimator=0)

    assert row_q0_e1 != row_q1_e0
    np.testing.assert_array_equal(pooled[row_q0_e1], emb[1, 0])
    np.testing.assert_array_equal(pooled[row_q1_e0], emb[0, 1])


def test_pooled_rows_for_queries_keeps_a_querys_estimator_rows_together():
    """The held-out split must move a query's rows as ONE unit.

    Splitting them would leave seven near-duplicate siblings of every held-out row
    in the training set, so the "held-out" FVE would not be held out at all.
    """
    emb = _distinct_embeddings(8, 10, 4)
    _pooled, prov = pool_estimator_embeddings(emb)

    rows = prov.rows_of_queries([2, 7])

    assert rows.size == 8 * 2
    assert set(prov.query_index[rows].tolist()) == {2, 7}
    assert sorted(prov.estimator_index[rows[prov.query_index[rows] == 2]].tolist()) == list(
        range(8)
    )


def test_pooled_rows_for_queries_rejects_an_out_of_range_query():
    emb = _distinct_embeddings(3, 4, 2)
    _pooled, prov = pool_estimator_embeddings(emb)
    with pytest.raises(ValueError, match="range"):
        prov.rows_of_queries([4])


# --------------------------------------------------------------------------- #
# per-query readout
# --------------------------------------------------------------------------- #
def test_per_query_readout_is_the_mean_of_exactly_n_estimators_activations():
    emb = _distinct_embeddings(8, 3, 2)
    _pooled, prov = pool_estimator_embeddings(emb)
    # Activation of row r = its estimator index, so query q's mean is
    # (0+1+...+7)/8 = 3.5 in every feature, hand-computed and independent of q.
    activations = np.repeat(
        prov.estimator_index.astype(np.float64)[:, None], 4, axis=1
    )

    readout = per_query_feature_mean(activations, prov)

    assert readout.shape == (3, 4)
    np.testing.assert_allclose(readout, np.full((3, 4), 3.5))


def test_per_query_readout_follows_provenance_not_row_order():
    """Permuting the pooled rows (and the provenance with them) changes nothing.

    An implementation that reshaped the activation block positionally would pass
    every other test here and fail this one.
    """
    rng = np.random.default_rng(0)
    emb = _distinct_embeddings(8, 6, 3)
    _pooled, prov = pool_estimator_embeddings(emb)
    activations = rng.normal(size=(prov.n_rows, 5))

    expected = per_query_feature_mean(activations, prov)

    order = rng.permutation(prov.n_rows)
    shuffled = prov.reindex(order)
    np.testing.assert_allclose(
        per_query_feature_mean(activations[order], shuffled), expected
    )


def test_per_query_readout_rejects_a_query_missing_an_estimator():
    emb = _distinct_embeddings(8, 4, 2)
    _pooled, prov = pool_estimator_embeddings(emb)
    keep = np.ones(prov.n_rows, dtype=bool)
    keep[prov.row_of(query=1, estimator=3)] = False
    partial = prov.reindex(np.flatnonzero(keep))

    with pytest.raises(ValueError, match="8"):
        per_query_feature_mean(np.zeros((partial.n_rows, 2)), partial)


def test_per_query_readout_rejects_row_count_mismatch():
    emb = _distinct_embeddings(8, 4, 2)
    _pooled, prov = pool_estimator_embeddings(emb)
    with pytest.raises(ValueError, match="row"):
        per_query_feature_mean(np.zeros((prov.n_rows - 1, 2)), prov)


# --------------------------------------------------------------------------- #
# held-out split + FVE
# --------------------------------------------------------------------------- #
def test_fold_split_holds_out_exactly_the_named_fold():
    """The held-out set is the fold's membership, not a count that happens to match."""
    folds = np.array([0, 1, 2, 0, 3, 4, 1, 0])
    train_q, eval_q = held_out_fold_split(folds, eval_fold=0)
    np.testing.assert_array_equal(eval_q, [0, 3, 7])
    np.testing.assert_array_equal(train_q, [1, 2, 4, 5, 6])


def test_fold_split_is_disjoint_and_covers_every_query():
    folds = np.repeat(np.arange(5), 4)
    train_q, eval_q = held_out_fold_split(folds, eval_fold=3)
    assert np.intersect1d(train_q, eval_q).size == 0
    np.testing.assert_array_equal(np.union1d(train_q, eval_q), np.arange(20))
    assert eval_q.size == 4


def test_fold_split_defaults_to_fold_zero():
    folds = np.array([0, 1, 1, 0])
    assert DEFAULT_EVAL_FOLD == 0
    default_train, default_eval = held_out_fold_split(folds)
    explicit_train, explicit_eval = held_out_fold_split(folds, eval_fold=0)
    np.testing.assert_array_equal(default_eval, explicit_eval)
    np.testing.assert_array_equal(default_train, explicit_train)


def test_fold_split_rejects_a_fold_no_query_belongs_to():
    with pytest.raises(ValueError, match="eval_fold"):
        held_out_fold_split(np.array([0, 1, 2]), eval_fold=7)


def test_fold_split_rejects_a_partition_that_leaves_no_training_queries():
    with pytest.raises(ValueError, match="training"):
        held_out_fold_split(np.zeros(6, dtype=int), eval_fold=0)


def test_fve_is_computed_on_the_held_out_rows_only():
    """The reported held-out FVE must equal the eval slice's, not the union's."""
    sae = _lossy_sae()
    # Rows 0-7 sit in the span of the decoder (reconstructed exactly); rows 8-11
    # carry all their signal in the coordinate the decoder cannot reach.
    pooled = np.zeros((12, 3), dtype=np.float32)
    pooled[:8, :2] = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    pooled[8:, 2] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    train_rows = np.arange(8)
    eval_rows = np.arange(8, 12)

    out = held_out_reconstruction(sae, pooled, train_rows=train_rows, eval_rows=eval_rows)

    expected_eval = evaluate_reconstruction(sae, pooled[eval_rows])
    union = evaluate_reconstruction(sae, pooled)
    assert out["held_out"]["fve"] == pytest.approx(expected_eval["fve"])
    assert out["train"]["fve"] == pytest.approx(1.0)
    assert out["held_out"]["fve"] < 0.5
    assert out["held_out"]["fve"] != pytest.approx(union["fve"])
    assert out["n_train_rows"] == 8
    assert out["n_held_out_rows"] == 4


def test_cached_codes_give_the_same_held_out_metrics_as_a_fresh_encode():
    """The cached path exists to drop a redundant encode/decode of the whole matrix.

    Numerically identical rather than merely close, because the encoder is row-wise, so
    a slice of the union codes IS the slice's codes.
    """
    sae = _lossy_sae()
    pooled = np.zeros((12, 3), dtype=np.float32)
    pooled[:8, :2] = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    pooled[8:, 2] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    train_rows, eval_rows = np.arange(8), np.arange(8, 12)

    fresh = held_out_reconstruction(
        sae, pooled, train_rows=train_rows, eval_rows=eval_rows
    )
    _metrics, codes, reconstruction = evaluate_reconstruction_with_cached_codes(
        sae, pooled
    )
    cached = held_out_reconstruction(
        sae, pooled, train_rows=train_rows, eval_rows=eval_rows,
        codes=codes, reconstruction=reconstruction,
    )
    for split in ("train", "held_out"):
        assert cached[split] == fresh[split]


def test_held_out_reconstruction_refuses_overlapping_rows():
    sae = _lossy_sae()
    pooled = np.arange(36, dtype=np.float32).reshape(12, 3)
    with pytest.raises(ValueError, match="overlap"):
        held_out_reconstruction(
            sae, pooled, train_rows=np.arange(8), eval_rows=np.arange(6, 12)
        )


# --------------------------------------------------------------------------- #
# causal-patch feature selection
# --------------------------------------------------------------------------- #
def test_top_features_rank_on_the_held_out_queries_only():
    """Feature 0 dominates in training and is silent out of sample.

    Ranking over every query would put it first; ranking over the held-out queries,
    which is what the criterion asks for, must not.
    """
    per_query_codes = np.zeros((6, 3), dtype=np.float64)
    per_query_codes[:4, 0] = 100.0   # training queries only
    per_query_codes[:, 1] = 5.0      # everywhere
    per_query_codes[4:, 2] = 1.0     # held-out queries only, but weaker than feature 1

    ranked = top_features_by_held_out_activation(
        per_query_codes, eval_queries=np.array([4, 5]), n_features=3
    )

    assert ranked == [1, 2, 0]


def test_top_features_are_ordered_by_mean_absolute_activation():
    per_query_codes = np.array([[0.0, 3.0, -9.0], [2.0, 3.0, 1.0]])
    ranked = top_features_by_held_out_activation(
        per_query_codes, eval_queries=np.array([0, 1]), n_features=2
    )
    # Means of |activation|: feature 2 -> 5.0, feature 1 -> 3.0, feature 0 -> 1.0.
    assert ranked == [2, 1]


def test_top_features_break_ties_by_index():
    per_query_codes = np.array([[4.0, 4.0, 4.0]])
    ranked = top_features_by_held_out_activation(
        per_query_codes, eval_queries=np.array([0]), n_features=3
    )
    assert ranked == [0, 1, 2]


def test_top_features_default_count_matches_the_inherited_control_count():
    assert DEFAULT_N_PATCH_FEATURES == 10


def test_top_features_rejects_more_features_than_the_dictionary_holds():
    with pytest.raises(ValueError, match="n_features"):
        top_features_by_held_out_activation(
            np.zeros((2, 3)), eval_queries=np.array([0]), n_features=4
        )


def test_top_features_rejects_an_empty_held_out_set():
    with pytest.raises(ValueError, match="empty"):
        top_features_by_held_out_activation(
            np.zeros((2, 3)), eval_queries=np.array([], dtype=int), n_features=1
        )


# --------------------------------------------------------------------------- #
# random-null shape matching
# --------------------------------------------------------------------------- #
def test_matched_null_is_accepted():
    trained = _lossy_sae()
    null = _lossy_sae()
    null.W_enc = null.W_enc + 0.5  # different weights, identical shapes
    assert assert_null_matches_trained(trained, null) is None


def test_null_with_a_different_dictionary_size_raises():
    trained = _lossy_sae()
    null = _lossy_sae()
    null.W_enc = np.zeros((4, 3), dtype=np.float32)
    null.W_dec = np.zeros((3, 4), dtype=np.float32)
    null.b_enc = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="W_enc"):
        assert_null_matches_trained(trained, null)


def test_null_with_a_different_input_width_raises():
    trained = _lossy_sae()
    null = _lossy_sae()
    null.W_dec = np.zeros((5, 2), dtype=np.float32)
    null.b_dec = np.zeros(5, dtype=np.float32)
    with pytest.raises(ValueError, match="W_dec"):
        assert_null_matches_trained(trained, null)


def test_null_with_a_different_config_raises():
    trained = _lossy_sae()
    null = _lossy_sae()
    null.config = SAEConfig(architecture="batch_topk", expansion=1, k=2)
    with pytest.raises(ValueError, match="architecture"):
        assert_null_matches_trained(trained, null)


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #
def test_sweep_grid_is_the_thirty_cell_three_axis_inheritance():
    grid = sweep_grid()
    assert len(grid) == 30
    assert len(set(grid)) == 30
    assert set(grid) == set(
        product(BASE_SAE_ARCHITECTURES, BASE_SAE_EXPANSIONS, BASE_SAE_K_VALUES)
    )
    assert all(len(cell) == 3 for cell in grid), "no fourth (layer) axis"


def test_grid_provenance_records_the_layer_axis_as_not_applicable():
    prov = grid_provenance()
    assert prov["n_cells"] == 30
    assert set(prov["axes"]) == {"architecture", "expansion", "k"}
    assert prov["layer_axis"]["applicable"] is False
    assert prov["layer_axis"]["dropped_axis"] == "layer"
    assert prov["encoder_sweep_reference"]["n_cells"] == 60
    assert prov["encoder_sweep_reference"]["axes"]["layer"] == ["attended", "fused"]


# --------------------------------------------------------------------------- #
# causal patch
# --------------------------------------------------------------------------- #
def test_patch_without_a_feature_is_the_bare_sae_round_trip():
    sae = _lossy_sae()
    x = torch.tensor([[2.0, 3.0, 5.0]], dtype=torch.float32)
    out = patch_embedding_tensor(x, sae, feature_idx=None, patch_value=None)
    # h = ReLU([2, 3]) with k=2 keeps both; decode drops coordinate 2.
    torch.testing.assert_close(out, torch.tensor([[2.0, 3.0, 0.0]]))
    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_patch_writes_the_named_feature_and_leaves_the_others():
    """Feature 1, not feature 0: patching index 0 is where an ignored index hides."""
    sae = _lossy_sae()
    x = torch.tensor([[2.0, 3.0, 5.0]], dtype=torch.float32)
    out = patch_embedding_tensor(x, sae, feature_idx=1, patch_value=10.0)
    torch.testing.assert_close(out, torch.tensor([[2.0, 10.0, 0.0]]))


def test_patch_preserves_a_three_dimensional_layout():
    """The hook site hands over ``[n_queries, batch, 192]``, not a flat matrix."""
    sae = _lossy_sae()
    x = torch.tensor([[[2.0, 3.0, 5.0]], [[4.0, 1.0, 9.0]]], dtype=torch.float32)
    out = patch_embedding_tensor(x, sae, feature_idx=1, patch_value=7.0)
    assert out.shape == (2, 1, 3)
    torch.testing.assert_close(
        out, torch.tensor([[[2.0, 7.0, 0.0]], [[4.0, 7.0, 0.0]]])
    )


def test_patch_requires_a_value_when_a_feature_is_named():
    sae = _lossy_sae()
    with pytest.raises(ValueError, match="patch_value"):
        patch_embedding_tensor(
            torch.zeros((1, 3)), sae, feature_idx=0, patch_value=None
        )


def test_patch_rejects_a_width_the_sae_was_not_trained_on():
    sae = _lossy_sae()
    with pytest.raises(ValueError, match="width"):
        patch_embedding_tensor(torch.zeros((2, 4)), sae, feature_idx=None)


def test_patch_rejects_a_feature_index_outside_the_dictionary():
    sae = _lossy_sae()
    with pytest.raises(ValueError, match="outside"):
        patch_embedding_tensor(
            torch.zeros((1, 3)), sae, feature_idx=9, patch_value=1.0
        )


def test_top_features_rejects_a_held_out_index_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        top_features_by_held_out_activation(
            np.zeros((2, 3)), eval_queries=np.array([5]), n_features=1
        )


# --------------------------------------------------------------------------- #
# driver: cell layout, sharding, aggregation
# --------------------------------------------------------------------------- #
def _write_cell(
    root, architecture, expansion, k, seed, *, fve_full, fve_held_out, eval_fold=0,
    negative_control=False,
):
    """A sweep cell on disk in exactly the layout the sweep stage writes."""
    run_dir = cell_run_dir(root, architecture, expansion, k, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "reconstruction_metrics.json").write_text(
        json.dumps({
            "config": {"architecture": architecture, "expansion": expansion,
                       "k": k, "seed": seed},
            "layer": "base_query",
            "n_input": 192,
            "full": {"fve": fve_full, "l0_mean": float(k), "dead_fraction": 0.0},
            "held_out": {"fve": fve_held_out},
            "held_out_split": {"scheme": "rosmap_fold", "eval_fold": eval_fold},
            "negative_control": negative_control,
        })
    )
    return run_dir


def test_cell_directory_carries_no_layer_segment():
    """The encoder layout is ``{arch}/{layer}/exp..``; the base has no layer axis."""
    path = cell_run_dir(Path("/root"), "batch_topk", 16, 8, 0)
    assert path.relative_to("/root").parts == ("batch_topk", "exp16_k8_seed0")


def test_shards_partition_the_grid_exactly_once():
    grid = list(sweep_grid())
    shard_a = shard_cells(grid, shard_index=0, n_shards=2)
    shard_b = shard_cells(grid, shard_index=1, n_shards=2)
    assert len(shard_a) + len(shard_b) == len(grid)
    assert set(shard_a).isdisjoint(shard_b)
    assert set(shard_a) | set(shard_b) == set(grid)


def test_shard_index_outside_the_shard_count_raises():
    with pytest.raises(ValueError, match="shard-index"):
        shard_cells(list(sweep_grid()), shard_index=2, n_shards=2)


def test_gather_cells_reads_the_sweep_layout_and_ignores_a_sibling_arm(tmp_path):
    _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=2)
    _write_cell(tmp_path, "batch_topk", 16, 8, 0, fve_full=0.8, fve_held_out=0.6,
                eval_fold=2)
    # The random-null arm lives in a sibling root under the same parent; gathering it
    # as one of this root's cells would compare a control against itself.
    _write_cell(tmp_path / "negative_control", "topk", 8, 4, 0,
                fve_full=0.1, fve_held_out=0.05)

    rows = gather_cells(tmp_path)

    assert len(rows) == 2
    assert {r["architecture"] for r in rows} == {"topk", "batch_topk"}
    assert all(r["fve_held_out"] >= 0.5 for r in rows)
    # The split the cell was trained under survives aggregation, so a reader can see
    # which fold every reported FVE is held out against.
    assert {r["eval_fold"] for r in rows} == {2}


def test_sweep_holds_out_fold_zero_and_offers_no_random_split_path():
    """The split is the pinned fold partition; the random-fraction path is gone.

    A remaining ``--eval-fraction`` would let a number be produced on an unpinned
    split, which is exactly what the fold ruling removes.

    The ``eval_fold`` assertion is the behavioural half. The rejected-flag loop is a
    NAME-level tripwire only: it passes for any string the parser does not register,
    so it catches the flags coming back under these names and nothing more.
    """
    parsed = build_parser().parse_args(["sweep"])
    assert parsed.eval_fold == 0
    for removed in ("--eval-fraction", "--split-seed"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["sweep", removed, "0.2"])


def test_patch_features_are_optional_so_the_data_driven_default_applies():
    parsed = build_parser().parse_args(["patch", "--sae-dir", "somewhere"])
    assert parsed.patch_features is None
    assert parsed.eval_fold == 0


def test_patch_accepts_a_cell_trained_under_the_same_held_out_fold(tmp_path):
    run_dir = _write_cell(
        tmp_path, "topk", 8, 4, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=3
    )
    assert assert_cell_matches_eval_fold(run_dir, 3) is None


def test_patch_refuses_a_cell_trained_under_a_different_held_out_fold(tmp_path):
    """A mismatch would rank the patch features on queries the SAE trained on.

    That leak fails nowhere: it produces a plausible number that overstates the
    features' causal effect, so the check must fail closed.
    """
    run_dir = _write_cell(
        tmp_path, "topk", 8, 4, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=1
    )
    with pytest.raises(ValueError, match="fold 1"):
        assert_cell_matches_eval_fold(run_dir, 0)


def test_patch_refuses_a_cell_with_no_metrics_file(tmp_path):
    missing = tmp_path / "topk" / "exp8_k4_seed0"
    missing.mkdir(parents=True)
    with pytest.raises(ValueError, match=r"reconstruction_metrics\.json"):
        assert_cell_matches_eval_fold(missing, 0)


def test_patch_refuses_a_cell_that_records_no_held_out_fold(tmp_path):
    """A cell predating the recorded split cannot be SHOWN to match, so it is refused."""
    run_dir = tmp_path / "topk" / "exp8_k4_seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "reconstruction_metrics.json").write_text(
        json.dumps({"config": {"architecture": "topk"}, "full": {"fve": 0.9}})
    )
    with pytest.raises(ValueError, match="records no held-out fold"):
        assert_cell_matches_eval_fold(run_dir, 0)


def test_cell_filter_narrows_the_grid_to_the_named_cell():
    filtered = filter_cells(list(sweep_grid()), architectures=["topk"],
                            expansions=[8], ks=[4])
    assert filtered == [("topk", 8, 4)]


def test_no_cell_filter_keeps_the_whole_grid():
    assert filter_cells(list(sweep_grid())) == list(sweep_grid())


def test_cell_filter_refuses_a_selection_that_matches_no_cell():
    """An empty selection would sweep nothing while reporting success."""
    with pytest.raises(ValueError, match="no cell"):
        filter_cells(list(sweep_grid()), ks=[5])


# --------------------------------------------------------------------------- #
# driver: on-disk stage boundaries
# --------------------------------------------------------------------------- #
def _write_embeddings(
    root, *, n_estimators=3, n_folds=5, per_fold=2, dim=QUERY_EMBEDDING_DIM,
    held_out_offset=0.0, negative_control=False, values=None,
):
    """A synthetic embeddings npz in exactly the layout the extract stage writes.

    The width defaults to the deployed 192 because the driver's loader refuses any
    other, which is a guard worth keeping: a fixture that needed it relaxed would stop
    testing the deployed path.
    """
    root.mkdir(parents=True, exist_ok=True)
    n_queries = n_folds * per_fold
    fold_indices = np.repeat(np.arange(n_folds), per_fold).astype(np.int64)
    if values is None:
        rng = np.random.default_rng(0)
        embeddings = rng.normal(
            scale=0.01, size=(n_estimators, n_queries, dim)
        ).astype(np.float32)
        embeddings[:, fold_indices == 0, :] += held_out_offset
    else:
        embeddings = np.asarray(values, dtype=np.float32)
    np.savez(
        root / _EMBEDDINGS_FILE,
        embeddings=embeddings,
        subject_ids=np.array([f"S{i:02d}" for i in range(n_queries)], dtype=object),
        fold_indices=fold_indices,
        y_true=np.arange(n_queries, dtype=np.float64),
        n_estimators=np.array(n_estimators),
        embedding_dim=np.array(embeddings.shape[2]),
        provenance_json=np.array(
            # The same keys the extract stage stamps, so a guard that reads them is
            # exercised rather than skipped.
            json.dumps({
                "cohort": "rosmap",
                "negative_control": negative_control,
                "base_bracket": "raw",
                "top_k": 2000,
                "seed": 42,
            }),
            dtype=object,
        ),
    )
    return embeddings, fold_indices


def _write_sae_model(run_dir, *, n, m, architecture="topk", k=None, seed=0,
                     signed_identity=False):
    """A trained-SAE npz in the layout ``save_sae_model`` writes.

    ``signed_identity`` builds an encoder whose feature ``i`` reads input dim ``i``
    and whose feature ``m/2 + i`` reads its negation, so a test can dictate exactly
    which features a given embedding activates. That layout fixes ``m`` at ``2 * n``,
    so the caller's ``m`` is checked rather than silently overwritten: a fixture that
    quietly ignored an argument would leave the caller believing it had set something.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if signed_identity:
        if m != 2 * n:
            raise ValueError(
                f"signed_identity fixes the dictionary at m = 2 * n = {2 * n}; "
                f"got m={m} with n={n}"
            )
        half = np.eye(n, dtype=np.float32)
        W_enc = np.concatenate([half, -half], axis=0)
    else:
        W_enc = np.random.default_rng(seed).normal(size=(m, n)).astype(np.float32)
    sae = SAEModel(
        W_enc=W_enc,
        b_enc=np.zeros(m, dtype=np.float32),
        W_dec=W_enc.T.copy(),
        b_dec=np.zeros(n, dtype=np.float32),
        config=SAEConfig(architecture=architecture, expansion=m // n,
                         k=m if k is None else k, seed=seed),
        activation_stats={
            "mean": np.zeros(m, dtype=np.float32),
            "std": np.ones(m, dtype=np.float32),
            "fraction_active": np.linspace(1.0, 0.0, m, dtype=np.float32),
            "is_dead": np.zeros(m, dtype=bool),
        },
    )
    save_sae_model(sae, run_dir / "sae_model.npz")
    return sae


def test_sweep_trains_on_the_train_rows_only_and_stamps_the_grid(tmp_path):
    """End to end through the driver's own loader, writer and split.

    The library primitives are unit-tested; this pins the WIRING that composes them,
    which no library test can see. The held-out fold is offset far from the rest, so
    the decoder bias (initialised to the mean of the rows actually trained on) MEASURES
    the training set rather than trusting the count the json reports.
    """
    embeddings, fold_indices = _write_embeddings(tmp_path, held_out_offset=100.0)
    pooled, provenance = pool_estimator_embeddings(embeddings)
    train_queries, eval_queries = held_out_fold_split(fold_indices, eval_fold=0)
    train_rows = provenance.rows_of_queries(train_queries)

    args = build_parser().parse_args([
        "sweep", "--out-dir", str(tmp_path), "--only-architecture", "topk",
        "--only-expansion", "8", "--only-k", "4", "--n-steps", "5", "--seed", "0",
    ])
    assert stage_sweep(args) == 0

    run_dir = cell_run_dir(tmp_path, "topk", 8, 4, 0)
    payload = json.loads((run_dir / "reconstruction_metrics.json").read_text())

    # Pooled-samples, not average-first: one row per (query, estimator).
    assert payload["n_pooled_rows"] == pooled.shape[0] == 30
    assert payload["n_train_rows"] == train_rows.size == 24
    assert payload["held_out_split"]["n_held_out_queries"] == eval_queries.size == 2
    assert payload["held_out_split"]["eval_fold"] == 0
    # The D30 30-versus-60 rationale reaches the artifact.
    assert payload["grid"]["n_cells"] == 30
    assert payload["grid"]["layer_axis"]["applicable"] is False

    b_dec = np.load(run_dir / "sae_model.npz", allow_pickle=True)["b_dec"]
    train_mean = pooled[train_rows].mean(axis=0)
    all_mean = pooled.mean(axis=0)
    assert np.abs(b_dec - train_mean).max() < 1.0
    assert np.abs(b_dec - all_mean).max() > 10.0


def test_patch_plan_ranks_features_on_the_held_out_queries(tmp_path):
    """Feature 1 wins out of sample, feature 0 wins overall; the plan must pick 1."""
    n, per_fold, n_estimators = QUERY_EMBEDDING_DIM, 2, 3
    values = np.zeros((n_estimators, 10, n), dtype=np.float32)
    fold_indices = np.repeat(np.arange(5), per_fold)
    values[:, fold_indices != 0, 0] = 200.0
    values[:, fold_indices == 0, 1] = 50.0
    _write_embeddings(tmp_path, values=values)
    cell = cell_run_dir(tmp_path, "topk", 2, 2 * n, 0)
    _write_sae_model(cell, n=n, m=2 * n, signed_identity=True)
    _write_cell(tmp_path, "topk", 2, 2 * n, 0, fve_full=0.9, fve_held_out=0.5,
                eval_fold=0)

    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
        "--n-random-controls", "2",
    ])
    plan = prepare_patch_plan(args)

    np.testing.assert_array_equal(plan["eval_queries"], [0, 1])
    assert plan["patch_features"][0] == 1, "ranked on all queries, feature 0 would lead"
    assert len(plan["patch_features"]) == 10
    assert set(plan["control_features"]).isdisjoint(plan["patch_features"])
    assert plan["per_query_codes"].shape == (10, 2 * n)


def test_patch_plan_refuses_a_cell_from_a_different_held_out_fold(tmp_path):
    """The cross-stage guard must be WIRED, not merely present."""
    _write_embeddings(tmp_path)
    cell = cell_run_dir(tmp_path, "topk", 2, 384, 0)
    _write_sae_model(cell, n=QUERY_EMBEDDING_DIM, m=384, signed_identity=True)
    _write_cell(tmp_path, "topk", 2, 384, 0, fve_full=0.9, fve_held_out=0.5,
                eval_fold=3)

    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
    ])
    with pytest.raises(ValueError, match="fold 3"):
        prepare_patch_plan(args)


def test_patch_plan_refuses_control_arm_embeddings(tmp_path):
    """The patch fits on TRUE labels, so control embeddings would be mis-encoded."""
    _write_embeddings(tmp_path, negative_control=True)
    cell = cell_run_dir(tmp_path, "topk", 2, 384, 0)
    _write_sae_model(cell, n=QUERY_EMBEDDING_DIM, m=384, signed_identity=True)
    _write_cell(tmp_path, "topk", 2, 384, 0, fve_full=0.9, fve_held_out=0.5,
                eval_fold=0)

    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
    ])
    with pytest.raises(ValueError, match="negative_control"):
        prepare_patch_plan(args)


def _codes_plan(**overrides):
    plan = {
        "per_query_codes": np.arange(12.0).reshape(4, 3),
        "subject_ids": np.array(["A", "B", "C", "D"], dtype=object),
        "fold_indices": np.array([0, 0, 1, 1]),
        "eval_queries": np.array([0, 1]),
        "sae_dir": Path("/root/topk/exp8_k4_seed0"),
        "eval_fold": 0,
    }
    plan.update(overrides)
    return plan


def test_per_query_codes_are_persisted_with_the_run_that_produced_them(tmp_path):
    """The design's named readout is an artifact, not an intermediate.

    One file per root, so like the patch report its mere existence cannot say which
    cell it describes; the stamp is what makes it identifiable.
    """
    plan = _codes_plan()
    out_path = tmp_path / "base_sae_per_query_codes.npz"
    write_per_query_codes(out_path, plan)

    loaded = np.load(out_path, allow_pickle=True)
    np.testing.assert_allclose(loaded["per_query_codes"], plan["per_query_codes"])
    np.testing.assert_array_equal(loaded["subject_ids"], plan["subject_ids"])
    np.testing.assert_array_equal(loaded["fold_indices"], plan["fold_indices"])
    np.testing.assert_array_equal(loaded["eval_queries"], plan["eval_queries"])
    assert loaded["sae_dir"].item() == str(plan["sae_dir"])
    assert int(loaded["eval_fold"]) == 0


def test_per_query_codes_writer_refuses_arrays_that_disagree_in_length(tmp_path):
    plan = _codes_plan(fold_indices=np.array([0, 0, 1]))
    with pytest.raises(ValueError, match="length"):
        write_per_query_codes(tmp_path / "codes.npz", plan)


def _null_pair(tmp_path, *, trained_control=False, null_control=True,
               null_fold=0, null_m=384, write_null_metrics=True):
    """An observed root and a control root, each holding the same matched cell."""
    trained_dir = _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=0.9,
                              fve_held_out=0.5, eval_fold=0,
                              negative_control=trained_control)
    _write_sae_model(trained_dir, n=QUERY_EMBEDDING_DIM, m=384)
    null_root = tmp_path / "negative_control"
    if write_null_metrics:
        _write_cell(null_root, "topk", 8, 4, 0, fve_full=0.3, fve_held_out=0.1,
                    eval_fold=null_fold, negative_control=null_control)
    null_dir = cell_run_dir(null_root, "topk", 8, 4, 0)
    _write_sae_model(null_dir, n=QUERY_EMBEDDING_DIM, m=null_m)
    return null_root, gather_cells(tmp_path)[0]


def test_random_null_computes_against_a_properly_swept_control_arm(tmp_path):
    null_root, cell = _null_pair(tmp_path)
    out = _random_null(tmp_path, null_root, cell)
    assert out["status"] == "computed"
    assert out["fve_held_out_difference"] == pytest.approx(0.4)


def test_random_null_refuses_the_observed_root_as_its_own_null(tmp_path):
    """The correct --null-root is this path plus ONE segment, so the typo is likely.

    Accepted, it compares the trained cell against itself and returns a perfect
    zero difference, which reads as a textbook dissolution verdict.
    """
    _null_pair(tmp_path)
    cell = gather_cells(tmp_path)[0]
    with pytest.raises(ValueError, match="same root"):
        _random_null(tmp_path, tmp_path, cell)


def test_random_null_refuses_a_null_cell_that_is_not_the_control_arm(tmp_path):
    null_root, cell = _null_pair(tmp_path, null_control=False)
    with pytest.raises(ValueError, match="negative_control"):
        _random_null(tmp_path, null_root, cell)


def test_random_null_refuses_a_null_cell_with_no_control_stamp(tmp_path):
    """A missing stamp fails CLOSED: an unprovable control is not a control."""
    null_root, cell = _null_pair(tmp_path)
    null_metrics = cell_run_dir(null_root, "topk", 8, 4, 0) / "reconstruction_metrics.json"
    payload = json.loads(null_metrics.read_text())
    del payload["negative_control"]
    null_metrics.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="negative_control"):
        _random_null(tmp_path, null_root, cell)


def test_random_null_refuses_a_trained_cell_that_is_itself_the_control_arm(tmp_path):
    null_root, cell = _null_pair(tmp_path, trained_control=True)
    with pytest.raises(ValueError, match="observed arm"):
        _random_null(tmp_path, null_root, cell)


def test_random_null_is_unavailable_when_the_null_cell_has_no_metrics(tmp_path):
    """Model written, metrics not: the normal state a killed sweep leaves behind.

    Raising here would abort stage_dissolve and discard the other three criteria.
    """
    null_root, cell = _null_pair(tmp_path, write_null_metrics=False)
    out = _random_null(tmp_path, null_root, cell)
    assert out["status"] == "unavailable"
    assert "scope" in out


def test_random_null_refuses_a_null_of_a_different_dictionary_size(tmp_path):
    """Pins that _random_null CALLS assert_null_matches_trained."""
    null_root, cell = _null_pair(tmp_path, null_m=768)
    with pytest.raises(ValueError, match="W_enc"):
        _random_null(tmp_path, null_root, cell)


def test_random_null_refuses_a_null_swept_under_a_different_fold(tmp_path):
    """Subtracting FVEs computed on different query sets is a non-contrast."""
    null_root, cell = _null_pair(tmp_path, null_fold=2)
    with pytest.raises(ValueError, match="fold"):
        _random_null(tmp_path, null_root, cell)


def test_patch_plan_refuses_a_bracket_the_embeddings_were_not_extracted_under(tmp_path):
    """An explicit --out-dir removes the bracket's path segment, so the flag must be
    checked against the stamp instead."""
    _write_embeddings(tmp_path)
    cell = cell_run_dir(tmp_path, "topk", 2, 384, 0)
    _write_sae_model(cell, n=QUERY_EMBEDDING_DIM, m=384, signed_identity=True)
    _write_cell(tmp_path, "topk", 2, 384, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=0)
    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
        "--base-bracket", "light",
    ])
    with pytest.raises(ValueError, match="base_bracket"):
        prepare_patch_plan(args)


def test_patch_plan_refuses_an_sae_of_a_different_input_width(tmp_path):
    _write_embeddings(tmp_path)
    cell = cell_run_dir(tmp_path, "topk", 2, 128, 0)
    _write_sae_model(cell, n=64, m=128)
    _write_cell(tmp_path, "topk", 2, 128, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=0)
    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
    ])
    with pytest.raises(ValueError, match="dim inputs"):
        prepare_patch_plan(args)


def test_patch_plan_refuses_a_feature_index_outside_the_dictionary(tmp_path):
    """A negative index would wrap silently and only surface after a fold's fit."""
    _write_embeddings(tmp_path)
    cell = cell_run_dir(tmp_path, "topk", 2, 384, 0)
    _write_sae_model(cell, n=QUERY_EMBEDDING_DIM, m=384, signed_identity=True)
    _write_cell(tmp_path, "topk", 2, 384, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=0)
    args = build_parser().parse_args([
        "patch", "--out-dir", str(tmp_path), "--sae-dir", str(cell),
        "--patch-features", "-1",
    ])
    with pytest.raises(ValueError, match="outside"):
        prepare_patch_plan(args)


def test_selection_note_states_the_actual_rule_and_the_actual_sizes():
    """A static caption would claim data-driven and symmetric whatever the run did."""
    plan = {
        "selection_rule": "caller-supplied via --patch-features",
        "patch_features": [1, 2, 3],
        "control_features": [7, 8],
    }
    note = selection_note(plan)
    assert note.startswith("caller-supplied via --patch-features")
    assert "3 patched feature(s) against 2 random control(s)" in note
    assert "data-driven" not in note
    assert "DIVERGENCE" in note


def test_embedding_bundle_refuses_a_width_other_than_the_deployed_emsize(tmp_path):
    _write_embeddings(tmp_path, dim=64)
    with pytest.raises(ValueError, match="192"):
        load_embedding_bundle(tmp_path / _EMBEDDINGS_FILE)


def test_out_dir_already_carrying_the_control_segment_is_refused():
    args = build_parser().parse_args([
        "extract", "--out-dir", "/root/negative_control", "--negative-control",
    ])
    with pytest.raises(ValueError, match="second segment"):
        resolve_root(args)


def test_extract_refuses_to_overwrite_an_existing_bundle(tmp_path):
    _write_embeddings(tmp_path)
    args = build_parser().parse_args(["extract", "--out-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="already exists"):
        stage_extract(args)


class _FakeFittedRegressor:
    def __init__(self, devices, models):
        self.devices_ = devices
        self.models_ = models


def test_hook_target_refuses_several_devices():
    """Several devices deepcopy the architecture, so the hook would miss the runner."""
    with pytest.raises(ValueError, match="ONE device"):
        _single_hook_target(_FakeFittedRegressor(["cuda:0", "cuda:1"], ["m"]))


def test_hook_target_refuses_several_architecture_instances():
    with pytest.raises(ValueError, match="single TabPFN architecture"):
        _single_hook_target(_FakeFittedRegressor(["cuda:0"], ["m0", "m1"]))


def test_hook_target_returns_the_only_model():
    assert _single_hook_target(_FakeFittedRegressor(["cuda:0"], ["m0"])) == "m0"


def test_causal_patch_status_is_mismatched_on_a_fold_disagreement(tmp_path):
    report = tmp_path / "base_sae_causal_patching.json"
    run_dir = cell_run_dir(tmp_path, "topk", 8, 4, 0)
    report.write_text(json.dumps({"sae_dir": str(run_dir), "eval_fold": 4}))
    primary = {"run_dir": str(run_dir), "eval_fold": 0}
    status = _causal_patch_status(report, primary)
    assert status["status"] == "mismatched"
    assert status["report_eval_fold"] == 4


def test_causal_patch_status_is_unavailable_without_a_primary(tmp_path):
    """No primary is an absence, not a report that describes the wrong cell."""
    report = tmp_path / "base_sae_causal_patching.json"
    report.write_text(json.dumps({"sae_dir": "/x", "eval_fold": 0}))
    assert _causal_patch_status(report, None)["status"] == "unavailable"


def test_causal_patch_status_matches_equivalent_paths(tmp_path):
    """The report's path and the primary's may be spelled differently."""
    run_dir = cell_run_dir(tmp_path, "topk", 8, 4, 0)
    run_dir.mkdir(parents=True)
    report = tmp_path / "base_sae_causal_patching.json"
    report.write_text(json.dumps({"sae_dir": f"{run_dir}/.", "eval_fold": 0}))
    status = _causal_patch_status(report, {"run_dir": str(run_dir), "eval_fold": 0})
    assert status["status"] == "computed"


def test_causal_patch_status_is_mismatched_when_the_report_names_another_cell(tmp_path):
    """One report path per root, so a second patched cell would overwrite the first."""
    report = tmp_path / "base_sae_causal_patching.json"
    report.write_text(json.dumps({"sae_dir": "/elsewhere/topk/exp16_k8_seed0",
                                  "eval_fold": 0}))
    primary = {"run_dir": str(cell_run_dir(tmp_path, "topk", 8, 4, 0)), "eval_fold": 0}

    status = _causal_patch_status(report, primary)

    assert status["status"] == "mismatched"
    assert status["report_sae_dir"] == "/elsewhere/topk/exp16_k8_seed0"
    assert status["primary_run_dir"] == primary["run_dir"]


def test_dissolution_keeps_the_interpretability_scope_with_no_surviving_config(tmp_path):
    """The deferral note matters MOST in the catastrophic-dissolution case."""
    _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=float("nan"),
                fve_held_out=float("nan"), eval_fold=0)
    args = build_parser().parse_args(["dissolve", "--out-dir", str(tmp_path)])
    assert stage_dissolve(args) == 0

    payload = json.loads((tmp_path / "base_sae_dissolution.json").read_text())
    assert payload["best_config"]["primary"] is None
    assert "deferred" in payload["dissolution_criteria"]["random_null"]["scope"].lower()


def test_cross_seed_searches_the_primary_cells_own_seed(tmp_path):
    """A sweep run at --seed 42 would otherwise report the criterion unavailable."""
    for seed in (42, 43):
        run_dir = _write_cell(tmp_path, "topk", 8, 4, seed, fve_full=0.9,
                              fve_held_out=0.5)
        _write_sae_model(run_dir, n=QUERY_EMBEDDING_DIM, m=384, seed=seed)
    cell = dict(gather_cells(tmp_path)[0])

    out = _cross_seed(tmp_path, cell, [43])

    assert out["status"] == "computed"
    assert out["available_seeds"] == [42, 43]
    # Unordered pairs only: the ordered form duplicated every entry.
    assert list(out["pair_offdiag_stats"]) == ["seed42_vs_seed43"]
    assert out["cosine_threshold"] == CROSS_SEED_COSINE_THRESHOLD


def test_fve_criterion_is_unavailable_when_no_cell_has_a_finite_score(tmp_path):
    _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=float("nan"),
                fve_held_out=float("nan"))
    args = build_parser().parse_args(["dissolve", "--out-dir", str(tmp_path)])
    assert stage_dissolve(args) == 0
    payload = json.loads((tmp_path / "base_sae_dissolution.json").read_text())
    assert payload["dissolution_criteria"]["fve"]["status"] == "unavailable"


def test_dissolution_refuses_a_primary_when_cells_mix_held_out_folds(tmp_path):
    """Cells split differently are not comparable, so no best config is nameable."""
    _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=0.9, fve_held_out=0.5, eval_fold=0)
    _write_cell(tmp_path, "batch_topk", 8, 4, 0, fve_full=0.8, fve_held_out=0.7,
                eval_fold=1)
    args = build_parser().parse_args(["dissolve", "--out-dir", str(tmp_path)])
    assert stage_dissolve(args) == 0

    payload = json.loads((tmp_path / "base_sae_dissolution.json").read_text())
    assert payload["held_out_split"]["mixed_eval_folds"] is True
    assert payload["best_config"]["primary"] is None


def test_best_config_ignores_replicate_seeds(tmp_path):
    """The seed is a REPLICATION axis, so it must not compete for best config.

    The two rows are the SAME configuration, and the replicate wins on a gap far
    inside seed noise. Selecting it would also de-pair the primary from the null and
    patch artifacts, which are built at the reference seed.
    """
    _write_cell(tmp_path, "batch_topk", 8, 64, 0, fve_full=0.99,
                fve_held_out=0.99527862780962)
    _write_cell(tmp_path, "batch_topk", 8, 64, 2, fve_full=0.99,
                fve_held_out=0.9953044065817911)
    rows = gather_cells(tmp_path)

    best = _best_by(rows, "fve_held_out", reference_seed=0)

    assert [r["seed"] for r in best] == [0]
    assert best[0]["selection_fve"] == pytest.approx(0.99527862780962)


def test_dissolution_names_the_reference_seed_and_the_replicates(tmp_path):
    _write_cell(tmp_path, "batch_topk", 8, 64, 0, fve_full=0.99, fve_held_out=0.995)
    _write_cell(tmp_path, "batch_topk", 8, 64, 2, fve_full=0.99, fve_held_out=0.996)
    args = build_parser().parse_args(["dissolve", "--out-dir", str(tmp_path)])
    assert stage_dissolve(args) == 0

    payload = json.loads((tmp_path / "base_sae_dissolution.json").read_text())
    best = payload["best_config"]
    assert best["reference_seed"] == 0
    assert best["replicate_seeds_present"] == [2]
    assert best["primary"]["seed"] == 0


def test_dissolution_reports_no_primary_when_no_cell_used_the_reference_seed(tmp_path):
    """A grid swept only at other seeds is a real unavailability.

    Falling back to a max over whatever seeds are present would silently reintroduce
    the replicate-competes-for-best defect.
    """
    _write_cell(tmp_path, "batch_topk", 8, 64, 5, fve_full=0.99, fve_held_out=0.995)
    args = build_parser().parse_args(["dissolve", "--out-dir", str(tmp_path)])
    assert stage_dissolve(args) == 0

    payload = json.loads((tmp_path / "base_sae_dissolution.json").read_text())
    assert payload["best_config"]["primary"] is None
    assert "reference seed 0" in payload["best_config"]["primary_absent_reason"]


def test_the_sweep_seed_and_the_dissolve_reference_seed_cannot_drift():
    """One constant, two stages: a drift would de-pair every downstream artifact."""
    sweep_seed = build_parser().parse_args(["sweep"]).seed
    reference = build_parser().parse_args(["dissolve"]).reference_seed
    assert sweep_seed == reference == DEFAULT_SAE_SEED


def test_best_config_follows_the_fve_column_it_is_selected_on(tmp_path):
    """Cell A wins in sample and loses out of sample; the selection must track that."""
    _write_cell(tmp_path, "topk", 8, 4, 0, fve_full=0.99, fve_held_out=0.10)
    _write_cell(tmp_path, "topk", 8, 8, 0, fve_full=0.80, fve_held_out=0.70)
    rows = gather_cells(tmp_path)

    best_held_out = _best_by(rows, "fve_held_out", reference_seed=0)
    best_full = _best_by(rows, "fve_full", reference_seed=0)

    assert [r["k"] for r in best_held_out] == [8]
    assert [r["k"] for r in best_full] == [4]
    assert best_held_out[0]["selection_fve"] == pytest.approx(0.70)
