"""Unit tests for the base-internal in-context donor attention layer (Task B1).

GPU-free by construction. Most tests build a TINY synthetic attention module with the
same attribute surface as the deployed ``AlongColumnAttention`` (separate
``q_projection`` / ``k_projection`` / ``v_projection``), so the recompute math is
exercised without TabPFN at all. Some tests do instantiate real tabpfn classes on CPU,
always with RANDOM weights and never a downloaded checkpoint: the oracle tests that pin
the recompute against the deployed ``AlongColumnAttention.forward``, and the package
contract that builds a whole ``TabPFNV2p6`` at toy width to check the context outcome
reaches the hooked sample-axis attention.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts.resdec_mhe.whole_model import run_donor_attention as driver
from tests.support.driver_args import args_for
from src.analysis.whole_model.donor_attention import (
    ATTENTION_VIEWS,
    COLUMN_REDUCTIONS,
    DONOR_MASS_MODES,
    LAST_LAYER,
    PRIMARY_ARM,
    ROLLOUT,
    ROLLOUT_ALPHAS,
    attention_peakedness,
    attention_rollout,
    average_over_estimators,
    column_attention_from_module,
    compose_rollout_step,
    covariate_matched_retrieval,
    donor_influence,
    estimator_consistency,
    extract_donor_attention,
    mean_over_heads,
    permute_context_labels,
    project_qk,
    query_row_dispersion,
    recompute_column_attention,
    reduce_columns,
    residual_augment,
    shuffle_query_features,
    slice_donor_block,
)

EMB = 8
HEADS = 2
HEAD_DIM = 4


# --------------------------------------------------------------------------- #
# synthetic modules
# --------------------------------------------------------------------------- #
class SeparateProjectionAttention(nn.Module):
    """Mirror of the DEPLOYED ``tabpfn_v2_6.AlongColumnAttention`` attribute surface."""

    def __init__(self, embedding_size=EMB, num_heads=HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        out = num_heads * head_dim
        self.q_projection = nn.Linear(embedding_size, out, bias=False)
        self.k_projection = nn.Linear(embedding_size, out, bias=False)
        self.v_projection = nn.Linear(embedding_size, out, bias=False)

    def forward(self, x_BcRE, single_eval_pos=None):  # pragma: no cover - shape only
        return x_BcRE


class _Block(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.per_column_attention_between_cells = attn


class TinyTabPFN(nn.Module):
    """Minimal stand-in exposing ``blocks`` + ``add_thinking_rows.num_thinking_rows``."""

    def __init__(self, n_layers=3, n_thinking=2):
        super().__init__()
        self.blocks = nn.ModuleList(
            _Block(SeparateProjectionAttention()) for _ in range(n_layers)
        )
        self.add_thinking_rows = nn.Module()
        self.add_thinking_rows.num_thinking_rows = n_thinking

    def forward(self, x_BcRE, single_eval_pos):
        for block in self.blocks:
            x_BcRE = x_BcRE + block.per_column_attention_between_cells(
                x_BcRE, single_eval_pos=single_eval_pos
            )
        return x_BcRE


class TinyTabPFNBatched(TinyTabPFN):
    """Stub whose forward takes the ARCHITECTURE's ``(n_rows, batch, n_columns)`` layout.

    ``TinyTabPFN.forward`` takes the already-folded ``[batch*columns, rows, emb]`` tensor,
    which is the level the attention modules see. The model-level batch-size guard reads
    ``x.shape[1]`` of the MODEL's input (``tabpfn_v2_6.py:671-672``), so exercising it
    needs a stub at that outer level; this one prepends thinking rows and folds, as the
    real forward does.
    """

    def forward(self, x_RiBC, single_eval_pos):
        n_rows_in, batch, n_columns = x_RiBC.shape
        n_thinking = int(self.add_thinking_rows.num_thinking_rows)
        h = torch.randn(batch * n_columns, n_rows_in + n_thinking, EMB)
        for block in self.blocks:
            h = h + block.per_column_attention_between_cells(
                h, single_eval_pos=single_eval_pos + n_thinking
            )
        return h


def _view(record, reduction, view, alpha=0.0):
    """One ``[n_queries, n_context]`` matrix out of an extractor record.

    Only ROLLOUT carries an alpha axis; LAST_LAYER is alpha-invariant by construction.
    """
    reduced = record["reductions"][reduction]
    return reduced[ROLLOUT][alpha] if view == ROLLOUT else reduced[view]


def _mean_views(record, alpha=0.0):
    """The ``{last_layer, rollout}`` pair of the "mean" reduction at one alpha."""
    return {v: _view(record, "mean", v, alpha) for v in ATTENTION_VIEWS}


def _qk(n_columns=3, n_rows=7, n_context=5, num_heads=HEADS, head_dim=HEAD_DIM, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_columns, n_rows, num_heads, head_dim, generator=g)
    k = torch.randn(n_columns, n_context, num_heads, head_dim, generator=g)
    return q, k


# --------------------------------------------------------------------------- #
# 1. softmax sanity
# --------------------------------------------------------------------------- #
def test_recomputed_attention_rows_sum_to_one():
    q, k = _qk()
    attn = recompute_column_attention(q, k)
    assert attn.shape == (3, 7, HEADS, 5)
    row_sums = attn.sum(dim=-1).numpy()
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=1e-6)


def test_attention_rows_sum_to_one_when_every_row_is_context():
    """``single_eval_pos == R`` (no test rows) must still be a proper softmax."""
    q, k = _qk(n_rows=5, n_context=5)
    attn = recompute_column_attention(q, k)
    row_sums = attn.sum(dim=-1).numpy()
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=1e-6)


# --------------------------------------------------------------------------- #
# 2. train/test causal mask
# --------------------------------------------------------------------------- #
def test_test_rows_attend_only_to_context_donors():
    n_rows, n_context = 7, 5
    q, k = _qk(n_rows=n_rows, n_context=n_context)
    attn = recompute_column_attention(q, k).numpy()

    # The causal mask is STRUCTURAL here: the recomputed matrix is [.., R, H, N] with
    # N == n_context < R, so there is no column for any test row to receive mass in.
    # Asserting a zero block scattered into R-width would only re-assert the zeros the
    # test itself wrote, so the real content is the width plus the fact that each test
    # row's mass is fully accounted for within the context columns.
    assert attn.shape[-1] == n_context < n_rows
    np.testing.assert_allclose(attn[:, n_context:].sum(axis=-1), 1.0, atol=1e-6)


def test_test_rows_use_the_first_key_head_multi_query():
    """v2_6 routes EVERY test query head to key/value head 0; a per-head key is wrong."""
    n_rows, n_context = 6, 4
    q, k = _qk(n_rows=n_rows, n_context=n_context)
    attn = recompute_column_attention(q, k)

    scores = torch.einsum("bqhd,bkd->bqhk", q[:, n_context:].float(), k[:, :, 0].float())
    expected = torch.softmax(scores / math.sqrt(HEAD_DIM), dim=-1)
    torch.testing.assert_close(attn[:, n_context:], expected, atol=1e-6, rtol=0)


def test_train_rows_use_their_own_key_head():
    n_rows, n_context = 6, 4
    q, k = _qk(n_rows=n_rows, n_context=n_context)
    attn = recompute_column_attention(q, k)

    scores = torch.einsum("bqhd,bkhd->bqhk", q[:, :n_context].float(), k.float())
    expected = torch.softmax(scores / math.sqrt(HEAD_DIM), dim=-1)
    torch.testing.assert_close(attn[:, :n_context], expected, atol=1e-6, rtol=0)


def test_rows_selector_matches_the_all_rows_slices():
    n_rows, n_context = 7, 5
    q, k = _qk(n_rows=n_rows, n_context=n_context)
    allrows = recompute_column_attention(q, k)
    torch.testing.assert_close(
        recompute_column_attention(q[:, :n_context], k, rows="train"),
        allrows[:, :n_context],
    )
    torch.testing.assert_close(
        recompute_column_attention(q[:, n_context:], k, rows="test"),
        allrows[:, n_context:],
    )


# --------------------------------------------------------------------------- #
# 2b. oracle: the REAL deployed AlongColumnAttention
# --------------------------------------------------------------------------- #
def _real_along_column_attention(embedding_size, num_heads, head_dim):
    """A real ``tabpfn_v2_6.AlongColumnAttention`` with a NON-ZERO out projection.

    ``tabpfn_v2_6.py:170`` zero-initialises ``out_projection.weight``, so the module's
    forward would return zeros regardless of the attention weights and any comparison
    against it would pass vacuously. Randomising it is what makes this an oracle.
    """
    from tabpfn.architectures.tabpfn_v2_6 import AlongColumnAttention

    module = AlongColumnAttention(
        embedding_size=embedding_size, num_heads=num_heads, head_dim=head_dim
    )
    torch.nn.init.xavier_uniform_(module.out_projection.weight)
    return module


def _apply_attention_like_the_module(module, attn, x_BcRE, n_context):
    """Contract ``attn`` with the module's own values and out-projection.

    Mirrors ``AlongColumnAttention.forward``: train rows use their own per-head value,
    test rows use value head 0 (the multi-query path at ``tabpfn_v2_6.py:260-262``).
    """
    n_heads, head_dim = module.num_heads, module.head_dim
    v = module.v_projection(x_BcRE[:, :n_context])
    v = v.view(*v.shape[:-1], n_heads, head_dim)
    train = torch.einsum("bqhk,bkhd->bqhd", attn[:, :n_context], v)
    test = torch.einsum("bqhk,bkd->bqhd", attn[:, n_context:], v[:, :, 0])
    out = torch.cat([train, test], dim=1)
    return module.out_projection(out.reshape(*out.shape[:2], n_heads * head_dim))


@pytest.mark.parametrize(
    ("n_columns", "n_rows", "n_context"),
    [(2, 6, 4), (3, 9, 5), (1, 4, 3), (2, 5, 5)],
)
def test_recompute_reproduces_the_real_module_forward(n_columns, n_rows, n_context):
    """The ONLY test that checks the recompute against the deployed implementation.

    Every other correctness test compares this module against a restatement of the same
    einsum, which cannot catch a shared misreading of the architecture. Here the real
    ``AlongColumnAttention.forward`` is the oracle: if the recovered attention weights
    are right, contracting them with the module's own values and out-projection must
    reproduce its output. The last case has ``n_context == n_rows`` (no test rows), the
    ``single_eval_pos == R`` branch at ``tabpfn_v2_6.py:252``.
    """
    torch.manual_seed(7)
    emb, heads, head_dim = 12, 3, 4
    module = _real_along_column_attention(emb, heads, head_dim)
    x = torch.randn(n_columns, n_rows, emb)

    with torch.no_grad():
        attn = column_attention_from_module(module, x, n_context, rows="all")
        reproduced = _apply_attention_like_the_module(module, attn, x, n_context)
        reference = module(x, single_eval_pos=n_context)

    torch.testing.assert_close(reproduced, reference, atol=1e-5, rtol=1e-4)


def test_real_module_oracle_would_catch_a_wrong_key_head():
    """Guards the oracle itself: with the multi-query path replaced by a per-head key,
    the comparison must FAIL. Otherwise the oracle proves nothing."""
    torch.manual_seed(8)
    emb, heads, head_dim = 12, 3, 4
    n_columns, n_rows, n_context = 2, 6, 4
    module = _real_along_column_attention(emb, heads, head_dim)
    x = torch.randn(n_columns, n_rows, emb)

    with torch.no_grad():
        q, k = project_qk(module, x, n_context)
        # MUTATION: give the test rows their own per-head key instead of key head 0.
        scale = 1.0 / math.sqrt(head_dim)
        wrong_test = torch.softmax(
            torch.einsum("bqhd,bkhd->bqhk", q[:, n_context:].float(), k.float()) * scale,
            dim=-1,
        )
        good = column_attention_from_module(module, x, n_context, rows="all")
        mutated = torch.cat([good[:, :n_context], wrong_test], dim=1)
        reference = module(x, single_eval_pos=n_context)
        reproduced = _apply_attention_like_the_module(module, mutated, x, n_context)

    assert not torch.allclose(reproduced, reference, atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 3. head aggregation
# --------------------------------------------------------------------------- #
def test_mean_over_heads_reduces_head_axis_and_keeps_donor_axis():
    attn = torch.arange(2 * 3 * HEADS * 5, dtype=torch.float32).reshape(2, 3, HEADS, 5)
    reduced = mean_over_heads(attn)
    assert reduced.shape == (2, 3, 5)
    torch.testing.assert_close(reduced, attn.mean(dim=-2))


def test_mean_over_heads_preserves_the_row_normalisation():
    q, k = _qk()
    reduced = mean_over_heads(recompute_column_attention(q, k))
    np.testing.assert_allclose(reduced.sum(dim=-1).numpy(), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# 4. attention rollout
# --------------------------------------------------------------------------- #
def test_rollout_equals_the_ordered_matrix_product():
    """ORDER PIN: ``mats`` is in FORWARD layer order (mats[0] = earliest layer), and
    the rollout is ``mats[-1] @ ... @ mats[1] @ mats[0]`` (the later layer multiplies
    on the LEFT). The fixture matrices do not commute, so a reversed order fails."""
    a0 = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    a1 = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    a2 = torch.tensor([[0.5, 0.5], [0.1, 0.9]])

    rolled = attention_rollout([a0, a1, a2])
    torch.testing.assert_close(rolled, a2 @ a1 @ a0)
    assert not torch.allclose(rolled, a0 @ a1 @ a2)


def test_rollout_of_a_single_layer_is_that_layer():
    a0 = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    torch.testing.assert_close(attention_rollout([a0]), a0)


def test_compose_rollout_step_builds_the_same_product():
    """The extractor composes incrementally (one [N, N] retained, not L of them); it
    must agree with the batch function exactly."""
    mats = [torch.rand(3, 3) for _ in range(4)]
    acc = None
    for m in mats:
        acc = compose_rollout_step(acc, m)
    torch.testing.assert_close(acc, attention_rollout(mats))


def test_rollout_rejects_an_empty_layer_list():
    with pytest.raises(ValueError, match="empty"):
        attention_rollout([])


# --------------------------------------------------------------------------- #
# 5. per-estimator consistency diagnostic
# --------------------------------------------------------------------------- #
def test_estimator_consistency_returns_one_value_per_estimator_pair():
    rng = np.random.default_rng(0)
    per_estimator = [rng.random((4, 6)) for _ in range(3)]
    out = estimator_consistency(per_estimator)

    assert out["pairs"] == [(0, 1), (0, 2), (1, 2)]
    assert len(out["spearman"]) == 3
    assert out["n_estimators"] == 3


def test_estimator_consistency_is_one_for_identical_estimators():
    rng = np.random.default_rng(1)
    vec = rng.random((5, 7))
    out = estimator_consistency([vec, vec.copy()])
    assert out["pairs"] == [(0, 1)]
    np.testing.assert_allclose(out["spearman"], [1.0], atol=1e-12)
    np.testing.assert_allclose(out["mean"], 1.0, atol=1e-12)


def test_estimator_consistency_needs_at_least_two_estimators():
    with pytest.raises(ValueError, match="at least 2"):
        estimator_consistency([np.zeros((2, 3))])


def test_average_over_estimators_is_the_plain_mean():
    a = np.array([[1.0, 3.0], [5.0, 7.0]])
    b = np.array([[3.0, 5.0], [7.0, 9.0]])
    np.testing.assert_allclose(average_over_estimators([a, b]), [[2.0, 4.0], [6.0, 8.0]])


# --------------------------------------------------------------------------- #
# 6. PRIMARY estimand C_q
# --------------------------------------------------------------------------- #
def test_covariate_matched_retrieval_matches_a_hand_computed_dot_product():
    # 2 queries x 3 context donors.
    attn = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    cogn = np.array([-1.0, 0.0, 2.0])

    c_q = covariate_matched_retrieval(attn, cogn)

    hand = [
        0.5 * -1.0 + 0.3 * 0.0 + 0.2 * 2.0,
        0.1 * -1.0 + 0.1 * 0.0 + 0.8 * 2.0,
    ]
    np.testing.assert_allclose(c_q, hand)


def test_covariate_matched_retrieval_rejects_a_length_mismatch():
    with pytest.raises(ValueError, match="donor"):
        covariate_matched_retrieval(np.zeros((2, 3)), np.zeros(4))


# --------------------------------------------------------------------------- #
# 7. query-shuffle structural floor
# --------------------------------------------------------------------------- #
def test_query_shuffle_floor_changes_c_q():
    """A floor that leaves ``C_q`` untouched is a no-op floor and would make every
    observed value look free of structural bias."""
    rng = np.random.default_rng(0)
    x_query = rng.random((6, 12))
    shuffled = shuffle_query_features(x_query, np.random.default_rng(7))

    assert shuffled.shape == x_query.shape
    assert not np.allclose(shuffled, x_query)

    # A fixed linear "model" mapping query features to donor attention: the shuffle
    # must propagate all the way through to C_q, not just to the input.
    w = rng.random((12, 4))

    def _attn(x):
        logits = x @ w
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    cogn = rng.normal(size=4)
    observed = covariate_matched_retrieval(_attn(x_query), cogn)
    floor = covariate_matched_retrieval(_attn(shuffled), cogn)
    assert not np.allclose(observed, floor)


def test_query_shuffle_preserves_each_rows_value_multiset():
    rng = np.random.default_rng(3)
    x_query = rng.random((5, 9))
    shuffled = shuffle_query_features(x_query, np.random.default_rng(1))
    np.testing.assert_allclose(np.sort(shuffled, axis=1), np.sort(x_query, axis=1))


def test_query_shuffle_keeps_every_row_with_its_own_donor():
    """Only the FEATURE axis moves; a donor-axis permutation is ruled out by P-floor."""
    x_query = np.tile(np.arange(4.0), (3, 1)) + np.array([[0.0], [100.0], [200.0]])
    shuffled = shuffle_query_features(x_query, np.random.default_rng(0))
    assert (shuffled[0] < 100).all()
    assert ((shuffled[1] >= 100) & (shuffled[1] < 200)).all()
    assert (shuffled[2] >= 200).all()


def test_query_shuffle_requires_a_2d_matrix():
    with pytest.raises(ValueError, match="2-D"):
        shuffle_query_features(np.zeros((2, 3, 4)), np.random.default_rng(0))


# --------------------------------------------------------------------------- #
# 8. q/k projection recovery
# --------------------------------------------------------------------------- #
def test_project_qk_on_the_deployed_separate_projection_module():
    """The DEPLOYED tabpfn 8.0.8 ``tabpfn_v2_6.AlongColumnAttention`` carries SEPARATE
    q/k/v projections (``:153-161``). A fused ``qkv_projection`` is never a runtime
    attribute in tabpfn 8.0.8 -- the name is only a state-dict key that
    ``tabpfn_v2_5.py:993-1009`` splits before load -- so there is no fused layout to
    support."""
    module = SeparateProjectionAttention()
    x = torch.randn(3, 7, EMB)
    q, k = project_qk(module, x, n_context=5)
    assert q.shape == (3, 7, HEADS, HEAD_DIM)
    assert k.shape == (3, 5, HEADS, HEAD_DIM)
    torch.testing.assert_close(
        q, module.q_projection(x).view(3, 7, HEADS, HEAD_DIM)
    )
    torch.testing.assert_close(
        k, module.k_projection(x[:, :5]).view(3, 5, HEADS, HEAD_DIM)
    )


def test_project_qk_rejects_a_module_with_neither_layout():
    with pytest.raises(ValueError, match="q_projection"):
        project_qk(nn.Linear(2, 2), torch.randn(1, 2, 2), n_context=1)


def test_column_attention_from_module_matches_the_two_step_path():
    module = SeparateProjectionAttention()
    x = torch.randn(3, 7, EMB)
    q, k = project_qk(module, x, n_context=5)
    torch.testing.assert_close(
        column_attention_from_module(module, x, n_context=5),
        recompute_column_attention(q, k),
    )


# --------------------------------------------------------------------------- #
# column reduction / donor block / supporting readouts
# --------------------------------------------------------------------------- #
def test_reduce_columns_mean_averages_the_column_axis():
    attn = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])  # [2 columns, 1 row, 2 donors]
    torch.testing.assert_close(reduce_columns(attn, "mean"), torch.tensor([[0.5, 0.5]]))


def test_reduce_columns_target_takes_the_last_column():
    attn = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    torch.testing.assert_close(reduce_columns(attn, "target"), torch.tensor([[0.0, 1.0]]))


def test_reduce_columns_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="column_reduction"):
        reduce_columns(torch.zeros(2, 1, 2), "median")


def test_slice_donor_block_drops_the_thinking_rows_and_renormalises():
    attn = np.array([[0.4, 0.1, 0.3, 0.2]])  # 2 thinking rows, then 2 donors
    donors, mass = slice_donor_block(attn, n_thinking_rows=2, mode="renormalize")
    np.testing.assert_allclose(donors, [[0.6, 0.4]])
    np.testing.assert_allclose(mass, [0.5])


def test_slice_donor_block_raw_keeps_the_unnormalised_donor_mass():
    attn = np.array([[0.4, 0.1, 0.3, 0.2]])
    donors, mass = slice_donor_block(attn, n_thinking_rows=2, mode="raw")
    np.testing.assert_allclose(donors, [[0.3, 0.2]])
    np.testing.assert_allclose(mass, [0.5])


def test_slice_donor_block_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="donor_mass_mode"):
        slice_donor_block(np.zeros((1, 4)), n_thinking_rows=2, mode="softmax")


def test_attention_peakedness_is_maximal_for_a_uniform_query():
    attn = np.array([[0.25, 0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.0]])
    out = attention_peakedness(attn)
    np.testing.assert_allclose(out["entropy"], [math.log(4.0), 0.0], atol=1e-12)
    np.testing.assert_allclose(out["effective_n_donors"], [4.0, 1.0], atol=1e-12)


def test_donor_influence_is_the_mean_attention_received():
    attn = np.array([[0.5, 0.5], [0.1, 0.9]])
    np.testing.assert_allclose(donor_influence(attn), [0.3, 0.7])


# --------------------------------------------------------------------------- #
# extractor (tiny synthetic model, still GPU-free)
# --------------------------------------------------------------------------- #
def test_extractor_returns_both_views_with_the_donor_axis_intact():
    torch.manual_seed(0)
    model = TinyTabPFN(n_layers=3, n_thinking=2)
    n_context, n_rows, n_columns = 5, 8, 4
    x = torch.randn(n_columns, n_rows, EMB)

    records = extract_donor_attention(
        model, lambda: model(x, single_eval_pos=n_context), column_reductions=["mean"]
    )
    assert len(records) == 1
    out = _mean_views(records[0])
    meta = records[0]

    assert set(out) >= {LAST_LAYER, ROLLOUT}
    assert out[LAST_LAYER].shape == (n_rows - n_context, n_context)
    assert out[ROLLOUT].shape == (n_rows - n_context, n_context)
    assert meta["n_thinking_rows"] == 2
    assert meta["n_context_rows"] == n_context
    assert meta["n_columns"] == n_columns
    np.testing.assert_allclose(out[LAST_LAYER].sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("reduction", COLUMN_REDUCTIONS)
def test_extractor_last_layer_matches_a_direct_recompute(reduction):
    """Pins the STREAMING reduction against the reference ``reduce_columns`` form for
    EVERY reduction, under a chunk size that does NOT divide n_columns. Covering only
    "mean" would leave ``_LayerAccumulator.last`` -- the PRIMARY reduction -- unchecked,
    and mutations like keeping the FIRST chunk's last column would survive."""
    torch.manual_seed(1)
    model = TinyTabPFN(n_layers=2, n_thinking=1)
    n_context, n_rows, n_columns = 4, 6, 5
    x = torch.randn(n_columns, n_rows, EMB)

    captured = {}

    def _run():
        h = x
        for i, block in enumerate(model.blocks):
            if i == len(model.blocks) - 1:
                captured["x"] = h
            h = h + block.per_column_attention_between_cells(h, single_eval_pos=n_context)
        return h

    out = extract_donor_attention(
        model, _run, column_reductions=[reduction], column_chunk=3
    )[0]["reductions"][reduction]

    last = model.blocks[-1].per_column_attention_between_cells
    with torch.no_grad():
        expected = reduce_columns(
            mean_over_heads(
                column_attention_from_module(last, captured["x"], n_context, rows="test")
            ),
            reduction,
        ).numpy()
    np.testing.assert_allclose(out[LAST_LAYER], expected, atol=1e-6)


def test_extractor_rollout_matches_the_ordered_product_of_its_layers():
    torch.manual_seed(2)
    model = TinyTabPFN(n_layers=3, n_thinking=1)
    n_context, n_rows, n_columns = 4, 6, 2
    x = torch.randn(n_columns, n_rows, EMB)

    inputs = []

    def _run():
        h = x
        for block in model.blocks:
            inputs.append(h)
            h = h + block.per_column_attention_between_cells(h, single_eval_pos=n_context)
        return h

    out = _mean_views(extract_donor_attention(model, _run, column_reductions=["mean"])[0])

    mats = []
    with torch.no_grad():
        for i, block in enumerate(model.blocks):
            attn_module = block.per_column_attention_between_cells
            rows = "test" if i == len(model.blocks) - 1 else "train"
            mats.append(
                reduce_columns(
                    mean_over_heads(
                        column_attention_from_module(
                            attn_module, inputs[i], n_context, rows=rows
                        )
                    ),
                    "mean",
                )
            )
        expected = attention_rollout(mats).numpy()
    np.testing.assert_allclose(out[ROLLOUT], expected, atol=1e-6)


@pytest.mark.parametrize("reduction", COLUMN_REDUCTIONS)
def test_extractor_column_chunking_does_not_change_the_result(reduction):
    torch.manual_seed(3)
    model = TinyTabPFN(n_layers=2, n_thinking=1)
    # 7 columns with chunk 3: the last chunk is RAGGED, which is where a "keep the last
    # column" reduction is most likely to pick the wrong chunk's tail.
    n_context, n_rows, n_columns = 4, 7, 7
    x = torch.randn(n_columns, n_rows, EMB)

    whole = extract_donor_attention(
        model, lambda: model(x, single_eval_pos=n_context),
        column_reductions=[reduction], column_chunk=n_columns,
    )[0]["reductions"][reduction]
    chunked = extract_donor_attention(
        model, lambda: model(x, single_eval_pos=n_context),
        column_reductions=[reduction], column_chunk=3,
    )[0]["reductions"][reduction]
    np.testing.assert_allclose(whole[LAST_LAYER], chunked[LAST_LAYER], atol=1e-6)
    np.testing.assert_allclose(whole[ROLLOUT][0.0], chunked[ROLLOUT][0.0], atol=1e-6)


def test_extractor_splits_one_predict_into_per_estimator_records():
    """TabPFN's predict runs the 8 estimators as SEQUENTIAL forwards over one model, so
    a layer index that stops advancing is the estimator boundary."""
    torch.manual_seed(4)
    model = TinyTabPFN(n_layers=3, n_thinking=1)
    n_context, n_rows, n_columns = 4, 7, 3
    xs = [torch.randn(n_columns, n_rows, EMB) for _ in range(3)]

    def _ensemble():
        for x in xs:
            model(x, single_eval_pos=n_context)

    records = extract_donor_attention(model, _ensemble, column_reductions=["mean"])

    assert len(records) == 3
    singles = [
        _mean_views(extract_donor_attention(
            model, lambda x=x: model(x, single_eval_pos=n_context), column_reductions=["mean"]
        )[0])
        for x in xs
    ]
    for record, want in zip(records, singles):
        got = _mean_views(record)
        np.testing.assert_allclose(got[LAST_LAYER], want[LAST_LAYER], atol=1e-6)
        np.testing.assert_allclose(got[ROLLOUT], want[ROLLOUT], atol=1e-6)


def test_extractor_allows_a_different_column_count_per_estimator():
    """TabPFN subsamples FEATURES per estimator once the panel exceeds that estimator's
    max_features_per_estimator budget, and _remove_constant_features then drops a further
    subset-dependent count, so a differing column count BETWEEN estimators is the normal
    deployed regime and must not hard-stop the run. The budget for V2_6 comes from the
    config stored in the CHECKPOINT (inference_config.py:272-274), where the deployed
    v2.6 regressor's two preprocessor configs carry different budgets (680 and 500)
    against this project's 2000 top-k features."""
    torch.manual_seed(6)
    model = TinyTabPFN(n_layers=2, n_thinking=1)
    n_context, n_rows = 4, 6
    xs = [torch.randn(n_columns, n_rows, EMB) for n_columns in (5, 3)]

    def _ensemble():
        for x in xs:
            model(x, single_eval_pos=n_context)

    records = extract_donor_attention(model, _ensemble, column_reductions=["mean"])

    assert [r["n_columns"] for r in records] == [5, 3]


def test_extractor_raises_when_no_attention_layer_fired():
    model = TinyTabPFN(n_layers=2)
    with pytest.raises(ValueError, match="no column-attention"):
        extract_donor_attention(model, lambda: None, column_reductions=["mean"])


def test_extractor_rejects_a_single_layer_model():
    model = TinyTabPFN(n_layers=1)
    with pytest.raises(ValueError, match="at least 2 attention layers"):
        extract_donor_attention(model, lambda: None, column_reductions=["mean"])


def test_extractor_removes_its_hooks_even_when_the_forward_raises():
    model = TinyTabPFN(n_layers=2)

    def _boom():
        raise RuntimeError("forward exploded")

    with pytest.raises(RuntimeError, match="exploded"):
        extract_donor_attention(model, _boom, column_reductions=["mean"])

    attn = model.blocks[0].per_column_attention_between_cells
    assert not attn._forward_pre_hooks


# --------------------------------------------------------------------------- #
# neither sweep axis may be a silent no-op
#
# An arm flag that quietly resolves to the same numbers under both settings would make
# the entire sensitivity analysis worthless while still LOOKING like a completed sweep,
# so each axis is pinned to genuinely differ.
# --------------------------------------------------------------------------- #
def test_column_reduction_target_differs_from_mean_on_a_pinned_fixture():
    # 3 columns, 1 query, 2 donors. The LAST column is peaked on donor 1 while the two
    # earlier columns are peaked on donor 0, so the target column and the column mean
    # MUST disagree.
    attn = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]])

    target = reduce_columns(attn, "target")
    mean = reduce_columns(attn, "mean")

    torch.testing.assert_close(target, torch.tensor([[0.0, 1.0]]))
    torch.testing.assert_close(mean, torch.tensor([[2 / 3, 1 / 3]]))
    assert not torch.allclose(target, mean)


def test_column_reductions_differ_end_to_end_through_the_extractor():
    torch.manual_seed(5)
    model = TinyTabPFN(n_layers=3, n_thinking=1)
    n_context, n_rows, n_columns = 4, 7, 5
    x = torch.randn(n_columns, n_rows, EMB)

    record = extract_donor_attention(
        model,
        lambda: model(x, single_eval_pos=n_context),
        column_reductions=["target", "mean"],
    )[0]

    assert set(record["reductions"]) == {"target", "mean"}
    for view in ATTENTION_VIEWS:
        target = _view(record, "target", view)
        mean = _view(record, "mean", view)
        assert target.shape == mean.shape
        assert not np.allclose(target, mean), f"{view} collapsed the column-reduction axis"


def test_donor_mass_modes_differ_and_can_change_the_rank_readout():
    """renormalize and raw differ whenever the donor mass VARIES across queries, which
    is exactly the regime in which the choice can move a Spearman readout."""
    # 1 thinking row then 2 donors. Query 0 spends most of its attention on the thinking
    # row (donor mass 0.2); query 1 spends almost none (donor mass 0.9).
    attn = np.array([[0.8, 0.1, 0.1], [0.1, 0.45, 0.45]])
    cogn = np.array([1.0, 3.0])

    renorm, mass_renorm = slice_donor_block(attn, n_thinking_rows=1, mode="renormalize")
    raw, mass_raw = slice_donor_block(attn, n_thinking_rows=1, mode="raw")

    # The discarded thinking-row mass is reported IDENTICALLY under both modes.
    np.testing.assert_allclose(mass_renorm, mass_raw)
    np.testing.assert_allclose(mass_renorm, [0.2, 0.9])
    assert not np.allclose(renorm, raw)

    c_renorm = covariate_matched_retrieval(renorm, cogn)
    c_raw = covariate_matched_retrieval(raw, cogn)
    np.testing.assert_allclose(c_renorm, [2.0, 2.0])
    np.testing.assert_allclose(c_raw, [0.4, 1.8])
    assert not np.allclose(c_renorm, c_raw)
    # Not merely a rescale: renormalize TIES the two queries, raw ORDERS them, so the
    # rank readout the estimand reports is genuinely arm-dependent.
    assert c_renorm[0] == c_renorm[1]
    assert c_raw[0] < c_raw[1]


def test_residual_augment_adds_alpha_times_identity():
    a = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
    torch.testing.assert_close(residual_augment(a, 0.0), a)
    torch.testing.assert_close(
        residual_augment(a, 0.5), torch.tensor([[1.3, 0.2], [0.3, 1.2]])
    )
    torch.testing.assert_close(
        residual_augment(a, 1.0), torch.tensor([[1.8, 0.2], [0.3, 1.7]])
    )


def test_residual_augment_rejects_a_query_to_context_block():
    """A rectangular query-to-context block has no self-column, so it carries no
    residual term; adding one would be meaningless."""
    with pytest.raises(ValueError, match="square"):
        residual_augment(torch.rand(2, 5), 0.5)


def test_rollout_alpha_zero_is_the_plain_ordered_product():
    mats = [torch.rand(3, 3) for _ in range(3)]
    torch.testing.assert_close(
        attention_rollout(mats, alpha=0.0), mats[2] @ mats[1] @ mats[0]
    )


def test_rollout_augments_every_layer_but_the_last():
    """PIN-DETERMINED: the last layer contributes the rectangular query-to-context block
    and takes no identity term; the earlier square blocks do."""
    mats = [torch.rand(3, 3), torch.rand(3, 3), torch.rand(2, 3)]
    eye = torch.eye(3)
    expected = mats[2] @ (mats[1] + 0.5 * eye) @ (mats[0] + 0.5 * eye)
    torch.testing.assert_close(attention_rollout(mats, alpha=0.5), expected)


def test_rollout_alphas_are_not_a_no_op_and_stay_distinct_after_renormalisation():
    """The alpha axis must move real numbers, and must keep moving them after the
    PRIMARY donor-mass renormalisation. A parameterisation whose grid points differ only
    by a global scalar would collapse here, because renormalisation divides it out."""
    torch.manual_seed(11)
    mats = [torch.rand(4, 4), torch.rand(4, 4), torch.rand(3, 4)]

    rolled = {a: attention_rollout(mats, alpha=a).numpy() for a in ROLLOUT_ALPHAS}
    for a, b in ((0.0, 0.5), (0.0, 1.0), (0.5, 1.0)):
        assert not np.allclose(rolled[a], rolled[b]), f"alpha {a} and {b} agree"

    renorm = {
        a: slice_donor_block(m, n_thinking_rows=1, mode="renormalize")[0]
        for a, m in rolled.items()
    }
    for a, b in ((0.0, 0.5), (0.0, 1.0), (0.5, 1.0)):
        assert not np.allclose(renorm[a], renorm[b]), (
            f"alpha {a} and {b} collapse once the donor block is renormalised"
        )


def test_extractor_alpha_axis_is_distinct_and_last_layer_is_alpha_invariant():
    torch.manual_seed(12)
    model = TinyTabPFN(n_layers=3, n_thinking=1)
    n_context, n_rows, n_columns = 4, 7, 3
    x = torch.randn(n_columns, n_rows, EMB)

    record = extract_donor_attention(
        model,
        lambda: model(x, single_eval_pos=n_context),
        column_reductions=["target"],
        rollout_alphas=list(ROLLOUT_ALPHAS),
    )[0]

    rollouts = record["reductions"]["target"][ROLLOUT]
    assert set(rollouts) == set(ROLLOUT_ALPHAS)
    for a, b in ((0.0, 0.5), (0.0, 1.0), (0.5, 1.0)):
        assert not np.allclose(rollouts[a], rollouts[b])
    # The last-layer view is a single layer's attention, never a product, so no alpha
    # enters it. It is stored once, outside the alpha axis.
    assert not isinstance(record["reductions"]["target"][LAST_LAYER], dict)


class _FakeRegressor:
    """Minimal TabPFNRegressor stand-in that crosses the driver -> extractor seam.

    ``attention_per_estimator`` is the only place the driver hands its swept axes to
    ``extract_donor_attention``. Every other driver test hand-builds the record dicts, so
    without this fake nothing exercises that call and an axis the driver forgets to pass
    is invisible to the suite.
    """

    def __init__(
        self, model, *, n_estimators, n_context, n_queries, n_columns=3, batch_size=1
    ):
        self._batch_size = batch_size
        self.models_ = [model]
        self.devices_ = ["cpu"]
        self.n_estimators_ = n_estimators
        self.inference_config_ = SimpleNamespace(SUBSAMPLE_SAMPLES=None)
        self._model = model
        self._n_context = n_context
        self._n_queries = n_queries
        self._n_columns = n_columns

    def predict(self, X, output_type=None, quantiles=None):
        # The architecture's own input layout, (n_rows, batch, n_columns) with batch 1,
        # so the model-level batch-size guard sees a realistic shape. The stub prepends
        # the thinking rows itself, as the real forward does.
        n_rows_in = self._n_context + self._n_queries
        x = torch.zeros(n_rows_in, self._batch_size, self._n_columns)
        for _ in range(self.n_estimators_):
            self._model(x, single_eval_pos=self._n_context)
        median = np.zeros(self._n_queries)
        if output_type == "full":
            return {"median": median, "quantiles": [median - 1.0, median + 1.0]}
        return median


def test_driver_passes_every_swept_alpha_through_the_extractor_seam():
    """The driver must request the alphas it is going to look up. Omitting the argument
    leaves the extractor on its (0.0,) default, and every arm except alpha=0.0 -- the
    PRIMARY included -- then raises KeyError after both GPU forwards have already run."""
    torch.manual_seed(20)
    model = TinyTabPFNBatched(n_layers=3, n_thinking=1)
    n_context, n_queries = 4, 2
    reg = _FakeRegressor(
        model, n_estimators=2, n_context=n_context, n_queries=n_queries
    )
    args = _sweep_args()

    per_estimator, prediction = driver.attention_per_estimator(
        reg, np.zeros((n_queries, 5)), n_context, args
    )

    assert len(per_estimator) == 2
    assert prediction.shape == (n_queries,)
    for record in per_estimator:
        for reduction in args.column_reduction:
            assert set(record["reductions"][reduction][ROLLOUT]) == set(args.rollout_alpha)

    # The consequence that matters: every swept arm, PRIMARY first, resolves to a matrix.
    for reduction, _dm, alpha in driver.sweep_arms(args):
        for view in ATTENTION_VIEWS:
            assert driver._view_matrix(per_estimator[0], reduction, view, alpha) is not None


def test_batch_size_guard_rejects_a_multi_item_batch():
    """With B > 1 the folded (batch x column) axis makes 'target' pick the last column of
    the LAST BATCH ITEM and 'mean' average across items, silently. _check_roster only
    guards the row axis, so this is the only thing standing between that and a wrong
    number."""
    torch.manual_seed(21)
    model = TinyTabPFNBatched(n_layers=2, n_thinking=1)
    x = torch.zeros(6, 2, 3)  # (n_rows, batch=2, n_columns)

    with pytest.raises(ValueError, match="batch size 2"):
        extract_donor_attention(
            model,
            lambda: model(x, single_eval_pos=4),
            column_reductions=["target"],
            expect_batch_size=1,
        )


def test_batch_size_guard_records_the_observed_size_when_it_passes():
    torch.manual_seed(22)
    model = TinyTabPFNBatched(n_layers=2, n_thinking=1)
    x = torch.zeros(6, 1, 3)

    records = extract_donor_attention(
        model,
        lambda: model(x, single_eval_pos=4),
        column_reductions=["target"],
        expect_batch_size=1,
    )
    assert records[0]["batch_size"] == 1


def test_context_row_guard_rejects_a_row_subsampling_config():
    reg = SimpleNamespace(inference_config_=SimpleNamespace(SUBSAMPLE_SAMPLES=500))
    with pytest.raises(ValueError, match="SUBSAMPLE_SAMPLES"):
        driver._assert_context_rows_are_stable(reg)


def test_context_row_guard_fails_closed_when_the_attribute_is_missing():
    """An upstream rename must not look identical to the safe value; reading the
    attribute through getattr(..., None) would fail OPEN."""
    reg = SimpleNamespace(inference_config_=SimpleNamespace())
    with pytest.raises(ValueError, match="no SUBSAMPLE_SAMPLES attribute"):
        driver._assert_context_rows_are_stable(reg)


def test_context_row_guard_accepts_the_deployed_value():
    driver._assert_context_rows_are_stable(
        SimpleNamespace(inference_config_=SimpleNamespace(SUBSAMPLE_SAMPLES=None))
    )


def test_hook_target_guard_rejects_multiple_devices_and_models():
    model = TinyTabPFN(n_layers=2)
    with pytest.raises(ValueError, match="ONE device"):
        driver._hook_target_model(
            SimpleNamespace(devices_=["cuda:0", "cuda:1"], models_=[model])
        )
    with pytest.raises(ValueError, match="single TabPFN architecture"):
        driver._hook_target_model(
            SimpleNamespace(devices_=["cpu"], models_=[model, model])
        )


# --------------------------------------------------------------------------- #
# rollout-degeneracy detector
#
# The detector exists to stop a fully contracted rollout being reported as a real
# Spearman. It therefore has to survive the two things a deep rollout actually does to
# the numbers: multiply everything by (1+alpha)^L, and differ from fold to fold.
# --------------------------------------------------------------------------- #
def _collapsed_block(n_queries, n_donors, scale, seed=0):
    """Every query row identical (the contracted limit), times a global ``scale``."""
    rng = np.random.default_rng(seed)
    row = rng.random(n_donors)
    row /= row.sum()
    block = np.tile(row, (n_queries, 1)) * scale
    return block + rng.normal(0.0, scale * 1e-16, block.shape)


def _healthy_block(n_queries, n_donors, scale, seed=1):
    rng = np.random.default_rng(seed)
    block = rng.random((n_queries, n_donors))
    block /= block.sum(axis=1, keepdims=True)
    return block * scale


# alpha=0.0 leaves the rollout scale at 1; alpha=1.0 with 24 layers multiplies every
# entry by 2**23, because each augmented layer has row sums 1+alpha.
_ALPHA_SCALES = [("alpha0.0", 1.0), ("alpha1.0", float(2**23))]


@pytest.mark.parametrize(("label", "scale"), _ALPHA_SCALES)
def test_degeneracy_detector_flags_a_collapsed_rollout_at_both_alpha_extremes(
    label, scale
):
    """A collapsed rollout must read collapsed under BOTH alpha extremes. An absolute
    deviation would inherit the (1+alpha)^L factor and read ~1e7 times larger at
    alpha=1.0, i.e. healthy, on the PRIMARY arm."""
    collapsed = _collapsed_block(8, 12, scale)
    assert query_row_dispersion(collapsed) < 1e-12, label


@pytest.mark.parametrize(("label", "scale"), _ALPHA_SCALES)
def test_degeneracy_detector_passes_a_healthy_rollout_at_both_alpha_extremes(
    label, scale
):
    healthy = _healthy_block(8, 12, scale)
    assert query_row_dispersion(healthy) > 0.1, label


def test_degeneracy_detector_is_invariant_to_the_alpha_global_scale():
    """The SAME matrix at two alpha scales must give the SAME number, so the arms are
    comparable. This is the property an un-normalised deviation lacks."""
    base = _healthy_block(8, 12, 1.0)
    for _label, scale in _ALPHA_SCALES:
        np.testing.assert_allclose(
            query_row_dispersion(base * scale), query_row_dispersion(base), rtol=1e-9
        )


def test_degeneracy_detector_is_invariant_to_the_folds_stationary_vector():
    """Two folds collapsed onto DIFFERENT stationary rows are each collapsed. Pooling
    them first would make the difference between the rows look like across-query signal,
    which is why this is computed per fold."""
    a = _collapsed_block(6, 10, 1.0, seed=2)
    b = _collapsed_block(6, 10, 1.0, seed=3)
    assert query_row_dispersion(a) < 1e-12
    assert query_row_dispersion(b) < 1e-12
    # Concatenating the two folds is exactly the ROSMAP pooling that hid the collapse.
    assert query_row_dispersion(np.concatenate([a, b], axis=0)) > 0.1


def test_degeneracy_aggregate_reports_the_minimum_over_folds():
    """One collapsed fold is a collapsed result for that fold; a median would hide it."""
    arm = _PRIMARY_ARM_KEY

    def _fold(fold, dispersion):
        record = _fold_record(fold, ["D1"], [1.0], ["C1"], [1.0], [1.0])
        for view in ATTENTION_VIEWS:
            record["arms"][arm][view]["degeneracy"] = {
                "query_row_dispersion": dispersion,
                "query_row_dispersion_floor": dispersion,
                "c_q_relative_spread": {"cogn_global": dispersion},
            }
        return record

    per_fold = [_fold(0, 0.4), _fold(1, 1e-15), _fold(2, 0.5)]
    out = driver.aggregate_degeneracy(per_fold, arm, LAST_LAYER, ["cogn_global"])

    assert out["query_row_dispersion"]["min"] == 1e-15
    np.testing.assert_allclose(out["query_row_dispersion"]["median"], 0.4)
    assert out["query_row_dispersion_per_fold"] == [0.4, 1e-15, 0.5]


def test_driver_donor_blocks_read_the_requested_alpha():
    record = {
        "reductions": {
            "target": {
                LAST_LAYER: np.array([[0.2, 0.3, 0.5]]),
                ROLLOUT: {
                    0.0: np.array([[0.1, 0.1, 0.8]]),
                    0.5: np.array([[0.4, 0.4, 0.2]]),
                },
            }
        },
        "n_thinking_rows": 1,
    }
    a0, _ = driver._donor_blocks([record], "target", ROLLOUT, "raw", 0.0)
    a5, _ = driver._donor_blocks([record], "target", ROLLOUT, "raw", 0.5)
    np.testing.assert_allclose(a0[0], [[0.1, 0.8]])
    np.testing.assert_allclose(a5[0], [[0.4, 0.2]])

    # The last-layer view ignores alpha entirely.
    last0, _ = driver._donor_blocks([record], "target", LAST_LAYER, "raw", 0.0)
    last5, _ = driver._donor_blocks([record], "target", LAST_LAYER, "raw", 0.5)
    np.testing.assert_allclose(last0[0], last5[0])


def test_driver_donor_blocks_read_the_requested_arm():
    """The driver must actually route each arm to its own reduction, not read one and
    label it four ways."""
    record = {
        "reductions": {
            "target": {LAST_LAYER: np.array([[0.2, 0.3, 0.5]])},
            "mean": {LAST_LAYER: np.array([[0.6, 0.2, 0.2]])},
        },
        "n_thinking_rows": 1,
    }
    target_blocks, _ = driver._donor_blocks([record], "target", LAST_LAYER, "raw", 0.0)
    mean_blocks, _ = driver._donor_blocks([record], "mean", LAST_LAYER, "raw", 0.0)

    np.testing.assert_allclose(target_blocks[0], [[0.3, 0.5]])
    np.testing.assert_allclose(mean_blocks[0], [[0.2, 0.2]])


def test_driver_donor_blocks_honour_the_donor_mass_mode():
    """The donor-mass axis must be routed too: holding it fixed while varying only the
    column reduction would leave donor-mass routing pinned by no test at all."""
    record = {
        "reductions": {"target": {LAST_LAYER: np.array([[0.5, 0.3, 0.2]])}},
        "n_thinking_rows": 1,
    }
    raw_blocks, raw_mass = driver._donor_blocks([record], "target", LAST_LAYER, "raw", 0.0)
    renorm_blocks, renorm_mass = driver._donor_blocks(
        [record], "target", LAST_LAYER, "renormalize", 0.0
    )

    np.testing.assert_allclose(raw_blocks[0], [[0.3, 0.2]])
    np.testing.assert_allclose(renorm_blocks[0], [[0.6, 0.4]])
    assert not np.allclose(raw_blocks[0], renorm_blocks[0])
    # The reported mass is mode-invariant by construction (see the emitted json note).
    np.testing.assert_allclose(raw_mass[0], renorm_mass[0])


# --------------------------------------------------------------------------- #
# driver aggregation (pure python, no model, no GPU)
# --------------------------------------------------------------------------- #
# A distinct multiplier per arm, so every arm's numbers are unique. Without this the
# fixture would hand all four arms the SAME object and the driver tests would still pass
# if write_arm_outputs ignored its `arm` argument and read one arm four times.
_PRIMARY_ARM_KEY = (
    PRIMARY_ARM["column_reduction"],
    PRIMARY_ARM["donor_mass"],
    PRIMARY_ARM["rollout_alpha"],
)
# The PRIMARY arm is scaled by 1.0 so the aggregation tests read the raw fixture values;
# every other arm gets its own distinct factor so an arm's numbers identify which arm
# produced them.
_ARM_SCALE = {
    _PRIMARY_ARM_KEY: 1.0,
    **{
        arm: float(i + 2)
        for i, arm in enumerate(
            arm
            for arm in (
                (cr, dm, a)
                for cr in COLUMN_REDUCTIONS
                for dm in DONOR_MASS_MODES
                for a in ROLLOUT_ALPHAS
            )
            if arm != _PRIMARY_ARM_KEY
        )
    },
}


def _arm_view(c_q, influence, scale):
    """One arm's view payload, scaled so no two arms share a value."""
    c_q = np.asarray(c_q, dtype=float) * scale
    metrics = {
        "c_q_cogn_global": c_q,
        "c_q_cogn_global_floor": c_q * 0.5,
        "donor_mass": np.full(c_q.shape, 0.9 * scale),
        "donor_mass_floor": np.full(c_q.shape, 0.8 * scale),
        "entropy": np.full(c_q.shape, 1.0 * scale),
        "entropy_floor": np.full(c_q.shape, 1.2 * scale),
        "effective_n_donors": np.full(c_q.shape, math.e * scale),
        "effective_n_donors_floor": np.full(c_q.shape, math.e ** 1.2 * scale),
    }
    return {
        "metrics": metrics,
        "degeneracy": {
            "query_row_dispersion": 0.4 * scale,
            "query_row_dispersion_floor": 0.3 * scale,
            "c_q_relative_spread": {"cogn_global": 0.5 * scale},
        },
        "donor_influence": np.asarray(influence, dtype=float) * scale,
        "donor_influence_floor": np.asarray(influence, dtype=float) * scale * 0.5,
        "estimator_consistency": {
            "n_estimators": 2, "pairs": [(0, 1)], "spearman": [1.0], "mean": 1.0, "min": 1.0
        },
    }


def _fold_record(fold, query_ids, y, context_ids, c_q, influence):
    return {
        "fold": fold,
        "query_ids": list(query_ids),
        "y": np.asarray(y, dtype=float),
        "context_ids": list(context_ids),
        "n_estimators": 8,
        "base_prediction": np.asarray(c_q, dtype=float) * 0.1,
        "covariate_n_missing": {"cogn_global": 0},
        "subsample_samples": None,
        "arms": {
            arm: {v: _arm_view(c_q, influence, scale) for v in ATTENTION_VIEWS}
            for arm, scale in _ARM_SCALE.items()
        },
    }


_ARM = _PRIMARY_ARM_KEY


def test_driver_rosmap_aggregation_concatenates_the_fold_partition():
    per_fold = [
        _fold_record(0, ["A", "B"], [1.0, 2.0], ["C1"], [10.0, 20.0], [0.5]),
        _fold_record(1, ["C"], [3.0], ["C1"], [30.0], [0.5]),
    ]
    ids, metrics = driver.aggregate_per_query(per_fold, _ARM, LAST_LAYER, "rosmap")
    assert ids == ["A", "B", "C"]
    np.testing.assert_allclose(metrics["c_q_cogn_global"], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(
        driver.aggregate_query_outcome(per_fold, ids, "rosmap"), [1.0, 2.0, 3.0]
    )


def test_driver_seaad_aggregation_means_the_full_roster_over_folds():
    per_fold = [
        _fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1"], [10.0, 20.0], [0.5]),
        _fold_record(1, ["D1", "D2"], [1.0, 2.0], ["C1"], [30.0, 60.0], [0.5]),
    ]
    ids, metrics = driver.aggregate_per_query(per_fold, _ARM, LAST_LAYER, "seaad")
    assert ids == ["D1", "D2"]
    np.testing.assert_allclose(metrics["c_q_cogn_global"], [20.0, 40.0])
    np.testing.assert_allclose(
        driver.aggregate_query_outcome(per_fold, ids, "seaad"), [1.0, 2.0]
    )


def test_driver_base_prediction_is_ensembled_but_the_outcome_is_not():
    """The outcome is identical in every SEA-AD fold, so it is looked up; the base
    prediction differs per fold (different ROSMAP context) and must be MEANED."""
    per_fold = [
        _fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1"], [10.0, 20.0], [0.5]),
        _fold_record(1, ["D1", "D2"], [1.0, 2.0], ["C1"], [30.0, 60.0], [0.5]),
    ]
    np.testing.assert_allclose(
        driver.aggregate_base_prediction(per_fold, ["D1", "D2"], "seaad"), [2.0, 4.0]
    )
    np.testing.assert_allclose(
        driver.aggregate_base_prediction(per_fold, ["D1", "D2"], "rosmap"),
        [1.0, 2.0, 3.0, 6.0],
    )


def test_driver_pool_donor_influence_records_the_fold_denominator():
    """ROSMAP fold-train sets DIFFER, so a context donor is present in some folds only;
    the pooled mean must record the denominator it actually used."""
    per_fold = [
        _fold_record(0, ["A"], [1.0], ["C1", "C2"], [1.0], [0.2, 0.8]),
        _fold_record(1, ["B"], [2.0], ["C2"], [1.0], [0.4]),
    ]
    pooled = driver.pool_donor_influence(per_fold, _ARM, LAST_LAYER, "donor_influence")
    assert pooled["C1"] == {"influence": 0.2, "n_folds_present": 1}
    np.testing.assert_allclose(pooled["C2"]["influence"], 0.6)
    assert pooled["C2"]["n_folds_present"] == 2


def test_driver_readouts_report_the_floor_and_the_input_driven_residual():
    metrics = {
        "c_q_cogn_global": np.array([1.0, 2.0, 3.0, 4.0]),
        "c_q_cogn_global_floor": np.array([4.0, 3.0, 2.0, 1.0]),
    }
    out = driver.readouts_for_view(metrics, np.array([1.0, 2.0, 3.0, 4.0]), ["cogn_global"])
    cell = out["cogn_global"]
    np.testing.assert_allclose(cell["spearman_c_q_vs_y"], 1.0)
    np.testing.assert_allclose(cell["floor_spearman_c_q_vs_y"], -1.0)
    np.testing.assert_allclose(cell["input_driven"], 2.0)
    assert cell["n_used"] == 4


# --------------------------------------------------------------------------- #
# durability surface: atomic writes, fold checkpoints, sweep manifest
# --------------------------------------------------------------------------- #
def test_atomic_write_text_leaves_no_temp_file(tmp_path):
    target = tmp_path / "x.json"
    driver._atomic_write_text(target, '{"a": 1}')
    assert json.loads(target.read_text()) == {"a": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_text_cleans_up_when_serialisation_fails(tmp_path):
    target = tmp_path / "x.json"
    with pytest.raises(TypeError):
        driver._atomic_write_text(target, json.dumps({"a": object()}))
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_savez_round_trips_and_leaves_no_temp_file(tmp_path):
    target = tmp_path / "x.npz"
    driver._atomic_savez(target, {"v": np.arange(3.0)})
    np.testing.assert_allclose(np.load(target)["v"], [0.0, 1.0, 2.0])
    assert not list(tmp_path.glob("*.tmp"))


def test_fold_checkpoint_round_trips_with_tuple_arm_keys(tmp_path):
    args = _sweep_args(tmp_path)
    fingerprint = driver.run_fingerprint(args)
    record = {"fold": 0, "v": np.arange(3.0), "arms": {_PRIMARY_ARM_KEY: {}}}

    driver.save_fold_checkpoint(tmp_path, 0, record, fingerprint)
    back = driver.load_fold_checkpoint(tmp_path, 0, fingerprint)

    np.testing.assert_allclose(back["v"], record["v"])
    assert list(back["arms"]) == [_PRIMARY_ARM_KEY]
    assert not list(tmp_path.rglob("*.tmp"))


def test_missing_fold_checkpoint_returns_none(tmp_path):
    args = _sweep_args(tmp_path)
    assert driver.load_fold_checkpoint(tmp_path, 3, driver.run_fingerprint(args)) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [("top_k", 500), ("seed", 7), ("column_chunk", 8), ("base_bracket", "light")],
)
def test_fold_checkpoint_refuses_a_different_fingerprint(tmp_path, field, value):
    """Resuming a checkpoint made under other settings would leave the provenance block,
    which stamps the CURRENT args, misreporting what produced the numbers."""
    args = _sweep_args(tmp_path)
    driver.save_fold_checkpoint(tmp_path, 0, {"fold": 0}, driver.run_fingerprint(args))

    changed = _sweep_args(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=field):
        driver.load_fold_checkpoint(tmp_path, 0, driver.run_fingerprint(changed))


def test_fold_checkpoint_rejects_the_unfingerprinted_legacy_format(tmp_path):
    path = driver.fold_checkpoint_path(tmp_path, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump({"fold": 0}, fh)
    with pytest.raises(ValueError, match="predates"):
        driver.load_fold_checkpoint(tmp_path, 0, driver.run_fingerprint(_sweep_args(tmp_path)))


def test_manifest_is_written_incomplete_first_then_completed(tmp_path):
    """A completion-only marker would be ABSENT exactly when a run crashed, which is the
    case the guard most needs to catch."""
    args = _sweep_args(tmp_path)

    driver.write_manifest(tmp_path, args)
    started = driver.read_manifest(tmp_path)
    assert started["completed_utc"] is None
    assert started["started_utc"]
    assert len(started["arms"]) == len(_ARM_SCALE)

    driver.write_manifest(tmp_path, args, elapsed_min=2.0, n_folds_resumed=3)
    done = driver.read_manifest(tmp_path)
    assert done["completed_utc"] is not None
    assert done["elapsed_min"] == 2.0
    assert done["n_folds_resumed"] == 3


def test_read_manifest_returns_none_on_absent_or_corrupt(tmp_path):
    assert driver.read_manifest(tmp_path) is None
    (tmp_path / "sweep_manifest.json").write_text("{not json")
    assert driver.read_manifest(tmp_path) is None


def test_manifest_guard_accepts_a_clean_root(tmp_path):
    driver.check_manifest_compatible(tmp_path, _sweep_args(tmp_path))


def test_manifest_guard_refuses_a_narrower_re_run(tmp_path):
    args = _sweep_args(tmp_path)
    driver.write_manifest(tmp_path, args, elapsed_min=1.0)
    narrow = _sweep_args(
        tmp_path, column_reduction=["target"], donor_mass=["renormalize"],
        rollout_alpha=[1.0],
    )
    with pytest.raises(ValueError, match="does not compute"):
        driver.check_manifest_compatible(tmp_path, narrow)
    narrow.overwrite = True
    driver.check_manifest_compatible(tmp_path, narrow)


def test_manifest_guard_refuses_an_incomplete_previous_sweep(tmp_path):
    args = _sweep_args(tmp_path)
    driver.write_manifest(tmp_path, args)  # incomplete: no completed_utc
    with pytest.raises(ValueError, match="INCOMPLETE"):
        driver.check_manifest_compatible(tmp_path, args)


def test_manifest_guard_catches_a_crash_that_left_no_manifest(tmp_path):
    """The likelier accident: a run dies partway, so there is no manifest at all, but the
    arm directories it already wrote are sitting there."""
    arm_dir = driver.arm_out_dir(tmp_path, "target", "renormalize", 1.0)
    arm_dir.mkdir(parents=True)
    (arm_dir / "donor_attention.json").write_text("{}")

    args = _sweep_args(tmp_path)
    with pytest.raises(ValueError, match="no sweep_manifest.json"):
        driver.check_manifest_compatible(tmp_path, args)
    args.overwrite = True
    driver.check_manifest_compatible(tmp_path, args)


def test_manifest_guard_refuses_a_different_cohort_in_the_same_root(tmp_path):
    driver.write_manifest(tmp_path, _sweep_args(tmp_path), elapsed_min=1.0)
    other = _sweep_args(tmp_path, cohort="rosmap", region=None)
    with pytest.raises(ValueError, match="different"):
        driver.check_manifest_compatible(tmp_path, other)


def test_rosmap_feature_cache_reads_each_subject_once(monkeypatch, tmp_path):
    """The five folds' train/val sets overlap almost completely, so a per-fold read
    re-loads the same vectors five times."""
    calls = []

    def _fake_load(precomputed_dir, subject_ids):
        calls.append(list(subject_ids))
        return {s: np.array([float(len(s))]) for s in subject_ids}

    monkeypatch.setattr(driver, "load_flat_features", _fake_load)
    driver._load_all_rosmap_features.cache_clear()
    driver._ALL_ROSMAP_IDS["ids"] = ("A", "B", "C")

    first = driver._rosmap_features(tmp_path, ["A", "B"])
    second = driver._rosmap_features(tmp_path, ["B", "C"])

    assert list(first) == ["A", "B"]
    assert list(second) == ["B", "C"]
    assert len(calls) == 1, "the roster should be read exactly once"
    driver._load_all_rosmap_features.cache_clear()
    driver._ALL_ROSMAP_IDS.clear()


def test_rosmap_feature_cache_falls_back_for_an_unwarmed_subject(monkeypatch, tmp_path):
    calls = []

    def _fake_load(precomputed_dir, subject_ids):
        calls.append(list(subject_ids))
        return {s: np.array([1.0]) for s in subject_ids}

    monkeypatch.setattr(driver, "load_flat_features", _fake_load)
    driver._load_all_rosmap_features.cache_clear()
    driver._ALL_ROSMAP_IDS["ids"] = ("A",)

    out = driver._rosmap_features(tmp_path, ["A", "Z"])

    assert set(out) == {"A", "Z"}
    assert calls[-1] == ["Z"], "only the missing subject is re-read"
    driver._load_all_rosmap_features.cache_clear()
    driver._ALL_ROSMAP_IDS.clear()


def test_driver_out_dir_puts_the_bracket_in_the_path():
    """Both base brackets must be addressable at once, so neither can overwrite the
    other (D30/D-open-1 computes BOTH)."""
    raw = driver.resolve_out_dir(
        argparse.Namespace(
            out_dir=None, cohort="seaad", region="MTG", base_bracket="raw",
            negative_control=False,
        )
    )
    light = driver.resolve_out_dir(
        argparse.Namespace(
            out_dir=None, cohort="seaad", region="MTG", base_bracket="light",
            negative_control=False,
        )
    )
    assert raw != light
    assert raw.name == "MTG" and raw.parent.name == "raw"
    assert light.parent.name == "light"


def _sweep_args(tmp_path=None, **overrides):
    """Every dest the driver declares, at its own defaults, with the sweep fields set.

    ``_argv`` carries the three options the driver's parser marks REQUIRED, and nothing
    else: without them ``parse_args([])`` exits rather than returning a namespace. The
    values there are immediately replaced by the keyword overrides below, so the argv
    states the driver's mandatory-argument rule and never a fixture value.
    """
    args = args_for(
        driver,
        _argv=[
            "--column-reduction", "target",
            "--donor-mass", "raw",
            "--rollout-alpha", "0.0",
        ],
        cohort="seaad", region="MTG", base_bracket="raw",
        column_reduction=list(COLUMN_REDUCTIONS), donor_mass=list(DONOR_MASS_MODES),
        rollout_alpha=list(ROLLOUT_ALPHAS),
        context_covariates=["cogn_global"], seed=42, top_k=2000, column_chunk=32,
        splits_path="splits.json", metadata_path="meta", precomputed_dir="pre",
        top_k_dir="topk", config="cfg.yaml", outcome="harmonized_composite",
        device="cuda:0", out_dir=tmp_path, overwrite=False, ignore_checkpoints=False,
        n_folds=1, negative_control=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


# --------------------------------------------------------------------------- #
# (c) the 4 arms are 4 distinct paths, and the primary arm is stamped
# --------------------------------------------------------------------------- #
def test_driver_sweeps_every_arm_into_its_own_distinct_path(tmp_path):
    """Arm identity is a PATH component (D30's bracket-in-path rule), so no arm can
    overwrite another. The grid is 2 column reductions x 2 donor-mass modes x 3 rollout
    alphas."""
    per_fold = [
        _fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1", "C2"], [10.0, 20.0], [0.4, 0.6]),
        _fold_record(1, ["D1", "D2"], [1.0, 2.0], ["C1", "C2"], [30.0, 60.0], [0.5, 0.5]),
    ]
    args = _sweep_args(tmp_path, n_folds=2)
    n_expected = len(COLUMN_REDUCTIONS) * len(DONOR_MASS_MODES) * len(ROLLOUT_ALPHAS)
    assert len(driver.sweep_arms(args)) == n_expected

    written = driver.write_outputs(tmp_path, per_fold, args, 1.5)

    assert len(written) == n_expected
    assert len(set(written)) == n_expected
    for arm_dir in written:
        assert (arm_dir / "donor_attention.json").is_file()
        assert (arm_dir / "donor_attention.npz").is_file()
    # Arm identity is in the DIRECTORY names, not only in a filename.
    assert {d.parts[-3:] for d in written} == {
        (f"column_{cr}", f"donor_mass_{dm}", f"alpha_{a}")
        for cr in COLUMN_REDUCTIONS
        for dm in DONOR_MASS_MODES
        for a in ROLLOUT_ALPHAS
    }


def test_driver_routes_each_arms_own_content_to_its_own_directory(tmp_path):
    """The four PATHS existing is not enough: each directory must receive the numbers of
    ITS arm. This fails if write_arm_outputs ignores its `arm` argument and reads one arm
    (e.g. the primary) four times."""
    per_fold = [
        _fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1", "C2"], [10.0, 20.0], [0.4, 0.6]),
    ]
    written = driver.write_outputs(tmp_path, per_fold, _sweep_args(tmp_path), 1.0)

    seen = {}
    for arm_dir in written:
        payload = json.loads((arm_dir / "donor_attention.json").read_text())
        arm = (
            payload["arm"]["column_reduction"],
            payload["arm"]["donor_mass"],
            payload["arm"]["rollout_alpha"],
        )
        npz = np.load(arm_dir / "donor_attention.npz", allow_pickle=True)
        c_q = npz[f"{LAST_LAYER}__c_q_cogn_global"]
        # The fixture scales every arm by a distinct factor, so the content a directory
        # holds identifies which arm actually produced it.
        np.testing.assert_allclose(c_q, np.array([10.0, 20.0]) * _ARM_SCALE[arm])
        seen[arm] = c_q[0]

    assert set(seen) == set(_ARM_SCALE)
    # Every arm a DISTINCT value: nothing was duplicated across directories.
    assert len(set(seen.values())) == len(_ARM_SCALE)


def test_driver_stamps_exactly_one_primary_arm(tmp_path):
    per_fold = [_fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1"], [10.0, 20.0], [1.0])]
    written = driver.write_outputs(tmp_path, per_fold, _sweep_args(tmp_path), 1.0)

    primary = []
    for arm_dir in written:
        payload = json.loads((arm_dir / "donor_attention.json").read_text())
        assert payload["primary_arm"] == {
            "column_reduction": "target", "donor_mass": "renormalize", "rollout_alpha": 1.0
        }
        assert len(payload["swept_arms"]) == len(_ARM_SCALE)
        if payload["is_primary_arm"]:
            primary.append((arm_dir, payload["arm"]))

    assert len(primary) == 1
    arm_dir, arm = primary[0]
    assert arm == {
        "column_reduction": "target", "donor_mass": "renormalize", "rollout_alpha": 1.0
    }
    assert arm_dir.parts[-3:] == (
        "column_target", "donor_mass_renormalize", "alpha_1.0"
    )


def test_driver_every_arm_payload_self_identifies_and_carries_its_floor(tmp_path):
    """Cohort + region + arm on EVERY payload (a downstream consumer hard-fails without
    them), and no bare C_q under any arm."""
    per_fold = [
        _fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1", "C2"], [10.0, 20.0], [0.4, 0.6]),
        _fold_record(1, ["D1", "D2"], [1.0, 2.0], ["C1", "C2"], [30.0, 60.0], [0.5, 0.5]),
    ]
    written = driver.write_outputs(tmp_path, per_fold, _sweep_args(tmp_path, n_folds=2), 1.5)

    for arm_dir in written:
        payload = json.loads((arm_dir / "donor_attention.json").read_text())
        assert payload["cohort"] == "seaad"
        assert payload["region"] == "MTG"
        assert set(payload["arm"]) == {
            "column_reduction", "donor_mass", "rollout_alpha"
        }
        assert set(payload["views"]) == set(ATTENTION_VIEWS)
        for view in ATTENTION_VIEWS:
            cell = payload["views"][view]["primary_retrieval"]["cogn_global"]
            assert {
                "spearman_c_q_vs_y", "floor_spearman_c_q_vs_y", "input_driven"
            } <= set(cell)

        npz = np.load(arm_dir / "donor_attention.npz", allow_pickle=True)
        assert list(npz["subject_ids"]) == ["D1", "D2"]
        for view in ATTENTION_VIEWS:
            # The floor vector sits beside the observed vector in the npz too.
            assert f"{view}__c_q_cogn_global" in npz
            assert f"{view}__c_q_cogn_global_floor" in npz


def test_driver_rosmap_payload_reports_a_null_region(tmp_path):
    per_fold = [_fold_record(0, ["A", "B"], [1.0, 2.0], ["C1"], [10.0, 20.0], [1.0])]
    args = _sweep_args(
        tmp_path, cohort="rosmap", region=None, base_bracket="light",
        column_reduction=["target"], donor_mass=["raw"], rollout_alpha=[0.0],
    )
    written = driver.write_outputs(tmp_path, per_fold, args, 0.5)

    assert len(written) == 1
    payload = json.loads((written[0] / "donor_attention.json").read_text())
    assert payload["cohort"] == "rosmap"
    assert "region" in payload and payload["region"] is None
    assert payload["is_primary_arm"] is False
    assert payload["provenance"]["seaad_config"] is None


# --------------------------------------------------------------------------- #
# random-model negative control (permuted ROSMAP context labels)
#
# The query-shuffle STRUCTURAL floor and this control answer different questions and
# must stay separable: the floor asks what the frozen model does to an input with no
# feature identity, the control asks what it does with a context that carries no real
# cognition signal. Their seeds are deliberately different rules, so these tests pin
# both against each other.
# --------------------------------------------------------------------------- #
def _tiny_real_tabpfn():
    """A REAL ``TabPFNV2p6`` at toy width with random weights, on CPU.

    No checkpoint is downloaded and nothing is fitted: the contract below is about
    DATAFLOW (does the context outcome reach the hooked module), which random weights
    exercise exactly as well as trained ones.
    """
    from tabpfn.architectures.tabpfn_v2_6 import TabPFNV2p6, TabPFNV2p6Config

    config = TabPFNV2p6Config(
        max_num_classes=0, num_buckets=8, name="donor-attention-contract", emsize=16,
        nlayers=2, nhead=2, features_per_group=1, num_thinking_rows=2,
        encoder_type="linear", encoder_mlp_hidden_dim=16,
    )
    return TabPFNV2p6(config=config, task_type="regression", n_out=8, device="cpu").eval()


def _hooked_block_inputs(model, x, ys):
    """The tensor the FIRST block's sample-axis attention receives, once per ``y``."""
    seen = []
    handle = model.blocks[0].per_column_attention_between_cells.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0].detach().clone())
    )
    try:
        with torch.no_grad():
            for y in ys:
                model(x, y)
    finally:
        handle.remove()
    return seen


def test_permuted_context_labels_reach_the_hooked_attention_in_the_real_tabpfn():
    """PACKAGE CONTRACT the negative control rests on, asserted BEHAVIOURALLY.

    Permuting the context labels is only a control because the outcome reaches the
    hooked sample-axis attention. If an upstream release broke that dataflow, the
    attention would stop depending on the labels and every control run would silently
    reproduce the observed numbers under a control label, with nothing raising. That is
    an EXTERNAL package fact this project does not control, so it is asserted rather
    than assumed (the same standing this driver gives SUBSAMPLE_SAMPLES).

    Asserted by running the real architecture rather than by reading its source: a
    source-text check passes whenever the statements keep their ORDER, so it misses
    every other way the dataflow can break, and it fails on reformatting, renaming and
    loop restructuring that change nothing.
    """
    torch.manual_seed(40)
    model = _tiny_real_tabpfn()
    x = torch.randn(8, 1, 3)
    y = torch.arange(6, dtype=torch.float32)

    permuted = _hooked_block_inputs(model, x, [y, y.flip(0)])
    repeated = _hooked_block_inputs(model, x, [y, y.clone()])

    assert len(permuted) == 2 and len(repeated) == 2, "the hook did not fire per forward"
    # The same features under a DIFFERENT label order must reach the attention
    # differently, or permuting the context labels is a no-op on this method.
    assert not torch.equal(permuted[0], permuted[1])
    # ...and the same features under the SAME labels must reach it identically, so the
    # difference above is the labels rather than nondeterminism in the forward.
    assert torch.equal(repeated[0], repeated[1])


def test_permute_context_labels_preserves_the_multiset_and_changes_the_order():
    y = np.arange(24, dtype=np.float32)
    out = permute_context_labels(y, np.random.default_rng(0))

    np.testing.assert_array_equal(np.sort(out), y)
    assert not np.array_equal(out, y)
    assert out.dtype == y.dtype
    # The caller keeps its TRUE labels: they are still the covariates C_q is built from.
    np.testing.assert_array_equal(y, np.arange(24, dtype=np.float32))


def test_permute_context_labels_rejects_a_non_1d_input():
    with pytest.raises(ValueError, match="1-D"):
        permute_context_labels(np.zeros((2, 3)), np.random.default_rng(0))


def test_negative_control_seed_rule_is_seed_plus_fold_not_the_floors_fold_index():
    """The two nulls must never be unified onto one seed rule: the control is
    default_rng(seed + fold), the query-shuffle floor is default_rng(fold)."""
    y = np.arange(24, dtype=np.float32)
    args = _sweep_args(seed=42, negative_control=True)

    for fold in range(3):
        got = driver.context_labels_for_fit(args, {"y": y}, fold)
        np.testing.assert_array_equal(
            got, permute_context_labels(y, np.random.default_rng(42 + fold))
        )
        assert not np.array_equal(
            got, permute_context_labels(y, np.random.default_rng(fold))
        )

    # The seed is genuinely part of the rule, not decoration.
    other_seed = _sweep_args(seed=7, negative_control=True)
    assert not np.array_equal(
        driver.context_labels_for_fit(args, {"y": y}, 0),
        driver.context_labels_for_fit(other_seed, {"y": y}, 0),
    )


def test_context_labels_for_fit_returns_the_true_labels_by_default():
    y = np.arange(24, dtype=np.float32)
    got = driver.context_labels_for_fit(_sweep_args(), {"y": y}, 1)
    np.testing.assert_array_equal(got, y)
    # Seed-INVARIANT with the flag off, which no permuting path can be: the permutation
    # machinery does not run at all rather than running and being discarded.
    np.testing.assert_array_equal(
        driver.context_labels_for_fit(_sweep_args(seed=7), {"y": y}, 1),
        driver.context_labels_for_fit(_sweep_args(seed=42), {"y": y}, 1),
    )


def test_negative_control_refuses_seed_zero_which_collides_with_the_floor():
    """At seed 0 the control's default_rng(seed + fold) IS the floor's default_rng(fold)
    at every fold, so the two nulls would silently share one stream."""
    with pytest.raises(ValueError, match="--seed 0"):
        driver.validate_seed(_sweep_args(seed=0, negative_control=True))
    # Only the control cares: the floor's own rule does not involve the seed.
    driver.validate_seed(_sweep_args(seed=0, negative_control=False))


# NOT parametrized on the name "seed": the autouse set_random_seeds fixture in
# tests/conftest.py consumes a fixture of that name, and a negative parametrized value
# reaches np.random.seed and errors in SETUP, before the test body runs.
@pytest.mark.parametrize("bad_seed", [-1, -42])
def test_negative_seed_is_refused_up_front(bad_seed):
    """np.random.default_rng rejects a negative seed, which without this guard surfaces
    only after fold 0's context load."""
    with pytest.raises(ValueError, match="must be >= 0"):
        driver.validate_seed(_sweep_args(seed=bad_seed, negative_control=True))
    with pytest.raises(ValueError, match="must be >= 0"):
        driver.validate_seed(_sweep_args(seed=bad_seed, negative_control=False))


def test_control_out_dir_refuses_an_already_control_root():
    """main() logs the RESOLVED root, so pasting it back with the flag still set would
    otherwise nest a second segment and recompute instead of resuming."""
    args = argparse.Namespace(
        out_dir=Path("/x/y/negative_control"), cohort="rosmap", region=None,
        base_bracket="raw", negative_control=True,
    )
    with pytest.raises(ValueError, match="already ends in"):
        driver.resolve_out_dir(args)

    # Without the flag it is an ordinary root: re-reading a control run's outputs, or
    # writing an observed run beneath one, must both stay possible.
    args.negative_control = False
    assert driver.resolve_out_dir(args) == Path("/x/y/negative_control")


_CTL_N_CONTEXT = 12
_CTL_N_QUERIES = 3
_CTL_N_FEATURES = 5
_CTL_FOLD = 1


class _RecordingRegressor(_FakeRegressor):
    """``_FakeRegressor`` that captures what ``process_fold`` fits and scores.

    The control changes ONE input to ONE call (the labels handed to ``fit``), so the
    only way to pin that it changes nothing else is to record every array the driver
    submits to the regressor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fit_X = None
        self.fit_y = None
        self.predict_X = []

    def fit(self, X, y):
        self.fit_X = np.array(X, copy=True)
        self.fit_y = np.array(y, copy=True)

    def predict(self, X, output_type=None, quantiles=None):
        self.predict_X.append(np.array(X, copy=True))
        return super().predict(X, output_type=output_type, quantiles=quantiles)


def _control_fixture():
    rng = np.random.default_rng(99)
    return {
        "X_ctx": rng.normal(size=(_CTL_N_CONTEXT, _CTL_N_FEATURES)).astype(np.float32),
        # Distinct ascending values, so any reordering is detectable.
        "y_ctx": np.arange(_CTL_N_CONTEXT, dtype=np.float32) * 1.5,
        "X_query": rng.normal(size=(_CTL_N_QUERIES, _CTL_N_FEATURES)).astype(np.float32),
    }


def _run_process_fold(monkeypatch, fixture, *, negative_control):
    """One real ``process_fold`` pass over a tiny CPU model, loaders stubbed out."""
    torch.manual_seed(30)
    context = {
        "X_topk": fixture["X_ctx"],
        "y": fixture["y_ctx"],
        "ids": [f"C{i}" for i in range(_CTL_N_CONTEXT)],
        "top_k_indices": np.arange(_CTL_N_FEATURES),
        "covariates": {"cogn_global": np.arange(_CTL_N_CONTEXT, dtype=np.float64)},
        "covariate_n_missing": {"cogn_global": 0},
    }
    query = {
        "X_topk": fixture["X_query"],
        "ids": [f"Q{i}" for i in range(_CTL_N_QUERIES)],
        "y": np.arange(_CTL_N_QUERIES, dtype=np.float64),
    }
    reg = _RecordingRegressor(
        TinyTabPFNBatched(n_layers=3, n_thinking=1),
        n_estimators=2,
        n_context=_CTL_N_CONTEXT,
        n_queries=_CTL_N_QUERIES,
    )
    monkeypatch.setattr(driver, "load_base_context", lambda *a, **k: context)
    monkeypatch.setattr(driver, "build_regressor", lambda **k: reg)

    args = _sweep_args(
        cohort="rosmap", region=None, base_bracket="raw", column_reduction=["target"],
        donor_mass=["renormalize"], rollout_alpha=[1.0], device="cpu",
        context_covariates=["cogn_global"], seed=42, negative_control=negative_control,
    )
    record = driver.process_fold(args, _CTL_FOLD, {}, query)
    return reg, record


def test_negative_control_permutes_the_context_labels_and_nothing_else(monkeypatch):
    fixture = _control_fixture()
    true_y = fixture["y_ctx"].copy()

    control, _ = _run_process_fold(monkeypatch, fixture, negative_control=True)
    plain, _ = _run_process_fold(monkeypatch, fixture, negative_control=False)

    # LABELS: permuted, and only in the control arm. Pinned to the EXACT expected draw,
    # so a wrong fold index (or a wrong seed rule) cannot pass as "some permutation".
    np.testing.assert_array_equal(
        control.fit_y,
        permute_context_labels(true_y, np.random.default_rng(42 + _CTL_FOLD)),
    )
    np.testing.assert_array_equal(np.sort(control.fit_y), np.sort(true_y))
    assert not np.array_equal(control.fit_y, true_y)
    np.testing.assert_array_equal(plain.fit_y, true_y)

    # CONTEXT FEATURES: identical in both arms.
    np.testing.assert_array_equal(control.fit_X, plain.fit_X)
    np.testing.assert_array_equal(control.fit_X, fixture["X_ctx"])

    # QUERY: both scored passes (observed, then the query-shuffle floor) are identical.
    assert len(control.predict_X) == 2
    for got, want in zip(control.predict_X, plain.predict_X, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(control.predict_X[0], fixture["X_query"])
    # The floor keeps its OWN seed rule (the fold index) under the control.
    np.testing.assert_array_equal(
        control.predict_X[1],
        shuffle_query_features(
            fixture["X_query"], np.random.default_rng(_CTL_FOLD)
        ).astype(np.float32),
    )

    # The caller's labels are not permuted in place: C_q is built from the TRUE values.
    np.testing.assert_array_equal(fixture["y_ctx"], true_y)


def test_negative_control_changes_the_checkpoint_fingerprint(tmp_path):
    """A control checkpoint reloading into a non-control run would relabel the control
    numbers as observed, which is the one cross-load that must never happen silently."""
    plain = _sweep_args(tmp_path)
    control = _sweep_args(tmp_path, negative_control=True)

    assert "negative_control" in driver.fingerprint_mismatch(
        driver.run_fingerprint(plain), driver.run_fingerprint(control)
    )

    driver.save_fold_checkpoint(tmp_path, 0, {"fold": 0}, driver.run_fingerprint(plain))
    with pytest.raises(ValueError, match="negative_control"):
        driver.load_fold_checkpoint(tmp_path, 0, driver.run_fingerprint(control))


@pytest.mark.parametrize(("cohort", "region"), [("rosmap", None), ("seaad", "MTG")])
def test_negative_control_is_a_path_segment_above_the_arm_directory(cohort, region):
    def _root(flag, out_dir=None):
        return driver.resolve_out_dir(
            argparse.Namespace(
                out_dir=out_dir, cohort=cohort, region=region, base_bracket="raw",
                negative_control=flag,
            )
        )

    plain, control = _root(False), _root(True)
    assert "negative_control" not in plain.parts
    assert control == plain / "negative_control"
    assert driver.arm_out_dir(control, "target", "renormalize", 1.0).parts[-4] == (
        "negative_control"
    )
    # An explicit root gets the segment too, so no two runs can share a directory.
    assert _root(True, out_dir=Path("/x/y")) == Path("/x/y/negative_control")
    assert _root(False, out_dir=Path("/x/y")) == Path("/x/y")


@pytest.mark.parametrize("flag", [False, True])
def test_negative_control_is_stamped_in_both_the_json_and_the_npz(tmp_path, flag):
    per_fold = [_fold_record(0, ["D1", "D2"], [1.0, 2.0], ["C1"], [10.0, 20.0], [1.0])]
    args = _sweep_args(
        tmp_path, column_reduction=["target"], donor_mass=["renormalize"],
        rollout_alpha=[1.0], negative_control=flag,
    )

    written = driver.write_outputs(tmp_path, per_fold, args, 1.0)

    payload = json.loads((written[0] / "donor_attention.json").read_text())
    assert payload["negative_control"] is flag
    npz = np.load(written[0] / "donor_attention.npz", allow_pickle=True)
    assert bool(npz["negative_control"]) == flag


def test_manifest_guard_refuses_a_control_run_in_a_non_control_root(tmp_path):
    driver.write_manifest(tmp_path, _sweep_args(tmp_path), elapsed_min=1.0)
    with pytest.raises(ValueError, match="negative_control"):
        driver.check_manifest_compatible(
            tmp_path, _sweep_args(tmp_path, negative_control=True)
        )


def test_manifest_guard_reads_a_manifest_without_the_key_as_non_control(tmp_path):
    """A manifest carrying no negative_control key cannot have come from a control run,
    so its absence must not read as a difference and refuse a plain re-run."""
    args = _sweep_args(tmp_path)
    driver.write_manifest(tmp_path, args, elapsed_min=1.0)

    manifest = json.loads((tmp_path / "sweep_manifest.json").read_text())
    del manifest["negative_control"]
    del manifest["fingerprint"]["negative_control"]
    (tmp_path / "sweep_manifest.json").write_text(json.dumps(manifest))

    driver.check_manifest_compatible(tmp_path, args)
