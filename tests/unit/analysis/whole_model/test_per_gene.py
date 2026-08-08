"""Unit tests for the per-gene attribution + primitive bake-off layer (Task 2.3).

The per-gene layer mirrors the per-CT occlusion at the GENE granularity: perturb a gene
COLUMN ``[:, :, g]`` (all cell types) and read the prediction change. Two primitives are
compared on ROSMAP (occlusion=zero vs permutation=fold-seeded donor shuffle), the more
faithful one is picked by the P10 deletion-AUC, and the selected primitive drives the
per-gene importance of 3 targets.

These tests are GPU-free and run NO real model / TabPFN: a synthetic gene-dependent fake
model + a fake regressor / base predict are injected so the mechanics are exercised
without real data. The perturbation is pseudobulk-only (D14): a gene perturbation must
touch ONLY pseudobulk[:, :, g] (and region_pseudobulk[:, :, :, g]), never cell_data /
ccc_* / cell_type_mask.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.whole_model.per_gene import (
    base_per_gene_deltas,
    deletion_auc,
    per_gene_importance_from_deltas,
    per_gene_importance_over_reaching_subjects,
    per_gene_occlusion_deltas,
    per_gene_occlusion_deltas_chunked,
    per_gene_permutation_deltas,
    per_gene_permutation_deltas_chunked,
    permute_gene_across_chunks,
    permute_gene_in_pseudobulk,
    select_primitive,
    zero_gene_in_batch,
    zero_gene_in_pseudobulk,
)
from src.analysis.whole_model.per_gene import _genes_reachable_by_topk
from src.analysis.whole_model.occlusion import deployed_residual_forward
from src.data.constants import N_CELL_TYPES
from tests.support.encoder_double import CachedCellEmbDouble


# --------------------------------------------------------------------------- #
# Fakes (no GPU, no real model / TabPFN)
# --------------------------------------------------------------------------- #
class _FakeReg:
    """Stand-in TabPFN regressor: records the fit call, holds no predict state."""

    def __init__(self):
        self.fit_shapes = None

    def fit(self, X, y):
        self.fit_shapes = (np.asarray(X).shape, np.asarray(y).shape)
        return self


def _fake_factory(**kwargs):
    assert kwargs["ignore_pretraining_limits"] is False
    assert kwargs["model_version"] == "V2_6"
    return _FakeReg()


def _sum_selected(reg, X):
    """Fake base prediction = sum of the (already-top-k-selected) columns."""
    return np.asarray(X, dtype=np.float64).sum(axis=1)


class _FakeEncoder(CachedCellEmbDouble):
    """Cell-branch + rest-of-encoder stand-in exposing the cached-forward model API.

    ``compute_cell_emb_only`` returns a FIXED tensor (the real cell_emb is ignored by the
    fake head) and counts its calls so a test can assert the cell branch is cached ONCE (not
    per gene). ``forward_with_cached_cell_emb`` records the batch it saw and returns
    ``{"attended": pseudobulk}`` so a gene occlusion/permutation changes ``attended``.
    """

    def __init__(self, parent):
        self._parent = parent

    def compute_cell_emb_only(self, batch):
        self._parent.cell_emb_calls += 1
        B = int(batch["pseudobulk"].shape[0])
        return torch.zeros(B, 1)  # fixed; the fake head reads ``attended``, not cell_emb

    def _forward_cached(self, batch, cell_emb):
        self._parent.cached_forward_calls += 1
        self._parent.received.append(batch)
        return {"attended": batch["pseudobulk"]}  # [B, C, G], gene-dependent


class _FakeResidualModel(torch.nn.Module):
    """Encoder+head stand-in whose f_hat_1 = ``sum_{ct, g in used_genes} pseudobulk`` + the
    FiLM metadata sum. Exposes BOTH the naive ``model(batch)`` path AND the cached
    ``.encoder.compute_cell_emb_only`` / ``.encoder.forward_with_cached_cell_emb`` / ``.head`` /
    ``._get_metadata`` API, which agree by construction (mirroring the real full_model
    ``forward == head o forward_with_cached_cell_emb o compute_cell_emb_only`` equivalence). The
    per-gene DELTA is metadata-independent (the FiLM sum is constant across a pseudobulk-only
    perturbation, so it cancels), which is why occlusion/permutation deltas ignore the label."""

    def __init__(self, used_genes):
        super().__init__()
        self.used_genes = list(used_genes)
        self.received: list[dict] = []
        self.cell_emb_calls = 0
        self.cached_forward_calls = 0
        self.head_calls = 0
        self.encoder = _FakeEncoder(self)

    @staticmethod
    def _get_metadata(batch, batch_size):
        return batch["cognition"].reshape(batch_size, -1)

    def head(self, attended, metadata):
        self.head_calls += 1
        used = attended[:, :, self.used_genes].sum(dim=(1, 2))  # [B]
        return {"prediction": used + metadata.sum(dim=-1)}

    def forward(self, batch):
        # Naive path: the SAME formula as head o forward_with_cached_cell_emb, so the cached
        # and naive per-gene deltas agree (the equality the D20 refactor must preserve).
        B = int(batch["pseudobulk"].shape[0])
        used = batch["pseudobulk"][:, :, self.used_genes].sum(dim=(1, 2))
        return {"prediction": used + self._get_metadata(batch, B).sum(dim=-1)}


def _residual_batch(n=3, C=2, G=4, R=6, *, cognition=99.0):
    # Distinct per-(donor, ct, gene) values so a donor shuffle actually changes a column.
    pb = torch.arange(n * C * G, dtype=torch.float32).reshape(n, C, G) + 1.0
    return {
        "subject_ids": [f"s{i}" for i in range(n)],
        "pseudobulk": pb,
        "region_pseudobulk": torch.arange(
            n * R * C * G, dtype=torch.float32
        ).reshape(n, R, C, G) + 1.0,
        "cell_data": torch.ones(5, G),
        "cell_offsets": torch.tensor([[0, 1, 2, 5], [0, 2, 3, 5]]),
        "ccc_edge_index": torch.tensor([[0, 1], [1, 2]]),
        "ccc_edge_type": torch.zeros(2, dtype=torch.long),
        "ccc_edge_attr": torch.ones(2, 1),
        "cell_type_mask": torch.ones(n, C, dtype=torch.bool),
        "cognition": torch.full((n, 1), float(cognition)),
    }


# --------------------------------------------------------------------------- #
# Gene perturbation primitives (pseudobulk-only; D14)
# --------------------------------------------------------------------------- #
def test_zero_gene_in_pseudobulk_zeros_only_that_gene_no_mutation():
    pb = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) + 1.0
    orig = pb.copy()
    occ = zero_gene_in_pseudobulk(pb, 1)
    assert np.all(occ[:, :, 1] == 0.0)  # gene 1 column zeroed (all cell types)
    for g in (0, 2, 3):
        np.testing.assert_array_equal(occ[:, :, g], orig[:, :, g])
    np.testing.assert_array_equal(pb, orig)  # input not mutated


def test_permute_gene_in_pseudobulk_reorders_donors_preserves_multiset():
    pb = np.arange(3 * 2 * 4, dtype=np.float64).reshape(3, 2, 4) + 1.0
    orig = pb.copy()
    perm = np.array([2, 0, 1])
    out = permute_gene_in_pseudobulk(pb, 1, perm)
    # gene-1 column reordered by the donor perm; every other gene untouched.
    np.testing.assert_array_equal(out[:, :, 1], orig[perm, :, 1])
    for g in (0, 2, 3):
        np.testing.assert_array_equal(out[:, :, g], orig[:, :, g])
    # multiset of the gene-1 column preserved (a permutation reorders, never drops).
    np.testing.assert_array_equal(np.sort(out[:, :, 1].ravel()), np.sort(orig[:, :, 1].ravel()))
    np.testing.assert_array_equal(pb, orig)  # input not mutated


def test_zero_gene_in_batch_single_and_multi_gene_pseudobulk_only():
    batch = _residual_batch(n=2, C=3, G=5)
    pb_orig = batch["pseudobulk"].clone()
    rpb_orig = batch["region_pseudobulk"].clone()

    occ = zero_gene_in_batch(batch, 2)  # single gene
    assert torch.all(occ["pseudobulk"][:, :, 2] == 0)
    assert torch.all(occ["region_pseudobulk"][:, :, :, 2] == 0)
    for g in (0, 1, 3, 4):
        assert torch.equal(occ["pseudobulk"][:, :, g], pb_orig[:, :, g])
    # untouched paths keep object identity (D14: gene g's cells + ccc persist)
    for key in ("cell_data", "cell_offsets", "ccc_edge_index", "ccc_edge_type",
                "ccc_edge_attr", "cell_type_mask"):
        assert occ[key] is batch[key]
    # input not mutated
    assert torch.equal(batch["pseudobulk"], pb_orig)
    assert torch.equal(batch["region_pseudobulk"], rpb_orig)

    occ2 = zero_gene_in_batch(batch, np.array([0, 3]))  # multi-gene (P10 deletion set)
    assert torch.all(occ2["pseudobulk"][:, :, 0] == 0)
    assert torch.all(occ2["pseudobulk"][:, :, 3] == 0)
    assert torch.equal(occ2["pseudobulk"][:, :, 1], pb_orig[:, :, 1])


def test_zero_gene_in_batch_empty_set_is_a_noop():
    """The P10 fraction-0 baseline zeroes an EMPTY gene set -> the pseudobulk is unchanged."""
    batch = _residual_batch(n=2, C=2, G=4)
    occ = zero_gene_in_batch(batch, np.array([], dtype=int))
    assert torch.equal(occ["pseudobulk"], batch["pseudobulk"])
    assert torch.equal(occ["region_pseudobulk"], batch["region_pseudobulk"])


def test_permute_gene_across_chunks_spans_full_roster_and_preserves_multiset():
    a = _residual_batch(n=2, C=2, G=3)
    b = _residual_batch(n=3, C=2, G=3)
    a["subject_ids"] = ["d0", "d1"]
    b["subject_ids"] = ["d2", "d3", "d4"]
    perm = np.array([4, 0, 2, 1, 3])  # over the full 5-donor roster
    out = permute_gene_across_chunks([a, b], 1, perm)

    full_orig = torch.cat([a["pseudobulk"], b["pseudobulk"]], dim=0)  # [5, 2, 3]
    full_out = torch.cat([out[0]["pseudobulk"], out[1]["pseudobulk"]], dim=0)
    # gene-1 column reordered by the ROSTER-WIDE perm (not within-chunk).
    np.testing.assert_allclose(full_out[:, :, 1].numpy(), full_orig[perm, :, 1].numpy())
    # other genes untouched; multiset of gene 1 preserved.
    for g in (0, 2):
        np.testing.assert_allclose(full_out[:, :, g].numpy(), full_orig[:, :, g].numpy())
    np.testing.assert_array_equal(
        np.sort(full_out[:, :, 1].numpy().ravel()), np.sort(full_orig[:, :, 1].numpy().ravel())
    )
    # region_pseudobulk permuted with the SAME donor perm (kept consistent with pseudobulk).
    full_rpb_orig = torch.cat([a["region_pseudobulk"], b["region_pseudobulk"]], dim=0)
    full_rpb_out = torch.cat(
        [out[0]["region_pseudobulk"], out[1]["region_pseudobulk"]], dim=0
    )
    np.testing.assert_allclose(
        full_rpb_out[:, :, :, 1].numpy(), full_rpb_orig[perm, :, :, 1].numpy()
    )


def test_permute_gene_across_chunks_rejects_wrong_length_perm():
    a = _residual_batch(n=2, C=2, G=3)
    with pytest.raises(ValueError, match="perm"):
        permute_gene_across_chunks([a], 0, np.array([0, 1, 2]))  # len 3 != 2 donors


# --------------------------------------------------------------------------- #
# RESIDUAL per-gene occlusion / permutation (single batch)
# --------------------------------------------------------------------------- #
def test_per_gene_occlusion_delta_zero_for_unused_gene_nonzero_for_used():
    batch = _residual_batch(n=3, C=2, G=4)
    pb = batch["pseudobulk"]
    model = _FakeResidualModel(used_genes=[0, 2])

    d = per_gene_occlusion_deltas(model, batch)
    assert d.shape == (3, 4)
    np.testing.assert_allclose(d[:, 1], 0.0)  # gene 1 unused -> Delta 0
    np.testing.assert_allclose(d[:, 3], 0.0)  # gene 3 unused -> Delta 0
    np.testing.assert_allclose(d[:, 0], -pb[:, :, 0].sum(dim=1).numpy())
    np.testing.assert_allclose(d[:, 2], -pb[:, :, 2].sum(dim=1).numpy())


def test_per_gene_occlusion_perturbs_only_pseudobulk_paths():
    n, C, G = 2, 3, 4
    batch = _residual_batch(n=n, C=C, G=G)
    model = _FakeResidualModel(used_genes=[0, 1, 2, 3])
    per_gene_occlusion_deltas(model, batch)

    assert len(model.received) == 1 + G  # unocc + one per gene
    for b in model.received:
        for key in ("cell_data", "cell_offsets", "ccc_edge_index", "ccc_edge_type",
                    "ccc_edge_attr", "cell_type_mask"):
            assert b[key] is batch[key]
    assert torch.equal(model.received[0]["pseudobulk"], batch["pseudobulk"])  # unocc
    for g in range(G):
        occ = model.received[1 + g]
        assert torch.all(occ["pseudobulk"][:, :, g] == 0)
        assert torch.all(occ["region_pseudobulk"][:, :, :, g] == 0)


def test_per_gene_permutation_is_seed_deterministic_and_preserves_multiset():
    batch = _residual_batch(n=4, C=2, G=3)
    model_a = _FakeResidualModel(used_genes=[0])
    model_b = _FakeResidualModel(used_genes=[0])

    d1 = per_gene_permutation_deltas(model_a, batch, seed=0)
    d2 = per_gene_permutation_deltas(model_b, batch, seed=0)
    np.testing.assert_array_equal(d1, d2)  # seed-deterministic

    # different seed -> generally different deltas (the shuffle changed).
    d3 = per_gene_permutation_deltas(_FakeResidualModel([0]), batch, seed=1)
    assert not np.array_equal(d1, d3)

    # received[0] = unocc; received[1+g] = gene-g permuted. The permuted column is a
    # multiset-permutation of the original (across donors); other columns untouched.
    orig = batch["pseudobulk"]
    for g in range(3):
        perm_pb = model_a.received[1 + g]["pseudobulk"]
        np.testing.assert_array_equal(
            np.sort(perm_pb[:, :, g].numpy().ravel()), np.sort(orig[:, :, g].numpy().ravel())
        )
        for other in range(3):
            if other != g:
                np.testing.assert_array_equal(
                    perm_pb[:, :, other].numpy(), orig[:, :, other].numpy()
                )


def test_per_gene_permutation_ignores_label():
    d_a = per_gene_permutation_deltas(_FakeResidualModel([0]), _residual_batch(cognition=0.0), seed=0)
    d_b = per_gene_permutation_deltas(_FakeResidualModel([0]), _residual_batch(cognition=5.0), seed=0)
    np.testing.assert_array_equal(d_a, d_b)


# --------------------------------------------------------------------------- #
# D20: the cached cell-branch path is EXACT vs the naive per-call forward
# --------------------------------------------------------------------------- #
def _naive_per_gene_occlusion(model, batch):
    """Reference: the naive per-gene occlusion re-running the WHOLE forward per gene."""
    n_genes = int(batch["pseudobulk"].shape[2])
    unocc = np.asarray(deployed_residual_forward(model, batch), dtype=np.float64)
    deltas = np.empty((unocc.shape[0], n_genes), dtype=np.float64)
    for g in range(n_genes):
        occ = np.asarray(
            deployed_residual_forward(model, zero_gene_in_batch(batch, g)), dtype=np.float64
        )
        deltas[:, g] = occ - unocc
    return deltas


def _naive_per_gene_permutation(model, batch, seed):
    """Reference: the naive per-gene permutation re-running the WHOLE forward per gene."""
    n = int(batch["pseudobulk"].shape[0])
    n_genes = int(batch["pseudobulk"].shape[2])
    unocc = np.asarray(deployed_residual_forward(model, batch), dtype=np.float64)
    deltas = np.empty((n, n_genes), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for g in range(n_genes):
        perm_batch = permute_gene_across_chunks([batch], g, rng.permutation(n))[0]
        occ = np.asarray(deployed_residual_forward(model, perm_batch), dtype=np.float64)
        deltas[:, g] = occ - unocc
    return deltas


def test_per_gene_occlusion_cached_equals_naive_and_caches_cell_branch():
    """The refactored cached path EQUALS the naive per-call forward (D20) AND computes the
    cell branch ONCE (not per gene) while forward_with_cached_cell_emb runs once per (unocc+gene)."""
    batch = _residual_batch(n=3, C=2, G=4)
    G = int(batch["pseudobulk"].shape[2])

    naive = _naive_per_gene_occlusion(_FakeResidualModel(used_genes=[0, 2]), batch)

    cached_model = _FakeResidualModel(used_genes=[0, 2])
    cached = per_gene_occlusion_deltas(cached_model, batch)

    np.testing.assert_allclose(cached, naive)          # EXACT equality (D20)
    assert cached_model.cell_emb_calls == 1            # cell branch cached ONCE, not per gene
    assert cached_model.cached_forward_calls == 1 + G  # unocc + one per gene


def test_per_gene_permutation_cached_equals_naive_and_caches_cell_branch():
    """Permutation also leaves cell_data fixed, so the SAME cached cell_emb is valid; the
    cached permutation deltas EQUAL the naive per-call forward and cache the cell branch once."""
    batch = _residual_batch(n=4, C=2, G=3)
    G = int(batch["pseudobulk"].shape[2])

    naive = _naive_per_gene_permutation(_FakeResidualModel(used_genes=[0, 1]), batch, seed=2)

    cached_model = _FakeResidualModel(used_genes=[0, 1])
    cached = per_gene_permutation_deltas(cached_model, batch, seed=2)

    np.testing.assert_allclose(cached, naive)
    assert cached_model.cell_emb_calls == 1
    assert cached_model.cached_forward_calls == 1 + G


# --------------------------------------------------------------------------- #
# RESIDUAL per-gene (chunked): cell branch cached per chunk, NPT head ONCE over cohort
# --------------------------------------------------------------------------- #
class _FakeChunkedEncoder(CachedCellEmbDouble):
    """Chunked cell-branch stand-in: ``compute_cell_emb_only`` returns a fixed tensor + counts
    calls (so a test can assert the cell branch is cached ONCE per chunk, not per gene);
    ``forward_with_cached_cell_emb`` returns ``{"attended": pseudobulk.sum(dim=1)}`` (per-donor
    gene profile, row-independent) so concatenating chunk ``attended`` == the full-roster
    ``attended``."""

    def __init__(self, parent):
        self._parent = parent

    def compute_cell_emb_only(self, batch):
        self._parent.cell_emb_calls += 1
        B = int(batch["pseudobulk"].shape[0])
        return torch.zeros(B, 1)  # fixed; the fake head reads ``attended``, not cell_emb

    def _forward_cached(self, batch, cell_emb):
        self._parent.cached_forward_calls += 1
        pb = batch["pseudobulk"]  # [B, C, G]
        return {"attended": pb.sum(dim=1)}  # [B, G] per-donor, row-independent


class _FakeChunkedModel:
    """Chunked stand-in exposing the cached-forward API: the cell branch is cached ONCE per
    chunk (``.encoder.compute_cell_emb_only``); the rest-of-encoder
    (``.encoder.forward_with_cached_cell_emb``) is a per-donor gene profile; the NPT head =
    per-donor gene-sum + metadata, run ONCE over the concatenated cohort."""

    def __init__(self):
        self.cell_emb_calls = 0
        self.cached_forward_calls = 0
        self.head_calls = 0
        self.encoder = _FakeChunkedEncoder(self)

    @staticmethod
    def _get_metadata(batch, batch_size):
        return batch["cognition"].reshape(batch_size, -1)

    def head(self, z, meta):
        self.head_calls += 1
        return {"prediction": z.sum(dim=-1) + meta.sum(dim=-1)}  # [B]


def _chunk_batch(sids, *, C=2, G=3, R=6, offset=0.0):
    n = len(sids)
    pb = torch.arange(n * C * G, dtype=torch.float32).reshape(n, C, G) + 1.0 + offset
    return {
        "subject_ids": list(sids),
        "pseudobulk": pb,
        "region_pseudobulk": torch.zeros(n, R, C, G),
        "cognition": (torch.arange(n, dtype=torch.float32) + offset).reshape(n, 1),
    }


def test_per_gene_occlusion_chunked_shape_order_and_delta():
    c0 = _chunk_batch(["d0", "d1"])
    c1 = _chunk_batch(["d2", "d3", "d4"], offset=100.0)
    deltas, sids = per_gene_occlusion_deltas_chunked(_FakeChunkedModel(), [c0, c1])
    assert deltas.shape == (5, 3)
    assert deltas.dtype == np.float64
    assert sids == ["d0", "d1", "d2", "d3", "d4"]  # chunk-concat order

    full_pb = torch.cat([c0["pseudobulk"], c1["pseudobulk"]], dim=0)
    for g in range(3):
        np.testing.assert_allclose(deltas[:, g], -full_pb[:, :, g].sum(dim=1).numpy())


def test_per_gene_occlusion_chunked_caches_cell_branch_and_runs_head_once_per_forward():
    c0 = _chunk_batch(["d0", "d1"])
    c1 = _chunk_batch(["d2"], offset=100.0)
    G = 3
    model = _FakeChunkedModel()
    per_gene_occlusion_deltas_chunked(model, [c0, c1])
    # 1 unoccluded + G occluded forwards; each forward = 1 head call + n_chunks cached-forward
    # calls; the cell branch is cached ONCE per chunk (NOT per gene) -> 2 compute_cell_emb_only.
    assert model.head_calls == 1 + G
    assert model.cell_emb_calls == 2                    # once per chunk, cached across all genes
    assert model.cached_forward_calls == (1 + G) * 2


def test_per_gene_occlusion_chunked_requires_consistent_gene_count():
    c0 = _chunk_batch(["d0"], G=3)
    c1 = _chunk_batch(["d1"], G=4)
    with pytest.raises(ValueError, match="gene"):
        per_gene_occlusion_deltas_chunked(_FakeChunkedModel(), [c0, c1])


def test_per_gene_permutation_chunked_deterministic_and_full_roster_scope():
    a = _chunk_batch(["d0", "d1"])
    b = _chunk_batch(["d2", "d3", "d4"], offset=100.0)

    d1, ids1 = per_gene_permutation_deltas_chunked(_FakeChunkedModel(), [a, b], seed=0)
    d2, ids2 = per_gene_permutation_deltas_chunked(_FakeChunkedModel(), [a, b], seed=0)
    assert ids1 == ids2 == ["d0", "d1", "d2", "d3", "d4"]
    np.testing.assert_array_equal(d1, d2)  # seed-deterministic

    # Splitting the SAME roster into 1 chunk vs 2 gives IDENTICAL deltas: the donor shuffle
    # spans the full roster (not within-chunk) and the head attends over the full cohort.
    from src.analysis.whole_model.per_gene import per_gene_permutation_deltas_chunked as pgp
    full = _chunk_batch(["d0", "d1", "d2", "d3", "d4"])
    # rebuild the split from the same full tensor so the roster values match exactly
    a2 = {k: (v[:2] if torch.is_tensor(v) and v.shape[:1] == full["pseudobulk"].shape[:1] else v)
          for k, v in full.items()}
    a2["subject_ids"] = ["d0", "d1"]
    b2 = {k: (v[2:] if torch.is_tensor(v) and v.shape[:1] == full["pseudobulk"].shape[:1] else v)
          for k, v in full.items()}
    b2["subject_ids"] = ["d2", "d3", "d4"]
    ref, _ = pgp(_FakeChunkedModel(), [full], seed=3)
    split, _ = pgp(_FakeChunkedModel(), [a2, b2], seed=3)
    np.testing.assert_allclose(split, ref)


# --------------------------------------------------------------------------- #
# BASE per-gene (P4): fit-once, predict-many, gene-set restricted (P9)
# --------------------------------------------------------------------------- #
def test_genes_reachable_by_topk_maps_flat_index_to_gene():
    G = 4785
    idx = [0 * G + 10, 2 * G + 100, 5 * G + 10]  # two distinct genes: 10 (twice), 100
    assert _genes_reachable_by_topk(idx, G) == [10, 100]


def test_base_per_gene_occlusion_only_reachable_genes_move():
    n, C, G = 3, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    for i in range(n):
        pb[i, 0, 10] = i + 1.0   # CT0, gene 10 -> flat 0*G + 10 (distinct per donor)
    pb[:, 2, 100] = 7.0          # CT2, gene 100 -> flat 2*G + 100 (constant)
    idx = [0 * G + 10, 2 * G + 100]
    X_ctx = np.zeros((3, len(idx)), dtype=np.float32)
    y_ctx = np.array([0.0, 1.0, 2.0], dtype=np.float32)

    d = base_per_gene_deltas(
        pb, X_ctx, y_ctx, idx, primitive="occlusion",
        regressor_factory=_fake_factory, base_predict=_sum_selected,
    )
    assert d.shape == (n, G)
    # unocc[i] = (i+1) + 7; zeroing gene 10 removes (i+1); zeroing gene 100 removes 7.
    np.testing.assert_allclose(d[:, 10], [-(i + 1.0) for i in range(n)])
    np.testing.assert_allclose(d[:, 100], -7.0)
    # every gene NOT reachable by the top-k selection has an EXACT 0 base delta (P9).
    reachable = {10, 100}
    for g in range(G):
        if g not in reachable:
            np.testing.assert_allclose(d[:, g], 0.0)


def test_base_per_gene_permutation_constant_column_and_unreachable_are_zero():
    n, C, G = 3, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    for i in range(n):
        pb[i, 0, 10] = i + 1.0   # distinct per donor -> a shuffle CAN move it
    pb[:, 2, 100] = 7.0          # constant across donors -> a shuffle CANNOT move it
    idx = [0 * G + 10, 2 * G + 100]
    common = dict(regressor_factory=_fake_factory, base_predict=_sum_selected)

    d1 = base_per_gene_deltas(pb, np.zeros((3, 2), np.float32), np.zeros(3), idx,
                              primitive="permutation", perm_seed=0, **common)
    d2 = base_per_gene_deltas(pb, np.zeros((3, 2), np.float32), np.zeros(3), idx,
                              primitive="permutation", perm_seed=0, **common)
    np.testing.assert_array_equal(d1, d2)  # perm_seed-deterministic
    # permuting a CONSTANT column changes nothing -> gene 100 delta exactly 0.
    np.testing.assert_allclose(d1[:, 100], 0.0)
    # multiset preserved so the SUM over donors of the distinct column is unchanged: the
    # per-donor deltas net to zero across donors.
    np.testing.assert_allclose(d1[:, 10].sum(), 0.0, atol=1e-9)
    # unreachable genes untouched.
    np.testing.assert_allclose(d1[:, 0], 0.0)


def test_base_per_gene_fits_context_once():
    n, C, G = 2, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    pb[:, 0, 0] = 1.0
    made: list[_FakeReg] = []

    def _counting_factory(**kwargs):
        reg = _fake_factory(**kwargs)
        made.append(reg)
        return reg

    base_per_gene_deltas(
        pb, np.zeros((2, 1), np.float32), np.array([0.0, 1.0]), [0],
        primitive="occlusion", regressor_factory=_counting_factory, base_predict=_sum_selected,
    )
    assert len(made) == 1
    assert made[0].fit_shapes is not None


def test_base_per_gene_rejects_bad_primitive():
    pb = np.zeros((1, N_CELL_TYPES, 4785), dtype=np.float32)
    with pytest.raises(ValueError, match="primitive"):
        base_per_gene_deltas(pb, np.zeros((1, 1)), np.zeros(1), [0], primitive="shap",
                             regressor_factory=_fake_factory, base_predict=_sum_selected)


# --------------------------------------------------------------------------- #
# Importance = mean|Delta| over subjects
# --------------------------------------------------------------------------- #
def test_per_gene_importance_is_abs_mean_over_subjects():
    d = np.array([[1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]])
    imp = per_gene_importance_from_deltas(d)
    assert imp.shape == (3,)
    np.testing.assert_allclose(imp, [1.0, 2.0, 3.0])


def test_per_gene_importance_requires_2d():
    with pytest.raises(ValueError):
        per_gene_importance_from_deltas(np.zeros(5))


# --------------------------------------------------------------------------- #
# P10 deletion-AUC math + P1 primitive selection
# --------------------------------------------------------------------------- #
def test_deletion_auc_matches_hand_computation_and_removes_top_first():
    """Known importance + a fake forward keyed by the #genes zeroed -> hand-computed AUC.

    importance = [4, 1, 3, 2] -> descending order [0, 2, 3, 1]. With step=0.5 the fractions
    are [0.0, 0.5, 1.0] -> k = [0, 2, 4] genes zeroed. The fake forward returns a known
    prediction per k, giving R2 = [1.0, 0.8, -0.2] and AUC = trapz(R2, fractions) = 0.60.
    """
    true_y = np.array([1.0, 2.0, 3.0, 4.0])
    preds_by_k = {
        0: np.array([1.0, 2.0, 3.0, 4.0]),  # exact -> R2 = 1.0
        2: np.array([1.0, 2.0, 3.0, 5.0]),  # SS_res=1, SS_tot=5 -> R2 = 0.8
        4: np.array([2.0, 2.0, 2.0, 2.0]),  # SS_res=6, SS_tot=5 -> R2 = -0.2
    }
    seen: list[list[int]] = []

    def predict_fn(genes):
        seen.append([int(x) for x in np.asarray(genes)])
        return preds_by_k[len(np.asarray(genes))]

    auc, fractions, r2s = deletion_auc(
        predict_fn, np.array([4.0, 1.0, 3.0, 2.0]), true_y, step=0.5
    )
    np.testing.assert_allclose(fractions, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(r2s, [1.0, 0.8, -0.2])
    assert auc == pytest.approx(0.60)
    # the top-importance genes are removed FIRST (descending order), fraction 0 = baseline.
    assert seen == [[], [0, 2], [0, 2, 3, 1]]


def test_deletion_auc_default_step_has_21_fractions():
    true_y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    _auc, fractions, r2s = deletion_auc(
        lambda g: true_y.copy(), np.arange(10.0), true_y
    )
    assert fractions.shape == (21,)  # 0.0, 0.05, ..., 1.0
    np.testing.assert_allclose(fractions[0], 0.0)
    np.testing.assert_allclose(fractions[-1], 1.0)


def test_select_primitive_tie_rule_prefers_occlusion():
    # exact tie -> occlusion
    assert select_primitive(0.50, 0.50) == ("occlusion", 0.50)
    # permutation better but only by <= 0.02 -> still occlusion (consistency band)
    assert select_primitive(0.50, 0.49) == ("occlusion", 0.50)
    assert select_primitive(0.50, 0.48) == ("occlusion", 0.50)  # exactly 0.02
    # permutation better by MORE than 0.02 -> permutation
    prim, auc = select_primitive(0.50, 0.47)
    assert prim == "permutation"
    assert auc == pytest.approx(0.47)
    # occlusion strictly lower -> occlusion
    assert select_primitive(0.40, 0.55) == ("occlusion", 0.40)


# ─────────────────────────────────────────────────────────────────────────────
# The undiluted per-gene importance (D194). The deployed reduction divides by EVERY
# subject, so a gene reachable in one fold of five is deflated ~5x by the denominator
# alone, and the base ranking becomes partly a ranking of feature-selection stability.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_undiluted_importance_divides_by_the_REACHING_subjects_only():
    """THE DEFECT THIS NAMES: dividing by N when a gene is structurally zero outside its
    own folds. Both genes below move a reaching subject by exactly 1.0, so any correct
    undiluted reduction must score them EQUALLY, while the deployed one must not.

    UNEQUAL fold sizes are essential: with equal ones, ``N / n_folds`` coincides with the
    per-fold subject count and a reduction that divides by the WRONG one of those two is
    invisible. Sizes here are 1, 2 and 5.
    """
    fold = np.array([0, 1, 1, 2, 2, 2, 2, 2])
    deltas = np.zeros((8, 2), dtype=np.float64)
    deltas[0, 0] = 1.0                        # gene 0: reached by fold 0 only (1 subject)
    deltas[:, 1] = 1.0                        # gene 1: reached by all three folds

    diluted = per_gene_importance_from_deltas(deltas)
    undiluted = per_gene_importance_over_reaching_subjects(deltas, fold)

    assert diluted[0] == pytest.approx(1.0 / 8.0)
    assert diluted[1] == pytest.approx(1.0)
    assert undiluted[0] == pytest.approx(1.0)
    assert undiluted[1] == pytest.approx(1.0)
    # N / n_folds = 8/3 = 2.667, against gene 0's true reaching count of 1. A reduction
    # that used the former would score gene 0 at 0.375, not 1.0.
    assert undiluted[0] != pytest.approx(1.0 / (8.0 / 3.0))


def test_a_gene_reached_by_NO_fold_is_zero_not_nan():
    """A never-reached gene must stay elementwise comparable with the diluted vector.
    NaN would silently propagate into any argsort or correlation downstream."""
    deltas = np.zeros((4, 3), dtype=np.float64)
    fold = np.array([0, 0, 1, 1])
    deltas[:, 1] = 2.0
    out = per_gene_importance_over_reaching_subjects(deltas, fold)
    assert out[0] == 0.0 and out[2] == 0.0
    assert np.isfinite(out).all()
    assert out[1] == pytest.approx(2.0)


def test_the_two_reductions_AGREE_when_every_gene_is_reached_everywhere():
    """The undiluted form must not be a different estimator in the unrestricted case,
    or the residual and composite targets would silently change."""
    rng = np.random.default_rng(3)
    deltas = rng.normal(size=(12, 5))
    fold = np.repeat([0, 1, 2], 4)
    np.testing.assert_allclose(
        per_gene_importance_from_deltas(deltas),
        per_gene_importance_over_reaching_subjects(deltas, fold),
    )


def test_a_fold_length_mismatch_is_REFUSED():
    """Silently broadcasting a wrong-length fold vector would mis-assign every subject."""
    with pytest.raises(ValueError, match="fold has"):
        per_gene_importance_over_reaching_subjects(np.zeros((4, 2)), np.array([0, 1]))
