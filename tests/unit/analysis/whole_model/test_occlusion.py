"""Unit tests for the prediction-change occlusion layer (whole-model Phase 2, Task 2.1).

Prediction-change occlusion is Delta = pred(CT-c-zeroed) - pred(unoccluded), scored
against the UNOCCLUDED prediction (NOT the label), for three targets:

  * base      -- P4 model-agnostic occlusion: fit the fold TabPFN once on the ROSMAP
                 context, predict the unoccluded query + 31 CT-occluded queries with
                 the ALREADY-FIT regressor (context unchanged). Delta = occ - unocc.
  * residual  -- the deployed encoder forward f_hat_1; clone the batch, zero
                 pseudobulk[:, c, :] AND region_pseudobulk[:, :, c, :], forward.
                 Delta = occ - unocc.
  * composite -- base + residual, aligned by subject id.

Per-CT importance = mean over subjects of |Delta|.

The perturbation is pseudobulk-only (pinned decision D14): "occlude CT c" zeroes ONLY
the pseudobulk row c (and, for the encoder, the region_pseudobulk row c); it must NOT
touch cell_data / cell_offsets / ccc_edge_* / cell_type_mask. These tests are GPU-free
and run NO real model / TabPFN: a synthetic 3-CT fake model + a fake regressor / base
predict are injected so the mechanics are exercised without real data.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.whole_model.occlusion import (
    align_deltas_by_subject,
    base_ct_deltas,
    composite_ct_deltas,
    deployed_residual_forward_chunked,
    ensemble_mean_over_folds,
    occlude_ct_for_one_subject,
    occlude_ct_in_batch,
    occlude_region_in_batch,
    shuffle_region_across_donors,
    per_ct_importance_from_deltas,
    residual_ct_deltas,
    residual_ct_deltas_chunked,
)
from src.data.constants import N_CELL_TYPES
from tests.support.encoder_double import CachedCellEmbDouble


# --------------------------------------------------------------------------- #
# Fakes (no GPU, no real model / TabPFN)
# --------------------------------------------------------------------------- #
class _FakeReg:
    """Stand-in TabPFN regressor: records the fit call, holds no predict state
    (the injected ``base_predict`` computes the prediction from X directly)."""

    def __init__(self):
        self.fit_shapes = None

    def fit(self, X, y):
        self.fit_shapes = (np.asarray(X).shape, np.asarray(y).shape)
        return self


def _fake_factory(**kwargs):
    # Mirrors build_regressor's kwargs so a signature drift trips the test.
    assert kwargs["ignore_pretraining_limits"] is False
    assert kwargs["model_version"] == "V2_6"
    return _FakeReg()


def _sum_selected(reg, X):
    """Fake base prediction = sum of the (already-top-k-selected) columns.

    A prediction that depends ONLY on the selected feature values, so zeroing a
    CT whose gene sits in a selected column changes the prediction, and zeroing a
    CT with no selected column leaves it unchanged.
    """
    return np.asarray(X, dtype=np.float64).sum(axis=1)


class _FakeCellEncoder(CachedCellEmbDouble):
    """Cell-branch stand-in exposing the cached-forward model API (mirrors
    ``per_gene.py``'s test fixture): ``compute_cell_emb_only`` returns a fixed tensor (the
    fake head ignores it), ``forward_with_cached_cell_emb`` records the batch it saw (so
    pass-through assertions on ``cell_data``/``ccc_*`` still work) and returns
    ``{"attended": pseudobulk}`` so a CT occlusion changes ``attended``."""

    def __init__(self, parent):
        self._parent = parent

    def compute_cell_emb_only(self, batch):
        B = int(batch["pseudobulk"].shape[0])
        return torch.zeros(B, 1)

    def _forward_cached(self, batch, cell_emb):
        self._parent.received.append(batch)
        return {"attended": batch["pseudobulk"]}  # [B, C, G]


class _FakeResidualModel(torch.nn.Module):
    """Encoder+head stand-in whose f_hat_1 depends ONLY on ``used_cts`` of the
    pseudobulk (and NOT on the label / cognition). Exposes the cached
    ``.encoder.compute_cell_emb_only`` / ``.encoder.forward_with_cached_cell_emb`` /
    ``._get_metadata`` / ``.head`` API that :func:`occlusion.cache_cell_branch` +
    :func:`occlusion.deployed_residual_forward_cached` call (D20)."""

    def __init__(self, used_cts):
        super().__init__()
        self.used_cts = list(used_cts)
        self.received: list[dict] = []
        self.encoder = _FakeCellEncoder(self)

    @staticmethod
    def _get_metadata(batch, batch_size):
        return batch["cognition"].reshape(batch_size, -1)

    def head(self, attended, metadata):
        pred = attended[:, self.used_cts, :].sum(dim=(1, 2))  # [B]
        # The metadata term is CONSTANT across an occlusion (same batch, same cognition),
        # so it cancels out of Delta = occ - unocc; included (not nulled) so
        # test_residual_delta_ignores_label exercises that cancellation, not its absence.
        return {"prediction": pred + metadata.sum(dim=-1)}


def _residual_batch(n=2, C=3, G=4, R=6, *, cognition=99.0):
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
# BASE occlusion (P4): fit-once, predict-many; Delta = occ - unocc
# --------------------------------------------------------------------------- #
def test_base_delta_zero_for_unused_ct_nonzero_for_used():
    """Zeroing a CT whose gene is NOT in the top-k -> Delta 0; a selected CT -> Delta!=0.

    Uses the REAL (31, 4785) feature-set-A contract (flatten_to_feature_set_A guards
    that shape), with only two selected flat columns carrying signal.
    """
    n, C, G = 2, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    pb[:, 0, 10] = 5.0    # CT 0, gene 10 -> flat column 0*G + 10
    pb[:, 2, 100] = 7.0   # CT 2, gene 100 -> flat column 2*G + 100
    idx = [0 * G + 10, 2 * G + 100]

    X_ctx = np.zeros((3, len(idx)), dtype=np.float32)   # 3 context subjects, top-k selected
    y_ctx = np.array([0.0, 1.0, 2.0], dtype=np.float32)

    d = base_ct_deltas(
        pb, X_ctx, y_ctx, idx,
        regressor_factory=_fake_factory, base_predict=_sum_selected,
    )
    assert d.shape == (n, C)
    # unoccluded prediction = 5 + 7 = 12; zeroing CT0 removes the 5 -> Delta -5.
    np.testing.assert_allclose(d[:, 0], -5.0)
    np.testing.assert_allclose(d[:, 1], 0.0)   # CT1 has no selected column
    np.testing.assert_allclose(d[:, 2], -7.0)
    np.testing.assert_allclose(d[:, 3:], 0.0)  # every other CT is unused


def test_base_delta_is_prediction_change_not_label_comparison():
    """Delta is occ - unocc, INDEPENDENT of the context label (which only fits the
    regressor). Two different y_ctx give identical deltas."""
    n, C, G = 1, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    pb[:, 0, 0] = 3.0
    idx = [0]

    common = dict(regressor_factory=_fake_factory, base_predict=_sum_selected)
    d1 = base_ct_deltas(pb, np.zeros((2, 1), np.float32), np.array([0.0, 0.0]), idx, **common)
    d2 = base_ct_deltas(pb, np.zeros((2, 1), np.float32), np.array([9.0, -9.0]), idx, **common)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_allclose(d1[:, 0], -3.0)


def test_base_ct_deltas_returns_unoccluded_when_requested():
    """return_unoccluded=True yields (deltas, unocc) so a caller can self-check the
    unoccluded base against the deployed OOF cache without a second predict pass."""
    n, C, G = 2, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    pb[:, 0, 5] = 4.0
    idx = [0 * G + 5]

    out = base_ct_deltas(
        pb, np.zeros((2, 1), np.float32), np.array([0.0, 1.0]), idx,
        regressor_factory=_fake_factory, base_predict=_sum_selected,
        return_unoccluded=True,
    )
    assert isinstance(out, tuple) and len(out) == 2
    deltas, unocc = out
    assert deltas.shape == (n, C)
    assert unocc.shape == (n,)
    np.testing.assert_allclose(unocc, 4.0)      # unoccluded = sum of selected column
    np.testing.assert_allclose(deltas[:, 0], -4.0)  # zeroing CT0 removes the 4


def test_base_fits_context_once_and_reuses_it():
    """The fold regressor is fit exactly once (context unchanged across occlusions)."""
    n, C, G = 1, N_CELL_TYPES, 4785
    pb = np.zeros((n, C, G), dtype=np.float32)
    pb[:, 0, 0] = 1.0
    made: list[_FakeReg] = []

    def _counting_factory(**kwargs):
        reg = _fake_factory(**kwargs)
        made.append(reg)
        return reg

    base_ct_deltas(
        pb, np.zeros((2, 1), np.float32), np.array([0.0, 1.0]), [0],
        regressor_factory=_counting_factory, base_predict=_sum_selected,
    )
    assert len(made) == 1              # one regressor built
    assert made[0].fit_shapes is not None  # fit once


# --------------------------------------------------------------------------- #
# RESIDUAL occlusion: deployed encoder forward; Delta = occ - unocc
# --------------------------------------------------------------------------- #
def test_residual_delta_zero_for_unused_ct_nonzero_for_used():
    batch = _residual_batch(n=2, C=3, G=4)
    pb = batch["pseudobulk"]
    model = _FakeResidualModel(used_cts=[0, 2])

    d = residual_ct_deltas(model, batch)
    assert d.shape == (2, 3)
    np.testing.assert_allclose(d[:, 1], 0.0)                       # CT1 unused -> Delta 0
    np.testing.assert_allclose(d[:, 0], -pb[:, 0, :].sum(dim=1).numpy())
    np.testing.assert_allclose(d[:, 2], -pb[:, 2, :].sum(dim=1).numpy())


def test_residual_delta_ignores_label():
    """Delta is scored against the UNOCCLUDED prediction, not cognition: changing the
    label leaves the residual delta unchanged (the fake f_hat_1 ignores it)."""
    d_a = residual_ct_deltas(_FakeResidualModel([0]), _residual_batch(cognition=0.0))
    d_b = residual_ct_deltas(_FakeResidualModel([0]), _residual_batch(cognition=123.0))
    np.testing.assert_array_equal(d_a, d_b)


def test_residual_pipeline_perturbs_only_pseudobulk_paths():
    """Through the full residual pipeline: the model sees 1 unoccluded + C occluded
    batches; every batch keeps the SAME cell_data / ccc / mask objects (never
    perturbed), and each occluded batch zeroes exactly its own CT's pseudobulk row."""
    n, C, G = 2, 3, 4
    batch = _residual_batch(n=n, C=C, G=G)
    model = _FakeResidualModel(used_cts=[0, 1, 2])

    residual_ct_deltas(model, batch)

    assert len(model.received) == 1 + C  # unocc + one per CT
    for b in model.received:
        assert b["cell_data"] is batch["cell_data"]
        assert b["cell_offsets"] is batch["cell_offsets"]
        assert b["ccc_edge_index"] is batch["ccc_edge_index"]
        assert b["ccc_edge_type"] is batch["ccc_edge_type"]
        assert b["ccc_edge_attr"] is batch["ccc_edge_attr"]
        assert b["cell_type_mask"] is batch["cell_type_mask"]
    # received[0] is the unoccluded forward (pseudobulk untouched).
    assert torch.equal(model.received[0]["pseudobulk"], batch["pseudobulk"])
    # received[1+c] zeroes CT c's pseudobulk row and region row, nothing else.
    for c in range(C):
        occ = model.received[1 + c]
        assert torch.all(occ["pseudobulk"][:, c, :] == 0)
        assert torch.all(occ["region_pseudobulk"][:, :, c, :] == 0)
        for other in range(C):
            if other != c:
                assert torch.equal(
                    occ["pseudobulk"][:, other, :], batch["pseudobulk"][:, other, :]
                )


def test_occlude_ct_in_batch_zeros_only_pseudobulk_and_region_no_mutation():
    """occlude_ct_in_batch zeros pseudobulk[:, c, :] + region_pseudobulk[:, :, c, :],
    leaves cell_data / cell_offsets / ccc_* / cell_type_mask as the SAME object, and
    does NOT mutate the input batch."""
    batch = _residual_batch(n=2, C=3, G=4)
    pb_orig = batch["pseudobulk"].clone()
    rpb_orig = batch["region_pseudobulk"].clone()

    occ = occlude_ct_in_batch(batch, 1)

    # perturbed paths
    assert torch.all(occ["pseudobulk"][:, 1, :] == 0)
    assert torch.equal(occ["pseudobulk"][:, 0, :], pb_orig[:, 0, :])
    assert torch.equal(occ["pseudobulk"][:, 2, :], pb_orig[:, 2, :])
    assert torch.all(occ["region_pseudobulk"][:, :, 1, :] == 0)
    assert torch.equal(occ["region_pseudobulk"][:, :, 0, :], rpb_orig[:, :, 0, :])
    # untouched paths keep object identity (D14: CT c's cells + ccc persist)
    assert occ["cell_data"] is batch["cell_data"]
    assert occ["cell_offsets"] is batch["cell_offsets"]
    assert occ["ccc_edge_index"] is batch["ccc_edge_index"]
    assert occ["ccc_edge_type"] is batch["ccc_edge_type"]
    assert occ["ccc_edge_attr"] is batch["ccc_edge_attr"]
    assert occ["cell_type_mask"] is batch["cell_type_mask"]
    # input batch not mutated
    assert torch.equal(batch["pseudobulk"], pb_orig)
    assert torch.equal(batch["region_pseudobulk"], rpb_orig)


# --------------------------------------------------------------------------- #
# REGION occlusion: the region analogue, and its identity control
# --------------------------------------------------------------------------- #
def _region_batch(n=3, C=3, G=4, R=6):
    batch = _residual_batch(n=n, C=C, G=G, R=R)
    mask = torch.zeros(n, R, dtype=torch.bool)
    mask[0, [0, 1, 2]] = True      # three regions
    mask[1, [0, 3]] = True         # two regions
    mask[2, 0] = True              # PFC only
    batch["region_mask"] = mask
    return batch


def test_occlude_region_in_batch_zeros_one_region_and_clears_its_mask_bit():
    batch = _region_batch()
    rpb_orig = batch["region_pseudobulk"].clone()
    mask_orig = batch["region_mask"].clone()

    occ = occlude_region_in_batch(batch, 1, drop_from_mask=True)

    assert torch.all(occ["region_pseudobulk"][:, 1] == 0)
    assert torch.equal(occ["region_pseudobulk"][:, 0], rpb_orig[:, 0])
    assert torch.equal(occ["region_pseudobulk"][:, 2], rpb_orig[:, 2])
    assert not occ["region_mask"][:, 1].any()
    assert torch.equal(occ["region_mask"][:, [0, 2, 3, 4, 5]],
                       mask_orig[:, [0, 2, 3, 4, 5]])
    # the flat pseudobulk and the cell branch are a different axis and stay untouched
    assert occ["pseudobulk"] is batch["pseudobulk"]
    assert occ["cell_data"] is batch["cell_data"]
    assert torch.equal(batch["region_pseudobulk"], rpb_orig)
    assert torch.equal(batch["region_mask"], mask_orig)


def test_occlude_region_zero_only_keeps_the_mask_bit():
    """drop_from_mask=False is the other counterfactual: the region was sampled and
    carries nothing, so RegionHandler averages a zero block in rather than excluding it."""
    batch = _region_batch()
    occ = occlude_region_in_batch(batch, 1, drop_from_mask=False)

    assert torch.all(occ["region_pseudobulk"][:, 1] == 0)
    assert occ["region_mask"] is batch["region_mask"]


def test_occlude_region_rejects_an_out_of_range_slot():
    with pytest.raises(ValueError, match="outside"):
        occlude_region_in_batch(_region_batch(), 6)


def test_shuffle_region_across_donors_swaps_blocks_and_leaves_the_mask():
    """The null holds the region, the input magnitude and the mask fixed, and moves only
    which donor's block each donor receives."""
    batch = _region_batch()
    rpb_orig = batch["region_pseudobulk"].clone()

    occ = shuffle_region_across_donors(batch, 0, rows=[0, 1], perm=[1, 0])

    assert torch.equal(occ["region_pseudobulk"][0, 0], rpb_orig[1, 0])
    assert torch.equal(occ["region_pseudobulk"][1, 0], rpb_orig[0, 0])
    # a row outside `rows` keeps its own block, and no other region moves
    assert torch.equal(occ["region_pseudobulk"][2, 0], rpb_orig[2, 0])
    assert torch.equal(occ["region_pseudobulk"][:, 1:], rpb_orig[:, 1:])
    # the mask is the same object: every participating donor still carries the region
    assert occ["region_mask"] is batch["region_mask"]
    assert torch.equal(batch["region_pseudobulk"], rpb_orig)


def test_shuffle_region_across_donors_preserves_the_multiset_of_blocks():
    """The permuted cohort holds exactly the blocks the real one held, which is what makes
    it a null for donor-specific content rather than for input magnitude."""
    batch = _region_batch(n=3)
    before = batch["region_pseudobulk"][:, 0].sum(dim=(1, 2)).sort().values

    occ = shuffle_region_across_donors(batch, 0, rows=[0, 1, 2], perm=[2, 0, 1])

    after = occ["region_pseudobulk"][:, 0].sum(dim=(1, 2)).sort().values
    assert torch.equal(before, after)


def test_shuffle_region_across_donors_rejects_a_perm_over_a_different_donor_set():
    """The laziest wrong version draws the donor set independently of `rows`, which would
    hand a block to a donor that was never in the scored subset."""
    with pytest.raises(ValueError, match="reordering of rows"):
        shuffle_region_across_donors(_region_batch(), 0, rows=[0, 1], perm=[1, 2])


def test_shuffle_region_across_donors_rejects_an_out_of_range_slot():
    with pytest.raises(ValueError, match="outside"):
        shuffle_region_across_donors(_region_batch(), 6, rows=[0], perm=[0])


# --------------------------------------------------------------------------- #
# RESIDUAL occlusion (chunked): encoder per chunk, NPT head ONCE over the cohort
# --------------------------------------------------------------------------- #
class _FakeChunkedEncoder(CachedCellEmbDouble):
    """Exposes BOTH the uncached callable encoder API (``encoder(**kwargs)``, used by
    :func:`deployed_residual_forward_chunked`, still called for single un-occluded
    forwards elsewhere) and the cached API (``compute_cell_emb_only`` /
    ``forward_with_cached_cell_emb``, used by :func:`residual_ct_deltas_chunked`, D20).
    Both paths derive the SAME per-donor ``attended`` from the chunk's pseudobulk
    (``pb.sum`` over genes, ROW-INDEPENDENT), so a chunk's contribution to the
    concatenated cohort is identical whichever path calls it."""

    def __init__(self, parent):
        self._parent = parent

    def __call__(self, **kw):
        self._parent.encoder_calls += 1
        pb = kw["pseudobulk"]  # [B, C, G]
        return {"attended": pb.sum(dim=2)}  # [B, C] per-donor, row-independent

    def compute_cell_emb_only(self, batch):
        self._parent.cell_emb_calls += 1
        B = int(batch["pseudobulk"].shape[0])
        return torch.zeros(B, 1)  # fixed; the fake head reads ``attended``, not cell_emb

    def _forward_cached(self, batch, cell_emb):
        self._parent.cached_forward_calls += 1
        pb = batch["pseudobulk"]  # [B, C, G]
        return {"attended": pb.sum(dim=2)}  # [B, C] per-donor, row-independent


class _FakeChunkedModel:
    """Stand-in exposing the components the chunked residual forward calls
    (``encoder`` / ``_batch_to_encoder_kwargs`` / ``_get_metadata`` / ``head``), BOTH the
    uncached and D20-cached encoder APIs (see :class:`_FakeChunkedEncoder`). The head is
    an NPT stand-in that runs ONCE over the concatenated cohort embeddings + metadata
    (``z.sum(-1) + meta.sum(-1)``). The call counters expose that the cell branch is
    cached ONCE per chunk (not per forward) while the head runs once per forward.
    """

    def __init__(self):
        self.encoder_calls = 0
        self.cell_emb_calls = 0
        self.cached_forward_calls = 0
        self.head_calls = 0
        self.encoder = _FakeChunkedEncoder(self)

    @staticmethod
    def _batch_to_encoder_kwargs(batch):
        return batch

    @staticmethod
    def _get_metadata(batch, batch_size):
        # per-donor FiLM stand-in (constant across occlusion); cognition is donor-distinct
        # so the head's meta term exercises the metadata concatenation order.
        return batch["cognition"].reshape(batch_size, -1)

    def head(self, z, meta):
        self.head_calls += 1
        return {"prediction": z.sum(dim=-1) + meta.sum(dim=-1)}  # [B]


def _chunk_batch(sids, *, C=3, G=4, R=6, offset=0.0):
    """A collated-style chunk batch with donor-distinct pseudobulk + cognition."""
    n = len(sids)
    pb = torch.arange(n * C * G, dtype=torch.float32).reshape(n, C, G) + 1.0 + offset
    return {
        "subject_ids": list(sids),
        "pseudobulk": pb,
        "region_pseudobulk": torch.zeros(n, R, C, G),
        "cognition": (torch.arange(n, dtype=torch.float32) + offset).reshape(n, 1),
    }


def _concat_chunk_batches(chunks):
    """Single full-roster batch = the chunks concatenated (encoder-independence ref)."""
    return {
        "subject_ids": [s for cb in chunks for s in cb["subject_ids"]],
        "pseudobulk": torch.cat([cb["pseudobulk"] for cb in chunks], dim=0),
        "region_pseudobulk": torch.cat([cb["region_pseudobulk"] for cb in chunks], dim=0),
        "cognition": torch.cat([cb["cognition"] for cb in chunks], dim=0),
    }


def _single_full_forward(model, batch):
    """The full-batch encoder+head path (reference for the chunked forward)."""
    enc = model.encoder(**model._batch_to_encoder_kwargs(batch))
    z = enc["attended"]
    meta = model._get_metadata(batch, z.shape[0])
    return model.head(z, meta)["prediction"].detach().cpu().numpy().reshape(-1)


def test_deployed_residual_forward_chunked_equals_full_batch_forward():
    """(i) The per-chunk encoder + single head equals a single full-batch forward, and the
    head runs ONCE (not per chunk) while the encoder runs once per chunk."""
    c0 = _chunk_batch(["d0", "d1"])
    c1 = _chunk_batch(["d2", "d3", "d4"], offset=100.0)

    model = _FakeChunkedModel()
    got = deployed_residual_forward_chunked(model, [c0, c1])

    ref = _single_full_forward(_FakeChunkedModel(), _concat_chunk_batches([c0, c1]))

    assert got.shape == (5,)
    np.testing.assert_allclose(got, ref)
    # encoder ran once per chunk; the NPT head ran ONCE over the full cohort.
    assert model.encoder_calls == 2
    assert model.head_calls == 1


def test_residual_ct_deltas_chunked_shape_and_subject_order():
    """(ii) [N, C] deltas + subject_ids in chunk-concat order; the delta reflects the
    occluded CT's pseudobulk contribution (the fake f_hat_1 drops that CT's summed row)."""
    c0 = _chunk_batch(["d0", "d1"])
    c1 = _chunk_batch(["d2", "d3", "d4"], offset=100.0)

    deltas, sids = residual_ct_deltas_chunked(_FakeChunkedModel(), [c0, c1])
    assert deltas.shape == (5, 3)
    assert deltas.dtype == np.float64
    assert sids == ["d0", "d1", "d2", "d3", "d4"]  # chunk-concat order

    full_pb = torch.cat([c0["pseudobulk"], c1["pseudobulk"]], dim=0)
    for c in range(3):
        np.testing.assert_allclose(deltas[:, c], -full_pb[:, c, :].sum(dim=1).numpy())


def test_residual_ct_deltas_chunked_runs_head_once_per_forward():
    """(iii) The NPT head runs ONCE per forward (unocc + one per CT = 1 + C), never per
    chunk; the cell branch is cached ONCE per chunk (D20), NOT per forward, while the
    rest-of-encoder (``forward_with_cached_cell_emb``) still runs once per chunk per
    forward."""
    c0 = _chunk_batch(["d0", "d1"], C=3)
    c1 = _chunk_batch(["d2"], C=3, offset=100.0)
    C = 3
    model = _FakeChunkedModel()

    residual_ct_deltas_chunked(model, [c0, c1])

    # 1 unoccluded + C occluded forwards; each forward = 1 head call.
    assert model.head_calls == 1 + C
    # cell branch cached ONCE per chunk (2 chunks), NOT once per forward (D20's point).
    assert model.cell_emb_calls == 2
    # the rest-of-encoder still runs once per chunk per forward.
    assert model.cached_forward_calls == (1 + C) * 2
    # the uncached callable path is never used by the cached driver.
    assert model.encoder_calls == 0


def test_residual_ct_deltas_chunked_requires_consistent_cell_types():
    """A chunk with a different pseudobulk cell-type count is a hard error (mis-concat)."""
    c0 = _chunk_batch(["d0"], C=3)
    c1 = _chunk_batch(["d1"], C=4)
    with pytest.raises(ValueError, match="cell-type"):
        residual_ct_deltas_chunked(_FakeChunkedModel(), [c0, c1])


def test_residual_ct_deltas_chunked_matches_single_batch_residual_ct_deltas():
    """FAITHFULNESS: one chunk through the chunked path equals residual_ct_deltas on that
    same batch (the head-once chunked path reduces to the full-batch path at one chunk).
    Both go through the SAME D20-cached API on ``_FakeChunkedModel``."""
    batch = _chunk_batch(["d0", "d1", "d2"])
    ref = residual_ct_deltas(_FakeChunkedModel(), batch)
    got, sids = residual_ct_deltas_chunked(_FakeChunkedModel(), [batch])
    np.testing.assert_allclose(got, ref)
    assert sids == ["d0", "d1", "d2"]


class _FakeRowMixingModel(_FakeChunkedModel):
    """Head that COUPLES all rows via a ``z.sum()`` term, so a per-chunk head call would
    give a numerically DIFFERENT answer than a single full-cohort head call."""

    def head(self, z, meta):
        self.head_calls += 1
        return {"prediction": z.sum(dim=-1) + z.sum()}  # z.sum() couples every row


def test_residual_ct_deltas_chunked_head_sees_full_cohort_not_per_chunk():
    """A row-COUPLING head (the ``z.sum()`` term mixes all rows) yields the SAME deltas
    whether the roster is one chunk or split, proving the head runs ONCE over the FULL
    cohort. A regression to a per-chunk head call would change the NUMBERS (each chunk's
    z.sum() would cover only its own rows), not merely the head-call count."""
    a = _chunk_batch(["d0", "d1"])
    b = _chunk_batch(["d2", "d3", "d4"], offset=100.0)
    full = _concat_chunk_batches([a, b])

    ref, ref_ids = residual_ct_deltas_chunked(_FakeRowMixingModel(), [full])
    split, split_ids = residual_ct_deltas_chunked(_FakeRowMixingModel(), [a, b])

    assert ref_ids == split_ids == ["d0", "d1", "d2", "d3", "d4"]
    np.testing.assert_allclose(split, ref)


# --------------------------------------------------------------------------- #
# COMPOSITE = base + residual, aligned by subject id
# --------------------------------------------------------------------------- #
def test_composite_is_base_plus_residual():
    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    res = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    np.testing.assert_allclose(composite_ct_deltas(base, res), base + res)


def test_composite_requires_matching_shapes():
    with pytest.raises(ValueError):
        composite_ct_deltas(np.zeros((2, 3)), np.zeros((3, 3)))


def test_align_deltas_by_subject_reorders_residual_to_base_order():
    base = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    base_ids = ["a", "b", "c"]
    res = np.array([[30.0, 40.0], [10.0, 20.0], [50.0, 60.0]])
    res_ids = ["c", "a", "b"]  # shuffled relative to base

    base_al, res_al, common = align_deltas_by_subject(base, base_ids, res, res_ids)
    assert common == ["a", "b", "c"]
    np.testing.assert_allclose(base_al, base)
    # residual rows re-ordered to [a, b, c]
    np.testing.assert_allclose(res_al, np.array([[10.0, 20.0], [50.0, 60.0], [30.0, 40.0]]))
    # composite after alignment sums the SAME subject's base + residual
    np.testing.assert_allclose(
        composite_ct_deltas(base_al, res_al),
        np.array([[11.0, 22.0], [53.0, 64.0], [35.0, 46.0]]),
    )


def test_align_deltas_by_subject_raises_on_mismatched_sets():
    with pytest.raises(ValueError, match="subject"):
        align_deltas_by_subject(
            np.zeros((2, 2)), ["a", "b"], np.zeros((2, 2)), ["a", "x"]
        )


# --------------------------------------------------------------------------- #
# Aggregation + SEA-AD fold ensemble
# --------------------------------------------------------------------------- #
def test_per_ct_importance_is_abs_mean_over_subjects():
    # signed deltas cancel across subjects; the magnitude must still survive.
    d = np.array([[1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]])
    imp = per_ct_importance_from_deltas(d)
    assert imp.shape == (3,)
    np.testing.assert_allclose(imp, [1.0, 2.0, 3.0])


def test_ensemble_mean_over_folds_is_per_donor_mean():
    f0 = np.array([[1.0, 2.0], [3.0, 4.0]])
    f1 = np.array([[3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(
        ensemble_mean_over_folds([f0, f1]), np.array([[2.0, 3.0], [4.0, 5.0]])
    )


def test_ensemble_mean_over_folds_requires_matching_shapes():
    with pytest.raises(ValueError):
        ensemble_mean_over_folds([np.zeros((2, 3)), np.zeros((3, 3))])


# ─────────────────────────────────────────────────────────────────────────────
# Per-subject residual occlusion (EXP-098 / #423). The deployed residual arm zeroes a
# cell type for EVERY row while the base arm zeroes only the QUERY, and the residual
# head attends across the batch axis, so the two arms measure different perturbations.
# ─────────────────────────────────────────────────────────────────────────────

def test_per_subject_occlusion_touches_ONE_row_and_leaves_the_others_REAL():
    """THE DEFECT THIS NAMES: reusing the batch-wide helper here. If every row were
    zeroed, the NPT head's reference population would move with the query and the
    control would measure the same thing the deployed arm already does."""
    n, C, G, R = 4, 3, 5, 2
    pb = torch.arange(n * C * G, dtype=torch.float32).reshape(n, C, G) + 1.0
    rpb = torch.arange(n * R * C * G, dtype=torch.float32).reshape(n, R, C, G) + 1.0
    batch = {"pseudobulk": pb, "region_pseudobulk": rpb, "cell_data": torch.ones(2, G)}

    out = occlude_ct_for_one_subject(batch, ct=1, row=2)

    assert torch.all(out["pseudobulk"][2, 1, :] == 0)
    assert torch.all(out["region_pseudobulk"][2, :, 1, :] == 0)
    for other in (0, 1, 3):
        torch.testing.assert_close(out["pseudobulk"][other], pb[other])
        torch.testing.assert_close(out["region_pseudobulk"][other], rpb[other])
    # the perturbed row keeps its OTHER cell types
    for c in (0, 2):
        torch.testing.assert_close(out["pseudobulk"][2, c, :], pb[2, c, :])
    # D14 scope: everything else passes through by reference, input not mutated
    assert out["cell_data"] is batch["cell_data"]
    torch.testing.assert_close(batch["pseudobulk"], pb)


def test_per_subject_occlusion_REFUSES_an_out_of_range_row():
    """A silent wrap (row -1, or numpy-style negative indexing) would occlude the LAST
    subject while the caller believes it occluded row n, mis-assigning every delta."""
    batch = {"pseudobulk": torch.ones(3, 2, 2)}
    for bad in (3, -1, 99):
        with pytest.raises(IndexError, match="out of range"):
            occlude_ct_for_one_subject(batch, ct=0, row=bad)


def test_per_subject_occlusion_handles_a_batch_with_NO_region_path():
    """SEA-AD region batches and single-region cohorts have no region tensor; the helper
    must not require one."""
    batch = {"pseudobulk": torch.ones(2, 2, 3)}
    out = occlude_ct_for_one_subject(batch, ct=0, row=1)
    assert "region_pseudobulk" not in out
    assert torch.all(out["pseudobulk"][1, 0, :] == 0)
    assert torch.all(out["pseudobulk"][0, 0, :] == 1)
