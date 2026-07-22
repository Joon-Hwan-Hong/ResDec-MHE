"""Unit tests for ``_BatchTilingWrapper._tile_fixed`` (gradient_shap_smoothgrad_attribution.py).

Captum's GradientSHAP / NoiseTunnel internally replicate ``pseudobulk``
along the batch dimension (n_samples copies). The encoder strictly
validates that ``cell_type_mask``, ``cell_offsets``, ``pathology`` etc.
share the same batch size as ``pseudobulk``. ``_BatchTilingWrapper``
detects the size mismatch and tiles the cached fixed inputs along dim 0
to match.

These tests exercise the synthetic-batch tiling-fidelity invariants
called out as a deferred follow-up in the Fix C summary (File 16).

Specifically we verify:
  * tile_factor == 1 returns the original kwargs unchanged.
  * cell_type_mask + pathology + per-sample tensors get
    ``repeat_interleave``-d along dim 0.
  * ccc_* graph edges pass through unchanged (graph-level, not batch-indexed).
  * cell_data / cell_offsets layout matches the per-sample-K-tile spec:
    sample i's K replicas occupy
    ``[K * cum_count[<i], K * cum_count[<i] + K * count_i)`` and
    ``cell_offsets_tiled[i*K + k, t] == sample_starts_tiled[i] + k * count_i + within_sample[i, t]``.
"""
from __future__ import annotations

import torch

from scripts.resdec_mhe.interpretability.gradient_shap_smoothgrad_attribution import (
    _BatchTilingWrapper,
)


class _StubBaseWrapper(torch.nn.Module):
    """Minimal stand-in for ``_ResDecCompositeWrapper`` that exposes
    ``_fixed_kwargs`` / ``_active_slot_per_row`` and a no-op ``set_fixed_inputs``."""

    def __init__(self):
        super().__init__()
        self._fixed_kwargs: dict = {}
        self._active_slot_per_row: torch.Tensor | None = None
        self.forward_calls: list[int] = []  # records len(_active_slot_per_row) seen

    def set_fixed_inputs(self, batch: dict) -> None:
        # Mimic the canonical wrapper: cache the non-pseudobulk inputs.
        self._fixed_kwargs = {
            "ccc_edge_index": batch.get("ccc_edge_index"),
            "ccc_edge_type": batch.get("ccc_edge_type"),
            "ccc_edge_attr": batch.get("ccc_edge_attr"),
            "cell_type_mask": batch.get("cell_type_mask"),
            "pathology": batch.get("pathology"),
            "cell_data": batch.get("cell_data"),
            "cell_offsets": batch.get("cell_offsets"),
        }
        mask = batch.get("region_mask")
        if torch.is_tensor(mask) and bool(torch.all(mask.sum(dim=1) == 1).item()):
            self._active_slot_per_row = mask.long().argmax(dim=1)
        else:
            self._active_slot_per_row = None

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        # Record what _BatchTilingWrapper handed us, so tests can assert the
        # slot vector was tiled to match pseudobulk's batch size (D28 follow-up).
        if self._active_slot_per_row is not None:
            assert len(self._active_slot_per_row) == pseudobulk.shape[0], (
                f"_active_slot_per_row length {len(self._active_slot_per_row)} != "
                f"pseudobulk batch {pseudobulk.shape[0]} (not tiled to match)"
            )
            self.forward_calls.append(self._active_slot_per_row.clone())
        else:
            self.forward_calls.append(None)
        return pseudobulk.sum(dim=(1, 2))


def _make_synthetic_batch(B: int = 2, n_types: int = 3, n_genes: int = 4):
    """Build a synthetic ragged-cells batch.

    Sample 0 has 4 cells (split across 3 types: 2/1/1).
    Sample 1 has 3 cells (split: 1/1/1).
    cell_data is dense [total_cells, n_genes] flat tensor.
    """
    # Per-sample cell counts (sum over types per sample).
    counts_per_sample = [4, 3]
    total = sum(counts_per_sample)
    cell_data = torch.arange(total * n_genes, dtype=torch.float32).reshape(total, n_genes)

    # cell_offsets: [B, n_types+1] with absolute pointers.
    # Sample 0: [0, 2, 3, 4]   (types 0/1/2 own cells [0,2)/[2,3)/[3,4))
    # Sample 1: [4, 5, 6, 7]   (types 0/1/2 own cells [4,5)/[5,6)/[6,7))
    cell_offsets = torch.tensor(
        [
            [0, 2, 3, 4],
            [4, 5, 6, 7],
        ],
        dtype=torch.int64,
    )

    cell_type_mask = torch.ones(B, n_types, dtype=torch.bool)
    pathology = torch.randn(B, 5)
    pseudobulk = torch.randn(B, n_types, n_genes)

    # Graph-level CCC edges (batch-invariant — should pass through unchanged).
    ccc_edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.int64)
    ccc_edge_type = torch.zeros(3, dtype=torch.int64)
    ccc_edge_attr = torch.randn(3, 8)

    return {
        "pseudobulk": pseudobulk,
        "cell_data": cell_data,
        "cell_offsets": cell_offsets,
        "cell_type_mask": cell_type_mask,
        "pathology": pathology,
        "ccc_edge_index": ccc_edge_index,
        "ccc_edge_type": ccc_edge_type,
        "ccc_edge_attr": ccc_edge_attr,
    }


class TestTileFixedFactorOne:
    """tile_factor == 1: identity-like behaviour."""

    def test_returns_copy_of_original_kwargs(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        out = wrapper._tile_fixed(1)
        assert set(out.keys()) == set(wrapper._original_fixed.keys())
        # Each value identical to the original.
        for k, v in out.items():
            orig = wrapper._original_fixed[k]
            if torch.is_tensor(v):
                torch.testing.assert_close(v, orig)
            else:
                assert v is orig


class TestTileFixedSimpleTensors:
    """Per-sample tensors (cell_type_mask, pathology) tile via repeat_interleave."""

    def test_cell_type_mask_repeat_interleaved(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch(B=2, n_types=3)
        wrapper.set_fixed_inputs(batch)
        K = 5
        out = wrapper._tile_fixed(K)
        expected = batch["cell_type_mask"].repeat_interleave(K, dim=0)
        torch.testing.assert_close(out["cell_type_mask"], expected)

    def test_pathology_repeat_interleaved(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch(B=2)
        wrapper.set_fixed_inputs(batch)
        K = 3
        out = wrapper._tile_fixed(K)
        expected = batch["pathology"].repeat_interleave(K, dim=0)
        torch.testing.assert_close(out["pathology"], expected)


class TestTileFixedCccEdges:
    """CCC graph edges (ccc_*) are batch-invariant — should pass through untouched."""

    def test_ccc_edges_pass_through(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        out = wrapper._tile_fixed(4)
        for key in ("ccc_edge_index", "ccc_edge_type", "ccc_edge_attr"):
            torch.testing.assert_close(out[key], batch[key])
            # Identity check — the original tensor object is reused.
            assert out[key] is batch[key]


class TestTileFixedCellDataLayout:
    """cell_data + cell_offsets must satisfy the per-sample-K-tile invariants."""

    def test_cell_data_total_size(self):
        """Tiled cell_data length == K * sum(per_sample_counts)."""
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        K = 3
        out = wrapper._tile_fixed(K)
        # Sample counts: 4, 3 -> total 7. Tiled total = K * 7 = 21.
        assert out["cell_data"].shape[0] == K * 7
        assert out["cell_data"].shape[1] == 4  # n_genes preserved

    def test_cell_data_block_layout(self):
        """Sample i's K replicas of its cell-block lie consecutively in cell_data_tiled."""
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        K = 2
        out = wrapper._tile_fixed(K)
        cell_data = batch["cell_data"]
        cell_offsets = batch["cell_offsets"]
        cd_tiled = out["cell_data"]
        # Sample 0: original [0:4), tiled occupies [0:8) (K=2 copies).
        s0, e0 = int(cell_offsets[0, 0]), int(cell_offsets[0, -1])
        block0 = cell_data[s0:e0]
        torch.testing.assert_close(cd_tiled[0:4], block0)
        torch.testing.assert_close(cd_tiled[4:8], block0)
        # Sample 1: original [4:7), tiled occupies [8:14).
        s1, e1 = int(cell_offsets[1, 0]), int(cell_offsets[1, -1])
        block1 = cell_data[s1:e1]
        torch.testing.assert_close(cd_tiled[8:11], block1)
        torch.testing.assert_close(cd_tiled[11:14], block1)

    def test_cell_offsets_pointer_invariant(self):
        """cell_offsets_tiled[i*K + k, t] - cell_offsets_tiled[i*K + k, 0]
        == within_sample[i, t] (shifts cancel)."""
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        K = 3
        out = wrapper._tile_fixed(K)
        cell_offsets = batch["cell_offsets"]
        co_tiled = out["cell_offsets"]
        B0, n_types_plus_1 = cell_offsets.shape
        # Reconstruct within_sample from original.
        within_sample = cell_offsets - cell_offsets[:, :1]  # [B0, n_types+1]
        for i in range(B0):
            for k in range(K):
                row = co_tiled[i * K + k]
                # Shift cancels: row - row[0] == within_sample[i].
                torch.testing.assert_close(
                    row - row[0],
                    within_sample[i],
                )

    def test_cell_offsets_starts_match_cumsum(self):
        """For each sample i and replica k, the first offset
        ``co_tiled[i*K + k, 0]`` equals
        ``K * sum(counts_<i) + k * count_i``."""
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        K = 2
        out = wrapper._tile_fixed(K)
        cell_offsets = batch["cell_offsets"]
        co_tiled = out["cell_offsets"]
        # counts: sample 0 -> 4, sample 1 -> 3.
        counts = (cell_offsets[:, -1] - cell_offsets[:, 0]).tolist()
        # Cum starts after tiling.
        cum_starts = [0]
        for c in counts[:-1]:
            cum_starts.append(K * c + cum_starts[-1])
        for i in range(len(counts)):
            for k in range(K):
                expected_start = cum_starts[i] + k * counts[i]
                assert int(co_tiled[i * K + k, 0]) == expected_start

    def test_cell_offsets_end_pointer_within_tiled_data(self):
        """The last offset of every tiled row must point inside ``cd_tiled``."""
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        K = 4
        out = wrapper._tile_fixed(K)
        co_tiled = out["cell_offsets"]
        cd_tiled = out["cell_data"]
        assert int(co_tiled[:, -1].max()) <= cd_tiled.shape[0]


class TestForwardTilesActiveSlotPerRow:
    """D28 follow-up: ``_active_slot_per_row`` (region-slot routing) must be tiled
    to match a Captum-replicated ``pseudobulk``, not left at its original B0 length."""

    def test_tile_factor_one_leaves_slots_untiled(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        batch["region_mask"] = torch.zeros(2, 6, dtype=torch.bool)
        batch["region_mask"][:, 3] = True  # both donors share slot 3 (EC)
        wrapper.set_fixed_inputs(batch)
        wrapper(batch["pseudobulk"])
        torch.testing.assert_close(
            base.forward_calls[-1], torch.tensor([3, 3])
        )

    def test_tiled_pseudobulk_tiles_the_slot_vector_to_match(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        batch["region_mask"] = torch.zeros(2, 6, dtype=torch.bool)
        batch["region_mask"][0, 0] = True  # donor 0 -> PFC
        batch["region_mask"][1, 4] = True  # donor 1 -> HC
        wrapper.set_fixed_inputs(batch)
        K = 3
        tiled_pb = batch["pseudobulk"].repeat_interleave(K, dim=0)  # [2*K, ...]
        wrapper(tiled_pb)
        # base.forward saw a length-(2*K) slot vector, per-sample K-tiled:
        # [0,0,0, 4,4,4] -- NOT the untiled [0, 4] (would shape-mismatch pseudobulk)
        # and NOT a naive .repeat(K) ([0,4,0,4,0,4], wrong sample grouping).
        expected = torch.tensor([0, 0, 0, 4, 4, 4])
        torch.testing.assert_close(base.forward_calls[-1], expected)
        # The original (untiled) slots are restored afterward, for the next call.
        assert base._active_slot_per_row.tolist() == [0, 4]

    def test_no_region_mask_stays_none_through_tiling(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        wrapper.set_fixed_inputs(batch)
        tiled_pb = batch["pseudobulk"].repeat_interleave(3, dim=0)
        wrapper(tiled_pb)
        assert base.forward_calls[-1] is None


class TestTileFixedNoneTensors:
    """``None`` entries (missing kwargs) propagate without raising."""

    def test_none_kwarg_passes_through(self):
        base = _StubBaseWrapper()
        wrapper = _BatchTilingWrapper(base)
        batch = _make_synthetic_batch()
        # Drop cell_data + cell_offsets so the special branch sees None.
        batch["cell_data"] = None
        batch["cell_offsets"] = None
        wrapper.set_fixed_inputs(batch)
        out = wrapper._tile_fixed(2)
        # Both keys exist but values are None.
        assert out["cell_data"] is None
        assert out["cell_offsets"] is None
        # Other tensors still tile.
        torch.testing.assert_close(
            out["cell_type_mask"],
            batch["cell_type_mask"].repeat_interleave(2, dim=0),
        )
