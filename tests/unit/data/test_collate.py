"""Tests for src/data/collate.py cross-sample assembly arithmetic.

Directly asserts the load-bearing arithmetic that batches heterogeneous
graph samples into flat concatenated tensors:

- _collate_edges per-sample node-index offset (ei + i * n_nodes_per_graph)
- _collate_cell_data running-cumulative cell_offsets
- empty-batch (all samples without edges) returns empty tensors
- collate_for_hgt_multiregion fast torch.stack (pre_stacked) path and the
  slow _assemble_region_tensors path agree for identical inputs
- region_mask is False for a missing region
"""

import torch

from src.data.collate import (
    _assemble_region_tensors,
    _collate_cell_data,
    _collate_edges,
    collate_for_hgt,
    collate_for_hgt_multiregion,
)
from src.data.constants import N_CELL_TYPES, N_REGIONS


def _make_flat_cell_sample(n_cell_types, n_genes, cells_per_type=20):
    """Build flat cell_data + cell_offsets for one sample.

    cell_offsets[ct + 1] is the cumulative cell count through cell type ct,
    so cell_offsets[-1] equals the total number of cells in the sample.
    """
    total = n_cell_types * cells_per_type
    cell_data = torch.randn(total, n_genes)
    cell_offsets = torch.zeros(n_cell_types + 1, dtype=torch.long)
    for ct in range(n_cell_types):
        cell_offsets[ct + 1] = cell_offsets[ct] + cells_per_type
    return cell_data, cell_offsets


def _make_sample(
    n_cell_types: int = N_CELL_TYPES,
    n_genes: int = 50,
    cells_per_type: int = 20,
    n_edges: int = 10,
    n_regions: int = N_REGIONS,
    subject_id: str = "TEST_SUBJECT",
) -> dict:
    """Build a single-region sample dictionary matching the Dataset output."""
    cell_data, cell_offsets = _make_flat_cell_sample(
        n_cell_types, n_genes, cells_per_type,
    )
    return {
        "subject_id": subject_id,
        "pseudobulk": torch.randn(n_cell_types, n_genes),
        "cell_type_mask": torch.ones(n_cell_types, dtype=torch.bool),
        "cell_counts": torch.randint(0, 100, (n_cell_types,)),
        "cell_data": cell_data,
        "cell_offsets": cell_offsets,
        "ccc_edge_index": torch.randint(0, n_cell_types, (2, n_edges)),
        "ccc_edge_type": torch.randint(0, 5, (n_edges,)),
        "ccc_edge_attr": torch.rand(n_edges, 1),
        "pathology": torch.rand(3),
        "cognition": torch.randn(1),
        "region_mask": torch.ones(n_regions, dtype=torch.bool),
    }


class TestCollateEdgeOffsets:
    """_collate_edges offsets per-sample node indices by i * n_nodes_per_graph."""

    def test_self_loops_offset_by_running_node_count(self):
        """Three samples each with a self-loop 0->0 collate to a diagonal.

        For per-graph node count N, sample i's node 0 maps to global index
        i * N, so the batched ccc_edge_index is [[0, N, 2N], [0, N, 2N]].
        """
        n_nodes = N_CELL_TYPES
        batch = []
        for sid in range(3):
            s = _make_sample(n_edges=1, subject_id=f"subj_{sid}")
            s["ccc_edge_index"] = torch.tensor([[0], [0]], dtype=torch.long)
            s["ccc_edge_type"] = torch.tensor([0], dtype=torch.long)
            s["ccc_edge_attr"] = torch.tensor([[1.0]])
            batch.append(s)

        ccc_edge_index, ccc_edge_type, ccc_edge_attr = _collate_edges(
            batch, n_nodes,
        )

        expected = torch.tensor(
            [[0, n_nodes, 2 * n_nodes], [0, n_nodes, 2 * n_nodes]],
            dtype=torch.long,
        )
        assert torch.equal(ccc_edge_index, expected)
        assert torch.equal(ccc_edge_type, torch.tensor([0, 0, 0]))
        assert ccc_edge_attr.shape == (3, 1)

    def test_offsets_visible_through_collate_for_hgt(self):
        """The same diagonal offset is produced end-to-end by collate_for_hgt."""
        n_nodes = N_CELL_TYPES
        batch = []
        for sid in range(3):
            s = _make_sample(n_edges=1, subject_id=f"subj_{sid}")
            s["ccc_edge_index"] = torch.tensor([[0], [0]], dtype=torch.long)
            s["ccc_edge_type"] = torch.tensor([0], dtype=torch.long)
            s["ccc_edge_attr"] = torch.tensor([[1.0]])
            batch.append(s)

        result = collate_for_hgt(batch)

        expected = torch.tensor(
            [[0, n_nodes, 2 * n_nodes], [0, n_nodes, 2 * n_nodes]],
            dtype=torch.long,
        )
        assert torch.equal(result["ccc_edge_index"], expected)

    def test_empty_batch_returns_empty_tensors(self):
        """All samples without edges yield empty, correctly-typed tensors."""
        n_nodes = N_CELL_TYPES
        batch = []
        for sid in range(3):
            s = _make_sample(n_edges=0, subject_id=f"subj_{sid}")
            s["ccc_edge_index"] = torch.zeros((2, 0), dtype=torch.long)
            s["ccc_edge_type"] = torch.zeros((0,), dtype=torch.long)
            s["ccc_edge_attr"] = torch.zeros((0, 1))
            batch.append(s)

        ccc_edge_index, ccc_edge_type, ccc_edge_attr = _collate_edges(
            batch, n_nodes,
        )

        assert ccc_edge_index.shape == (2, 0)
        assert ccc_edge_index.dtype == torch.long
        assert ccc_edge_type.shape == (0,)
        assert ccc_edge_type.dtype == torch.long
        assert ccc_edge_attr.shape == (0, 1)


class TestCollateCellOffsets:
    """_collate_cell_data accumulates per-sample offsets at the running total."""

    def test_offsets_start_at_running_cumulative_total(self):
        """Each sample's offset block starts at the prior samples' cell total.

        With known per-type counts, sample i's cell_offsets[0] equals the
        cumulative number of cells contributed by samples 0..i-1, and the
        within-sample increments are preserved.
        """
        n_genes = 8
        n_cell_types = 4
        counts = [3, 5, 2]  # cells_per_type for samples 0, 1, 2
        batch = [
            _make_sample(
                n_cell_types=n_cell_types,
                n_genes=n_genes,
                cells_per_type=c,
                subject_id=f"subj_{i}",
            )
            for i, c in enumerate(counts)
        ]

        cell_data, cell_offsets = _collate_cell_data(batch, n_genes)

        # Per-sample totals: cells_per_type * n_cell_types.
        per_sample_totals = [c * n_cell_types for c in counts]
        running = 0
        for i, total in enumerate(per_sample_totals):
            assert cell_offsets[i, 0].item() == running
            assert cell_offsets[i, -1].item() == running + total
            # Within-sample increments stay equal to cells_per_type.
            diffs = cell_offsets[i, 1:] - cell_offsets[i, :-1]
            assert torch.all(diffs == counts[i])
            running += total

        # Concatenated cell_data row count equals the grand total.
        assert cell_data.shape == (running, n_genes)

    def test_offsets_visible_through_collate_for_hgt(self):
        """collate_for_hgt exposes the same batch-adjusted cell_offsets."""
        n_genes = 8
        n_cell_types = 4
        counts = [3, 5, 2]
        batch = [
            _make_sample(
                n_cell_types=n_cell_types,
                n_genes=n_genes,
                cells_per_type=c,
                subject_id=f"subj_{i}",
            )
            for i, c in enumerate(counts)
        ]

        result = collate_for_hgt(batch)
        cell_offsets = result["cell_offsets"]

        assert cell_offsets.shape == (len(counts), n_cell_types + 1)
        running = 0
        for i, c in enumerate(counts):
            assert cell_offsets[i, 0].item() == running
            running += c * n_cell_types
        assert result["cell_data"].shape[0] == running


class TestAssembleRegionTensors:
    """_assemble_region_tensors places per-region data and sets the mask."""

    def test_region_mask_false_for_missing_region(self):
        """Regions without per-region keys stay zero-filled with mask False."""
        n_genes = 12
        present = [0, 2]
        sample = {
            "pseudobulk": torch.randn(N_CELL_TYPES, n_genes),
            "available_regions": present,
        }
        for idx in present:
            sample[f"region_{idx}_pseudobulk"] = torch.randn(N_CELL_TYPES, n_genes)

        region_pb, region_mask = _assemble_region_tensors(
            [sample],
            batch_size=1,
            n_cell_types=N_CELL_TYPES,
            n_genes=n_genes,
        )

        assert region_pb.shape == (1, N_REGIONS, N_CELL_TYPES, n_genes)
        assert region_mask.shape == (1, N_REGIONS)
        for r in range(N_REGIONS):
            expected = r in present
            assert bool(region_mask[0, r].item()) is expected
            if not expected:
                assert torch.all(region_pb[0, r] == 0)


class TestCollateForHgtMultiregionPathEquivalence:
    """Fast torch.stack path and slow assembly path produce identical output."""

    def test_pre_stacked_and_assembled_paths_match(self):
        """Identical region content yields identical region tensors on both paths.

        The fast path triggers when each sample carries a pre-stacked
        region_pseudobulk [n_regions, C, G] plus its own region_mask. The slow
        path triggers from per-region region_{idx}_pseudobulk keys routed
        through _assemble_region_tensors. Feeding both the same per-region data
        must yield identical region_pseudobulk and region_mask.
        """
        n_genes = 10
        present = [0, 2]

        # Shared per-region payloads (one tensor per present region).
        region_payloads = {
            idx: torch.randn(N_CELL_TYPES, n_genes) for idx in present
        }

        # Slow path: per-region keys + available_regions, no pre-stack.
        slow_sample = _make_sample(n_genes=n_genes, subject_id="slow")
        slow_sample["available_regions"] = present
        for idx in present:
            slow_sample[f"region_{idx}_pseudobulk"] = region_payloads[idx].clone()
        slow_result = collate_for_hgt_multiregion([slow_sample])

        # Fast path: pre-stacked region_pseudobulk [n_regions, C, G] + mask.
        stacked = torch.zeros(N_REGIONS, N_CELL_TYPES, n_genes)
        mask = torch.zeros(N_REGIONS, dtype=torch.bool)
        for idx in present:
            stacked[idx] = region_payloads[idx].clone()
            mask[idx] = True
        fast_sample = _make_sample(n_genes=n_genes, subject_id="fast")
        fast_sample["region_pseudobulk"] = stacked
        fast_sample["region_mask"] = mask
        fast_result = collate_for_hgt_multiregion([fast_sample])

        assert torch.equal(
            fast_result["region_mask"], slow_result["region_mask"],
        )
        assert torch.allclose(
            fast_result["region_pseudobulk"], slow_result["region_pseudobulk"],
        )
        # Sanity: the missing region (1) is False on both.
        assert fast_result["region_mask"][0, 1].item() is False
        assert slow_result["region_mask"][0, 1].item() is False
