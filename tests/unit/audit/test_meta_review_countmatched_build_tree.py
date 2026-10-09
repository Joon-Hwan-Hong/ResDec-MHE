"""The count-matched tree builder's per-donor rewrite.

Each test names a wrong implementation it fails on.

1. A draw that ignores the matched count, or samples with replacement, or depends on donor order.
2. A thinned population left PRESENT at zero drawn nuclei (mask still True), which would give
   the encoder a "present with zero expression" population the loader never produces.
3. Nucleus rows kept below the 50-nucleus threshold, or dropped at or above it.
4. A pooled row that is not the mean of the drawn nuclei, or region rows left at the old value.
5. Collateral damage: any other population's rows, counts, mask or nuclei changing.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
BUILDER = ROOT / "scripts/audit/meta_review_countmatched_build_tree.py"


@pytest.fixture(scope="module")
def b():
    spec = importlib.util.spec_from_file_location("meta_review_countmatched_build_tree", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N_CT, G = 4, 6


def payload(counts=(120, 60, 3, 0), seed=0):
    """A donor with stored nuclei for populations at >= 50, as the producer writes."""
    rng = np.random.default_rng(seed)
    blocks = [rng.random((n, G)).astype(np.float32) if n >= 50 else np.zeros((0, G), np.float32)
              for n in counts]
    pb = np.stack([blk.mean(0) if blk.shape[0] else (rng.random(G) if n else np.zeros(G))
                   for blk, n in zip(blocks, counts)]).astype(np.float32)
    off = np.concatenate([[0], np.cumsum([blk.shape[0] for blk in blocks])])
    return {
        "pseudobulk": torch.from_numpy(pb),
        "cell_counts": torch.tensor(counts, dtype=torch.int64),
        "cell_type_mask": torch.tensor([n > 0 for n in counts]),
        "cell_data": torch.from_numpy(np.concatenate(blocks)),
        "cell_offsets": torch.from_numpy(off.astype(np.int64)),
        "region_0_pseudobulk": torch.from_numpy(pb.copy()),
        "region_3_pseudobulk": torch.from_numpy((pb * 0.5).astype(np.float32)),
        "available_regions": [0, 3],
        "ccc_edge_index": torch.tensor([[0, 1], [1, 0]]),
        "ccc_edge_type": torch.tensor([0, 1]),
        "ccc_edge_attr": torch.tensor([[0.5], [0.7]]),
    }


def block(d, c):
    off = d["cell_offsets"]
    return d["cell_data"][int(off[c]): int(off[c + 1])]


def unchanged_elsewhere(d, new, c):
    for j in range(N_CT):
        if j == c:
            continue
        assert torch.equal(new["pseudobulk"][j], d["pseudobulk"][j])
        assert int(new["cell_counts"][j]) == int(d["cell_counts"][j])
        assert bool(new["cell_type_mask"][j]) == bool(d["cell_type_mask"][j])
        assert torch.equal(block(new, j), block(d, j))
        for key in ("region_0_pseudobulk", "region_3_pseudobulk"):
            assert torch.equal(new[key][j], d[key][j])


def test_draw_matches_count_without_replacement_and_order_free(b):
    pos = np.arange(1000, 1300)
    ch = b.draw(pos, 7, b.donor_rng(1, "R1", 0))
    assert len(ch) == 7 and len(set(ch.tolist())) == 7 and set(ch) <= set(pos)
    assert np.all(np.diff(ch) > 0)
    again = b.draw(pos, 7, b.donor_rng(1, "R1", 0))
    assert np.array_equal(ch, again)                     # same donor, same draw, any order
    assert not np.array_equal(ch, b.draw(pos, 7, b.donor_rng(1, "R2", 0)))
    assert np.array_equal(b.draw(pos[:4], 7, b.donor_rng(1, "R1", 0)), pos[:4])  # min(k, avail)
    assert len(b.draw(pos, 0, b.donor_rng(1, "R1", 0))) == 0


def test_sparse_draw_count_mask_pooled_row_and_no_nucleus_rows(b):
    d = payload()
    rows = np.random.default_rng(5).random((2, G)).astype(np.float32)
    new = b.thin_payload(d, 0, rows)
    assert int(new["cell_counts"][0]) == 2 and bool(new["cell_type_mask"][0])
    assert np.allclose(new["pseudobulk"][0].numpy(), rows.mean(0), atol=1e-7)
    assert block(new, 0).shape[0] == 0                   # below 50: no individual nuclei
    assert int(new["cell_offsets"][-1]) == new["cell_data"].shape[0]
    for key in ("region_0_pseudobulk", "region_3_pseudobulk"):
        assert torch.equal(new[key][0], new["pseudobulk"][0])   # regional copy
    unchanged_elsewhere(d, new, 0)


def test_pooled_override_is_written_as_given(b):
    d = payload()
    rows = np.random.default_rng(3).random((5, G)).astype(np.float32)
    pooled = rows.mean(0).astype(np.float32) + np.float32(1e-3)
    new = b.thin_payload(d, 0, rows, pooled=pooled)
    assert np.array_equal(new["pseudobulk"][0].numpy(), pooled)
    assert torch.equal(new["region_3_pseudobulk"][0], new["pseudobulk"][0])


def test_zero_draw_marks_absent(b):
    d = payload()
    new = b.thin_payload(d, 1, np.zeros((0, G), np.float32))
    assert int(new["cell_counts"][1]) == 0
    assert not bool(new["cell_type_mask"][1])
    assert torch.count_nonzero(new["pseudobulk"][1]) == 0
    assert torch.count_nonzero(new["region_3_pseudobulk"][1]) == 0
    assert block(new, 1).shape[0] == 0
    unchanged_elsewhere(d, new, 1)


def test_threshold_boundary_keeps_rows_at_50_not_49(b):
    d = payload()
    r49 = np.random.default_rng(1).random((49, G)).astype(np.float32)
    r50 = np.random.default_rng(2).random((50, G)).astype(np.float32)
    assert block(b.thin_payload(d, 0, r49), 0).shape[0] == 0
    kept = block(b.thin_payload(d, 0, r50), 0).numpy()
    assert np.array_equal(kept, r50)
    with pytest.raises(ValueError):
        b.thin_payload(d, 0, np.zeros((1001, G), np.float32))


def test_edges_replaced_only_when_given(b):
    d = payload()
    rows = np.ones((3, G), np.float32)
    kept = b.thin_payload(d, 0, rows)
    assert torch.equal(kept["ccc_edge_index"], d["ccc_edge_index"])
    e = {"edge_index": np.zeros((2, 0), np.int64), "edge_type": np.zeros(0, np.int64),
         "edge_attr": np.zeros((0, 1), np.float32)}
    new = b.thin_payload(d, 0, rows, e)
    assert new["ccc_edge_index"].shape == (2, 0) and new["ccc_edge_attr"].shape == (0, 1)


def test_payload_fixture_matches_the_loader_rule():
    """Guard the fixture itself: stored nuclei exist exactly for populations at >= 50."""
    d = payload()
    sizes = (d["cell_offsets"][1:] - d["cell_offsets"][:-1]).tolist()
    assert sizes == [120, 60, 0, 0]
