"""Unit tests for ``seaad_batch`` (Analysis 2, Phase 4.2).

Synthetic + real-data-free: no SEA-AD h5ad, no checkpoint, no GPU. These exercise
the pure batch assembler + the FiLM-metadata / pathology input helpers against the
deployed model-forward contract (``src/models/full_model.py``) and the canonical
collate output (``src/data/collate.py``). The round-trip check imports the real
``move_batch_to_device`` from ``src.utils.device``, exactly as the Phase-4.3 driver
does.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.replication.seaad_batch import (
    build_seaad_batch,
    build_seaad_metadata_vector,
    build_seaad_pathology_vector,
)
from src.analysis.replication.seaad_cell_tensors import build_cell_data
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, N_REGIONS
from src.data.enriched_features import PATHOLOGY_COLUMNS
from src.data.tabpfn_input import METADATA_FIELDS

# Import the exact device-move helper the Phase-4.3 driver reuses.
from src.utils.device import move_batch_to_device

_N_GENES = 4785
_EXPECTED_KEYS = {
    "region_pseudobulk",
    "region_mask",
    "cell_data",
    "cell_offsets",
    "pathology",
    "cell_type_mask",
    "metadata",
}


# ── helpers ───────────────────────────────────────────────────────────────────


def _collate_cells(per_donor):
    """Mirror ``src/data/collate.py::_collate_cell_data`` (lines 156-172) EXACTLY.

    ``per_donor`` is a list of ``(cell_data [n_i, G], cell_offsets [32])`` pairs
    (each the output of ``build_cell_data`` for one donor). Returns the batched
    ``(cell_data [total, G], cell_offsets [B, 32])`` with the running-offset shift.
    """
    all_data = []
    batch_offsets = []
    cumulative = 0
    for cd, off in per_donor:
        batch_offsets.append(off + cumulative)
        cumulative += int(off[-1])
        if cd.shape[0] > 0:
            all_data.append(cd)
    cell_data = (
        np.concatenate(all_data, axis=0)
        if all_data
        else np.empty((0, _N_GENES), dtype=np.float32)
    )
    cell_offsets = np.stack(batch_offsets)
    return cell_data, cell_offsets


def _synthetic_batch_inputs(seed=0):
    """Two-donor synthetic model-input set (region_pb, mask, cells, path, ctm, meta)."""
    rng = np.random.default_rng(seed)
    B = 2

    # region_pseudobulk: DFC in the PFC slot only (multi-region path, DFC-only).
    region_pb = np.zeros((B, N_REGIONS, N_CELL_TYPES, _N_GENES), dtype=np.float32)
    region_pb[:, 0] = rng.random((B, N_CELL_TYPES, _N_GENES)).astype(np.float32)
    region_mask = np.zeros((B, N_REGIONS), dtype=bool)
    region_mask[:, 0] = True

    # cell tensors: donor 0 has 60 cells in CT0, donor 1 has 55 cells in CT1.
    cd0, off0 = build_cell_data(
        {CELL_TYPE_ORDER[0]: rng.random((60, _N_GENES)).astype(np.float32)}
    )
    cd1, off1 = build_cell_data(
        {CELL_TYPE_ORDER[1]: rng.random((55, _N_GENES)).astype(np.float32)}
    )
    cell_data, cell_offsets = _collate_cells([(cd0, off0), (cd1, off1)])

    # per-donor cell_type_mask (which superclusters are present).
    cell_type_mask = np.zeros((B, N_CELL_TYPES), dtype=bool)
    cell_type_mask[0, 0] = True
    cell_type_mask[1, 1] = True

    pathology = build_seaad_pathology_vector(np.array([0.4, 1.1]), mode="composite")
    metadata = build_seaad_metadata_vector(
        sex=np.array([1.0, 0.0]),
        age=np.array([90.0, 82.0]),
        age_mean=86.0,
        age_std=6.5,
        mode="faithful",
    )
    return dict(
        region_pb=region_pb,
        region_mask=region_mask,
        cell_data=cell_data,
        cell_offsets=cell_offsets,
        pathology=pathology,
        cell_type_mask=cell_type_mask,
        metadata=metadata,
    )


# ── build_seaad_batch: keys, shapes, dtypes ──────────────────────────────────


def test_batch_has_exactly_the_forward_keys_no_ccc():
    ins = _synthetic_batch_inputs()
    batch = build_seaad_batch(**ins)
    assert set(batch.keys()) == _EXPECTED_KEYS
    # ccc edges are OMITTED (the model synthesizes empty edges, full_model.py:647-650).
    for k in ("ccc_edge_index", "ccc_edge_type", "ccc_edge_attr"):
        assert k not in batch
    # single-region fallback + training-only target are NOT in the batch.
    assert "pseudobulk" not in batch
    assert "cognition" not in batch


def test_batch_dtypes_and_shapes():
    ins = _synthetic_batch_inputs()
    B = ins["region_pb"].shape[0]
    total_cells = ins["cell_data"].shape[0]
    batch = build_seaad_batch(**ins)

    assert batch["region_pseudobulk"].dtype == torch.float32
    assert batch["region_pseudobulk"].shape == (B, N_REGIONS, N_CELL_TYPES, _N_GENES)
    assert batch["region_mask"].dtype == torch.bool
    assert batch["region_mask"].shape == (B, N_REGIONS)
    assert batch["cell_data"].dtype == torch.float32
    assert batch["cell_data"].shape == (total_cells, _N_GENES)
    assert batch["cell_offsets"].dtype == torch.int64
    assert batch["cell_offsets"].shape == (B, N_CELL_TYPES + 1)
    assert batch["pathology"].dtype == torch.float32
    assert batch["pathology"].shape == (B, 3)
    assert batch["cell_type_mask"].dtype == torch.bool
    assert batch["cell_type_mask"].shape == (B, N_CELL_TYPES)
    assert batch["metadata"].dtype == torch.float32
    assert batch["metadata"].shape == (B, len(METADATA_FIELDS))


def test_batch_offsets_are_the_collate_running_offset():
    # Donor 0 = 60 cells (rows 0..60), donor 1 = 55 cells (rows 60..115).
    ins = _synthetic_batch_inputs()
    off = ins["cell_offsets"]
    assert off[0, 0] == 0
    assert off[0, 1] == 60  # donor-0 CT0 block
    assert off[1, 1] == 60  # donor-1 running offset starts at 60
    assert off[1, 2] == 115  # donor-1 CT1 block ends at total
    assert off[-1, -1] == ins["cell_data"].shape[0] == 115


def test_batch_single_donor_offsets_are_1x32():
    rng = np.random.default_rng(3)
    cd0, off0 = build_cell_data(
        {CELL_TYPE_ORDER[0]: rng.random((70, _N_GENES)).astype(np.float32)}
    )
    cell_data, cell_offsets = _collate_cells([(cd0, off0)])
    assert cell_offsets.shape == (1, N_CELL_TYPES + 1)

    region_pb = np.zeros((1, N_REGIONS, N_CELL_TYPES, _N_GENES), dtype=np.float32)
    region_mask = np.zeros((1, N_REGIONS), dtype=bool)
    region_mask[:, 0] = True
    ctm = np.zeros((1, N_CELL_TYPES), dtype=bool)
    ctm[0, 0] = True
    batch = build_seaad_batch(
        region_pb=region_pb,
        region_mask=region_mask,
        cell_data=cell_data,
        cell_offsets=cell_offsets,
        pathology=build_seaad_pathology_vector(np.array([0.2]), mode="zeros"),
        cell_type_mask=ctm,
        metadata=build_seaad_metadata_vector(
            np.array([1.0]), np.array([88.0]), 86.0, 6.5, mode="faithful"
        ),
    )
    assert batch["cell_offsets"].shape == (1, N_CELL_TYPES + 1)
    assert batch["cell_data"].shape == (70, _N_GENES)


def test_batch_accepts_torch_inputs_too():
    ins = _synthetic_batch_inputs()
    ins_t = {k: torch.as_tensor(v) for k, v in ins.items()}
    batch = build_seaad_batch(**ins_t)
    assert batch["region_pseudobulk"].dtype == torch.float32
    assert batch["region_mask"].dtype == torch.bool


# ── build_seaad_batch: move_batch_to_device round-trip ───────────────────────


def test_batch_roundtrips_through_move_batch_to_device():
    batch = build_seaad_batch(**_synthetic_batch_inputs())
    moved = move_batch_to_device(batch, torch.device("cpu"))
    assert set(moved.keys()) == set(batch.keys())
    for k, v in moved.items():
        assert torch.is_tensor(v)
        assert v.device.type == "cpu"
        assert v.dtype == batch[k].dtype
        assert v.shape == batch[k].shape


# ── build_seaad_batch: negative (shape-mismatch) tests ───────────────────────


def test_batch_wrong_pathology_width_raises():
    ins = _synthetic_batch_inputs()
    ins["pathology"] = np.zeros((2, 2), dtype=np.float32)  # 2 != 3
    with pytest.raises(ValueError):
        build_seaad_batch(**ins)


def test_batch_inconsistent_batch_size_raises():
    ins = _synthetic_batch_inputs()
    ins["metadata"] = np.zeros((3, len(METADATA_FIELDS)), dtype=np.float32)  # B=3 != 2
    with pytest.raises(ValueError):
        build_seaad_batch(**ins)


def test_batch_wrong_gene_width_raises():
    ins = _synthetic_batch_inputs()
    ins["region_pb"] = np.zeros((2, N_REGIONS, N_CELL_TYPES, 4000), dtype=np.float32)
    with pytest.raises(ValueError):
        build_seaad_batch(**ins)


def test_batch_offsets_inconsistent_with_cell_data_raises():
    ins = _synthetic_batch_inputs()
    # Corrupt the final offset so it no longer equals cell_data row count.
    bad = ins["cell_offsets"].copy()
    bad[-1, -1] = bad[-1, -1] + 7
    ins["cell_offsets"] = bad
    with pytest.raises(ValueError):
        build_seaad_batch(**ins)


# ── build_seaad_metadata_vector ──────────────────────────────────────────────


def test_metadata_faithful_layout_matches_load_metadata_vector_fields():
    sex = np.array([1.0, 0.0])
    age = np.array([90.0, 82.0])
    vec = build_seaad_metadata_vector(sex, age, age_mean=86.0, age_std=6.5, mode="faithful")
    assert vec.shape == (2, len(METADATA_FIELDS))
    assert vec.dtype == np.float32

    idx = {name: i for i, name in enumerate(METADATA_FIELDS)}
    # APOE always missing for SEA-AD: one-hot all zero, missing flag 1.
    assert np.all(vec[:, idx["apoe_e2"]] == 0)
    assert np.all(vec[:, idx["apoe_e3"]] == 0)
    assert np.all(vec[:, idx["apoe_e4"]] == 0)
    assert np.all(vec[:, idx["apoe_missing"]] == 1)
    # SEX real (M=1/F=0), not missing.
    assert np.allclose(vec[:, idx["sex"]], [1.0, 0.0])
    assert np.all(vec[:, idx["sex_missing"]] == 0)
    # AGE z-scored on the passed ROSMAP fold-train stats, not missing.
    assert np.allclose(vec[:, idx["age"]], (age - 86.0) / 6.5)
    assert np.all(vec[:, idx["age_missing"]] == 0)


def test_metadata_zeros_mode_is_all_zero():
    vec = build_seaad_metadata_vector(
        np.array([1.0, 0.0]), np.array([90.0, 82.0]), 86.0, 6.5, mode="zeros"
    )
    assert vec.shape == (2, len(METADATA_FIELDS))
    assert np.all(vec == 0.0)


def test_metadata_nan_sets_missing_flags():
    idx = {name: i for i, name in enumerate(METADATA_FIELDS)}
    vec = build_seaad_metadata_vector(
        np.array([np.nan]), np.array([np.nan]), 86.0, 6.5, mode="faithful"
    )
    assert vec[0, idx["sex"]] == 0
    assert vec[0, idx["sex_missing"]] == 1
    assert vec[0, idx["age"]] == 0
    assert vec[0, idx["age_missing"]] == 1
    assert vec[0, idx["apoe_missing"]] == 1


def test_metadata_faithful_requires_age_stats():
    with pytest.raises(ValueError):
        build_seaad_metadata_vector(np.array([1.0]), np.array([88.0]), None, None, mode="faithful")


def test_metadata_unknown_mode_raises():
    with pytest.raises(ValueError):
        build_seaad_metadata_vector(np.array([1.0]), np.array([88.0]), 86.0, 6.5, mode="nope")


def test_metadata_sex_age_length_mismatch_raises():
    with pytest.raises(ValueError):
        build_seaad_metadata_vector(np.array([1.0, 0.0]), np.array([88.0]), 86.0, 6.5)


# ── build_seaad_pathology_vector ─────────────────────────────────────────────


def test_pathology_composite_puts_gpath_in_slot0_rest_zero():
    g = np.array([0.4, 1.1, 0.0])
    vec = build_seaad_pathology_vector(g, mode="composite")
    assert vec.shape == (3, 3)
    assert vec.dtype == np.float32
    gslot = PATHOLOGY_COLUMNS.index("gpath")
    assert gslot == 0
    assert np.allclose(vec[:, gslot], g)
    # amylsqrt + tangsqrt have no scale-faithful SEA-AD analog -> 0.
    assert np.all(vec[:, PATHOLOGY_COLUMNS.index("amylsqrt")] == 0)
    assert np.all(vec[:, PATHOLOGY_COLUMNS.index("tangsqrt")] == 0)


def test_pathology_zeros_mode_is_all_zero():
    vec = build_seaad_pathology_vector(np.array([0.4, 1.1]), mode="zeros")
    assert vec.shape == (2, 3)
    assert np.all(vec == 0.0)


def test_pathology_unknown_mode_raises():
    with pytest.raises(ValueError):
        build_seaad_pathology_vector(np.array([0.4]), mode="nope")
