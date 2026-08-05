"""The ROSMAP precomputed loader must refuse a cell-type axis it cannot label.

THE DEFECT THIS FILE NAMES. `PrecomputedDataset` validated that every subject agreed
with the order DETECTED in the first `.pt`, but never compared that detected order to
`CELL_TYPE_ORDER`. Downstream per-cell-type readouts label the axis POSITIONALLY from
`CELL_TYPE_ORDER` (`run_occlusion.py` and `run_loco_zero_out.py` both take
`CELL_TYPE_ORDER[:n_cell_types]`), so a precompute written in a different supercluster
order would load cleanly and be MISLABELLED there, attributing every per-cell-type
result to the wrong cell type.

The SEA-AD path has asserted this since it was written (`batch_provider.py`, "a
mislabeled axis would silently mis-route both pseudobulk and edges"). The REFERENCE
cohort was the unguarded one, which is the wrong way round: SEA-AD is the replication.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from src.data.constants import CELL_TYPE_ORDER
from src.data.datasets import PrecomputedDataset

_N_CT = len(CELL_TYPE_ORDER)
_N_GENE = 4
_SUBJECTS = ["S1", "S2"]


def _write_subject(d: Path, sid: str, order: list[str]) -> None:
    n_cells = 3
    torch.save(
        {
            "pseudobulk": torch.ones((_N_CT, _N_GENE)),
            "cell_type_mask": torch.ones(_N_CT, dtype=torch.bool),
            "cell_counts": torch.ones(_N_CT, dtype=torch.long),
            "region_mask": torch.tensor([True, False, False, False, False, False]),
            "ccc_edge_index": torch.zeros((2, 1), dtype=torch.long),
            "ccc_edge_type": torch.zeros(1, dtype=torch.long),
            "ccc_edge_attr": torch.zeros((1, 1)),
            "cell_data": torch.ones((n_cells, _N_GENE)),
            "cell_offsets": torch.tensor([0] + [n_cells] * _N_CT, dtype=torch.long),
            "cell_type_order": list(order),
            "region_0_pseudobulk": torch.ones((_N_CT, _N_GENE)),
            "available_regions": [0],
        },
        d / f"{sid}.pt",
    )


def _metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ROSMAP_IndividualID": _SUBJECTS,
            "cogn_global": [0.5, -0.5],
            "gpath": [1.0, 2.0],
        }
    )


def _build(feature_dir: Path, **kwargs) -> PrecomputedDataset:
    return PrecomputedDataset(
        feature_dir=feature_dir,
        subject_ids=list(_SUBJECTS),
        metadata=_metadata(),
        pathology_columns=["gpath"],
        **kwargs,
    )


def test_a_PERMUTED_cell_type_order_is_REFUSED(tmp_path):
    """The whole point. A swap of two adjacent superclusters is invisible to every other
    check in the loader (the shapes, the widths and the per-subject agreement all pass)
    and would silently relabel two cell types in every downstream result."""
    permuted = list(CELL_TYPE_ORDER)
    permuted[0], permuted[1] = permuted[1], permuted[0]
    for sid in _SUBJECTS:
        _write_subject(tmp_path, sid, permuted)

    with pytest.raises(RuntimeError, match="does not match CELL_TYPE_ORDER"):
        _build(tmp_path)


def test_the_CANONICAL_order_loads(tmp_path):
    """The guard must not block the deployed data. Every `data/precomputed/*.pt` on disk
    carries CELL_TYPE_ORDER, so this is the case that has to keep working."""
    for sid in _SUBJECTS:
        _write_subject(tmp_path, sid, list(CELL_TYPE_ORDER))
    ds = _build(tmp_path)
    assert list(ds.cell_type_order) == list(CELL_TYPE_ORDER)


def test_an_EXPLICIT_order_is_honoured_and_not_second_guessed(tmp_path):
    """Passing `cell_type_order=` is a deliberate caller choice. The guard fires only
    where the order would otherwise be INFERRED and then mislabelled by a consumer."""
    permuted = list(CELL_TYPE_ORDER)
    permuted[0], permuted[1] = permuted[1], permuted[0]
    for sid in _SUBJECTS:
        _write_subject(tmp_path, sid, permuted)

    ds = _build(tmp_path, cell_type_order=permuted)
    assert list(ds.cell_type_order) == permuted
