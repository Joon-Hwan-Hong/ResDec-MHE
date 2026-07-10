"""Tests for ``src/analysis/replication/seaad_model_inputs.py`` (Analysis 2, Phase 1).

Unit-level coverage of the SEA-AD efficacy-transport model-input builders: the
thin 4785-panel pseudobulk verifier, the region_pseudobulk / region_mask
assembler, the outcome accessor over the Cohort Protocol, and the exact
gene-order build-gate. Real-data-free (tiny fake ``.pt`` fixtures + a stub
cohort), so the file runs without the SEA-AD workbooks or GPU.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.replication.seaad_model_inputs import (
    build_region_pseudobulk,
    load_seaad_pseudobulk_matrix,
)
from src.data.constants import CELL_TYPE_ORDER

_N_GENES = 4785


def _write_donor(precomputed_dir, donor_id, pb):
    """Write a ``{donor_id}.pt`` holding ``{"pseudobulk": pb}`` (mirrors the
    per-donor schema the pseudobulk builder emits)."""
    torch.save({"pseudobulk": pb}, precomputed_dir / f"{donor_id}.pt")


def _write_gene_names(path, genes):
    np.save(path, np.array(list(genes), dtype=object), allow_pickle=True)


# --- Task 1.1 ---------------------------------------------------------------


def test_load_seaad_pseudobulk_matrix_shapes_and_values(tmp_path):
    pb0 = torch.rand(31, _N_GENES)
    pb1 = torch.rand(31, _N_GENES)
    _write_donor(tmp_path, "D0", pb0)
    _write_donor(tmp_path, "D1", pb1)
    genes = [f"GENE{i}" for i in range(_N_GENES)]
    gene_names_npy = tmp_path / "gene_names.npy"
    _write_gene_names(gene_names_npy, genes)

    array, donor_ids, cell_types, out_genes = load_seaad_pseudobulk_matrix(
        tmp_path, gene_names_npy, ["D0", "D1"]
    )

    assert array.shape == (2, 31, _N_GENES)
    assert donor_ids == ["D0", "D1"]
    assert cell_types == list(CELL_TYPE_ORDER)
    assert list(out_genes) == list(np.load(gene_names_npy, allow_pickle=True))
    assert np.allclose(array[0], pb0.numpy())
    assert np.allclose(array[1], pb1.numpy())


def test_load_seaad_pseudobulk_matrix_wrong_gene_count_raises(tmp_path):
    _write_donor(tmp_path, "D0", torch.rand(31, 4000))
    genes = [f"GENE{i}" for i in range(_N_GENES)]
    gene_names_npy = tmp_path / "gene_names.npy"
    _write_gene_names(gene_names_npy, genes)

    with pytest.raises(ValueError, match="4785"):
        load_seaad_pseudobulk_matrix(tmp_path, gene_names_npy, ["D0"])


# --- Task 1.2 ---------------------------------------------------------------


def test_build_region_pseudobulk_dfc_only_fills_pfc_slot():
    n = 3
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    region_pb, region_mask = build_region_pseudobulk({"DFC": arr_dfc}, primary="DFC")

    assert region_pb.shape == (n, 6, 31, _N_GENES)
    assert region_mask.shape == (n, 6)
    assert region_mask.dtype == np.bool_
    # DFC -> PFC (slot 0, the primary slot).
    assert np.array_equal(region_pb[:, 0], arr_dfc)
    for slot in range(1, 6):
        assert np.all(region_pb[:, slot] == 0.0)
    assert bool(np.all(region_mask[:, 0]))
    assert not bool(np.any(region_mask[:, 1:]))


def test_build_region_pseudobulk_three_regions_slot_placement():
    n = 4
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    arr_mtg = np.random.rand(n, 31, _N_GENES)
    arr_mec = np.random.rand(n, 31, _N_GENES)
    region_pb, region_mask = build_region_pseudobulk(
        {"DFC": arr_dfc, "MTG": arr_mtg, "MEC": arr_mec}
    )

    assert region_pb.shape == (n, 6, 31, _N_GENES)
    # DFC -> PFC (0), MTG -> MTC (2), MEC -> EC (3).
    assert np.array_equal(region_pb[:, 0], arr_dfc)
    assert np.array_equal(region_pb[:, 2], arr_mtg)
    assert np.array_equal(region_pb[:, 3], arr_mec)
    # AG (1), HC (4), TH (5) stay zero.
    for slot in (1, 4, 5):
        assert np.all(region_pb[:, slot] == 0.0)
    filled = {0, 2, 3}
    for slot in range(6):
        assert bool(np.all(region_mask[:, slot])) == (slot in filled)


def test_build_region_pseudobulk_mismatched_n_raises():
    arr_dfc = np.random.rand(3, 31, _N_GENES)
    arr_mtg = np.random.rand(4, 31, _N_GENES)
    with pytest.raises(ValueError, match="same"):
        build_region_pseudobulk({"DFC": arr_dfc, "MTG": arr_mtg})


def test_build_region_pseudobulk_primary_absent_raises():
    arr_mtg = np.random.rand(3, 31, _N_GENES)
    with pytest.raises(ValueError, match="primary"):
        build_region_pseudobulk({"MTG": arr_mtg}, primary="DFC")
