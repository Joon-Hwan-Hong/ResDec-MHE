"""Tests for ``src/analysis/replication/seaad_model_inputs.py`` (Analysis 2, Phase 1).

Unit-level coverage of the SEA-AD efficacy-transport model-input builders: the
thin 4785-panel pseudobulk verifier, the region_pseudobulk / region_mask
assembler, the outcome accessor over the Cohort Protocol, and the exact
gene-order build-gate. Real-data-free (tiny fake ``.pt`` fixtures + a stub
cohort), so the file runs without the SEA-AD workbooks or GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.replication.seaad_model_inputs import (
    _CHECKPOINT_PANEL_NPY,
    align_outcome,
    assert_checkpoint_panel,
    build_multiregion_pseudobulk,
    build_region_pseudobulk,
    load_seaad_pseudobulk_matrix,
)
from src.data.constants import CELL_TYPE_ORDER

_N_GENES = 4785


def _real_panel():
    return list(np.load(_CHECKPOINT_PANEL_NPY, allow_pickle=True))


def _write_donor(precomputed_dir, donor_id, pb, cell_type_order=None):
    """Write a ``{donor_id}.pt`` holding ``{"pseudobulk", "cell_type_order"}``
    (mirrors the per-donor schema the pseudobulk builder emits, which carries the
    cell-type axis order used by the load-time build-gate)."""
    if cell_type_order is None:
        cell_type_order = list(CELL_TYPE_ORDER)
    torch.save(
        {"pseudobulk": pb, "cell_type_order": list(cell_type_order)},
        precomputed_dir / f"{donor_id}.pt",
    )


def _write_gene_names(path, genes):
    np.save(path, np.array(list(genes), dtype=object), allow_pickle=True)


# --- Task 1.1 ---------------------------------------------------------------


def test_load_seaad_pseudobulk_matrix_shapes_and_values(tmp_path, monkeypatch):
    pb0 = torch.rand(31, _N_GENES)
    pb1 = torch.rand(31, _N_GENES)
    _write_donor(tmp_path, "D0", pb0)
    _write_donor(tmp_path, "D1", pb1)
    genes = [f"GENE{i}" for i in range(_N_GENES)]
    gene_names_npy = tmp_path / "gene_names.npy"
    _write_gene_names(gene_names_npy, genes)
    # The loader runs the Task-1.4 build-gate on every load. Pin the checkpoint
    # panel to this fixture's fake panel so the happy-path loader test is
    # isolated from the repo's real 4785 panel (the gate's own behaviour is
    # exercised separately in the Task 1.4 tests).
    monkeypatch.setattr(
        "src.analysis.replication.seaad_model_inputs._CHECKPOINT_PANEL_NPY",
        gene_names_npy,
    )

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

    with pytest.raises(ValueError, match=r"n_genes=4000"):
        load_seaad_pseudobulk_matrix(tmp_path, gene_names_npy, ["D0"])


def test_load_seaad_pseudobulk_matrix_permuted_cell_type_order_raises(tmp_path):
    # A .pt whose cell_type_order axis is permuted must be rejected: the
    # (cell_type, gene) flatten alignment depends on the checkpoint cell-axis.
    pb = torch.rand(31, _N_GENES)
    permuted = list(CELL_TYPE_ORDER)
    permuted[0], permuted[1] = permuted[1], permuted[0]
    _write_donor(tmp_path, "D0", pb, cell_type_order=permuted)
    genes = [f"GENE{i}" for i in range(_N_GENES)]
    gene_names_npy = tmp_path / "gene_names.npy"
    _write_gene_names(gene_names_npy, genes)

    with pytest.raises(ValueError, match="cell-type order"):
        load_seaad_pseudobulk_matrix(tmp_path, gene_names_npy, ["D0"])


def test_load_seaad_pseudobulk_matrix_missing_donor_raises(tmp_path):
    # Only D0 has a .pt; requesting D1 too must raise (not silently return an
    # all-NaN feature row that would pair with a real outcome downstream).
    _write_donor(tmp_path, "D0", torch.rand(31, _N_GENES))
    genes = [f"GENE{i}" for i in range(_N_GENES)]
    gene_names_npy = tmp_path / "gene_names.npy"
    _write_gene_names(gene_names_npy, genes)

    with pytest.raises(ValueError, match="D1"):
        load_seaad_pseudobulk_matrix(tmp_path, gene_names_npy, ["D0", "D1"])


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


def test_build_region_pseudobulk_wrong_n_ct_raises():
    arr = np.random.rand(3, 30, _N_GENES)  # 30 cell types, not 31
    with pytest.raises(ValueError, match="31"):
        build_region_pseudobulk({"DFC": arr})


def test_build_region_pseudobulk_wrong_n_gene_raises():
    arr = np.random.rand(3, 31, 4000)  # 4000 genes, not 4785
    with pytest.raises(ValueError, match="4785"):
        build_region_pseudobulk({"DFC": arr})


def test_build_region_pseudobulk_unknown_region_raises():
    arr_dfc = np.random.rand(3, 31, _N_GENES)
    arr_hip = np.random.rand(3, 31, _N_GENES)
    with pytest.raises(ValueError, match="crosswalk"):
        build_region_pseudobulk({"DFC": arr_dfc, "HIP": arr_hip})


def test_build_region_pseudobulk_primary_non_pfc_slot_raises():
    arr_mtg = np.random.rand(3, 31, _N_GENES)
    with pytest.raises(ValueError, match="PFC"):
        build_region_pseudobulk({"MTG": arr_mtg}, primary="MTG")


def test_build_region_pseudobulk_mismatched_ct_gene_raises():
    # Same donor count n=3 but different (n_ct, n_gene) across two regions.
    arr_dfc = np.random.rand(3, 31, _N_GENES)
    arr_mtg = np.random.rand(3, 31, 4000)
    with pytest.raises(ValueError, match="shape"):
        build_region_pseudobulk({"DFC": arr_dfc, "MTG": arr_mtg})


# --- Task 1.2 (multi-region, PER-DONOR availability) ------------------------
#
# build_multiregion_pseudobulk differs from build_region_pseudobulk only in the
# mask: it takes a per-donor availability array per region, so a donor missing one
# region (e.g. the 3 SEA-AD DFC donors with no MEC tissue) gets that slot masked
# OFF for that donor alone, while build_region_pseudobulk sets a uniform per-region
# mask (True for every donor of every supplied region).


def test_build_multiregion_pseudobulk_per_donor_mec_mask():
    n = 4
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    arr_mtg = np.random.rand(n, 31, _N_GENES)
    arr_mec = np.random.rand(n, 31, _N_GENES)
    # Donor 2 lacks MEC: the caller zero-fills that region's row and marks the
    # donor unavailable for MEC (the exact 74/77-has-MEC SEA-AD pattern).
    arr_mec[2] = 0.0
    region_available = {
        "DFC": np.ones(n, dtype=bool),
        "MTG": np.ones(n, dtype=bool),
        "MEC": np.array([True, True, False, True]),
    }
    region_pb, region_mask = build_multiregion_pseudobulk(
        {"DFC": arr_dfc, "MTG": arr_mtg, "MEC": arr_mec}, region_available
    )

    assert region_pb.shape == (n, 6, 31, _N_GENES)
    assert region_mask.shape == (n, 6)
    assert region_mask.dtype == np.bool_
    # DFC -> PFC (0), MTG -> MTC (2), MEC -> EC (3).
    assert np.array_equal(region_pb[:, 0], arr_dfc)
    assert np.array_equal(region_pb[:, 2], arr_mtg)
    assert np.array_equal(region_pb[:, 3], arr_mec)
    # Per-donor availability: DFC + MTG all True; MEC True except donor 2.
    assert bool(np.all(region_mask[:, 0]))
    assert bool(np.all(region_mask[:, 2]))
    np.testing.assert_array_equal(region_mask[:, 3], [True, True, False, True])
    # Donor 2's MEC slot row is the zero row the caller supplied (masked out).
    assert np.all(region_pb[2, 3] == 0.0)
    # AG (1), HC (4), TH (5) stay zero + masked off for every donor.
    for slot in (1, 4, 5):
        assert np.all(region_pb[:, slot] == 0.0)
        assert not bool(np.any(region_mask[:, slot]))


def test_build_multiregion_pseudobulk_single_region_dfc():
    # The 1-region degenerate case must match the DFC->PFC-slot placement.
    n = 2
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    region_pb, region_mask = build_multiregion_pseudobulk(
        {"DFC": arr_dfc}, {"DFC": np.ones(n, dtype=bool)}
    )
    assert np.array_equal(region_pb[:, 0], arr_dfc)
    assert bool(np.all(region_mask[:, 0]))
    assert not bool(np.any(region_mask[:, 1:]))


def test_build_multiregion_pseudobulk_missing_availability_raises():
    n = 3
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    arr_mtg = np.random.rand(n, 31, _N_GENES)
    with pytest.raises(ValueError, match="region_available"):
        build_multiregion_pseudobulk(
            {"DFC": arr_dfc, "MTG": arr_mtg},
            {"DFC": np.ones(n, dtype=bool)},  # MTG availability missing
        )


def test_build_multiregion_pseudobulk_availability_wrong_length_raises():
    n = 3
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    with pytest.raises(ValueError, match="length"):
        build_multiregion_pseudobulk(
            {"DFC": arr_dfc},
            {"DFC": np.ones(n + 1, dtype=bool)},
        )


def test_build_multiregion_pseudobulk_unknown_region_raises():
    n = 3
    arr_dfc = np.random.rand(n, 31, _N_GENES)
    arr_hip = np.random.rand(n, 31, _N_GENES)
    with pytest.raises(ValueError, match="crosswalk"):
        build_multiregion_pseudobulk(
            {"DFC": arr_dfc, "HIP": arr_hip},
            {"DFC": np.ones(n, dtype=bool), "HIP": np.ones(n, dtype=bool)},
        )


def test_build_multiregion_pseudobulk_mismatched_n_raises():
    arr_dfc = np.random.rand(3, 31, _N_GENES)
    arr_mtg = np.random.rand(4, 31, _N_GENES)
    with pytest.raises(ValueError, match="same"):
        build_multiregion_pseudobulk(
            {"DFC": arr_dfc, "MTG": arr_mtg},
            {"DFC": np.ones(3, dtype=bool), "MTG": np.ones(4, dtype=bool)},
        )


# --- Task 1.3 ---------------------------------------------------------------


class _FakeCohort:
    """Minimal Cohort stub: ``outcome(name)`` returns a preset Series whose index
    name mirrors ``SeaadCohort._series`` (``subject_id``)."""

    def __init__(self, series_by_name):
        self._series_by_name = series_by_name

    def outcome(self, name):
        return self._series_by_name[name]


def _donor_series(values_by_donor, index_name="subject_id"):
    idx = pd.Index(list(values_by_donor), name=index_name)
    return pd.Series(list(values_by_donor.values()), index=idx)


def test_align_outcome_reindexes_to_donor_ids_with_nan_for_absent():
    # Series covers D0, D2 (D1 absent -> NaN); extra D9 dropped by reindex.
    series = _donor_series({"D0": 1.5, "D2": -0.5, "D9": 9.0})
    cohort = _FakeCohort({"harmonized_composite": series})
    out = align_outcome(cohort, "harmonized_composite", ["D0", "D1", "D2"])

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == (3,)
    assert out[0] == 1.5
    assert np.isnan(out[1])
    assert out[2] == -0.5


def test_align_outcome_casi_mmse_same_shape():
    donor_ids = ["D0", "D1", "D2", "D3"]
    casi = _donor_series({d: float(i) for i, d in enumerate(donor_ids)})
    mmse = _donor_series({d: float(i) * 2 for i, d in enumerate(donor_ids)})
    cohort = _FakeCohort({"casi": casi, "mmse": mmse})
    out_casi = align_outcome(cohort, "casi", donor_ids)
    out_mmse = align_outcome(cohort, "mmse", donor_ids)

    assert out_casi.shape == (4,)
    assert out_mmse.shape == (4,)
    assert out_casi.shape == out_mmse.shape


def test_align_outcome_raises_when_index_name_missing():
    series = _donor_series({"D0": 1.0, "D1": 2.0}, index_name=None)
    cohort = _FakeCohort({"harmonized_composite": series})
    with pytest.raises(ValueError, match="subject_id"):
        align_outcome(cohort, "harmonized_composite", ["D0", "D1"])


def test_align_outcome_raises_when_index_name_wrong():
    series = _donor_series({"D0": 1.0, "D1": 2.0}, index_name="donor")
    cohort = _FakeCohort({"harmonized_composite": series})
    with pytest.raises(ValueError, match="subject_id"):
        align_outcome(cohort, "harmonized_composite", ["D0", "D1"])


# --- Task 1.4 ---------------------------------------------------------------
#
# The order check loads the real ``data/precomputed/gene_names.npy`` panel and
# permutes two entries (no monkeypatch): this exercises the gate against the
# actual 4785 checkpoint order, which is exactly what deploys.


def test_assert_checkpoint_panel_passes_on_exact_panel():
    # Passing the frozen panel back verbatim must not raise.
    assert assert_checkpoint_panel(_real_panel()) is None


def test_assert_checkpoint_panel_wrong_length_raises():
    too_long = _real_panel() + [f"EXTRA{i}" for i in range(11)]  # 4796
    assert len(too_long) == 4796
    with pytest.raises(ValueError, match="4785"):
        assert_checkpoint_panel(too_long)


def test_assert_checkpoint_panel_permuted_order_raises():
    permuted = _real_panel()
    permuted[0], permuted[1] = permuted[1], permuted[0]  # same length, wrong order
    assert len(permuted) == 4785
    with pytest.raises(ValueError, match="4785"):
        assert_checkpoint_panel(permuted)


def test_assert_checkpoint_panel_self_anchors_against_bad_panel_file(tmp_path, monkeypatch):
    # If the on-disk panel were replaced by a wrong-length export, the gate must
    # reject even an input that matches that bad file (self-anchored to 4785).
    bad_panel = [f"G{i}" for i in range(4796)]
    bad_npy = tmp_path / "bad_panel.npy"
    _write_gene_names(bad_npy, bad_panel)
    monkeypatch.setattr(
        "src.analysis.replication.seaad_model_inputs._CHECKPOINT_PANEL_NPY",
        bad_npy,
    )
    with pytest.raises(ValueError, match="4785"):
        assert_checkpoint_panel(bad_panel)
