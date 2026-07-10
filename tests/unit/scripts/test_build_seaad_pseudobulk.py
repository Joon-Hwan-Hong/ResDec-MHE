"""Unit tests for ``build_seaad_pseudobulk.py`` (Task 3.1).

Synthetic and real-data-free: no SEA-AD h5ad and no real panel are touched. The
load-bearing test (``test_fidelity_vs_scanpy_reference``) proves the pure core
reproduces the deployed ROSMAP recipe by comparing it against an INDEPENDENT
reference path built with the actual scanpy calls (``sc.pp.normalize_total`` ->
``sc.pp.log1p`` -> per-(donor, cell type) ``X[cells].mean``). The remaining tests
cover streaming exactness, a hand-computed row, absent cell types, missing panel
genes, and the on-disk .pt / manifest schema (via the end-to-end driver on a tiny
synthetic h5ad + parquet).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
import torch

from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES

WT = Path(__file__).resolve().parents[3]
SCRIPT = WT / "scripts" / "resdec_mhe" / "resilience_ops" / "build_seaad_pseudobulk.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_seaad_pseudobulk", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_seaad_pseudobulk"] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()
compute_pseudobulk_core = _MOD.compute_pseudobulk_core
PseudobulkAccumulator = _MOD.PseudobulkAccumulator
assemble_full_output = _MOD.assemble_full_output
resolve_panel_columns = _MOD.resolve_panel_columns
map_cell_type_indices = _MOD.map_cell_type_indices
build_region = _MOD.build_region
TARGET_SUM = _MOD.TARGET_SUM

# Two cell types used across the core tests (indices into CELL_TYPE_ORDER).
_CT_A = 0  # Astrocyte
_CT_B = 6  # Upper-layer intratelencephalic


def _scanpy_reference(raw_full, var_names, panel, donor_of_cell, ct_of_cell):
    """Independent reference: scanpy normalize+log1p+mean on panel-subsetted data.

    Mirrors the deployed ROSMAP order exactly: subset the AnnData to the panel
    genes (in panel order) FIRST, then ``sc.pp.normalize_total(target_sum=1e4)``,
    ``sc.pp.log1p``, then for each (donor, cell type) ``X[cells].mean(axis=0)``.
    Returns ``{donor: {ct_idx: np.ndarray[n_panel]}}`` in float64.
    """
    ad = anndata.AnnData(
        X=sp.csr_matrix(raw_full.astype(np.float64)),
        var=pd.DataFrame(index=list(var_names)),
    )
    ad_sub = ad[:, list(panel)].copy()
    sc.pp.normalize_total(ad_sub, target_sum=TARGET_SUM)
    sc.pp.log1p(ad_sub)
    Xn = np.asarray(ad_sub.X.todense(), dtype=np.float64)

    donor_of_cell = np.asarray(donor_of_cell, dtype=object)
    ct_of_cell = np.asarray(ct_of_cell, dtype=np.int64)
    ref: dict[str, dict[int, np.ndarray]] = {}
    for donor in np.unique(donor_of_cell):
        ref[str(donor)] = {}
        for ct in np.unique(ct_of_cell):
            sel = (donor_of_cell == donor) & (ct_of_cell == ct)
            if sel.any():
                ref[str(donor)][int(ct)] = Xn[sel].mean(axis=0)
    return ref


def _tiny_dataset(seed=0):
    """A small synthetic (cells x genes) raw-count dataset with 3 donors x 2 cts.

    Returns ``(raw_full, var_names, panel, donor_of_cell, ct_of_cell)`` where
    ``var_names`` = panel genes (5) + 2 non-panel genes, so the panel subset is a
    genuine column selection.
    """
    rng = np.random.default_rng(seed)
    panel = ["G0", "G1", "G2", "G3", "G4"]
    non_panel = ["NP0", "NP1"]
    var_names = panel + non_panel
    donors = ["D0", "D1", "D2"]
    cts = [_CT_A, _CT_B]

    donor_of_cell = []
    ct_of_cell = []
    for d in donors:
        for ct in cts:
            n = int(rng.integers(2, 5))  # 2-4 cells per (donor, ct)
            donor_of_cell.extend([d] * n)
            ct_of_cell.extend([ct] * n)
    n_cells = len(donor_of_cell)
    raw_full = rng.integers(0, 12, size=(n_cells, len(var_names))).astype(np.int64)
    # Guarantee no accidental all-zero cell (panel-sum 0) in this fixture.
    raw_full[:, 0] += 1
    return raw_full, var_names, panel, np.array(donor_of_cell, dtype=object), np.array(ct_of_cell)


def test_fidelity_vs_scanpy_reference():
    raw_full, var_names, panel, donor_of_cell, ct_of_cell = _tiny_dataset(seed=1)
    # Core receives the RAW counts already subsetted to the panel (present space).
    present_cols = [var_names.index(g) for g in panel]
    raw_present = raw_full[:, present_cols]

    pb, counts = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=len(panel)
    )
    ref = _scanpy_reference(raw_full, var_names, panel, donor_of_cell, ct_of_cell)

    for donor, cts in ref.items():
        for ct, expected in cts.items():
            assert counts[donor][ct] > 0
            np.testing.assert_allclose(
                pb[donor][ct], expected, atol=1e-5, rtol=1e-5
            )


def test_chunk_invariance():
    raw_full, var_names, panel, donor_of_cell, ct_of_cell = _tiny_dataset(seed=2)
    present_cols = [var_names.index(g) for g in panel]
    raw_present = raw_full[:, present_cols]

    pb_single, cnt_single = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=len(panel), chunk_size=None
    )
    pb_chunked, cnt_chunked = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=len(panel), chunk_size=3
    )

    assert set(pb_single) == set(pb_chunked)
    for donor in pb_single:
        np.testing.assert_array_equal(cnt_single[donor], cnt_chunked[donor])
        np.testing.assert_allclose(
            pb_single[donor], pb_chunked[donor], atol=1e-10, rtol=1e-10
        )


def test_handcomputed_two_cells():
    # One donor, one cell type, 2 cells, 3-gene panel, known small counts.
    raw_present = np.array([[1, 0, 3], [2, 2, 0]], dtype=np.int64)
    donor_of_cell = np.array(["D0", "D0"], dtype=object)
    ct_of_cell = np.array([_CT_A, _CT_A])

    pb, counts = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=3
    )

    # Hand-computed float64 mean(log1p(1e4 * count / panel_row_sum)) per gene.
    row_sums = raw_present.sum(axis=1, keepdims=True).astype(np.float64)  # [4], [4]
    norm = raw_present.astype(np.float64) / row_sums * TARGET_SUM
    expected = np.log1p(norm).mean(axis=0)

    assert counts["D0"][_CT_A] == 2
    np.testing.assert_allclose(pb["D0"][_CT_A], expected, atol=1e-6, rtol=0)


def test_absent_cell_type():
    # Only cell type A has cells; B must be an all-zeros row, mask False, count 0.
    raw_present = np.array([[3, 1, 0], [0, 2, 4]], dtype=np.int64)
    donor_of_cell = np.array(["D0", "D0"], dtype=object)
    ct_of_cell = np.array([_CT_A, _CT_A])

    pb, counts = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=3
    )
    assert counts["D0"][_CT_B] == 0
    np.testing.assert_array_equal(pb["D0"][_CT_B], np.zeros(3))

    # Full assembly: absent cell type -> all-zeros row, mask False.
    present_out = np.array([0, 1, 2], dtype=np.int64)
    missing_out = np.array([], dtype=np.int64)
    assembled = assemble_full_output(pb, counts, present_out, missing_out, n_panel=3)
    rec = assembled["D0"]
    assert rec["cell_type_mask"][_CT_A] == True  # noqa: E712
    assert rec["cell_type_mask"][_CT_B] == False  # noqa: E712
    np.testing.assert_array_equal(rec["pseudobulk"][_CT_B], np.zeros(3, dtype=np.float32))
    assert rec["cell_counts"][_CT_B] == 0


def _write_synthetic_region(tmp_path, panel, var_names, donor_of_cell, ct_names, raw_full):
    """Write a tiny SEA-AD-shaped h5ad (raw counts in layers['UMIs']) + parquet.

    ``X`` is deliberately set to a DIFFERENT (normalized-looking) matrix so a test
    fails loudly if the driver ever reads ``X`` instead of ``layers['UMIs']``.
    Returns ``(h5ad_path, parquet_path, panel_path)``.
    """
    n_cells, n_var = raw_full.shape
    cell_ids = [f"cell_{i:04d}" for i in range(n_cells)]
    umis = sp.csr_matrix(raw_full.astype(np.float64))
    # A distinct X (not the raw counts) to catch accidental X reads.
    x_decoy = sp.csr_matrix(np.full((n_cells, n_var), 0.123, dtype=np.float64))
    ad = anndata.AnnData(
        X=x_decoy,
        obs=pd.DataFrame(index=pd.Index(cell_ids, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(list(var_names), name="index")),
    )
    ad.layers["UMIs"] = umis
    h5ad_path = tmp_path / "region.h5ad"
    ad.write_h5ad(h5ad_path)

    # Parquet in a SHUFFLED row order relative to the h5ad obs order, to prove the
    # join is by cell_id (not positional).
    order = list(range(n_cells))
    order = order[::-1]
    df = pd.DataFrame(
        {
            "cell_id": [cell_ids[i] for i in order],
            "donor_id": [donor_of_cell[i] for i in order],
            "supercluster_name": [ct_names[i] for i in order],
        }
    )
    parquet_path = tmp_path / "per_nucleus_annotation.parquet"
    df.to_parquet(parquet_path, index=False)

    panel_path = tmp_path / "gene_names.npy"
    np.save(panel_path, np.array(panel, dtype=object))
    return h5ad_path, parquet_path, panel_path


def test_output_schema(tmp_path):
    # Panel fully present but var order SHUFFLED relative to panel order, so the
    # driver's column subsetting is exercised. Cross-check the on-disk .pt against
    # the pure core fed the correctly panel-ordered raw matrix.
    raw_full, panel_genes, panel, donor_of_cell, ct_idx = _tiny_dataset(seed=3)
    ct_names = [CELL_TYPE_ORDER[i] for i in ct_idx]
    # var order = panel genes shuffled + the two non-panel genes interleaved.
    var_names = ["NP0", "G3", "G0", "NP1", "G4", "G1", "G2"]

    h5ad_path, parquet_path, panel_path = _write_synthetic_region(
        tmp_path, panel, var_names, donor_of_cell, ct_names, raw_full
    )
    out_dir = tmp_path / "pseudobulk"
    region_dir = build_region(
        "DFC",
        chunk_size=3,
        out_dir=out_dir,
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=panel_path,
        region_slot=0,
    )

    # Reference via the pure core on panel-ordered raw counts.
    present_cols = [var_names.index(g) for g in panel]
    raw_present = raw_full[:, present_cols]
    pb_ref, cnt_ref = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_idx, n_present=len(panel)
    )
    present_out = np.arange(len(panel), dtype=np.int64)
    missing_out = np.array([], dtype=np.int64)
    ref_assembled = assemble_full_output(
        pb_ref, cnt_ref, present_out, missing_out, n_panel=len(panel)
    )

    donors = sorted(set(donor_of_cell))
    for donor in donors:
        rec = torch.load(region_dir / f"{donor}.pt", weights_only=False)
        # Keys / dtypes / shapes.
        assert rec["pseudobulk"].dtype == torch.float32
        assert tuple(rec["pseudobulk"].shape) == (N_CELL_TYPES, len(panel))
        assert rec["cell_type_mask"].dtype == torch.bool
        assert tuple(rec["cell_type_mask"].shape) == (N_CELL_TYPES,)
        assert rec["cell_counts"].dtype == torch.int64
        assert tuple(rec["cell_counts"].shape) == (N_CELL_TYPES,)
        assert rec["cell_type_order"] == list(CELL_TYPE_ORDER)
        assert rec["donor_id"] == donor
        assert rec["region"] == "DFC"
        assert rec["region_slot"] == 0
        assert rec["n_genes_missing"] == 0
        assert rec["n_cells_total"] == int(cnt_ref[donor].sum())
        # Values match the pure-core reference (proves panel-ordered columns +
        # rows in CELL_TYPE_ORDER).
        np.testing.assert_array_equal(
            rec["cell_counts"].numpy(), cnt_ref[donor]
        )
        np.testing.assert_allclose(
            rec["pseudobulk"].numpy(),
            ref_assembled[donor]["pseudobulk"],
            atol=1e-6,
            rtol=1e-6,
        )

    # gene_names.npy copy written for self-containment, in panel order.
    saved_panel = np.load(out_dir / "gene_names.npy", allow_pickle=True).tolist()
    assert saved_panel == panel

    # Manifest recipe params + provenance.
    manifest = json.loads((region_dir / "manifest.json").read_text())
    assert manifest["recipe"]["target_sum"] == TARGET_SUM
    assert manifest["recipe"]["log1p"] is True
    assert manifest["recipe"]["subset_first"] is True
    assert manifest["recipe"]["denominator"] == "panel_genes"
    assert manifest["recipe"]["chunk_size"] == 3
    assert manifest["missing_panel_genes"] == []
    assert manifest["n_donors"] == len(donors)
    assert manifest["region_slot"] == 0


def test_missing_panel_gene(tmp_path):
    # One panel gene ("G2") is absent from the region var index. It must be
    # excluded from the CP10k denominator and NaN in present-cell-type rows, and
    # n_genes_missing must reflect it.
    raw_full, panel_genes, panel, donor_of_cell, ct_idx = _tiny_dataset(seed=4)
    ct_names = [CELL_TYPE_ORDER[i] for i in ct_idx]
    # Drop G2 from the region: var has only G0,G1,G3,G4 (+ non-panel), plus a
    # decoy extra gene. raw_full column for G2 (index 2) is simply not present.
    keep_var = ["G0", "G1", "G3", "G4", "NP0", "NP1"]
    keep_cols = [panel_genes.index(g) for g in keep_var]
    raw_region = raw_full[:, keep_cols]

    h5ad_path, parquet_path, panel_path = _write_synthetic_region(
        tmp_path, panel, keep_var, donor_of_cell, ct_names, raw_region
    )
    out_dir = tmp_path / "pseudobulk"
    region_dir = build_region(
        "DFC",
        chunk_size=100,
        out_dir=out_dir,
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=panel_path,
        region_slot=0,
    )

    # Independent reference: denominator = present panel genes ONLY (G0,G1,G3,G4).
    present_panel = ["G0", "G1", "G3", "G4"]  # panel order minus G2
    present_region_cols = [keep_var.index(g) for g in present_panel]
    raw_present = raw_region[:, present_region_cols]
    pb_ref, cnt_ref = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_idx, n_present=len(present_panel)
    )
    # present_out_positions in the full 5-gene panel: G0,G1,G3,G4 -> 0,1,3,4.
    present_out = np.array([0, 1, 3, 4], dtype=np.int64)
    missing_out = np.array([2], dtype=np.int64)  # G2
    ref_assembled = assemble_full_output(
        pb_ref, cnt_ref, present_out, missing_out, n_panel=len(panel)
    )

    donors = sorted(set(donor_of_cell))
    for donor in donors:
        rec = torch.load(region_dir / f"{donor}.pt", weights_only=False)
        assert rec["n_genes_missing"] == 1
        pb = rec["pseudobulk"].numpy()
        for ct in range(N_CELL_TYPES):
            if rec["cell_type_mask"][ct]:
                # Present cell-type row: G2 column (index 2) is NaN, others match.
                assert np.isnan(pb[ct, 2])
                np.testing.assert_allclose(
                    pb[ct, present_out],
                    ref_assembled[donor]["pseudobulk"][ct, present_out],
                    atol=1e-6,
                    rtol=1e-6,
                )
            else:
                # Absent cell-type row stays all-zeros (no NaN).
                np.testing.assert_array_equal(pb[ct], np.zeros(len(panel), dtype=np.float32))

    manifest = json.loads((region_dir / "manifest.json").read_text())
    assert manifest["missing_panel_genes"] == ["G2"]
    assert manifest["n_present_genes"] == 4


def test_resolve_panel_columns_ordering():
    # panel order != var order; present genes map to var columns in panel order,
    # missing genes are recorded with their output positions.
    var_names = ["NPa", "G3", "G0", "NPb", "G4", "G1"]  # G2 absent
    panel = ["G0", "G1", "G2", "G3", "G4"]
    present_var_cols, present_out, missing, missing_out = resolve_panel_columns(
        var_names, panel
    )
    # G0->2, G1->5, G3->1, G4->4 (in panel order, skipping missing G2).
    np.testing.assert_array_equal(present_var_cols, np.array([2, 5, 1, 4]))
    np.testing.assert_array_equal(present_out, np.array([0, 1, 3, 4]))
    assert missing == ["G2"]
    np.testing.assert_array_equal(missing_out, np.array([2]))


def test_map_cell_type_indices_unknown_skipped():
    ct_names = np.array(
        [CELL_TYPE_ORDER[0], "NotARealType", CELL_TYPE_ORDER[6], np.nan],
        dtype=object,
    )
    ct_idx, unknown = map_cell_type_indices(ct_names)
    np.testing.assert_array_equal(ct_idx, np.array([0, -1, 6, -1]))
    assert unknown["NotARealType"] == 1
    assert unknown["<missing>"] == 1


def test_zero_panel_sum_cell():
    # A cell expressing only non-panel genes has a panel-sum of 0. scanpy leaves
    # such a cell's row all-zero, so it must contribute a zero row to the
    # (donor, cell type) mean (exercises the inv=0 branch, the one recipe path
    # with no other coverage). Two cells for (D0, CT_A): one normal, one all-zero
    # on the panel.
    raw_present = np.array([[4, 2, 0], [0, 0, 0]], dtype=np.int64)
    donor_of_cell = np.array(["D0", "D0"], dtype=object)
    ct_of_cell = np.array([_CT_A, _CT_A])

    pb, counts = compute_pseudobulk_core(
        raw_present, donor_of_cell, ct_of_cell, n_present=3
    )

    # Both cells counted; the zero-panel cell contributes a zero row.
    assert counts["D0"][_CT_A] == 2
    row_sums = raw_present.sum(axis=1, keepdims=True).astype(np.float64)
    norm = np.zeros_like(raw_present, dtype=np.float64)
    nz = row_sums.ravel() > 0
    norm[nz] = raw_present[nz].astype(np.float64) / row_sums[nz] * TARGET_SUM
    expected = np.log1p(norm).mean(axis=0)
    np.testing.assert_allclose(pb["D0"][_CT_A], expected, atol=1e-6, rtol=0)


def test_csc_umis_rejected(tmp_path):
    # A CSC-encoded UMIs layer must be rejected: row-chunk streaming slices the
    # indptr over rows, so a column-major (CSC) layout would silently corrupt
    # every result. The driver must fail loudly instead.
    raw_full, var_names, panel, donor_of_cell, ct_idx = _tiny_dataset(seed=5)
    ct_names = [CELL_TYPE_ORDER[i] for i in ct_idx]
    n_cells, n_var = raw_full.shape
    cell_ids = [f"cell_{i:04d}" for i in range(n_cells)]
    ad = anndata.AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, n_var), dtype=np.float64)),
        obs=pd.DataFrame(index=pd.Index(cell_ids, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(list(var_names), name="index")),
    )
    ad.layers["UMIs"] = sp.csc_matrix(raw_full.astype(np.float64))
    h5ad_path = tmp_path / "region_csc.h5ad"
    ad.write_h5ad(h5ad_path)

    df = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "donor_id": list(donor_of_cell),
            "supercluster_name": ct_names,
        }
    )
    parquet_path = tmp_path / "ann.parquet"
    df.to_parquet(parquet_path, index=False)
    panel_path = tmp_path / "gene_names.npy"
    np.save(panel_path, np.array(panel, dtype=object))

    with pytest.raises(ValueError, match="CSR"):
        build_region(
            "DFC",
            chunk_size=100,
            out_dir=tmp_path / "out",
            h5ad_path=h5ad_path,
            parquet_path=parquet_path,
            panel_path=panel_path,
            region_slot=0,
        )
