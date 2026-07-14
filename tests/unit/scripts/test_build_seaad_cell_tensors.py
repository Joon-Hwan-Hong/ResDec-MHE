"""End-to-end driver tests for ``build_seaad_cell_tensors.py`` (Task 4.1).

Synthetic and GPU-free: a tiny SEA-AD-shaped h5ad (raw UMIs in ``layers['UMIs']``
plus a DECOY ``X``) + shuffled parquet is streamed through
``build_seaad_cell_tensors.build_region`` into a tmp out-dir, closing the gap that
the ``__main__``-guarded h5ad path previously had zero automated coverage (the
pure sampler ``build_cell_data`` is covered by
``tests/unit/analysis/replication/test_seaad_cell_tensors.py``). The load-bearing
test (``test_fidelity_vs_scanpy_reference``) proves the driver plumbing
(group -> densify -> scatter -> concat) preserves the deployed ROSMAP
``normalize_total(1e4)`` + ``log1p`` values by comparing each retained cell row
against an INDEPENDENT scanpy reference, the cell-level analog of the pseudobulk
builder's ``test_fidelity_vs_scanpy_reference``.

Panel choice: unlike the pseudobulk builder, ``build_region`` gates the panel with
``assert_checkpoint_panel`` (it must equal the frozen 4785-gene checkpoint panel
exactly), so these tests use the REAL panel from ``data/precomputed/gene_names.npy``
rather than a toy 5-gene panel. This exercises the real build-gate instead of
bypassing it; only the cell/donor/cell-type counts are kept tiny. The synthetic
region carries all 4785 panel genes (in a shuffled var order, to exercise the
panel->var column mapping) plus two non-panel decoy genes.
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
import torch

from scripts.resdec_mhe.resilience_ops.build_seaad_cell_tensors import build_region
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES

_WT = Path(__file__).resolve().parents[3]
_PANEL_NPY = _WT / "data" / "precomputed" / "gene_names.npy"
_REAL_PANEL = [str(g) for g in np.load(_PANEL_NPY, allow_pickle=True)]

# Deployed normalize_total target (matches build_seaad_pseudobulk.TARGET_SUM).
TARGET_SUM = 1e4

# Deployed CellSampler thresholds (build_region defaults). take-all requires a
# per-(donor, cell type) count in [MIN_CELLS, MAX_CELLS]; a count < MIN_CELLS is
# dropped (offset does not advance).
MIN_CELLS = 50
MAX_CELLS = 1000

# Two gene symbols guaranteed absent from the 4785-gene panel, used as non-panel
# var columns so the driver's panel-subsetting is a genuine column selection.
_DECOYS = ["ZZZ_DECOY_NONPANEL_0", "ZZZ_DECOY_NONPANEL_1"]
assert not (set(_DECOYS) & set(_REAL_PANEL)), "decoy names must be off-panel"


def _region_var(seed: int, drop_gene: str | None = None) -> list[str]:
    """var index = a permutation of the 4785 panel genes (optionally minus one)
    followed by the two non-panel decoys.

    The permutation makes ``resolve_panel_columns`` a non-trivial mapping (present
    genes must be gathered in panel order, not var order); the decoys must be
    excluded from the panel subset.
    """
    genes = [g for g in _REAL_PANEL if g != drop_gene]
    perm = np.random.default_rng(seed).permutation(len(genes))
    return [genes[i] for i in perm] + list(_DECOYS)


def _make_region(donor_ct_counts, var_names, seed: int = 0, count_hi: int = 12):
    """Build ``(raw_full, donor_of_cell, ct_idx, ct_names)`` from a
    ``{(donor, ct_index): n_cells}`` spec.

    Cells of one (donor, cell type) are contiguous in the flat/obs order; the dict
    insertion order fixes the obs order (so a test can insert cell types in an
    order different from ``CELL_TYPE_ORDER``). ``raw_full[:, 0] += 1`` guarantees
    every cell has a positive panel-sum (column 0 is always a present panel gene),
    so no cell normalizes to an all-zero row.
    """
    rng = np.random.default_rng(seed)
    donor_of_cell: list[str] = []
    ct_idx: list[int] = []
    for (donor, ct), n in donor_ct_counts.items():
        donor_of_cell.extend([donor] * n)
        ct_idx.extend([ct] * n)
    n_cells = len(donor_of_cell)
    raw_full = rng.integers(0, count_hi, size=(n_cells, len(var_names))).astype(np.int64)
    raw_full[:, 0] += 1
    donor_of_cell = np.array(donor_of_cell, dtype=object)
    ct_idx = np.array(ct_idx, dtype=np.int64)
    ct_names = [CELL_TYPE_ORDER[i] for i in ct_idx]
    return raw_full, donor_of_cell, ct_idx, ct_names


def _write_synthetic_region(tmp_path, var_names, donor_of_cell, ct_names, raw_full):
    """Write a tiny SEA-AD-shaped h5ad (raw UMIs in ``layers['UMIs']``) + parquet.

    ``X`` is a DECOY constant matrix (not the raw counts), so a test fails loudly
    if the driver ever reads ``X`` instead of ``layers['UMIs']`` (a 0.123-constant
    X normalizes to identical rows, which the fidelity comparison would reject).
    The parquet rows are in REVERSED order relative to the h5ad obs order, proving
    the join is by cell_id (not positional). Returns ``(h5ad_path, parquet_path)``.
    """
    n_cells, n_var = raw_full.shape
    cell_ids = [f"cell_{i:05d}" for i in range(n_cells)]
    umis = sp.csr_matrix(raw_full.astype(np.float64))
    x_decoy = sp.csr_matrix(np.full((n_cells, n_var), 0.123, dtype=np.float64))
    ad = anndata.AnnData(
        X=x_decoy,
        obs=pd.DataFrame(index=pd.Index(cell_ids, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(list(var_names), name="index")),
    )
    ad.layers["UMIs"] = umis
    h5ad_path = tmp_path / "region.h5ad"
    ad.write_h5ad(h5ad_path)

    order = list(range(n_cells))[::-1]
    df = pd.DataFrame(
        {
            "cell_id": [cell_ids[i] for i in order],
            "donor_id": [donor_of_cell[i] for i in order],
            "supercluster_name": [ct_names[i] for i in order],
        }
    )
    parquet_path = tmp_path / "per_nucleus_annotation.parquet"
    df.to_parquet(parquet_path, index=False)
    return h5ad_path, parquet_path


def _scanpy_cell_reference(raw_full, var_names, present_panel) -> np.ndarray:
    """Independent per-cell reference: subset to ``present_panel`` (panel order)
    FIRST, then ``sc.pp.normalize_total(1e4)`` + ``sc.pp.log1p``.

    Returns dense ``[n_cells, len(present_panel)]`` float64 rows in obs order and
    panel order (the un-meaned analog of the pseudobulk builder's scanpy reference,
    with the SAME subset-first denominator).
    """
    ad = anndata.AnnData(
        X=sp.csr_matrix(raw_full.astype(np.float64)),
        var=pd.DataFrame(index=list(var_names)),
    )
    ad_sub = ad[:, list(present_panel)].copy()
    sc.pp.normalize_total(ad_sub, target_sum=TARGET_SUM)
    sc.pp.log1p(ad_sub)
    X = ad_sub.X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    return np.asarray(X, dtype=np.float64)


# ── 1. on-disk schema (keys / dtypes / shapes / offsets / manifest / panel) ───


def test_output_schema(tmp_path):
    var_names = _region_var(seed=10)
    # D0 CT index 3 has 10 cells (< MIN_CELLS) -> dropped, so n_cells_kept excludes
    # them and is provably KEPT-not-total.
    counts = {
        ("D0", 0): 55,
        ("D0", 6): 60,
        ("D0", 3): 10,
        ("D1", 0): 52,
        ("D1", 6): 58,
    }
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=11)
    h5ad_path, parquet_path = _write_synthetic_region(
        tmp_path, var_names, donor_of_cell, ct_names, raw_full
    )
    out_dir = tmp_path / "cell_tensors"
    region_dir = build_region(
        "DFC",
        chunk_size=37,
        out_dir=out_dir,
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )

    n_panel = len(_REAL_PANEL)
    expected_kept: dict[str, int] = {}
    for (d, _ct), n in counts.items():
        if n >= MIN_CELLS:
            expected_kept[d] = expected_kept.get(d, 0) + n

    donors = sorted(set(donor_of_cell))
    for donor in donors:
        rec = torch.load(region_dir / f"{donor}.pt", weights_only=False)
        assert set(rec.keys()) == {
            "cell_data",
            "cell_offsets",
            "donor_id",
            "region",
            "n_cells_kept",
            "cell_type_order",
        }
        cd = rec["cell_data"]
        off = rec["cell_offsets"]
        assert cd.dtype == torch.float32
        assert off.dtype == torch.int64
        assert tuple(cd.shape) == (int(off[-1]), n_panel)
        assert tuple(off.shape) == (N_CELL_TYPES + 1,)  # 32 = 31 cell types + 1
        off_np = off.numpy()
        assert off_np[0] == 0
        assert off_np[-1] == cd.shape[0]
        assert np.all(np.diff(off_np) >= 0)  # monotonic non-decreasing
        assert rec["n_cells_kept"] == int(off_np[-1]) == expected_kept[donor]
        assert rec["donor_id"] == donor
        assert rec["region"] == "DFC"
        assert rec["cell_type_order"] == list(CELL_TYPE_ORDER)
        # D0's sub-threshold CT index 3 contributes zero retained rows.
        if donor == "D0":
            assert np.diff(off_np)[3] == 0

    # gene_names.npy written once at the out-root, in checkpoint panel order.
    saved = np.load(out_dir / "gene_names.npy", allow_pickle=True).tolist()
    assert saved == _REAL_PANEL

    manifest = json.loads((region_dir / "manifest.json").read_text())
    assert manifest["region"] == "DFC"
    assert manifest["recipe"]["target_sum"] == TARGET_SUM
    assert manifest["recipe"]["log1p"] is True
    assert manifest["recipe"]["sampling"]["min_cells_threshold"] == MIN_CELLS
    assert manifest["recipe"]["sampling"]["max_cells_per_type"] == MAX_CELLS
    assert manifest["recipe"]["sampling"]["per_donor_seed"] == 42
    assert manifest["recipe"]["chunk_size"] == 37
    assert manifest["missing_panel_genes"] == []
    assert manifest["n_donors"] == len(donors)
    assert manifest["n_cells_kept_total"] == sum(expected_kept.values())


# ── 2. cell-path scanpy fidelity (the key missing test) ───────────────────────


def test_fidelity_vs_scanpy_reference(tmp_path):
    var_names = _region_var(seed=20)
    # All counts in [MIN_CELLS, MAX_CELLS] -> take-all, so NO rng sampling fires
    # and the retained block is exactly the donor+CT cells in obs order.
    counts = {("D0", 0): 55, ("D0", 6): 62, ("D1", 6): 51}
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=21)
    h5ad_path, parquet_path = _write_synthetic_region(
        tmp_path, var_names, donor_of_cell, ct_names, raw_full
    )
    # A small chunk splits each contiguous donor+CT block across several chunks,
    # exercising the cross-chunk group -> concat path.
    region_dir = build_region(
        "DFC",
        chunk_size=17,
        out_dir=tmp_path / "ct",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )

    Xn = _scanpy_cell_reference(raw_full, var_names, _REAL_PANEL)  # [n_cells, 4785]
    donor_arr = np.asarray(donor_of_cell)
    n_panel = len(_REAL_PANEL)
    for donor in sorted(set(donor_of_cell)):
        rec = torch.load(region_dir / f"{donor}.pt", weights_only=False)
        cd = rec["cell_data"].numpy()
        off = rec["cell_offsets"].numpy()
        for (d, ct), n in counts.items():
            if d != donor:
                continue
            block = cd[off[ct] : off[ct + 1]]
            ref = Xn[(donor_arr == donor) & (ct_idx == ct)]
            assert block.shape == ref.shape == (n, n_panel)
            np.testing.assert_allclose(block, ref, atol=1e-5, rtol=1e-5)


# ── 3. rows land in CELL_TYPE_ORDER, not insertion order ──────────────────────


def test_cell_type_order_placement(tmp_path):
    var_names = _region_var(seed=30)
    # Insertion (obs) order deliberately reversed vs CELL_TYPE_ORDER: CT index 10
    # cells precede CT index 1 cells in the stream.
    counts = {("D0", 10): 55, ("D0", 1): 58}
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=31)
    h5ad_path, parquet_path = _write_synthetic_region(
        tmp_path, var_names, donor_of_cell, ct_names, raw_full
    )
    region_dir = build_region(
        "DFC",
        chunk_size=13,
        out_dir=tmp_path / "ct",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )

    rec = torch.load(region_dir / "D0.pt", weights_only=False)
    off = rec["cell_offsets"].numpy()
    cd = rec["cell_data"].numpy()
    diffs = np.diff(off)
    # Blocks are placed by CELL_TYPE_ORDER index, so CT1 occupies [0:58] and CT10
    # occupies [58:113] EVEN THOUGH CT10 was streamed first.
    assert diffs[1] == 58
    assert diffs[10] == 55
    assert diffs[[i for i in range(N_CELL_TYPES) if i not in (1, 10)]].sum() == 0
    assert off[1] == 0 and off[2] == 58 and off[10] == 58 and off[11] == 113

    # And the block VALUES belong to the right cell type (compare to reference).
    Xn = _scanpy_cell_reference(raw_full, var_names, _REAL_PANEL)
    donor_arr = np.asarray(donor_of_cell)
    for ct in (1, 10):
        block = cd[off[ct] : off[ct + 1]]
        ref = Xn[(donor_arr == "D0") & (ct_idx == ct)]
        np.testing.assert_allclose(block, ref, atol=1e-5, rtol=1e-5)


# ── 4. a panel gene absent from the region -> NaN column, present cols finite ──


def test_missing_panel_gene_nan(tmp_path):
    drop_idx = 100
    drop_gene = _REAL_PANEL[drop_idx]  # a panel gene made absent from the region var
    var_names = _region_var(seed=40, drop_gene=drop_gene)
    counts = {("D0", 0): 55, ("D0", 6): 60}
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=41)
    h5ad_path, parquet_path = _write_synthetic_region(
        tmp_path, var_names, donor_of_cell, ct_names, raw_full
    )
    region_dir = build_region(
        "DFC",
        chunk_size=100,
        out_dir=tmp_path / "ct",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )

    rec = torch.load(region_dir / "D0.pt", weights_only=False)
    cd = rec["cell_data"].numpy()
    off = rec["cell_offsets"].numpy()
    n_panel = len(_REAL_PANEL)
    assert cd.shape[1] == n_panel  # full panel width preserved despite the gap
    # The absent gene's column is NaN across every retained row; every present
    # column is finite (no NaN, no inf).
    assert np.all(np.isnan(cd[:, drop_idx]))
    present_cols = [c for c in range(n_panel) if c != drop_idx]
    assert np.all(np.isfinite(cd[:, present_cols]))

    # Present columns still match the scanpy reference whose denominator is the
    # present panel genes only.
    present_panel = [g for g in _REAL_PANEL if g != drop_gene]
    Xn = _scanpy_cell_reference(raw_full, var_names, present_panel)  # [n_cells, 4784]
    donor_arr = np.asarray(donor_of_cell)
    for ct in (0, 6):
        block = cd[off[ct] : off[ct + 1]]
        ref = Xn[(donor_arr == "D0") & (ct_idx == ct)]
        np.testing.assert_allclose(block[:, present_cols], ref, atol=1e-5, rtol=1e-5)

    manifest = json.loads((region_dir / "manifest.json").read_text())
    assert manifest["missing_panel_genes"] == [drop_gene]
    assert manifest["n_present_genes"] == n_panel - 1


# ── 5. a CSC UMIs layer is rejected (inherited via _iter_umi_chunks) ──────────


def test_csc_umis_rejected(tmp_path):
    var_names = _region_var(seed=50)
    counts = {("D0", 0): 3, ("D1", 6): 3}  # rejected before any sampling
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=51)
    n_cells, n_var = raw_full.shape
    cell_ids = [f"cell_{i:05d}" for i in range(n_cells)]
    ad = anndata.AnnData(
        X=sp.csr_matrix(np.zeros((n_cells, n_var), dtype=np.float64)),
        obs=pd.DataFrame(index=pd.Index(cell_ids, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(list(var_names), name="index")),
    )
    # Column-major (CSC) UMIs: row-chunk streaming would silently corrupt every
    # result, so the driver must fail loudly.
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

    with pytest.raises(ValueError, match="CSR"):
        build_region(
            "DFC",
            chunk_size=100,
            out_dir=tmp_path / "out",
            h5ad_path=h5ad_path,
            parquet_path=parquet_path,
            panel_path=_PANEL_NPY,
            region_slot=0,
        )


# ── 6. chunk-split concatenation is order-stable ──────────────────────────────


def test_chunk_invariance(tmp_path):
    var_names = _region_var(seed=60)
    counts = {("D0", 0): 55, ("D0", 6): 60, ("D1", 0): 52}  # take-all
    raw_full, donor_of_cell, ct_idx, ct_names = _make_region(counts, var_names, seed=61)
    h5ad_path, parquet_path = _write_synthetic_region(
        tmp_path, var_names, donor_of_cell, ct_names, raw_full
    )
    dir_small = build_region(
        "DFC",
        chunk_size=3,
        out_dir=tmp_path / "small",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )
    dir_big = build_region(
        "DFC",
        chunk_size=1000,
        out_dir=tmp_path / "big",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_PANEL_NPY,
        region_slot=0,
    )
    for donor in sorted(set(donor_of_cell)):
        a = torch.load(dir_small / f"{donor}.pt", weights_only=False)
        b = torch.load(dir_big / f"{donor}.pt", weights_only=False)
        np.testing.assert_array_equal(a["cell_data"].numpy(), b["cell_data"].numpy())
        np.testing.assert_array_equal(
            a["cell_offsets"].numpy(), b["cell_offsets"].numpy()
        )
