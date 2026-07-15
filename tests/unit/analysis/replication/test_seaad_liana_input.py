"""Unit tests for ``seaad_liana_input.build_seaad_liana_adata`` (whole-model Task 0.4).

Synthetic + real-data-free (no SEA-AD h5ad, no GPU, no real LIANA run). A tiny
anndata-written h5ad supplies ``layers['UMIs']`` = raw counts and an ``X`` set to a
DISTINCT placeholder so the assertions prove the builder reads UMIs, never X. The
builder must faithfully mirror ``merge_adata.py`` lines 229-232: ``adata.raw =
adata.copy()`` (RAW COUNTS, the matrix LIANA reads via ``use_raw=True``) then
``sc.pp.normalize_total(target_sum=1e4)`` + ``sc.pp.log1p`` on ``.X`` (structural
parity only). The build also subsets to the ROSMAP gene panel (``panel_path``, a
small synthetic panel here so the fixtures stay tiny); ``var_names`` are the panel
gene SYMBOLS in panel order (CellChatDB matches symbols), ``obs`` is indexed by
cell_id (= the h5ad ``exp_component_name`` index) with the joined
``supercluster_name`` + ``donor_id``, and the cell_id join guard raises when any
h5ad cell is absent from the annotation parquet. The per-region build + the real
LIANA run are validated on the operator's real-data run, not here.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.analysis.replication.seaad_liana_input import build_seaad_liana_adata
from src.data.constants import CELL_TYPE_ORDER

# Raw UMI counts for 6 cells x 4 genes. Every cell has a non-zero row sum so the
# CP10k normalization is well defined for every row.
_UMIS = np.array(
    [
        [5, 0, 2, 0],
        [0, 3, 0, 1],
        [10, 1, 0, 0],
        [0, 0, 4, 2],
        [1, 1, 1, 1],
        [0, 2, 0, 3],
    ],
    dtype=np.float64,
)
_CELL_IDS = ["c0", "c1", "c2", "c3", "c4", "c5"]
_SYMBOLS = ["TGFB1", "TGFBR1", "GENE3", "GENE4"]  # symbols, not ENSG
# The "ROSMAP panel" for the baseline tests = the fixture's 4 genes in the same
# order, so the panel subset is an order-preserving no-op and the raw / X / var
# assertions read the fixture counts directly. Reorder + drop + missing-gene
# behavior is exercised by dedicated tests that pass a custom panel.
_PANEL = list(_SYMBOLS)
_DONORS = ["D1", "D1", "D1", "D2", "D2", "D2"]
_SUPERCLUSTERS = [CELL_TYPE_ORDER[i] for i in (0, 1, 0, 2, 1, 2)]


def _write_panel(tmp_path: Path, panel=_PANEL, *, name: str = "panel.npy") -> Path:
    """Write a synthetic gene panel ``.npy`` (gene symbols) and return its path.

    Mirrors ``data/precomputed/gene_names.npy`` so the build's
    ``np.load(panel_path, allow_pickle=True)`` reads it exactly as it reads the real
    ROSMAP panel, keeping the fixtures tiny instead of the real 4785-gene array.
    """
    path = tmp_path / name
    np.save(path, np.array(list(panel), dtype=object))
    return path


def _write_fixture(
    tmp_path: Path,
    *,
    drop_last_from_parquet: bool = False,
    symbols=_SYMBOLS,
    umis=_UMIS,
):
    """Write a tiny SEA-AD-shaped h5ad + re-annotation parquet.

    The h5ad mirrors the real SEA-AD layout: obs index name ``exp_component_name``
    (= cell_id), var index = gene symbols, ``layers['UMIs']`` = raw counts, and an
    ``X`` deliberately set to 99.0 everywhere (a value the raw counts never take)
    so any assertion that reads the true counts proves UMIs (not X) was used.
    ``symbols`` / ``umis`` override the gene axis so the panel-subset tests can add
    a non-panel gene.
    """
    umis = np.asarray(umis, dtype=np.float64)
    x_placeholder = np.full_like(umis, 99.0)
    adata = ad.AnnData(
        X=sp.csr_matrix(x_placeholder),
        obs=pd.DataFrame(
            {"Donor ID": _DONORS},
            index=pd.Index(_CELL_IDS, name="exp_component_name"),
        ),
        var=pd.DataFrame(index=pd.Index(list(symbols), name="index")),
        layers={"UMIs": sp.csr_matrix(umis)},
    )
    h5ad_path = tmp_path / "region.h5ad"
    adata.write_h5ad(h5ad_path)

    n = len(_CELL_IDS) - (1 if drop_last_from_parquet else 0)
    ann = pd.DataFrame(
        {
            "cell_id": _CELL_IDS[:n],
            "donor_id": _DONORS[:n],
            "supercluster_name": _SUPERCLUSTERS[:n],
            # an extra column the builder must ignore (real parquet carries more)
            "cluster_name": ["x"] * n,
        }
    )
    parquet_path = tmp_path / "per_nucleus_annotation.parquet"
    ann.to_parquet(parquet_path)
    return h5ad_path, parquet_path


def _expected_lognorm(umis: np.ndarray) -> np.ndarray:
    """log1p(CP10k): scale each cell to a total of 1e4, then log1p (natural)."""
    row_sums = umis.sum(axis=1, keepdims=True)
    return np.log1p(umis / row_sums * 1e4)


# ── raw = RAW COUNTS (the LIANA-relevant fidelity point) ──────────────────────


def test_raw_holds_raw_counts_not_X(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )

    assert adata.raw is not None
    raw = np.asarray(adata.raw.X.todense())
    # .raw is the raw UMI counts exactly (this is what LIANA reads via use_raw=True),
    # NOT the 99.0 placeholder that lived in the source h5ad's X.
    np.testing.assert_array_equal(raw, _UMIS)
    assert not np.allclose(raw, 99.0)


def test_X_is_normalized_log1p_cp10k(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )

    x = np.asarray(adata.X.todense())
    np.testing.assert_allclose(x, _expected_lognorm(_UMIS), rtol=1e-5, atol=1e-5)
    # The normalization actually happened: X differs from the raw counts.
    assert not np.allclose(x, _UMIS)


def test_counts_are_float32(tmp_path):
    # Lossless memory choice: raw UMI counts (integers well within float32's exact
    # range) are carried as float32 so the largest regions (DFC ~7.7e9 nnz) fit in
    # RAM once .raw doubles the matrix. Encodes the dtype contract for the build.
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )
    assert adata.X.dtype == np.float32
    assert adata.raw.X.dtype == np.float32


# ── var / obs structure ───────────────────────────────────────────────────────


def test_var_names_are_gene_symbols(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )
    assert list(adata.var_names) == _SYMBOLS


def test_obs_indexed_by_cell_id_with_joined_labels(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )

    assert list(adata.obs_names) == _CELL_IDS
    assert "supercluster_name" in adata.obs.columns
    assert "donor_id" in adata.obs.columns
    # Labels line up with the parquet, joined by cell_id (order-independent).
    assert list(adata.obs["supercluster_name"]) == _SUPERCLUSTERS
    assert list(adata.obs["donor_id"]) == _DONORS


def test_join_is_by_cell_id_not_position(tmp_path):
    # Shuffle the parquet rows: a correct cell_id join must still line labels up
    # with the h5ad obs order.
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    ann = pd.read_parquet(parquet_path)
    ann_shuffled = ann.iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True)
    ann_shuffled.to_parquet(parquet_path)

    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path),
    )
    assert list(adata.obs["supercluster_name"]) == _SUPERCLUSTERS
    assert list(adata.obs["donor_id"]) == _DONORS


# ── panel subset (matches the ROSMAP gene set) ────────────────────────────────


def test_subset_to_panel_reorders_and_drops_non_panel(tmp_path):
    # h5ad carries the 4 panel genes (shuffled) plus one extra non-panel gene; the
    # panel is a reordered subset. The build must keep exactly the panel genes, in
    # panel order, drop the extra, and reorder .raw to match.
    symbols = ["TGFBR1", "GENE4", "TGFB1", "GENE3", "EXTRA_GENE"]
    umis = np.array(
        [
            [3, 0, 5, 2, 7],
            [1, 1, 0, 0, 7],
            [1, 0, 10, 0, 7],
            [0, 2, 0, 4, 7],
            [1, 1, 1, 1, 7],
            [2, 3, 0, 0, 7],
        ],
        dtype=np.float64,
    )
    h5ad_path, parquet_path = _write_fixture(tmp_path, symbols=symbols, umis=umis)
    panel = ["GENE4", "TGFB1", "GENE3", "TGFBR1"]  # reordered subset, drops EXTRA_GENE
    adata = build_seaad_liana_adata(
        "DFC",
        h5ad_path=h5ad_path,
        parquet_path=parquet_path,
        panel_path=_write_panel(tmp_path, panel),
    )

    assert list(adata.var_names) == panel
    assert adata.n_vars == 4
    assert "EXTRA_GENE" not in list(adata.var_names)
    # .raw columns are the h5ad counts reordered to panel order
    # (GENE4, TGFB1, GENE3, TGFBR1 = source columns 1, 2, 3, 0); EXTRA_GENE dropped.
    expected_raw = umis[:, [1, 2, 3, 0]]
    np.testing.assert_array_equal(np.asarray(adata.raw.X.todense()), expected_raw)


def test_missing_panel_gene_raises(tmp_path):
    # A panel gene absent from the region var index is a hard error: the SEA-AD
    # LIANA input must run on the full ROSMAP panel, never a silent partial.
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    panel = _SYMBOLS + ["ABSENT_GENE"]
    with pytest.raises(ValueError, match="absent from the region var index"):
        build_seaad_liana_adata(
            "DFC",
            h5ad_path=h5ad_path,
            parquet_path=parquet_path,
            panel_path=_write_panel(tmp_path, panel),
        )


def test_duplicate_panel_gene_raises(tmp_path):
    # A duplicated panel symbol would silently emit that gene's column twice and hand
    # LIANA a non-unique var index, so it is a hard error (panel_path is injectable).
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    panel = _SYMBOLS + [_SYMBOLS[0]]  # TGFB1 listed twice
    with pytest.raises(ValueError, match="duplicate gene symbol"):
        build_seaad_liana_adata(
            "DFC",
            h5ad_path=h5ad_path,
            parquet_path=parquet_path,
            panel_path=_write_panel(tmp_path, panel),
        )


# ── join guard ────────────────────────────────────────────────────────────────


def test_missing_cell_id_raises(tmp_path):
    # Any h5ad cell absent from the annotation parquet must raise (strict guard).
    # The panel (= all fixture genes) passes first, so the cell_id join is reached.
    h5ad_path, parquet_path = _write_fixture(tmp_path, drop_last_from_parquet=True)
    with pytest.raises(ValueError, match="join"):
        build_seaad_liana_adata(
            "DFC",
            h5ad_path=h5ad_path,
            parquet_path=parquet_path,
            panel_path=_write_panel(tmp_path),
        )


def test_unknown_region_raises(tmp_path):
    with pytest.raises(ValueError, match="region"):
        build_seaad_liana_adata("NOT_A_REGION")
