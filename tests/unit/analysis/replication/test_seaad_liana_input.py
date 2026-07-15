"""Unit tests for ``seaad_liana_input.build_seaad_liana_adata`` (whole-model Task 0.4).

Synthetic + real-data-free (no SEA-AD h5ad, no GPU, no real LIANA run). A tiny
anndata-written h5ad supplies ``layers['UMIs']`` = raw counts and an ``X`` set to a
DISTINCT placeholder so the assertions prove the builder reads UMIs, never X. The
builder must faithfully mirror ``merge_adata.py`` lines 229-232: ``adata.raw =
adata.copy()`` (RAW COUNTS, the matrix LIANA reads via ``use_raw=True``) then
``sc.pp.normalize_total(target_sum=1e4)`` + ``sc.pp.log1p`` on ``.X`` (structural
parity only). ``var_names`` are gene SYMBOLS (CellChatDB matches symbols), ``obs``
is indexed by cell_id (= the h5ad ``exp_component_name`` index) with the joined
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
_DONORS = ["D1", "D1", "D1", "D2", "D2", "D2"]
_SUPERCLUSTERS = [CELL_TYPE_ORDER[i] for i in (0, 1, 0, 2, 1, 2)]


def _write_fixture(tmp_path: Path, *, drop_last_from_parquet: bool = False):
    """Write a tiny SEA-AD-shaped h5ad + re-annotation parquet.

    The h5ad mirrors the real SEA-AD layout: obs index name ``exp_component_name``
    (= cell_id), var index = gene symbols, ``layers['UMIs']`` = raw counts, and an
    ``X`` deliberately set to 99.0 everywhere (a value the raw counts never take)
    so any assertion that reads the true counts proves UMIs (not X) was used.
    """
    x_placeholder = np.full_like(_UMIS, 99.0)
    adata = ad.AnnData(
        X=sp.csr_matrix(x_placeholder),
        obs=pd.DataFrame(
            {"Donor ID": _DONORS},
            index=pd.Index(_CELL_IDS, name="exp_component_name"),
        ),
        var=pd.DataFrame(index=pd.Index(_SYMBOLS, name="index")),
        layers={"UMIs": sp.csr_matrix(_UMIS)},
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
    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)

    assert adata.raw is not None
    raw = np.asarray(adata.raw.X.todense())
    # .raw is the raw UMI counts exactly (this is what LIANA reads via use_raw=True),
    # NOT the 99.0 placeholder that lived in the source h5ad's X.
    np.testing.assert_array_equal(raw, _UMIS)
    assert not np.allclose(raw, 99.0)


def test_X_is_normalized_log1p_cp10k(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)

    x = np.asarray(adata.X.todense())
    np.testing.assert_allclose(x, _expected_lognorm(_UMIS), rtol=1e-5, atol=1e-5)
    # The normalization actually happened: X differs from the raw counts.
    assert not np.allclose(x, _UMIS)


def test_counts_are_float32(tmp_path):
    # Lossless memory choice: raw UMI counts (integers well within float32's exact
    # range) are carried as float32 so the largest regions (DFC ~7.7e9 nnz) fit in
    # RAM once .raw doubles the matrix. Encodes the dtype contract for the build.
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)
    assert adata.X.dtype == np.float32
    assert adata.raw.X.dtype == np.float32


# ── var / obs structure ───────────────────────────────────────────────────────


def test_var_names_are_gene_symbols(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)
    assert list(adata.var_names) == _SYMBOLS


def test_obs_indexed_by_cell_id_with_joined_labels(tmp_path):
    h5ad_path, parquet_path = _write_fixture(tmp_path)
    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)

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

    adata = build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)
    assert list(adata.obs["supercluster_name"]) == _SUPERCLUSTERS
    assert list(adata.obs["donor_id"]) == _DONORS


# ── join guard ────────────────────────────────────────────────────────────────


def test_missing_cell_id_raises(tmp_path):
    # Any h5ad cell absent from the annotation parquet must raise (strict guard).
    h5ad_path, parquet_path = _write_fixture(tmp_path, drop_last_from_parquet=True)
    with pytest.raises(ValueError, match="join"):
        build_seaad_liana_adata("DFC", h5ad_path=h5ad_path, parquet_path=parquet_path)


def test_unknown_region_raises(tmp_path):
    with pytest.raises(ValueError, match="region"):
        build_seaad_liana_adata("NOT_A_REGION")
