"""Unit tests for the pure/IO helpers of ``reannotate_seaad.py``.

These are synthetic and runner-free: no real SEA-AD h5ad and no MapMyCells run.
The load-bearing fidelity test builds a tiny AnnData whose ``X`` is normalized and
whose ``layers['UMIs']`` holds distinct raw integer counts, then proves
``build_query_h5ad`` produces a query whose ``X`` is the RAW UMIs (not the
normalized X) with ENSG ``var_names`` and barcode ``obs_names``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "reannotate_seaad.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("reannotate_seaad", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reannotate_seaad"] = module
    spec.loader.exec_module(module)
    return module


_MODULE = _load_module()
build_query_h5ad = _MODULE.build_query_h5ad
join_annotation = _MODULE.join_annotation
summarize_annotation = _MODULE.summarize_annotation
_count_comment_lines = _MODULE._count_comment_lines
SUBSTRATE_SUPERCLUSTERS = _MODULE.SUBSTRATE_SUPERCLUSTERS


def _write_source_h5ad(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Write a synthetic SEA-AD-shaped source: normalized X + raw UMIs layer.

    Returns ``(umis_dense, ensg, barcodes)`` for assertions.
    """
    n_obs, n_var = 6, 5
    rng = np.random.default_rng(0)

    # Raw integer counts (what the runner must ultimately annotate).
    umis_dense = rng.integers(0, 9, size=(n_obs, n_var)).astype("float64")
    # Distinct normalized X (log1p of a CPM-like scaling): non-integer floats.
    norm_dense = np.log1p(umis_dense / (umis_dense.sum(axis=1, keepdims=True) + 1) * 1e4)

    ensg = [f"ENSG0000000000{i}" for i in range(n_var)]
    symbols = [f"GENE{i}" for i in range(n_var)]
    barcodes = [f"BC-{i}" for i in range(n_obs)]

    var = pd.DataFrame({"gene_ids": ensg}, index=pd.Index(symbols, name="index"))
    obs = pd.DataFrame(index=pd.Index(barcodes, name="exp_component_name"))
    adata = anndata.AnnData(
        X=sp.csr_matrix(norm_dense),
        obs=obs,
        var=var,
        layers={"UMIs": sp.csr_matrix(umis_dense)},
    )
    adata.write_h5ad(path)
    return umis_dense, ensg, barcodes


def test_build_query_h5ad_uses_umis_and_ensg(tmp_path):
    src = tmp_path / "source.h5ad"
    dst = tmp_path / "query.h5ad"
    umis_dense, ensg, barcodes = _write_source_h5ad(src)

    info = build_query_h5ad(src, dst)
    assert info == {"n_obs": 6, "n_var": 5, "n_ensg": 5}

    built = anndata.read_h5ad(dst)
    x_built = built.X.toarray() if sp.issparse(built.X) else np.asarray(built.X)

    # X is the RAW UMIs matrix (integers), NOT the normalized X.
    np.testing.assert_array_equal(x_built, umis_dense)
    assert np.allclose(x_built, np.rint(x_built))
    # var_names are the ENSG ids (from gene_ids), not the gene symbols.
    assert list(built.var_names) == ensg
    # obs_names are the source barcodes.
    assert list(built.obs_names) == barcodes


def test_count_comment_lines_ignores_hash_in_cell_id(tmp_path):
    # cell_ids can contain '#'; the counter must key on a LEADING '#' only.
    csv = tmp_path / "out.csv"
    csv.write_text(
        "# metadata = output.json\n"
        "# taxonomy hierarchy = [...]\n"
        "# readable taxonomy hierarchy = [...]\n"
        "# algorithm: 'hierarchical'; version: 1.6.1\n"
        "cell_id,supercluster_name\n"
        "231019KelA_PHC1#AAACAGCC-1,Microglia\n"
        "sampleX#BC2-1,Astrocyte\n"
    )

    n = _count_comment_lines(csv)
    assert n == 4

    frame = pd.read_csv(csv, skiprows=n)
    assert list(frame["cell_id"]) == [
        "231019KelA_PHC1#AAACAGCC-1",
        "sampleX#BC2-1",
    ]
    assert list(frame["supercluster_name"]) == ["Microglia", "Astrocyte"]


def test_compact_join_and_summary():
    ult = "Upper-layer intratelencephalic"
    mge = "MGE interneuron"
    # 5 nuclei across 2 donors; 4 are substrate CTs, 1 is a non-substrate CT.
    assigned = pd.DataFrame(
        {
            "supercluster_name": [ult, ult, mge, "Astrocyte", mge],
            "supercluster_bootstrapping_probability": [0.9, 0.8, 0.7, 1.0, 0.6],
            "cluster_name": ["ULIT_1", "ULIT_2", "MGE_1", "Astro_1", "MGE_2"],
            "subcluster_name": ["a", "b", "c", "d", "e"],
        },
        index=pd.Index([f"BC-{i}" for i in range(5)], name="cell_id"),
    )
    # native indexed by cell_id, deliberately in a DIFFERENT order to prove the
    # join is on cell_id, not positional.
    native = pd.DataFrame(
        {
            "donor_id": ["D2", "D1", "D1", "D1", "D2"],
            "native_subclass": ["s4", "s0", "s1", "s2", "s3"],
            "native_supertype": ["t4", "t0", "t1", "t2", "t3"],
            "native_class": ["c4", "c0", "c1", "c2", "c3"],
        },
        index=pd.Index([f"BC-{i}" for i in (4, 0, 1, 2, 3)], name="cell_id"),
    )

    table = join_annotation(assigned, native)

    assert list(table.columns) == _MODULE._PARQUET_COLUMNS
    assert len(table) == 5
    # Join fidelity: BC-4's native row (from the shuffled frame) is D2 / s4, and
    # its assigned supercluster is MGE. The join is on cell_id, not position.
    row4 = table.set_index("cell_id").loc["BC-4"]
    assert row4["donor_id"] == "D2"
    assert row4["native_subclass"] == "s4"
    assert row4["supercluster_name"] == mge

    summary = summarize_annotation(table, region="DFC")
    assert summary["region"] == "DFC"
    assert summary["n_nuclei"] == 5
    assert summary["n_donors"] == 2
    # Substrate counts: ULT=2, MGE=2, all other substrate CTs=0; Astrocyte is
    # not a substrate CT and does not appear.
    assert summary["substrate_supercluster_counts"][ult] == 2
    assert summary["substrate_supercluster_counts"][mge] == 2
    for ct in SUBSTRATE_SUPERCLUSTERS:
        if ct not in (ult, mge):
            assert summary["substrate_supercluster_counts"][ct] == 0
    assert "Astrocyte" not in summary["substrate_supercluster_counts"]

    # Per-donor x substrate-CT matrix. D1: BC-0(ULT), BC-1(ULT), BC-2(MGE) ->
    # ULT=2, MGE=1. D2: BC-3(Astro, non-substrate), BC-4(MGE) -> ULT=0, MGE=1.
    mat = summary["per_donor_substrate_ct_matrix"]
    assert set(mat.keys()) == {"D1", "D2"}
    assert mat["D1"][ult] == 2
    assert mat["D1"][mge] == 1
    assert mat["D2"][ult] == 0
    assert mat["D2"][mge] == 1
    # Every donor row carries all substrate CTs as keys.
    for donor in mat:
        assert set(mat[donor].keys()) == set(SUBSTRATE_SUPERCLUSTERS)

    assert summary["mean_supercluster_bootstrapping_probability"] == float(
        np.mean([0.9, 0.8, 0.7, 1.0, 0.6])
    )
    assert summary["median_supercluster_bootstrapping_probability"] == float(
        np.median([0.9, 0.8, 0.7, 1.0, 0.6])
    )
