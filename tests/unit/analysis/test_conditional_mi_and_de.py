"""Tests for src/analysis/conditional_mi.py and src/analysis/de_resilience.py."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.analysis.conditional_mi import conditional_mi_per_celltype
from src.analysis.de_resilience import _bh_fdr, wilcoxon_de

# ---------- BH-FDR --------------------------------------------------------

def test_bh_fdr_monotone_in_input():
    p = np.array([0.001, 0.01, 0.05, 0.1, 0.5])
    adj = _bh_fdr(p)
    assert (adj <= 1.0).all()
    # Adjusted p should be >= original.
    assert (adj >= p).all()

def test_bh_fdr_alldistinct_simple_case():
    # 5 p-values, BH adjusted.
    p = np.array([0.01, 0.04, 0.05, 0.06, 0.20])
    adj = _bh_fdr(p)
    # Smallest p gets multiplied by n/1 = 5.
    expected_floor = np.array([0.05, 0.10, 0.0833, 0.075, 0.20])
    # We don't check exact (BH uses min over later ranks), just that
    # adjusted values are reasonable.
    assert adj[0] == pytest.approx(0.05, abs=0.01)
    assert (adj <= 1.0).all()

def test_bh_fdr_nan_vector_pins_canonical_equivalence():
    """Pin the de_resilience BH-FDR to the canonical cohort_inference.fdr.bh_fdr
    on a NaN-containing vector.

    de_resilience._bh_fdr was deduplicated to alias the canonical
    ``bh_fdr``. This pins (a) NaN passthrough at the original positions and
    (b) equality with an independent BH computation on the finite subset.
    The tolerance is fp64 machine epsilon, not bit-exact: the two
    implementations multiply ``n * p / rank`` in different operation order,
    so they can differ by one ULP without changing any FDR decision.
    """
    from src.analysis.cohort_inference.fdr import bh_fdr

    p = np.array([0.001, np.nan, 0.01, 0.05, np.nan, 0.1, 0.5])

    # Independent reference: BH on the finite subset, NaN re-inserted.
    finite_mask = np.isfinite(p)
    p_finite = p[finite_mask]
    n = p_finite.size
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    raw = n * ranked / np.arange(1, n + 1, dtype=np.float64)
    adj_sorted = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    adj = np.empty(n, dtype=np.float64)
    adj[order] = adj_sorted
    expected = np.full(p.size, np.nan, dtype=np.float64)
    expected[finite_mask] = adj

    got = _bh_fdr(p)

    # NaN positions preserved exactly.
    assert np.array_equal(np.isnan(got), np.isnan(p))
    # Finite values match the reference and the canonical fn to fp64 epsilon.
    np.testing.assert_allclose(
        got[finite_mask], expected[finite_mask], rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        got, bh_fdr(p), rtol=0, atol=1e-12, equal_nan=True,
    )

def test_bh_fdr_all_nan_returns_all_nan():
    got = _bh_fdr(np.array([np.nan, np.nan, np.nan]))
    assert np.isnan(got).all()
    assert got.size == 3

# ---------- wilcoxon_de --------------------------------------------------

def test_wilcoxon_de_recovers_planted_signal():
    rng = np.random.default_rng(0)
    n = 80
    n_genes = 30
    expr = rng.normal(size=(n, n_genes))
    is_res = np.array([True] * 40 + [False] * 40)
    # Plant strong shifts in genes 5 + 15.
    expr[is_res, 5] += 2.5
    expr[is_res, 15] += 2.5
    df = wilcoxon_de(expr, is_res)
    sig = df[df["padj_fdr"] < 0.05]
    sig_genes = set(sig["gene"].tolist())
    assert "gene_5" in sig_genes
    assert "gene_15" in sig_genes

def test_wilcoxon_de_columns():
    rng = np.random.default_rng(0)
    expr = rng.normal(size=(40, 5))
    is_res = np.array([True] * 20 + [False] * 20)
    df = wilcoxon_de(expr, is_res)
    expected_cols = {
        "gene", "log2_fold_change", "p_value", "padj_fdr",
        "rank_biserial", "n_resilient", "n_vulnerable", "method",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 5

def test_wilcoxon_de_method_label():
    rng = np.random.default_rng(0)
    expr = rng.normal(size=(20, 3))
    is_res = np.array([True] * 10 + [False] * 10)
    df = wilcoxon_de(expr, is_res)
    assert (df["method"] == "wilcoxon").all()

# ---------- deseq2 design-API equivalence --------------------------------

@pytest.mark.slow
def test_deseq2_design_formula_matches_deprecated_design_factors():
    """``design="~condition"`` must give byte-identical results to the
    deprecated ``design_factors="condition"``.

    Guards the migration off the deprecated ``design_factors`` argument: in
    the pinned pydeseq2 both forms resolve ``dds.design`` to ``"~condition"``,
    so the full DE result table (log2FoldChange/stat/pvalue/padj) must match
    exactly. A future pydeseq2 bump that breaks this equivalence fails here
    rather than silently shifting DE outputs.
    """
    import warnings as _warnings

    pytest.importorskip("pydeseq2")
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    rng = np.random.default_rng(0)
    n_subj, n_gene = 16, 12
    counts = rng.integers(5, 200, size=(n_subj, n_gene))
    is_res = np.zeros(n_subj, dtype=bool)
    is_res[:8] = True
    metadata = pd.DataFrame(
        {"condition": np.where(is_res, "resilient", "vulnerable")},
        index=[f"S{i:04d}" for i in range(n_subj)],
    )
    counts_df = pd.DataFrame(
        counts, index=metadata.index, columns=[f"g{j}" for j in range(n_gene)],
    )

    def _run(design_kwargs: dict) -> pd.DataFrame:
        inference = DefaultInference(n_cpus=2)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            dds = DeseqDataSet(
                counts=counts_df, metadata=metadata, inference=inference,
                refit_cooks=True, quiet=True, **design_kwargs,
            )
            dds.deseq2()
            st = DeseqStats(
                dds, contrast=["condition", "resilient", "vulnerable"],
                inference=inference, quiet=True, independent_filter=True,
            )
            st.summary()
        return st.results_df.copy()

    old = _run({"design_factors": "condition"})
    new = _run({"design": "~condition"})
    for col in ("log2FoldChange", "stat", "pvalue", "padj"):
        assert np.array_equal(
            old[col].to_numpy(), new[col].to_numpy(), equal_nan=True
        ), f"design-API divergence in {col}"

# ---------- conditional_mi -----------------------------------------------

def test_cmi_emits_one_entry_per_cell_type():
    rng = np.random.default_rng(0)
    n = 100
    n_ct = 4
    expr = rng.normal(size=(n, n_ct))
    y = rng.normal(size=n)
    z = rng.normal(size=(n, 2))
    out = conditional_mi_per_celltype(expr, y, z)
    assert len(out["per_cell_type"]) == n_ct

def test_cmi_delta_drops_when_signal_is_in_pathology():
    """If Y depends only on Z, residualizing Z out of X should largely kill MI(X, Y)."""
    rng = np.random.default_rng(0)
    n = 400
    z = rng.normal(size=(n, 1))
    x = z[:, 0] + 0.3 * rng.normal(size=n)
    y = z[:, 0] + 0.3 * rng.normal(size=n)
    expr = x.reshape(-1, 1)
    out = conditional_mi_per_celltype(expr, y, z, n_neighbors=5)
    entry = out["per_cell_type"][0]
    # Conditional MI should be substantially (≥ 50%) smaller than unconditional
    # when the only X→Y dependence flows through Z.
    assert entry["conditional_mi_given_pathology"] < 0.5 * entry["unconditional_mi"]

def test_cmi_n_jobs_parallel_matches_serial():
    """Parallel KSG (n_jobs>1) must yield identical per-CT MI to n_jobs=1.

    KSG is deterministic under a fixed seed, so joblib parallelism over
    cell types must not change values — only wall clock.
    """
    rng = np.random.default_rng(0)
    n = 100
    n_ct = 4
    expr = rng.normal(size=(n, n_ct))
    y = rng.normal(size=n)
    z = rng.normal(size=(n, 2))
    out_serial = conditional_mi_per_celltype(expr, y, z, n_jobs=1)
    out_parallel = conditional_mi_per_celltype(expr, y, z, n_jobs=2)
    assert len(out_serial["per_cell_type"]) == len(out_parallel["per_cell_type"])
    for a, b in zip(out_serial["per_cell_type"], out_parallel["per_cell_type"]):
        assert a["cell_type"] == b["cell_type"]
        assert a["unconditional_mi"] == pytest.approx(b["unconditional_mi"])
        assert a["conditional_mi_given_pathology"] == pytest.approx(b["conditional_mi_given_pathology"])
        assert a["n_used"] == b["n_used"]

def test_cmi_handles_nan_subjects():
    rng = np.random.default_rng(0)
    n = 100
    expr = rng.normal(size=(n, 2))
    y = rng.normal(size=n)
    z = rng.normal(size=(n, 1))
    expr[::10, 0] = np.nan  # 10 NaN subjects in CT 0
    out = conditional_mi_per_celltype(expr, y, z)
    assert out["per_cell_type"][0]["n_used"] == 90  # 100 - 10 NaN
    assert out["per_cell_type"][1]["n_used"] == 100  # CT 1 unaffected

def test_cmi_linear_residualizer_matches_sklearn_linear_regression():
    """F1: hat-matrix-based linear residualization is algebraically identical
    to sklearn.LinearRegression().fit(Z, X).predict(Z), agreeing to within
    fp64 reassociation rather than exactly.

    Pinned at rtol=1e-12, atol=1e-10, and asserted on the residual matrix.
    """
    from sklearn.linear_model import LinearRegression

    from src.analysis.conditional_mi import (
        _apply_linear_residualizer,
        _build_linear_residualizer,
    )

    rng = np.random.default_rng(123)
    n, n_x, n_z = 200, 11, 3
    X = rng.standard_normal(size=(n, n_x))
    Z = rng.standard_normal(size=(n, n_z))

    # Reference: sklearn per-column OLS.
    lr = LinearRegression()
    lr.fit(Z, X)
    sklearn_resid = X - lr.predict(Z)

    # F1 path: hat-matrix once, applied to X.
    Z_c, pinv_Z_c = _build_linear_residualizer(Z)
    fast_resid = _apply_linear_residualizer(X, Z_c, pinv_Z_c)

    np.testing.assert_allclose(sklearn_resid, fast_resid, rtol=1e-12, atol=1e-10)

class _PidStampingWorker:
    """Delegates to the real per-cell-type worker and records who ran it.

    Holds the wrapped callable directly rather than re-importing it, so the
    delegation is unaffected by the monkeypatch that installs this wrapper.
    """

    def __init__(self, real):
        self._real = real

    def __call__(self, *args, **kwargs):
        entry = self._real(*args, **kwargs)
        entry["_worker_pid"] = os.getpid()
        return entry


def test_cmi_parallel_path_dispatches_to_worker_processes(monkeypatch):
    """The n_jobs>1 path must execute cell types in separate processes.

    Per-cell-type KSG work is CPU-bound Python that holds the GIL, so a thread
    pool would serialise it and n_jobs would buy nothing. Asserts the observable
    property (a distinct OS process ran each task) rather than the spelling of
    the backend argument.
    """
    from src.analysis import conditional_mi as cmi_mod

    monkeypatch.setattr(
        cmi_mod, "_cmi_one_ct", _PidStampingWorker(cmi_mod._cmi_one_ct),
    )
    rng = np.random.default_rng(0)
    n, n_ct = 60, 4
    expr = rng.normal(size=(n, n_ct))
    y = rng.normal(size=n)
    z = rng.normal(size=(n, 2))
    out = conditional_mi_per_celltype(expr, y, z, n_jobs=2)
    pids = {e["_worker_pid"] for e in out["per_cell_type"]}
    assert len(out["per_cell_type"]) == n_ct
    assert pids, "no cell types were dispatched"
    assert os.getpid() not in pids, (
        f"parallel path ran in the calling process (pids={pids}); "
        "the backend is thread-based, so the cell types are serialised"
    )


def test_cmi_serial_matches_parallel_numerically():
    """F2: the parallel backend yields identical numerics to the serial path.

    KSG is deterministic under a fixed RNG seed and each cell type is computed
    independently, so the executor cannot re-associate anything: bit equality
    is the right bar here, not a tolerance.
    """
    rng = np.random.default_rng(0)
    n, n_ct = 80, 5
    expr = rng.normal(size=(n, n_ct))
    y = rng.normal(size=n)
    z = rng.normal(size=(n, 2))
    out_serial = conditional_mi_per_celltype(expr, y, z, n_jobs=1)
    out_parallel = conditional_mi_per_celltype(expr, y, z, n_jobs=4)
    for a, b in zip(out_serial["per_cell_type"], out_parallel["per_cell_type"]):
        assert a["unconditional_mi"] == b["unconditional_mi"]
        assert a["conditional_mi_given_pathology"] == b["conditional_mi_given_pathology"]
