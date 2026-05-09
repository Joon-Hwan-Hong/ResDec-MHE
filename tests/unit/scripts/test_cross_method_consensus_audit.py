"""Unit tests for ``scripts/resdec_mhe/resilience_ops/cross_method_consensus_audit.py``.

Each test builds a tiny synthetic manifest + per-method CSVs in ``tmp_path`` and
exercises one stage of the audit pipeline through the script's exported helpers
(``load_method_p_z_matrix``, ``run_aggregator_dispatch``, ``run_pairwise``,
``run_visualization`` orchestrated by ``main()``). Real-data execution is out of
scope; Tier-B recontrast for the 5 new Tier-C NPZs runs separately.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops"
    / "cross_method_consensus_audit.py"
)


@pytest.fixture
def mod():
    """Import the script under a stable module name (function scope).

    Function scope (default) keeps each test from leaking module-level state
    such as cached manifest queries or argparse defaults.
    """
    spec = importlib.util.spec_from_file_location(
        "cross_method_consensus_audit", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["cross_method_consensus_audit"] = module
    spec.loader.exec_module(module)
    return module


def _write_method_csv(
    path: Path,
    cell_types: list[str],
    genes: list[str],
    *,
    p_col: str = "p",
    seed: int = 0,
    include_effect_sign: bool = True,
) -> None:
    """Write a synthetic per-(CT, gene) CSV at ``path`` with the named p-column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for ct in cell_types:
        for g in genes:
            row = {
                "cell_type": ct,
                "gene": g,
                p_col: float(rng.uniform(0.001, 0.999)),
                "effect_size": float(rng.normal(0, 1)),
            }
            if include_effect_sign:
                row["effect_sign"] = float(np.sign(rng.normal(0, 1)) or 1.0)
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_manifest(
    tmp_path: Path,
    splitter: str = "BOCANCEA",
    model_target: str = "canonical",
    *,
    n_tier_a_methods: int = 2,
    n_tier_b_methods: int = 2,
    cell_types: list[str] | None = None,
    genes: list[str] | None = None,
) -> tuple[Path, list[str]]:
    """Build a synthetic manifest + on-disk per-(CT, gene) CSVs.

    Returns ``(manifest_path, method_names)``. Tier-A methods write
    ``per_ct_gene.csv`` with column ``p``; Tier-B methods write
    ``dge_wilcoxon.csv`` with column ``p_wilcoxon`` (matching real
    ``src.analysis.differential.wilcoxon_per_gene`` outputs).
    """
    cell_types = cell_types or ["CT_A", "CT_B", "CT_C"]
    genes = genes or [f"G{i}" for i in range(5)]
    manifest_path = tmp_path / "manifest.json"

    records: list[dict] = []
    method_names: list[str] = []

    # Tier-A methods
    tier_a_pool = [
        "interaction_term_de", "formal_mediation", "quantile_regression",
        "gcm_independence", "mmd_permutation", "causal_forest",
        "bayesian_hierarchical", "per_gene_cmi",
    ]
    for i in range(n_tier_a_methods):
        method = tier_a_pool[i]
        out = tmp_path / "cohort_inference" / method / "per_ct_gene.csv"
        _write_method_csv(out, cell_types, genes, p_col="p", seed=10 + i,
                          include_effect_sign=True)
        records.append({
            "tier": "cohort_inference",
            "method": method,
            "file_type": "per_ct_gene",
            "path": str(out),
            "config_hash": f"hash_a{i}",
            "produced_at": "2026-05-08T00:00:00+00:00",
            "git_sha": "deadbeef",
            "splitter": None,
            "model_target": None,
            "size_bytes": out.stat().st_size,
            "row_count": len(cell_types) * len(genes),
            "runtime_sec": None,
            "deps": {},
            "lit_citations": [],
        })
        method_names.append(method)

    # Tier-B methods (dge_wilcoxon outputs, with column p_wilcoxon — must be
    # supported by the loader).
    tier_b_pool = ["captum_ig", "gradient_shap", "smoothgrad", "attnlrp"]
    for i in range(n_tier_b_methods):
        method = tier_b_pool[i]
        out = (
            tmp_path / "subject_definition_recontrast" / splitter
            / model_target / method / "dge_wilcoxon.csv"
        )
        _write_method_csv(out, cell_types, genes, p_col="p_wilcoxon",
                          seed=20 + i, include_effect_sign=False)
        records.append({
            "tier": "subject_definition_recontrast",
            "method": method,
            "file_type": "dge_wilcoxon",
            "path": str(out),
            "config_hash": f"hash_b{i}",
            "produced_at": "2026-05-08T00:00:00+00:00",
            "git_sha": "deadbeef",
            "splitter": splitter,
            "model_target": model_target,
            "size_bytes": out.stat().st_size,
            "row_count": len(cell_types) * len(genes),
            "runtime_sec": None,
            "deps": {},
            "lit_citations": [],
        })
        method_names.append(method)

    manifest_path.write_text(json.dumps({"records": records}, indent=2))
    return manifest_path, method_names


# ---------------------------------------------------------------------------
# Test 1: synthetic manifest -> loader returns expected shapes
# ---------------------------------------------------------------------------


def test_load_method_p_z_matrix_synthetic(mod, tmp_path):
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(4)]
    manifest_path, method_names = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    key_df, p_matrix, sign_matrix, names = mod.load_method_p_z_matrix(
        splitter="BOCANCEA", model_target="canonical",
        manifest_path=manifest_path,
    )
    n_cells = len(cell_types) * len(genes)
    n_methods = len(method_names)
    assert p_matrix.shape == (n_cells, n_methods)
    assert sign_matrix.shape == (n_cells, n_methods)
    assert names == method_names
    # key_df also carries n_methods_used now (per-(CT, gene) coverage tracker).
    assert {"cell_type", "gene", "n_methods_used"}.issubset(key_df.columns)
    assert len(key_df) == n_cells
    # No NaNs because all (CT, gene) pairs are emitted by every method.
    assert not np.isnan(p_matrix).any()
    # Sign defaults to +1 for methods without an effect_sign column.
    # Tier-B methods (i >= n_tier_a_methods) use default +1.
    assert np.all(sign_matrix[:, 2:] == 1.0)
    # n_methods_used == n_methods because every method emits every cell.
    assert (key_df["n_methods_used"].to_numpy() == n_methods).all()


# ---------------------------------------------------------------------------
# Test 2: loader rejects CSVs missing the required p-column
# ---------------------------------------------------------------------------


def test_load_method_p_z_matrix_missing_p_column_raises(mod, tmp_path):
    """A method CSV without ``p`` or ``p_wilcoxon`` must raise ``ValueError``."""
    out = tmp_path / "cohort_inference" / "bad_method" / "per_ct_gene.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "cell_type": ["CT_A", "CT_B"],
        "gene": ["G1", "G2"],
        "effect_size": [0.1, 0.2],
        # No 'p' or 'p_wilcoxon' column.
    }).to_csv(out, index=False)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"records": [{
        "tier": "cohort_inference", "method": "bad_method",
        "file_type": "per_ct_gene", "path": str(out),
        "config_hash": "h", "produced_at": "t", "git_sha": "s",
        "splitter": None, "model_target": None,
    }]}))
    with pytest.raises(ValueError, match="missing required columns"):
        mod.load_method_p_z_matrix(
            splitter="BOCANCEA", model_target="canonical",
            manifest_path=manifest_path,
        )


# ---------------------------------------------------------------------------
# Test 3: aggregator dispatch writes 6 CSVs
# ---------------------------------------------------------------------------


def test_aggregator_dispatch_writes_six_csvs(mod, tmp_path):
    """End-to-end: 4 fake methods × 100 cells -> 6 aggregator CSVs in aggregator/."""
    cell_types = [f"CT_{c}" for c in "ABCD"]
    genes = [f"G{i}" for i in range(25)]  # 4 * 25 = 100 cells
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    agg_dir = out_dir / "aggregator"
    expected = {
        "cct_consensus", "rra_consensus", "ebm_consensus",
        "minp_consensus", "mcm_consensus", "hmp_consensus",
    }
    found = {p.stem for p in agg_dir.glob("*.csv")}
    assert expected <= found, f"missing: {expected - found}"
    # Parquet siblings also expected per plan spec.
    found_pq = {p.stem for p in agg_dir.glob("*.parquet")}
    assert expected <= found_pq, f"missing parquet: {expected - found_pq}"


# ---------------------------------------------------------------------------
# Test 4: aggregator CSVs include Storey q + 3-threshold sig columns
# ---------------------------------------------------------------------------


def test_storey_q_in_consensus_output(mod, tmp_path):
    cell_types = [f"CT_{c}" for c in "AB"]
    genes = [f"G{i}" for i in range(10)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    for agg in ("cct", "rra", "ebm", "minp", "mcm", "hmp"):
        df = pd.read_csv(out_dir / "aggregator" / f"{agg}_consensus.csv")
        for col in (
            f"{agg}_p", f"{agg}_q_storey",
            f"{agg}_lenient_sig", f"{agg}_moderate_sig", f"{agg}_strict_sig",
        ):
            assert col in df.columns, f"{agg} missing {col}"
        # 3-threshold sig columns must be boolean / integer 0-1.
        for col in (
            f"{agg}_lenient_sig", f"{agg}_moderate_sig", f"{agg}_strict_sig",
        ):
            assert df[col].dtype in (np.bool_, bool, np.int64, np.int32, int) or (
                set(df[col].unique()) <= {0, 1, True, False}
            )


# ---------------------------------------------------------------------------
# Test 5: pairwise Spearman matrix shape
# ---------------------------------------------------------------------------


def test_pairwise_spearman_shape(mod, tmp_path):
    cell_types = [f"CT_{c}" for c in "ABC"]
    genes = [f"G{i}" for i in range(8)]
    manifest_path, method_names = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    spearman_csv = out_dir / "pairwise_correlation" / "spearman_BOCANCEA_canonical.csv"
    assert spearman_csv.is_file()
    df = pd.read_csv(spearman_csv, index_col=0)
    n_methods = len(method_names)
    assert df.shape == (n_methods, n_methods)
    # Diagonal = 1 (self-correlation).
    np.testing.assert_allclose(np.diag(df.to_numpy()), np.ones(n_methods), atol=1e-9)


# ---------------------------------------------------------------------------
# Test 6: top-N consensus table shape + columns
# ---------------------------------------------------------------------------


def test_top_n_consensus_table_shape(mod, tmp_path):
    cell_types = [f"CT_{c}" for c in "ABCDE"]
    genes = [f"G{i}" for i in range(20)]  # 5 * 20 = 100 cells; top-N of 50 fits
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--top-n", "50",
    ])
    assert rc == 0
    table_csv = out_dir / "visualization" / "top_n_consensus_table.csv"
    assert table_csv.is_file()
    df = pd.read_csv(table_csv)
    assert len(df) == 50
    for col in ("cell_type", "gene", "cct_q_storey", "rra_q_storey",
                "consensus_score"):
        assert col in df.columns, f"missing {col} in top-N table"


# ---------------------------------------------------------------------------
# Test 7: summary.json has the keys gate_manuscript expects
# ---------------------------------------------------------------------------


def test_summary_json_keys(mod, tmp_path):
    cell_types = [f"CT_{c}" for c in "AB"]
    genes = [f"G{i}" for i in range(5)]
    manifest_path, method_names = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text())
    for key in ("headline_consensus_top_n", "n_methods", "n_splitters"):
        assert key in summary, f"summary.json missing key: {key}"
    assert summary["n_methods"] == len(method_names)
    assert summary["n_splitters"] >= 1
    # provenance.json sibling expected per plan spec.
    assert (out_dir / "provenance.json").is_file()


# ---------------------------------------------------------------------------
# Bonus tests: family heatmap + RRHO + visualization PNGs (gate_d_audit)
# ---------------------------------------------------------------------------


def test_family_heatmap_csv_present(mod, tmp_path):
    """Per-method-family consensus heatmap CSV must be written."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(5)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert (out_dir / "visualization" / "family_consensus_heatmap.csv").is_file()


def test_rrho_csv_present(mod, tmp_path):
    """RRHO method-pair CSV must be written under pairwise_correlation/."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(5)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    rrhos = list((out_dir / "pairwise_correlation").glob("rrho_*.csv"))
    assert rrhos, "no rrho_*.csv produced"


def test_gate_d_required_pngs_present(mod, tmp_path):
    """``verify_acceptance.gate_d_audit`` requires both viz PNGs to exist."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(5)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    for fig in ("family_consensus_heatmap.png", "top_n_consensus_table.png"):
        assert (out_dir / "visualization" / fig).is_file(), f"missing {fig}"


# ---------------------------------------------------------------------------
# Multi-pair / accumulation / idempotency tests (bug-fix coverage)
# ---------------------------------------------------------------------------


def _make_multi_pair_manifest(
    tmp_path: Path,
    pairs: list[tuple[str, str]],
    *,
    n_tier_a_methods: int = 2,
    n_tier_b_methods: int = 2,
    cell_types: list[str] | None = None,
    genes: list[str] | None = None,
) -> tuple[Path, list[str]]:
    """Build a synthetic manifest spanning multiple ``(splitter, model_target)``
    pairs.

    Tier-A records are emitted ONCE (they are not splitter-conditioned). For
    every pair, a Tier-B ``dge_wilcoxon.csv`` is emitted under
    ``subject_definition_recontrast/{splitter}/{model_target}/{method}/``.
    """
    cell_types = cell_types or ["CT_A", "CT_B"]
    genes = genes or [f"G{i}" for i in range(4)]
    manifest_path = tmp_path / "manifest.json"

    records: list[dict] = []
    method_names: list[str] = []

    tier_a_pool = [
        "interaction_term_de", "formal_mediation", "quantile_regression",
        "gcm_independence", "mmd_permutation", "causal_forest",
        "bayesian_hierarchical", "per_gene_cmi",
    ]
    for i in range(n_tier_a_methods):
        method = tier_a_pool[i]
        out = tmp_path / "cohort_inference" / method / "per_ct_gene.csv"
        _write_method_csv(out, cell_types, genes, p_col="p", seed=10 + i,
                          include_effect_sign=True)
        records.append({
            "tier": "cohort_inference",
            "method": method,
            "file_type": "per_ct_gene",
            "path": str(out),
            "config_hash": f"hash_a{i}",
            "produced_at": "2026-05-08T00:00:00+00:00",
            "git_sha": "deadbeef",
            "splitter": None,
            "model_target": None,
            "size_bytes": out.stat().st_size,
            "row_count": len(cell_types) * len(genes),
            "runtime_sec": None,
            "deps": {},
            "lit_citations": [],
        })
        method_names.append(method)

    tier_b_pool = ["captum_ig", "gradient_shap", "smoothgrad", "attnlrp"]
    for splitter, model_target in pairs:
        for i in range(n_tier_b_methods):
            method = tier_b_pool[i]
            out = (
                tmp_path / "subject_definition_recontrast" / splitter
                / model_target / method / "dge_wilcoxon.csv"
            )
            _write_method_csv(
                out, cell_types, genes, p_col="p_wilcoxon",
                seed=20 + i + abs(hash((splitter, model_target))) % 1000,
                include_effect_sign=False,
            )
            records.append({
                "tier": "subject_definition_recontrast",
                "method": method,
                "file_type": "dge_wilcoxon",
                "path": str(out),
                "config_hash": f"hash_b_{splitter}_{model_target}_{i}",
                "produced_at": "2026-05-08T00:00:00+00:00",
                "git_sha": "deadbeef",
                "splitter": splitter,
                "model_target": model_target,
                "size_bytes": out.stat().st_size,
                "row_count": len(cell_types) * len(genes),
                "runtime_sec": None,
                "deps": {},
                "lit_citations": [],
            })

    manifest_path.write_text(json.dumps({"records": records}, indent=2))
    return manifest_path, method_names


def test_aggregator_csvs_concatenate_across_iterations(mod, tmp_path):
    """When the audit iterates 2 (splitter, model_target) pairs, every
    aggregator CSV must contain rows from BOTH pairs (i.e. ``2 * n_cells``
    rows total) — not just the LAST pair.

    Uses a 100-cell fixture so the ECDF-cov estimator inside EBM is stable
    (small N <= 10 produces degenerate cov matrices that violate
    ``var(chi^2) > 0`` and abort the whole pair).
    """
    cell_types = [f"CT_{c}" for c in "ABCDE"]
    genes = [f"G{i}" for i in range(20)]  # 5 * 20 = 100 cells per pair
    n_cells = len(cell_types) * len(genes)
    pairs = [("BOCANCEA", "canonical"), ("CANRES", "gpath_only")]
    manifest_path, _ = _make_multi_pair_manifest(
        tmp_path, pairs=pairs,
        n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    for agg in ("cct", "rra", "ebm", "minp", "mcm", "hmp"):
        csv_path = out_dir / "aggregator" / f"{agg}_consensus.csv"
        assert csv_path.is_file(), f"{csv_path} missing"
        df = pd.read_csv(csv_path)
        assert len(df) == 2 * n_cells, (
            f"{agg}_consensus.csv has {len(df)} rows, expected {2 * n_cells} "
            f"(2 pairs * {n_cells} cells)"
        )
        # Both splitters must appear in the concatenated CSV.
        splitters_seen = set(df["splitter"].unique())
        assert splitters_seen == {"BOCANCEA", "CANRES"}, (
            f"{agg}: splitter values = {splitters_seen}, "
            "expected both BOCANCEA and CANRES"
        )
        model_targets_seen = set(df["model_target"].unique())
        assert model_targets_seen == {"canonical", "gpath_only"}, (
            f"{agg}: model_target values = {model_targets_seen}"
        )


def test_summary_json_always_written_with_errors_field(mod, tmp_path,
                                                       monkeypatch):
    """When a per-pair iteration crashes, the audit must still write
    ``summary.json`` + ``provenance.json`` and record the failure under an
    ``errors`` key in summary.json."""
    cell_types = ["CT_A"]
    genes = [f"G{i}" for i in range(3)]
    pairs = [("BOCANCEA", "canonical"), ("CANRES", "gpath_only")]
    manifest_path, _ = _make_multi_pair_manifest(
        tmp_path, pairs=pairs,
        n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )

    real_process = mod._process_one_pair

    def crashing_process(splitter, model_target, **kwargs):
        if splitter == "CANRES":
            raise RuntimeError("synthetic crash for testing")
        return real_process(splitter, model_target, **kwargs)

    monkeypatch.setattr(mod, "_process_one_pair", crashing_process)

    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    # Run completes (we swallow per-pair exceptions); rc == 0 even with errors.
    assert rc == 0
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file(), "summary.json must be written even on error"
    summary = json.loads(summary_path.read_text())
    assert "errors" in summary, "summary.json must have 'errors' key"
    assert len(summary["errors"]) >= 1
    err = summary["errors"][0]
    assert err["splitter"] == "CANRES"
    assert err["model_target"] == "gpath_only"
    assert "synthetic crash" in err["error"]
    # provenance still written
    assert (out_dir / "provenance.json").is_file()


def test_force_flag_overwrites_existing_csv(mod, tmp_path):
    """Pre-populated stale aggregator CSV must be wiped and replaced when
    ``--force`` is set."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(3)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    agg_dir = out_dir / "aggregator"
    agg_dir.mkdir(parents=True, exist_ok=True)
    stale_csv = agg_dir / "cct_consensus.csv"
    stale = pd.DataFrame({
        "splitter": ["STALE"] * 5, "model_target": ["STALE"] * 5,
        "cell_type": ["STALE_CT"] * 5, "gene": [f"STALE_G{i}" for i in range(5)],
        "cct_p": [0.999] * 5, "cct_q_storey": [0.999] * 5,
        "cct_lenient_sig": [0] * 5, "cct_moderate_sig": [0] * 5,
        "cct_strict_sig": [0] * 5,
    })
    stale.to_csv(stale_csv, index=False)
    assert stale_csv.is_file()

    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--force",
    ])
    assert rc == 0
    df = pd.read_csv(stale_csv)
    # Stale rows must be gone.
    assert "STALE" not in set(df["splitter"].unique()), (
        "force flag must overwrite stale CSV; STALE values still present"
    )
    assert "STALE_CT" not in set(df["cell_type"].unique())


def test_no_force_raises_on_existing_csv(mod, tmp_path):
    """Without ``--force``, pre-existing aggregator CSVs cause the audit to
    raise (mirroring the Tier-C ``--force`` flag pattern)."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(3)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    agg_dir = out_dir / "aggregator"
    agg_dir.mkdir(parents=True, exist_ok=True)
    stale_csv = agg_dir / "cct_consensus.csv"
    stale_csv.write_text("existing,stale,csv\n1,2,3\n")
    assert stale_csv.is_file()

    with pytest.raises((FileExistsError, ValueError)):
        mod.main_with_args([
            "--splitter", "BOCANCEA",
            "--model-target", "canonical",
            "--manifest-path", str(manifest_path),
            "--out-dir", str(out_dir),
        ])


def test_pairwise_csvs_per_iteration(mod, tmp_path):
    """Each (splitter, model_target) iteration must still write its own
    pairwise spearman + RRHO CSVs (per-iteration filenames).

    Uses 100 cells to keep the EBM cov estimator non-degenerate.
    """
    cell_types = [f"CT_{c}" for c in "ABCDE"]
    genes = [f"G{i}" for i in range(20)]  # 5 * 20 = 100 cells per pair
    pairs = [("BOCANCEA", "canonical"), ("CANRES", "gpath_only")]
    manifest_path, _ = _make_multi_pair_manifest(
        tmp_path, pairs=pairs,
        n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    rc = mod.main_with_args([
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    pairs_dir = out_dir / "pairwise_correlation"
    for splitter, model_target in pairs:
        spearman_csv = pairs_dir / f"spearman_{splitter}_{model_target}.csv"
        rrho_csv = pairs_dir / f"rrho_{splitter}_{model_target}.csv"
        assert spearman_csv.is_file(), f"missing {spearman_csv}"
        assert rrho_csv.is_file(), f"missing {rrho_csv}"


def test_manifest_register_dedups_on_rerun(mod, tmp_path):
    """Re-running the audit with --force MUST result in at most one
    manifest record per output path (latest produced_at wins). Without
    dedup, ``query(path=...)`` returns BOTH the stale and fresh records,
    confusing downstream callers.

    Regression test for the audit's append-only manifest registration:
    the post-Tier-A pipeline runs the audit multiple times (once per
    Tier-A method that completes), and each --force run must NOT
    accumulate duplicates.
    """
    cell_types = [f"CT_{c}" for c in "ABC"]
    genes = [f"G{i}" for i in range(8)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "audit_out"
    # Two consecutive runs with --force; each should produce ONE record per
    # registered output path, not two.
    rc1 = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
    ])
    assert rc1 == 0
    n_after_run1 = len(json.loads(manifest_path.read_text())["records"])

    rc2 = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--force",
    ])
    assert rc2 == 0
    records = json.loads(manifest_path.read_text())["records"]
    audit_records = [
        r for r in records
        if r.get("tier") in (
            "cross_method_consensus_audit",
            "cross_method_figures",
        )
    ]
    paths_seen = [r["path"] for r in audit_records]
    # Each unique path must appear exactly ONCE post-dedup.
    assert len(paths_seen) == len(set(paths_seen)), (
        f"manifest contains duplicate audit records: "
        f"{[(p, paths_seen.count(p)) for p in set(paths_seen) if paths_seen.count(p) > 1]}"
    )
    # Sanity: total count after run-2 should be no more than count after
    # run-1 + (audit-only delta should be 0 because dedup keeps newest
    # produced_at). Tier-A / Tier-B records from _make_manifest stay.
    assert len(records) <= n_after_run1, (
        "dedup must keep newest produced_at per path, not append duplicates"
    )
