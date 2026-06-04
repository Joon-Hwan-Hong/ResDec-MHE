"""Unit tests for ``scripts/resdec_mhe/resilience_ops/cross_method_perm_null.py``.

These tests cover the SCOPED variant of the cross-method permutation null
(per-method column-shuffle of the (n_cells, n_methods) p-matrix). The full
cohort-level shuffle is documented but not run; the ``--full-pipeline`` flag
is verified to surface a NotImplementedError so callers cannot silently
accept a partial implementation.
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
    / "cross_method_perm_null.py"
)


@pytest.fixture
def mod():
    """Import ``cross_method_perm_null.py`` under a stable module name.

    Function scope (default) avoids module-level state leakage between
    tests (manifest queries, argparse defaults).
    """
    spec = importlib.util.spec_from_file_location(
        "cross_method_perm_null", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["cross_method_perm_null"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Helpers: build a synthetic (manifest, on-disk CSV) tree compatible with
# the audit script's manifest-driven loader.
# ---------------------------------------------------------------------------


def _write_method_csv(
    path: Path,
    cell_types: list[str],
    genes: list[str],
    *,
    p_col: str,
    seed: int,
) -> None:
    """Write a synthetic per-(CT, gene) CSV at ``path`` with the named p-column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for ct in cell_types:
        for g in genes:
            rows.append({
                "cell_type": ct,
                "gene": g,
                p_col: float(rng.uniform(0.001, 0.999)),
                "effect_size": float(rng.normal(0, 1)),
                "effect_sign": float(np.sign(rng.normal(0, 1)) or 1.0),
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_manifest(
    tmp_path: Path,
    *,
    splitter: str = "BOCANCEA",
    model_target: str = "canonical",
    n_tier_a_methods: int = 2,
    n_tier_b_methods: int = 2,
    cell_types: list[str] | None = None,
    genes: list[str] | None = None,
) -> tuple[Path, list[str]]:
    """Build a synthetic manifest + on-disk per-(CT, gene) CSVs."""
    cell_types = cell_types or ["CT_A", "CT_B", "CT_C"]
    genes = genes or [f"G{i}" for i in range(5)]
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
        _write_method_csv(out, cell_types, genes, p_col="p", seed=10 + i)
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
    for i in range(n_tier_b_methods):
        method = tier_b_pool[i]
        out = (
            tmp_path / "subject_definition_recontrast" / splitter
            / model_target / method / "dge_wilcoxon.csv"
        )
        _write_method_csv(out, cell_types, genes, p_col="p_wilcoxon",
                          seed=20 + i)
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
# Test 1: scoped per-method shuffle preserves each column's marginal
# ---------------------------------------------------------------------------


def test_scoped_shuffle_preserves_marginal(mod):
    """After per-method shuffle each column has the same SET of values."""
    rng = np.random.default_rng(0)
    p_matrix = rng.uniform(0.001, 0.999, size=(100, 4))
    sign_matrix = np.ones_like(p_matrix)

    p_shuf, s_shuf = mod.scoped_shuffle_p_matrix(
        p_matrix=p_matrix, sign_matrix=sign_matrix, rng=rng,
    )
    assert p_shuf.shape == p_matrix.shape
    assert s_shuf.shape == sign_matrix.shape
    for col in range(p_matrix.shape[1]):
        # Marginal distribution preserved per method (just reordered).
        np.testing.assert_array_equal(
            np.sort(p_shuf[:, col]), np.sort(p_matrix[:, col]),
        )


# ---------------------------------------------------------------------------
# Test 2: scoped shuffle breaks cross-method co-localization on a planted top
# ---------------------------------------------------------------------------


def test_scoped_shuffle_breaks_correlation(mod):
    """If methods all agree on a planted top cell, post-shuffle they don't."""
    n_cells, n_methods = 200, 4
    p_matrix = np.full((n_cells, n_methods), 0.6, dtype=np.float64)
    # Plant: cell index 0 has p=0.001 across all 4 methods.
    p_matrix[0, :] = 0.001
    sign_matrix = np.ones_like(p_matrix)
    rng = np.random.default_rng(42)
    p_shuf, _ = mod.scoped_shuffle_p_matrix(
        p_matrix=p_matrix, sign_matrix=sign_matrix, rng=rng,
    )
    # After per-method shuffle, the 0.001 will fall in 4 different rows
    # (with overwhelming probability for 200 cells and 4 methods).
    rows_with_min_per_col = [int(p_shuf[:, c].argmin()) for c in range(n_methods)]
    assert len(set(rows_with_min_per_col)) > 1, (
        "all methods still agree on top cell: shuffle did not break cross-"
        "method correlation"
    )


# ---------------------------------------------------------------------------
# Test 3: empirical p-value floor formula
# ---------------------------------------------------------------------------


def test_empirical_p_value_floor(mod):
    """N=10 nulls > observed -> empirical p = 1/(N+1) = 1/11."""
    null_p_min = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
    real_p_min = 0.001  # smaller than every null
    p_emp = mod.empirical_p_value(real_p_min=real_p_min, null_p_mins=null_p_min)
    assert p_emp == pytest.approx(1.0 / 11.0)


def test_empirical_p_value_with_ties(mod):
    """N=10 nulls, 3 ≤ observed -> p = (1+3)/11 = 4/11."""
    null_p_mins = np.array([0.001, 0.001, 0.001, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04])
    real_p_min = 0.001
    p_emp = mod.empirical_p_value(real_p_min=real_p_min, null_p_mins=null_p_mins)
    assert p_emp == pytest.approx(4.0 / 11.0)


# ---------------------------------------------------------------------------
# Test 4: --full-pipeline raises NotImplementedError (DEVIATION documented)
# ---------------------------------------------------------------------------


def test_full_pipeline_flag_raises(mod, tmp_path):
    """``--full-pipeline`` must raise NotImplementedError (out of scope)."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(3)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "perm_null_out"
    with pytest.raises(NotImplementedError, match="full-pipeline"):
        mod.main_with_args([
            "--splitter", "BOCANCEA",
            "--model-target", "canonical",
            "--manifest-path", str(manifest_path),
            "--out-dir", str(out_dir),
            "--n-perm", "3",
            "--n-jobs", "1",
            "--full-pipeline",
        ])


# ---------------------------------------------------------------------------
# Test 5: N=3 shuffles -> 3 iter directories with the 6 aggregator CSVs each
# ---------------------------------------------------------------------------


def test_iteration_outputs_written(mod, tmp_path):
    """N=3 iters -> ``permutation_null/{splitter}_{model_target}/iter_00..02``."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(4)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "perm_null_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--n-perm", "3",
        "--n-jobs", "1",
        "--seed", "0",
    ])
    assert rc == 0
    pair_dir = out_dir / "permutation_null" / "BOCANCEA_canonical"
    assert pair_dir.is_dir(), f"pair subdir missing: {pair_dir}"
    iter_dirs = sorted(
        d for d in pair_dir.iterdir()
        if d.is_dir() and d.name.startswith("iter_")
    )
    assert [d.name for d in iter_dirs] == ["iter_00", "iter_01", "iter_02"]
    expected_aggs = {
        "cct_consensus", "rra_consensus", "ebm_consensus",
        "minp_consensus", "mcm_consensus", "hmp_consensus",
    }
    for d in iter_dirs:
        found = {p.stem for p in d.glob("*.csv")}
        assert expected_aggs <= found, f"{d.name} missing: {expected_aggs - found}"


def test_pair_subdirs_isolate_runs(mod, tmp_path):
    """Two consecutive runs with different (splitter, model_target) coexist.

    Regression test for the bug where ``permutation_null/iter_*`` was
    written without pair scoping and the second run silently overwrote the
    first. Each pair must land in its own ``permutation_null/{splitter}_{
    model_target}/iter_*`` subdir.
    """
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(3)]
    # Run 1: BOCANCEA / canonical with its own manifest tree.
    mp1, _ = _make_manifest(
        tmp_path / "m1", splitter="BOCANCEA", model_target="canonical",
        n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "perm_null_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(mp1),
        "--out-dir", str(out_dir),
        "--n-perm", "2",
        "--n-jobs", "1",
        "--seed", "0",
    ])
    assert rc == 0

    # Run 2: BOCANCEA / gpath_only with its own manifest tree.
    mp2, _ = _make_manifest(
        tmp_path / "m2", splitter="BOCANCEA", model_target="gpath_only",
        n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "gpath_only",
        "--manifest-path", str(mp2),
        "--out-dir", str(out_dir),
        "--n-perm", "2",
        "--n-jobs", "1",
        "--seed", "0",
    ])
    assert rc == 0

    perm_root = out_dir / "permutation_null"
    pair_a = perm_root / "BOCANCEA_canonical"
    pair_b = perm_root / "BOCANCEA_gpath_only"
    assert pair_a.is_dir(), f"first run missing: {pair_a}"
    assert pair_b.is_dir(), f"second run missing: {pair_b}"
    # Both pairs retain their own iter dirs and summary.json.
    for pair in (pair_a, pair_b):
        iter_dirs = sorted(
            d for d in pair.iterdir()
            if d.is_dir() and d.name.startswith("iter_")
        )
        assert [d.name for d in iter_dirs] == ["iter_00", "iter_01"], (
            f"{pair.name} iter dirs wrong: {[d.name for d in iter_dirs]}"
        )
        assert (pair / "summary.json").is_file()
        assert (pair / "provenance.json").is_file()
    # Each pair's summary.json carries its own (splitter, model_target).
    sum_a = json.loads((pair_a / "summary.json").read_text())
    sum_b = json.loads((pair_b / "summary.json").read_text())
    assert sum_a["model_target"] == "canonical"
    assert sum_b["model_target"] == "gpath_only"


# ---------------------------------------------------------------------------
# Test 6: summary.json contains per-aggregator empirical p + n_perm
# ---------------------------------------------------------------------------


def test_summary_json_keys(mod, tmp_path):
    """``summary.json`` must carry per-aggregator empirical p + n_perm."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(4)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "perm_null_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--n-perm", "3",
        "--n-jobs", "1",
    ])
    assert rc == 0
    summary_path = (
        out_dir / "permutation_null" / "BOCANCEA_canonical" / "summary.json"
    )
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text())
    assert summary["n_perm"] == 3
    for agg in ("cct", "rra", "ebm", "minp", "mcm", "hmp"):
        key = f"{agg}_emp_p"
        assert key in summary, f"summary.json missing key: {key}"
        # Each aggregator p must be in [1/(N+1), 1].
        assert 1.0 / 4.0 <= summary[key] <= 1.0, (
            f"{key}={summary[key]} out of valid range"
        )
    # Provenance trace and per-aggregator real p_min surfaced too.
    assert "real_p_min" in summary
    assert "null_p_min_summary" in summary
    for agg in ("cct", "rra", "ebm", "minp", "mcm", "hmp"):
        assert agg in summary["real_p_min"]
        assert agg in summary["null_p_min_summary"]


# ---------------------------------------------------------------------------
# Test 7: deterministic seeding -> same output across two runs
# ---------------------------------------------------------------------------


def test_seed_determinism(mod, tmp_path):
    """Same ``--seed`` and ``--n-perm`` -> identical iter_00 cct CSV."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(4)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_a = tmp_path / "perm_a"
    out_b = tmp_path / "perm_b"
    for out in (out_a, out_b):
        rc = mod.main_with_args([
            "--splitter", "BOCANCEA",
            "--model-target", "canonical",
            "--manifest-path", str(manifest_path),
            "--out-dir", str(out),
            "--n-perm", "2",
            "--n-jobs", "1",
            "--seed", "123",
        ])
        assert rc == 0
    df_a = pd.read_csv(
        out_a / "permutation_null" / "BOCANCEA_canonical"
        / "iter_00" / "cct_consensus.csv"
    )
    df_b = pd.read_csv(
        out_b / "permutation_null" / "BOCANCEA_canonical"
        / "iter_00" / "cct_consensus.csv"
    )
    pd.testing.assert_frame_equal(df_a, df_b)


def test_manifest_register_dedups_on_rerun(mod, tmp_path):
    """Two consecutive perm-null runs MUST result in at most one manifest
    record per output path (latest produced_at wins). Without dedup, the
    second run's append-only ``extend_records`` accumulates duplicate
    summary.json + provenance.json entries."""
    cell_types = ["CT_A", "CT_B"]
    genes = [f"G{i}" for i in range(4)]
    manifest_path, _ = _make_manifest(
        tmp_path, n_tier_a_methods=2, n_tier_b_methods=2,
        cell_types=cell_types, genes=genes,
    )
    out_dir = tmp_path / "perm_null_out"
    common_args = [
        "--splitter", "BOCANCEA",
        "--model-target", "canonical",
        "--manifest-path", str(manifest_path),
        "--out-dir", str(out_dir),
        "--n-perm", "2",
        "--n-jobs", "1",
        "--seed", "0",
    ]
    rc1 = mod.main_with_args(common_args)
    assert rc1 == 0
    records1 = json.loads(manifest_path.read_text())["records"]
    perm_paths_1 = [
        r["path"] for r in records1
        if r.get("tier") == "cross_method_perm_null"
    ]
    assert len(perm_paths_1) == len(set(perm_paths_1)), (
        "first run already produced duplicate perm-null records"
    )

    rc2 = mod.main_with_args(common_args)
    assert rc2 == 0
    records2 = json.loads(manifest_path.read_text())["records"]
    perm_paths_2 = [
        r["path"] for r in records2
        if r.get("tier") == "cross_method_perm_null"
    ]
    assert len(perm_paths_2) == len(set(perm_paths_2)), (
        "second run accumulated duplicate perm-null records "
        f"(paths seen: {[(p, perm_paths_2.count(p)) for p in set(perm_paths_2)]})"
    )


# ---------------------------------------------------------------------------
# Fix 2: perm null nulls the PER-GENE TRACK only (excludes per-CT methods)
# ---------------------------------------------------------------------------


def _write_broadcast_per_ct_csv(
    path: Path,
    cell_types: list[str],
    genes: list[str],
    *,
    per_ct_p: dict[str, float],
) -> None:
    """Write a per-CT-BROADCAST CSV: one constant p per CT repeated over genes.

    Mirrors ``run_cohort_inference._broadcast_per_ct_to_per_ct_gene`` for
    per-CT-only helpers (``causal_forest`` / ``mmd_permutation``): the p / sign
    are CONSTANT across every gene within a CT, so the method contributes
    exactly ``n_ct`` distinct p-values to the loaded matrix and classifies to
    the cell-type track.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ct in cell_types:
        for g in genes:
            rows.append({
                "cell_type": ct, "gene": g,
                "p": float(per_ct_p[ct]),
                "effect_size": float(per_ct_p[ct]),
                "effect_sign": 1.0,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_mixed_track_manifest(
    tmp_path: Path,
    *,
    cell_types: list[str],
    genes: list[str],
    per_gene_methods: list[str],
    per_ct_methods: list[str],
    splitter: str = "BOCANCEA",
    model_target: str = "canonical",
) -> Path:
    """Build a manifest mixing per-gene Tier-A methods + per-CT-broadcast ones.

    Per-gene methods get distinct random p per (CT, gene); per-CT methods get
    one constant p per CT broadcast across genes. A single Tier-B
    ``dge_wilcoxon`` record is added so the loader has a Tier-B contribution.
    """
    manifest_path = tmp_path / "manifest.json"
    records: list[dict] = []

    def _rec(method, file_type, out, splitter_v, target_v):
        records.append({
            "tier": ("cohort_inference" if file_type == "per_ct_gene"
                     else "subject_definition_recontrast"),
            "method": method, "file_type": file_type, "path": str(out),
            "config_hash": f"hash_{method}",
            "produced_at": "2026-06-04T00:00:00+00:00",
            "git_sha": "deadbeef", "splitter": splitter_v,
            "model_target": target_v,
            "size_bytes": out.stat().st_size,
            "row_count": len(cell_types) * len(genes),
            "runtime_sec": None, "deps": {}, "lit_citations": [],
        })

    for i, method in enumerate(per_gene_methods):
        out = tmp_path / "cohort_inference" / method / "per_ct_gene.csv"
        _write_method_csv(out, cell_types, genes, p_col="p", seed=100 + i)
        _rec(method, "per_ct_gene", out, None, None)

    for method in per_ct_methods:
        per_ct_p = {ct: 0.01 + 0.03 * j for j, ct in enumerate(cell_types)}
        out = tmp_path / "cohort_inference" / method / "per_ct_gene.csv"
        _write_broadcast_per_ct_csv(out, cell_types, genes, per_ct_p=per_ct_p)
        _rec(method, "per_ct_gene", out, None, None)

    tb_out = (
        tmp_path / "subject_definition_recontrast" / splitter
        / model_target / "captum_ig" / "dge_wilcoxon.csv"
    )
    _write_method_csv(tb_out, cell_types, genes, p_col="p_wilcoxon", seed=999)
    _rec("captum_ig", "dge_wilcoxon", tb_out, splitter, model_target)

    manifest_path.write_text(json.dumps({"records": records}, indent=2))
    return manifest_path


def test_perm_null_restricts_to_per_gene_track(mod, tmp_path, capsys):
    """The perm null must shuffle/aggregate the PER-GENE-TRACK methods ONLY,
    dropping per-CT-broadcast methods (``mmd_permutation`` / ``causal_forest``)
    so the empirical p calibrates the same statistic the audit headline
    reports (the per-gene track). The drop must be logged for auditability.
    """
    cell_types = [f"CT_{c}" for c in "ABCDE"]
    genes = [f"G{i}" for i in range(20)]
    manifest_path = _make_mixed_track_manifest(
        tmp_path, cell_types=cell_types, genes=genes,
        per_gene_methods=["gcm_independence", "quantile_regression"],
        per_ct_methods=["mmd_permutation", "causal_forest"],
    )
    out_dir = tmp_path / "perm_null_out"
    rc = mod.main_with_args([
        "--splitter", "BOCANCEA", "--model-target", "canonical",
        "--manifest-path", str(manifest_path), "--out-dir", str(out_dir),
        "--n-perm", "3", "--n-jobs", "1", "--seed", "0",
    ])
    assert rc == 0
    summary = json.loads(
        (out_dir / "permutation_null" / "BOCANCEA_canonical" / "summary.json")
        .read_text()
    )
    # The shuffled matrix retains the per-gene-track methods only.
    retained = set(summary["perm_null_method_set"])
    assert retained == {"gcm_independence", "quantile_regression", "captum_ig"}
    # Per-CT methods are recorded as excluded.
    assert set(summary["excluded_per_ct_methods"]) == {
        "mmd_permutation", "causal_forest"
    }
    # n_methods reflects the post-drop (shuffled) matrix width.
    assert summary["n_methods"] == 3
    # No per-CT method is in the shuffled matrix's column set.
    assert "mmd_permutation" not in retained
    assert "causal_forest" not in retained
    # A log line names the dropped methods (auditable run).
    out = capsys.readouterr().out
    assert "mmd_permutation" in out and "causal_forest" in out
    assert "per-gene track" in out.lower() or "per-ct" in out.lower()
