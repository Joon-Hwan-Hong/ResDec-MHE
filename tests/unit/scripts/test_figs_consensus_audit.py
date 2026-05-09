"""Unit tests for ``scripts/resdec_mhe/resilience_ops/figs_consensus_audit.py``.

Each test builds tiny synthetic CSV inputs in ``tmp_path`` and exercises one
figure-render helper, then verifies that the output PNG was written, has
DPI >= 600 (per manuscript requirement), and that no per-CT highlighting /
distinct color logic singles out any single cell type. Real-data render
happens after Tier-D end-of-tier review.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops"
    / "figs_consensus_audit.py"
)


@pytest.fixture
def mod():
    """Import the script under a stable module name (function scope).

    Function scope (default) avoids leaking module-level state (matplotlib
    font caches, argparse defaults) between tests.
    """
    spec = importlib.util.spec_from_file_location(
        "figs_consensus_audit", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["figs_consensus_audit"] = module
    spec.loader.exec_module(module)
    return module


_AGGREGATORS = ("cct", "rra", "ebm", "minp", "mcm", "hmp")
_THRESHOLDS = ("lenient", "moderate", "strict")


def _png_dpi(path: Path) -> int:
    """Read the X DPI tag from a PNG via PIL; round to nearest int."""
    with Image.open(path) as im:
        # PIL stores dpi as float tuple; pHYs PNG chunk has integer pixels-
        # per-unit so the round-trip is exact within 1 unit.
        dpi = im.info.get("dpi") or (0, 0)
    return int(round(dpi[0]))


def _make_family_csv(
    path: Path, cell_types: list[str], families: list[str],
) -> None:
    """Write a synthetic ``family_consensus_heatmap.csv`` (long form).

    Mirrors the schema produced by
    :func:`cross_method_consensus_audit.run_family_consensus_heatmap`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for fam in families:
        for ct in cell_types:
            row = {
                "family": fam,
                "cell_type": ct,
                "n_cells": 100,
                "frac_sig_lenient": float(rng.uniform(0.0, 0.5)),
                "frac_sig_moderate": float(rng.uniform(0.0, 0.3)),
                "frac_sig_strict": float(rng.uniform(0.0, 0.15)),
                "family_methods": "method_a,method_b",
            }
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_aggregator_csvs(
    out_dir: Path, cell_types: list[str], genes: list[str],
) -> None:
    """Write synthetic per-aggregator ``<agg>_consensus.csv`` outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for agg in _AGGREGATORS:
        rows = []
        for ct in cell_types:
            for g in genes:
                p = float(rng.uniform(0.0001, 0.999))
                q = float(rng.uniform(0.0001, 0.999))
                rows.append({
                    "splitter": "BOCANCEA",
                    "model_target": "canonical",
                    "cell_type": ct,
                    "gene": g,
                    f"{agg}_p": p,
                    f"{agg}_q_storey": q,
                    f"{agg}_lenient_sig": int(p < 0.05),
                    f"{agg}_moderate_sig": int(q < 0.10),
                    f"{agg}_strict_sig": int(q < 0.05),
                })
        pd.DataFrame(rows).to_csv(
            out_dir / f"{agg}_consensus.csv", index=False,
        )


def _make_top_n_csv(
    path: Path, cell_types: list[str], genes: list[str], n_rows: int,
) -> None:
    """Write a synthetic ``top_n_consensus_table.csv`` (matches script output)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    pairs = [(ct, g) for ct in cell_types for g in genes]
    sel = pairs[:n_rows]
    rows = []
    for ct, g in sel:
        rows.append({
            "cell_type": ct,
            "gene": g,
            "cct_p": float(rng.uniform(0, 0.05)),
            "cct_q_storey": float(rng.uniform(0, 0.10)),
            "cct_lenient_sig": 1, "cct_moderate_sig": 1,
            "cct_strict_sig": 1,
            "rra_p": float(rng.uniform(0, 0.05)),
            "rra_q_storey": float(rng.uniform(0, 0.10)),
            "consensus_score": float(rng.uniform(0, 0.2)),
        })
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Test 1: family heatmap writes PNG at DPI=600
# ---------------------------------------------------------------------------


def test_family_heatmap_writes_png_at_dpi_600(mod, tmp_path):
    cell_types = ["Astrocyte", "Microglia", "Oligodendrocyte",
                  "MGE interneuron", "Splatter", "Vascular"]
    families = ["F1_interaction_causal", "F3_cmi_independence",
                "F6_tier_b_recontrast"]
    family_csv = tmp_path / "input" / "visualization" / "family_consensus_heatmap.csv"
    _make_family_csv(family_csv, cell_types, families)

    out_path = tmp_path / "out" / "family_consensus_heatmap.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod.render_family_heatmap(
        family_csv=family_csv, out_path=out_path, dpi=600,
    )
    assert out_path.is_file()
    assert _png_dpi(out_path) >= 600, (
        f"family_consensus_heatmap.png DPI = {_png_dpi(out_path)} (<600)"
    )


# ---------------------------------------------------------------------------
# Test 2: volcano grid writes PNG
# ---------------------------------------------------------------------------


def test_volcano_grid_writes_png(mod, tmp_path):
    """Volcano-grid render at ~100K (CT, gene) rows.

    Real audit data is 2.67M rows per (splitter, model_target); a per-point
    matplotlib scatter at DPI=600 silently fails / hangs at that scale.
    Upsizing this fixture from ~24 rows to ~100K rows ensures the test
    actually exercises the density-render path and catches the regression
    if anyone reverts hexbin -> scatter.
    """
    cell_types = [f"CT{i}" for i in range(20)]
    genes = [f"G{i}" for i in range(5000)]  # 20 * 5000 = 100K (CT, gene) rows
    audit_dir = tmp_path / "audit"
    _make_aggregator_csvs(audit_dir / "aggregator", cell_types, genes)

    out_path = tmp_path / "out" / "volcano_grid.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod.render_volcano_grid(
        audit_dir=audit_dir, out_path=out_path, dpi=600,
    )
    assert out_path.is_file()
    assert _png_dpi(out_path) >= 600
    # Must be non-trivial: hexbin fails-silent if data is malformed.
    assert out_path.stat().st_size > 50_000, (
        f"volcano_grid.png size = {out_path.stat().st_size} bytes (<50KB); "
        "render likely failed silently"
    )


# ---------------------------------------------------------------------------
# Test 3: top-N consensus table writes PNG
# ---------------------------------------------------------------------------


def test_top_n_consensus_writes_png(mod, tmp_path):
    cell_types = ["Astrocyte", "Microglia", "MGE interneuron",
                  "Vascular", "Splatter"]
    genes = [f"G{i}" for i in range(10)]
    audit_dir = tmp_path / "audit"
    _make_aggregator_csvs(audit_dir / "aggregator", cell_types, genes)
    top_n_csv = audit_dir / "visualization" / "top_n_consensus_table.csv"
    _make_top_n_csv(top_n_csv, cell_types, genes, n_rows=15)

    out_path = tmp_path / "out" / "top_n_consensus_table.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod.render_top_n_consensus(
        top_n_csv=top_n_csv,
        audit_dir=audit_dir,
        out_path=out_path,
        dpi=600, top_n=15,
    )
    assert out_path.is_file()
    assert _png_dpi(out_path) >= 600


# ---------------------------------------------------------------------------
# Test 4: rework DAG writes PNG (data-independent)
# ---------------------------------------------------------------------------


def test_rework_dag_writes_png(mod, tmp_path):
    out_path = tmp_path / "out" / "rework_dag.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod.render_rework_dag(out_path=out_path, dpi=600)
    assert out_path.is_file()
    assert _png_dpi(out_path) >= 600


# ---------------------------------------------------------------------------
# Test 5: no per-CT highlight / no Splatter-specific special case in source
# ---------------------------------------------------------------------------


def test_no_splatter_special_case():
    """Source must not branch on a specific CT name (e.g. Splatter) to apply
    a distinct color, marker, outline, edgewidth, or zorder. Per
    ``feedback_no_default_protagonist.md``.
    """
    src = SCRIPT.read_text()
    # No CT-name-equality branches anywhere in source.
    forbidden_patterns = [
        r'==\s*"Splatter"',
        r"==\s*'Splatter'",
        r'cell_type\s*==\s*"',
        r"cell_type\s*==\s*'",
        r'highlight\s*=\s*True',
        r"red[_ ]star",
        r"facecolor\s*=\s*[\"']red[\"']",
    ]
    for pat in forbidden_patterns:
        assert not re.search(pat, src), (
            f"figs_consensus_audit.py contains forbidden per-CT special-case "
            f"pattern: {pat!r}"
        )

    # Bonus: zero-occurrence sanity check on the literal "Splatter" beyond
    # plain comments/docstrings (no Splatter-specific branching at all).
    # We allow the word to appear only inside string literals that are
    # formatting / docstring commentary - here we conservatively forbid it
    # entirely outside imports + (this) test file. Module never references
    # any specific CT by name, so the count must be zero.
    assert "Splatter" not in src, (
        "figs_consensus_audit.py references 'Splatter' by name; no single-CT "
        "literal references allowed (default-neutral palette only)."
    )


# ---------------------------------------------------------------------------
# Test 6: end-to-end main_with_args wires all 4 figs
# ---------------------------------------------------------------------------


def test_main_writes_all_four_pngs(mod, tmp_path):
    """End-to-end: synthetic inputs -> main() writes all 4 PNGs."""
    cell_types = ["Astrocyte", "Microglia", "MGE interneuron",
                  "Vascular", "Splatter"]
    genes = [f"G{i}" for i in range(6)]
    families = ["F1_interaction_causal", "F3_cmi_independence",
                "F6_tier_b_recontrast"]

    audit_dir = tmp_path / "audit"
    _make_aggregator_csvs(audit_dir / "aggregator", cell_types, genes)
    _make_family_csv(
        audit_dir / "visualization" / "family_consensus_heatmap.csv",
        cell_types, families,
    )
    _make_top_n_csv(
        audit_dir / "visualization" / "top_n_consensus_table.csv",
        cell_types, genes, n_rows=20,
    )

    out_dir = tmp_path / "out"
    rc = mod.main_with_args([
        "--input-dir", str(audit_dir),
        "--out-dir", str(out_dir),
        "--dpi", "600",
        "--top-n", "20",
    ])
    assert rc == 0
    for fig in (
        "family_consensus_heatmap.png", "volcano_grid.png",
        "top_n_consensus_table.png", "rework_dag.png",
    ):
        assert (out_dir / fig).is_file(), f"missing {fig}"
        assert _png_dpi(out_dir / fig) >= 600


# ---------------------------------------------------------------------------
# Test 7: --dpi < 600 raises ValueError (manuscript requirement)
# ---------------------------------------------------------------------------


def test_main_rejects_dpi_below_600(mod, tmp_path):
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    with pytest.raises(ValueError, match="dpi"):
        mod.main_with_args([
            "--input-dir", str(audit_dir),
            "--out-dir", str(tmp_path / "out"),
            "--dpi", "300",
        ])


# ---------------------------------------------------------------------------
# Test 8: aggregator p-matrix loader merges on the 4-tuple key, not on
# (CT, gene) only - catches the Cartesian-product blowup regression.
# ---------------------------------------------------------------------------


def test_load_aggregator_p_matrix_handles_multiple_splitters(mod, tmp_path):
    """Each aggregator CSV has rows for multiple (splitter, model_target) combos.

    The loader must merge on the 4-tuple key
    ``(splitter, model_target, cell_type, gene)`` rather than on
    ``(cell_type, gene)`` only - otherwise the inner merge across 6
    aggregator frames produces an 18^N Cartesian-product blowup that
    OOMs the volcano-grid renderer downstream.
    """
    agg_dir = tmp_path / "audit" / "aggregator"
    agg_dir.mkdir(parents=True)
    n_combos = 3
    n_cells = 100
    for agg in _AGGREGATORS:
        rows = []
        for s_idx in range(n_combos):
            for c_idx in range(n_cells):
                rows.append({
                    "splitter": f"S{s_idx}",
                    "model_target": f"M{s_idx}",
                    "cell_type": f"CT{c_idx % 5}",
                    "gene": f"G{c_idx}",
                    f"{agg}_p": 0.05 * (c_idx + 1) / n_cells,
                })
        pd.DataFrame(rows).to_csv(
            agg_dir / f"{agg}_consensus.csv", index=False,
        )
    # Loader should yield (n_combos * n_cells, 6), not
    # (n_combos * n_cells * n_combos**5, 6).
    p_matrix, names, key_df = mod._load_aggregator_p_matrix(agg_dir.parent)
    assert p_matrix.shape == (n_combos * n_cells, 6), (
        f"Cartesian-product bug: got shape {p_matrix.shape}, expected "
        f"({n_combos * n_cells}, 6)"
    )
    assert set(names) == set(_AGGREGATORS)
    assert list(key_df.columns) == [
        "splitter", "model_target", "cell_type", "gene",
    ]
    assert len(key_df) == n_combos * n_cells


def test_manifest_register_dedups_on_rerun(mod, tmp_path):
    """Two consecutive figs runs MUST result in at most one manifest record
    per PNG path (latest produced_at wins). Without dedup, the
    append-only ``extend_records`` accumulates duplicate PNG entries."""
    import json as _json

    cell_types = ["Astrocyte", "Microglia", "MGE interneuron",
                  "Vascular", "Splatter"]
    genes = [f"G{i}" for i in range(6)]
    families = ["F1_interaction_causal", "F3_cmi_independence",
                "F6_tier_b_recontrast"]

    audit_dir = tmp_path / "audit"
    _make_aggregator_csvs(audit_dir / "aggregator", cell_types, genes)
    _make_family_csv(
        audit_dir / "visualization" / "family_consensus_heatmap.csv",
        cell_types, families,
    )
    _make_top_n_csv(
        audit_dir / "visualization" / "top_n_consensus_table.csv",
        cell_types, genes, n_rows=20,
    )
    out_dir = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"
    # Seed a non-empty manifest so the figs registration's
    # `manifest_path.is_file()` branch is exercised.
    manifest_path.write_text(_json.dumps({"records": []}))
    common = [
        "--input-dir", str(audit_dir),
        "--out-dir", str(out_dir),
        "--dpi", "600",
        "--top-n", "20",
        "--manifest-path", str(manifest_path),
    ]
    rc1 = mod.main_with_args(common)
    assert rc1 == 0
    records1 = _json.loads(manifest_path.read_text())["records"]
    fig_paths_1 = [
        r["path"] for r in records1 if r.get("tier") == "cross_method_figures"
    ]
    assert len(fig_paths_1) == len(set(fig_paths_1)), (
        "first run already produced duplicate figs records"
    )

    rc2 = mod.main_with_args(common)
    assert rc2 == 0
    records2 = _json.loads(manifest_path.read_text())["records"]
    fig_paths_2 = [
        r["path"] for r in records2 if r.get("tier") == "cross_method_figures"
    ]
    assert len(fig_paths_2) == len(set(fig_paths_2)), (
        "second run accumulated duplicate figs records "
        f"(paths seen: {[(p, fig_paths_2.count(p)) for p in set(fig_paths_2)]})"
    )
