"""Tests for the generalized (cohort/region) P6 consensus computation.

Task 1.4 (whole-model Phase 1) extracts the deployed P6 cross-method consensus
into a reusable ``compute_consensus`` + a cohort/region path resolver, so the
SAME score-extraction + ranking can be applied to ANY cohort/region's per-method
summary JSONs (identical field names).

The KEY test is a byte-for-byte reproduction: ``compute_consensus`` on the 7 real
ROSMAP per-method JSONs must reproduce the cached v8
``consensus_heatmap_data.json`` (row_cts, methods, ranks, top5_counts) EXACTLY.
This proves the extracted compute is identical to the deployed inline path, hence
the ROSMAP ``main()`` output stays byte-unchanged.

These tests are pure JSON read + compute (no GPU, no figure render, no heavy run).
"""
from __future__ import annotations

import json

import pytest

from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (
    make_consensus_heatmap_figure as mod,
)

_CACHED_CONSENSUS = (
    "outputs/canonical/interpretability/figures/consensus_heatmap/"
    "consensus_heatmap_data.json"
)

# The 7 argparse/CLI method names the consensus consumes.
_METHOD_NAMES = [
    "captum_ig",
    "gradientshap",
    "smoothgrad",
    "attention",
    "wasserstein",
    "cmi",
    "loco",
]


# --------------------------------------------------------------------------- #
# resolve_method_json_paths — cohort/region path layer
# --------------------------------------------------------------------------- #
def test_resolve_rosmap_matches_deployed_defaults():
    """cohort='rosmap' resolves to the EXACT deployed argparse defaults (so the
    ROSMAP compute reads the same files as before)."""
    paths = mod.resolve_method_json_paths("rosmap")
    parser = mod.build_parser()
    expected = {name: parser.get_default(name) for name in _METHOD_NAMES}
    assert paths == expected


def test_resolve_seaad_region_suffixed():
    """cohort='seaad' resolves the SAME per-method layout under a region-suffixed
    dir (outputs/replication/seaad/interpretability/<region>/...)."""
    paths = mod.resolve_method_json_paths("seaad", region="MTG")
    base = "outputs/replication/seaad/interpretability/MTG"
    assert paths["captum_ig"] == f"{base}/captum_ig/composite_attribution_summary.json"
    assert (
        paths["gradientshap"]
        == f"{base}/captum_robustness/gradientshap_attribution_summary.json"
    )
    assert (
        paths["smoothgrad"]
        == f"{base}/captum_robustness/smoothgrad_attribution_summary.json"
    )
    assert (
        paths["attention"]
        == f"{base}/attention_attribution/attention_attribution_summary.json"
    )
    assert paths["wasserstein"] == f"{base}/wasserstein_per_celltype.json"
    assert paths["cmi"] == f"{base}/conditional_mi_per_celltype_raw_max.json"
    assert paths["loco"] == f"{base}/loco_zero_out/loco_per_celltype.json"
    assert set(paths) == set(_METHOD_NAMES)


def test_resolve_seaad_mirrors_rosmap_layout():
    """SEA-AD paths differ from ROSMAP ONLY in the base dir; the per-method
    relative subpaths (captum_ig/..., loco_zero_out/..., etc.) are identical."""
    ros = mod.resolve_method_json_paths("rosmap")
    sea = mod.resolve_method_json_paths("seaad", region="DFC")
    ros_base = "outputs/canonical/interpretability/"
    sea_base = "outputs/replication/seaad/interpretability/DFC/"
    for name in _METHOD_NAMES:
        assert ros[name].startswith(ros_base)
        assert sea[name].startswith(sea_base)
        assert ros[name][len(ros_base):] == sea[name][len(sea_base):]


def test_resolve_seaad_requires_region():
    """cohort='seaad' without a region is a clear error (before any path build)."""
    with pytest.raises(ValueError, match="region"):
        mod.resolve_method_json_paths("seaad", region=None)


def test_resolve_unknown_cohort_errors():
    with pytest.raises(ValueError, match="cohort"):
        mod.resolve_method_json_paths("banana")


def test_resolve_base_dir_override():
    """base_dir overrides the interpretability root for either cohort."""
    ros = mod.resolve_method_json_paths("rosmap", base_dir="/custom/root")
    assert ros["wasserstein"] == "/custom/root/wasserstein_per_celltype.json"
    sea = mod.resolve_method_json_paths("seaad", region="MTG", base_dir="/custom/root")
    assert sea["wasserstein"] == "/custom/root/MTG/wasserstein_per_celltype.json"


# --------------------------------------------------------------------------- #
# compute_consensus — REPRODUCTION of the cached v8 ROSMAP consensus
# --------------------------------------------------------------------------- #
def test_compute_consensus_reproduces_cached_rosmap():
    """THE key test: compute_consensus on the 7 real ROSMAP per-method JSONs
    reproduces the cached v8 consensus_heatmap_data.json EXACTLY."""
    rel_paths = mod.resolve_method_json_paths("rosmap")
    abs_paths = {k: str(WORKTREE_ROOT / v) for k, v in rel_paths.items()}

    result = mod.compute_consensus(abs_paths, top_n_rows=10)

    cached = json.loads((WORKTREE_ROOT / _CACHED_CONSENSUS).read_text())

    assert result["row_cts"] == cached["row_cts"]
    assert result["methods"] == cached["methods"]
    assert result["ranks"] == cached["ranks"]
    assert result["top5_counts"] == cached["top5_counts"]


def test_compute_consensus_full_dict_matches_cached_bytes():
    """The full matrix_summary dict (incl. key order) round-trips to the same JSON
    bytes as the cached file — proof main()'s written output is byte-unchanged."""
    rel_paths = mod.resolve_method_json_paths("rosmap")
    abs_paths = {k: str(WORKTREE_ROOT / v) for k, v in rel_paths.items()}

    result = mod.compute_consensus(abs_paths, top_n_rows=10)

    cached_text = (WORKTREE_ROOT / _CACHED_CONSENSUS).read_text()
    assert json.dumps(result, indent=2) == cached_text.rstrip("\n")


# --------------------------------------------------------------------------- #
# compute_consensus — synthetic wiring of the P6 extractors + ranking
# --------------------------------------------------------------------------- #
def _write_synthetic_method_jsons(tmp_path):
    """Emit the 7 per-method summary JSONs (correct field names) for 3 CTs A>B>C
    dominant across every method. Returns the {method_name: path} dict."""
    cts = ["A", "B", "C"]
    scores = {"A": 3.0, "B": 2.0, "C": 1.0}

    def _captum_blob():
        return {
            "top_genes_per_cell_type": {
                ct: [{"mean_abs_attribution": scores[ct]}] for ct in cts
            }
        }

    def _attn_block():
        return {
            "rank_by_mean_importance": [
                {"cell_type": ct, "mean_importance": scores[ct]} for ct in cts
            ]
        }

    paths = {}

    for name in ("captum_ig", "gradientshap", "smoothgrad"):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(_captum_blob()))
        paths[name] = str(p)

    attn = {k: _attn_block() for k in ("attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf")}
    p = tmp_path / "attention.json"
    p.write_text(json.dumps(attn))
    paths["attention"] = str(p)

    p = tmp_path / "wasserstein.json"
    p.write_text(
        json.dumps(
            {
                "per_cell_type": [
                    {"cell_type": ct, "wasserstein_per_gene_mean": scores[ct]}
                    for ct in cts
                ]
            }
        )
    )
    paths["wasserstein"] = str(p)

    p = tmp_path / "cmi.json"
    p.write_text(
        json.dumps(
            {
                "per_cell_type": [
                    {"cell_type": ct, "conditional_mi_given_pathology": scores[ct]}
                    for ct in cts
                ]
            }
        )
    )
    paths["cmi"] = str(p)

    # LOCO: -delta_r2 is the score, so more-important CT has the most-negative
    # delta_r2_vs_canonical. A(-3) < B(-2) < C(-1) -> -delta -> A(3)>B(2)>C(1).
    p = tmp_path / "loco.json"
    p.write_text(
        json.dumps(
            {
                "per_cell_type": [
                    {"cell_type": ct, "delta_r2_vs_canonical": -scores[ct]}
                    for ct in cts
                ]
            }
        )
    )
    paths["loco"] = str(p)

    return paths


def test_compute_consensus_synthetic_wiring(tmp_path):
    """The P6 extractors + ranking are wired: an A>B>C-dominant synthetic set
    ranks A first everywhere (rank 1 in all 11 methods, top5_count 11)."""
    paths = _write_synthetic_method_jsons(tmp_path)
    result = mod.compute_consensus(paths, top_n_rows=3)

    assert result["row_cts"] == ["A", "B", "C"]
    assert result["methods"] == mod.METHOD_ORDER
    assert len(result["methods"]) == 11
    assert all(result["ranks"]["A"][m] == 1 for m in mod.METHOD_ORDER)
    assert all(result["ranks"]["B"][m] == 2 for m in mod.METHOD_ORDER)
    assert all(result["ranks"]["C"][m] == 3 for m in mod.METHOD_ORDER)
    assert result["top5_counts"] == {"A": 11, "B": 11, "C": 11}
