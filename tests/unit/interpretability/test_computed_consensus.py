"""Tests for the generalized (cohort/region) P6 consensus computation.

Task 1.4 (whole-model Phase 1) extracts the deployed P6 cross-method consensus
into a reusable ``compute_consensus`` + a cohort/region path resolver, so the
SAME score-extraction + ranking can be applied to ANY cohort/region's per-method
summary JSONs (identical field names).

Two files on disk answer to the Wasserstein column's schema, and only one of them
is the model-free statistic the column is defined as: the tests below pin which
one both consensus builders read by default, and that the other is REFUSED by path
rather than silently ranked.

These tests are pure JSON read + compute (no GPU, no figure render, no heavy run).
"""
from __future__ import annotations

import json
import re

import pytest

from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.interpretability import (
    make_consensus_heatmap_figure as mod,
)
from scripts.resdec_mhe.interpretability import (
    make_readme_fig3_consensus_causal as fig3,
)
from src.analysis.whole_model.inputs import CorruptInputError

_CACHED_CONSENSUS = (
    "outputs/canonical/interpretability/figures/consensus_heatmap/"
    "consensus_heatmap_data.json"
)

# The pseudobulk Wasserstein-1 summary: the model-free statistic, carrying the
# provenance block that identifies it as such.
_PSEUDOBULK_WASSERSTEIN_RELPATH = (
    "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
)
# A summary of the same shape computed on the IG attribution tensor, carrying no
# provenance block. It is a statistic of another method's output, not a model-free
# distributional distance, so it does not belong in this column.
_ATTRIBUTION_WASSERSTEIN = (
    "outputs/canonical/interpretability/wasserstein_per_celltype.json"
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
    assert paths["wasserstein"] == f"{base}/{_PSEUDOBULK_WASSERSTEIN_RELPATH}"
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
    assert ros["wasserstein"] == f"/custom/root/{_PSEUDOBULK_WASSERSTEIN_RELPATH}"
    sea = mod.resolve_method_json_paths("seaad", region="MTG", base_dir="/custom/root")
    assert sea["wasserstein"] == f"/custom/root/MTG/{_PSEUDOBULK_WASSERSTEIN_RELPATH}"


# --------------------------------------------------------------------------- #
# The Wasserstein column's source file
# --------------------------------------------------------------------------- #
def test_both_builders_default_to_the_pseudobulk_wasserstein():
    """Both consensus builders read the model-free pseudobulk statistic.

    The two builders duplicate the ranking helpers rather than sharing them, so
    each one's default is pinned separately.
    """
    heatmap_default = mod.build_parser().get_default("wasserstein")
    assert heatmap_default.endswith(_PSEUDOBULK_WASSERSTEIN_RELPATH)

    fig3_default = str(fig3.build_parser().get_default("wasserstein"))
    assert fig3_default.endswith(_PSEUDOBULK_WASSERSTEIN_RELPATH)


def test_compute_consensus_refuses_the_attribution_wasserstein_by_path():
    """Pointed at the real unprovenanced file on disk, the builder names it and stops.

    The two files share the ``per_cell_type`` schema the extractor reads, so a
    consumer that only looked at that schema would rank whichever one it was given.
    """
    paths = {k: str(WORKTREE_ROOT / v)
             for k, v in mod.resolve_method_json_paths("rosmap").items()}
    paths["wasserstein"] = str(WORKTREE_ROOT / _ATTRIBUTION_WASSERSTEIN)

    with pytest.raises(CorruptInputError, match=re.escape(_ATTRIBUTION_WASSERSTEIN)):
        mod.compute_consensus(paths, top_n_rows=10)


def test_fig3_rankings_refuse_the_attribution_wasserstein_by_path():
    args = fig3.build_parser().parse_args([])
    args.wasserstein = WORKTREE_ROOT / _ATTRIBUTION_WASSERSTEIN

    with pytest.raises(CorruptInputError, match=re.escape(_ATTRIBUTION_WASSERSTEIN)):
        fig3._load_all_rankings(args)


def test_wasserstein_column_ranks_the_pseudobulk_statistic():
    """The column's ranks are the pseudobulk per-CT means in descending order."""
    rel_paths = mod.resolve_method_json_paths("rosmap")
    abs_paths = {k: str(WORKTREE_ROOT / v) for k, v in rel_paths.items()}
    result = mod.compute_consensus(abs_paths, top_n_rows=10)

    pseudobulk = json.loads(
        (
            WORKTREE_ROOT
            / "outputs/canonical/interpretability"
            / _PSEUDOBULK_WASSERSTEIN_RELPATH
        ).read_text()
    )
    expected = mod._rank_dict(mod._ct_score_from_wasserstein(pseudobulk))

    for ct in result["row_cts"]:
        assert result["ranks"][ct]["Wasserstein"] == expected.get(ct)


# --------------------------------------------------------------------------- #
# compute_consensus — REPRODUCTION of the cached v8 ROSMAP consensus
# --------------------------------------------------------------------------- #
def test_compute_consensus_reproduces_cached_rosmap_off_the_wasserstein_column():
    """compute_consensus on the real ROSMAP JSONs reproduces the cached consensus
    in every column whose input file it shares with the cache.

    The cache derives from the other Wasserstein file, so that one column and the
    row selection it feeds differ by construction. The remaining ten columns are
    what proves the extracted compute matches the deployed inline path.
    """
    rel_paths = mod.resolve_method_json_paths("rosmap")
    abs_paths = {k: str(WORKTREE_ROOT / v) for k, v in rel_paths.items()}

    result = mod.compute_consensus(abs_paths, top_n_rows=10)
    cached = json.loads((WORKTREE_ROOT / _CACHED_CONSENSUS).read_text())

    assert result["methods"] == cached["methods"]
    shared = [ct for ct in result["row_cts"] if ct in cached["ranks"]]
    assert len(shared) >= 9
    for ct in shared:
        for method in cached["methods"]:
            if method == "Wasserstein":
                continue
            assert result["ranks"][ct][method] == cached["ranks"][ct][method], (
                f"{ct} / {method}"
            )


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
                ],
                "provenance": {"analysis": "wasserstein", "source": "pseudobulk"},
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
