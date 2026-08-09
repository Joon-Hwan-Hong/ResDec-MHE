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
from pathlib import Path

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
# On the ROSMAP arm the same statistic is read from the refreshed tree, because the
# deployed artifact was computed against a superseded model.
_ROSMAP_WASSERSTEIN_RELPATH = (
    "whole_model/consensus_refresh/rosmap/"
    "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
)
# A summary of the same shape computed on the IG attribution tensor, carrying no
# provenance block. It is a statistic of another method's output, not a model-free
# distributional distance, so it does not belong in this column.
_ATTRIBUTION_WASSERSTEIN = (
    "outputs/canonical/interpretability/wasserstein_per_celltype.json"
)

# The SEA-AD regions the replication cohort carries.
_SEAAD_REGIONS = [
    "AnG", "DFC", "FI", "HIP", "ITG", "LEC", "MEC", "MTG", "STG", "V1C",
]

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


def test_resolve_rosmap_pins_all_seven_literal_paths():
    """Every ROSMAP path, written out. The literals are the contract: a rewrite of
    the resolver that changed any of them would move which files the deployed ROSMAP
    consensus reads, and a test that re-derived them by the same join could not see
    that."""
    assert mod.resolve_method_json_paths("rosmap") == {
        "captum_ig": (
            "outputs/canonical/interpretability/captum_ig/"
            "composite_attribution_summary.json"
        ),
        "gradientshap": (
            "outputs/canonical/interpretability/captum_robustness/"
            "gradientshap_attribution_summary.json"
        ),
        "smoothgrad": (
            "outputs/canonical/interpretability/captum_robustness/"
            "smoothgrad_attribution_summary.json"
        ),
        "attention": (
            "outputs/canonical/interpretability/attention_attribution/"
            "attention_attribution_summary.json"
        ),
        "wasserstein": (
            "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap/distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
        ),
        "cmi": (
            "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap/conditional_mi_per_celltype_raw_max.json"
        ),
        "loco": (
            "outputs/canonical/interpretability/loco_zero_out/loco_per_celltype.json"
        ),
    }


def test_resolve_seaad_pins_all_seven_literal_paths():
    """Every SEA-AD path for one region, written out. Six sit in the mirrored
    per-region interpretability layout; LOCO sits in the whole-model tree, a SIBLING
    of that layout and at a different depth, which is the asymmetry the table exists
    to express."""
    assert mod.resolve_method_json_paths("seaad", region="MTG") == {
        "captum_ig": (
            "outputs/replication/seaad/interpretability/MTG/captum_ig/"
            "composite_attribution_summary.json"
        ),
        "gradientshap": (
            "outputs/replication/seaad/interpretability/MTG/captum_robustness/"
            "gradientshap_attribution_summary.json"
        ),
        "smoothgrad": (
            "outputs/replication/seaad/interpretability/MTG/captum_robustness/"
            "smoothgrad_attribution_summary.json"
        ),
        "attention": (
            "outputs/replication/seaad/interpretability/MTG/attention_attribution/"
            "attention_attribution_summary.json"
        ),
        "wasserstein": (
            "outputs/replication/seaad/interpretability/MTG/"
            "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
        ),
        "cmi": (
            "outputs/replication/seaad/interpretability/MTG/"
            "conditional_mi_per_celltype_raw_max.json"
        ),
        "loco": (
            "outputs/replication/seaad/whole_model/loco/MTG/loco_per_celltype.json"
        ),
    }


def test_resolve_seaad_mirrors_rosmap_layout_except_loco_and_the_refreshed_pair():
    """Four methods differ from ROSMAP ONLY in the base dir. THREE do not, and each
    is asserted to differ rather than left out silently: LOCO sits in a sibling tree
    at another depth, and wasserstein and cmi read the REFRESHED ROSMAP tree because
    their deployed artifacts were computed against a superseded model. SEA-AD has no
    such split, its per-region summaries being current."""
    ros = mod.resolve_method_json_paths("rosmap")
    sea = mod.resolve_method_json_paths("seaad", region="DFC")
    ros_base = "outputs/canonical/interpretability/"
    sea_base = "outputs/replication/seaad/interpretability/DFC/"
    diverging = {"loco", "wasserstein", "cmi"}
    for name in _METHOD_NAMES:
        if name in diverging:
            continue
        assert ros[name].startswith(ros_base)
        assert sea[name].startswith(sea_base)
        assert ros[name][len(ros_base):] == sea[name][len(sea_base):]
    assert not sea["loco"].startswith(sea_base)
    for name in ("wasserstein", "cmi"):
        assert "consensus_refresh" in ros[name]
        assert "consensus_refresh" not in sea[name]


def test_resolve_seaad_resolves_real_artifacts_for_every_region():
    """The SEA-AD paths are not a naming convention this test invented: for all ten
    regions every one of the seven resolved files EXISTS on disk, which is the wiring
    no synthetic fixture can check."""
    missing = [
        f"{region}/{name}"
        for region in _SEAAD_REGIONS
        for name, rel in mod.resolve_method_json_paths("seaad", region=region).items()
        if not (WORKTREE_ROOT / rel).is_file()
    ]
    assert missing == []


def test_resolve_seaad_requires_region():
    """cohort='seaad' without a region is a clear error (before any path build)."""
    with pytest.raises(ValueError, match="region"):
        mod.resolve_method_json_paths("seaad", region=None)


def test_resolve_unknown_cohort_errors():
    with pytest.raises(ValueError, match="cohort"):
        mod.resolve_method_json_paths("banana")


def test_resolve_base_dir_override():
    """base_dir overrides the ROOT the cohort's relative paths hang off: the
    interpretability dir on ROSMAP, and the COHORT ROOT on SEA-AD.

    The SEA-AD root is the cohort root rather than its interpretability dir so that
    ONE override moves ALL SEVEN paths, LOCO included. LOCO is asserted here because
    a base_dir that silently left it on the deployed tree would make an override read
    six methods from one place and the seventh from another.
    """
    ros = mod.resolve_method_json_paths("rosmap", base_dir="/custom/root")
    assert ros["wasserstein"] == f"/custom/root/{_ROSMAP_WASSERSTEIN_RELPATH}"
    assert ros["loco"] == "/custom/root/loco_zero_out/loco_per_celltype.json"

    sea = mod.resolve_method_json_paths("seaad", region="MTG", base_dir="/custom/root")
    # The ROSMAP override carries the refreshed relpath; the SEA-AD one does not.
    assert sea["wasserstein"] == (
        f"/custom/root/interpretability/MTG/{_PSEUDOBULK_WASSERSTEIN_RELPATH}"
    )
    assert sea["loco"] == "/custom/root/whole_model/loco/MTG/loco_per_celltype.json"


# --------------------------------------------------------------------------- #
# The LOCO cohort/region identity check
# --------------------------------------------------------------------------- #
def _seaad_loco_path(region: str) -> str:
    return str(
        WORKTREE_ROOT / mod.resolve_method_json_paths("seaad", region=region)["loco"]
    )


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _fixture_paths_with_loco(tmp_path, loco_summary: dict) -> dict[str, str]:
    """The 7 method paths with six VALID synthetic summaries and one given LOCO one.

    The other six are valid so that no earlier load can raise: whatever the call
    raises is then the LOCO identity check and not the Wasserstein path refusal that
    runs before it.
    """
    paths = _write_synthetic_method_jsons(tmp_path)
    p = tmp_path / "loco_probe.json"
    p.write_text(json.dumps(loco_summary))
    paths["loco"] = str(p)
    return paths


def test_seaad_loco_stamps_match_the_real_artifact():
    """The real DFC artifact passes its own check, so the guard is not merely
    unfalsifiable strictness."""
    summary = _load(_seaad_loco_path("DFC"))
    mod.check_loco_identity(summary, _seaad_loco_path("DFC"), "seaad", "DFC")


def test_seaad_loco_wrong_region_stamp_is_refused(tmp_path):
    """A summary produced for one region, read under another region's name, is
    refused by CONTENT."""
    summary = _load(_seaad_loco_path("MTG"))
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="region='MTG'"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="seaad", region="DFC")


def test_seaad_loco_wrong_cohort_stamp_is_refused(tmp_path):
    summary = _load(_seaad_loco_path("DFC"))
    summary["provenance"]["cohort"] = "rosmap"
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="cohort='rosmap'"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="seaad", region="DFC")


def test_seaad_loco_unstamped_summary_is_refused(tmp_path):
    """The ROSMAP artifact read from a SEA-AD path: no stamps at all, so its cohort
    cannot be established and it is refused rather than read leniently.

    This input is missing BOTH keys, so it is the COHORT branch that answers for it.
    The region branch needs its own input and has one below.
    """
    summary = _load(str(WORKTREE_ROOT / mod.resolve_method_json_paths("rosmap")["loco"]))
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="no provenance 'cohort' stamp"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="seaad", region="DFC")


def test_seaad_loco_missing_region_stamp_is_refused(tmp_path):
    """A summary stamped with its cohort but NO region. The cohort check passes on
    it, so this is the only input shape that reaches the region-missing branch: an
    input missing both keys is intercepted by the cohort branch first."""
    summary = _load(_seaad_loco_path("DFC"))
    summary["provenance"] = {"cohort": "seaad"}
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="no provenance 'region' stamp"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="seaad", region="DFC")


@pytest.mark.parametrize("cohort,region", [("seaad", "DFC"), ("rosmap", None)])
@pytest.mark.parametrize("block", [["cohort", "region"], "seaad", 7])
def test_loco_non_mapping_provenance_is_refused_on_both_cohorts(
    tmp_path, cohort, region, block
):
    """A provenance that is PRESENT but not a mapping is its own failure, distinct
    from an absent one. Coerced to an empty mapping it would pass the ROSMAP absence
    check outright and be misreported as a missing stamp on the SEA-AD branch, so it
    is refused on both and the message names the type rather than a stamp."""
    summary = _load(_seaad_loco_path("DFC"))
    summary["provenance"] = block
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="rather than a mapping"):
        mod.compute_consensus(paths, top_n_rows=3, cohort=cohort, region=region)


def test_loco_absent_provenance_key_is_not_treated_as_malformed(tmp_path):
    """An ABSENT provenance keeps its per-branch behaviour: the SEA-AD branch reports
    the missing cohort stamp, and the ROSMAP branch accepts. Pinned so the
    non-mapping refusal cannot widen to swallow the absent case."""
    summary = _load(_seaad_loco_path("DFC"))
    summary.pop("provenance")
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match="no provenance 'cohort' stamp"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="seaad", region="DFC")
    result = mod.compute_consensus(paths, top_n_rows=3, cohort="rosmap", region=None)
    assert result["methods"] == list(mod.METHOD_ORDER)


def test_rosmap_loco_refuses_a_stamped_summary(tmp_path):
    """On the ROSMAP branch the check is for the ABSENCE of the stamps, which still
    refuses a SEA-AD summary read from the ROSMAP path."""
    summary = _load(_seaad_loco_path("DFC"))
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match=r"carries \['cohort', 'region'\] in"):
        mod.compute_consensus(paths, top_n_rows=3, cohort="rosmap")


@pytest.mark.parametrize(
    ("stamps", "rendered"),
    [
        ({"cohort": "seaad"}, "['cohort']"),
        ({"region": "DFC"}, "['region']"),
    ],
)
def test_rosmap_loco_refuses_a_partially_stamped_summary(tmp_path, stamps, rendered):
    """ONE stamp is enough to refuse, and the list of offending keys is rendered with
    exactly the keys found. A guard exercised only with both keys present would leave
    the one-key case, which is the shape a partially rewritten producer emits,
    unchecked and its message unread."""
    summary = _load(_seaad_loco_path("DFC"))
    summary["provenance"] = dict(stamps)
    paths = _fixture_paths_with_loco(tmp_path, summary)
    with pytest.raises(CorruptInputError, match=re.escape(f"carries {rendered} in")):
        mod.compute_consensus(paths, top_n_rows=3, cohort="rosmap")


def test_seaad_consensus_runs_end_to_end_on_the_real_dfc_artifacts():
    """The whole seaad path, on disk: resolve, load all seven real summaries, pass the
    identity check and produce an 11-column consensus. This is the only test that
    exercises the real LOCO artifact THROUGH the resolver, so it is what catches a
    correct-looking path table wired to nothing."""
    paths = {
        k: str(WORKTREE_ROOT / v)
        for k, v in mod.resolve_method_json_paths("seaad", region="DFC").items()
    }
    result = mod.compute_consensus(paths, top_n_rows=10, cohort="seaad", region="DFC")

    assert result["methods"] == list(mod.METHOD_ORDER)
    # >= 10, not == 10: the cut is extended through a tied group (#446), so the displayed
    # length is data-dependent. What this test is about is that LOCO reached the grid.
    assert len(result["row_cts"]) >= 10
    assert any(result["ranks"][ct]["LOCO"] is not None for ct in result["row_cts"])


def test_rosmap_loco_accepts_the_real_unstamped_artifact():
    """The deployed ROSMAP LOCO artifact carries neither stamp, which is the state
    the ROSMAP branch expects. This is the limit of that branch: it establishes no
    ROSMAP identity positively, so any unstamped file would pass here."""
    path = str(WORKTREE_ROOT / mod.resolve_method_json_paths("rosmap")["loco"])
    mod.check_loco_identity(_load(path), path, "rosmap", None)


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

    # Read the file the RESOLVER returns, not a second literal: on the ROSMAP arm
    # that is the refreshed tree, and a hardcoded path here would silently test a
    # file the consensus does not read.
    pseudobulk = json.loads((WORKTREE_ROOT / rel_paths["wasserstein"]).read_text())
    expected = mod._rank_dict(mod.score_wasserstein(pseudobulk))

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
    ranks A first everywhere (rank 1 in all 11 DISPLAYED methods).

    top5_count is out of the RANK methods, which is 10: conditional MI is displayed
    in the grid but does not vote, because its per-cell-type ordering is not
    identifiable at the cohort N."""
    paths = _write_synthetic_method_jsons(tmp_path)
    result = mod.compute_consensus(paths, top_n_rows=3)

    assert result["row_cts"] == ["A", "B", "C"]
    assert result["methods"] == list(mod.METHOD_ORDER)
    assert len(result["methods"]) == 11
    assert all(result["ranks"]["A"][m] == 1 for m in mod.METHOD_ORDER)
    assert all(result["ranks"]["B"][m] == 2 for m in mod.METHOD_ORDER)
    assert all(result["ranks"]["C"][m] == 3 for m in mod.METHOD_ORDER)
    assert result["n_rank_methods"] == 10
    assert result["top5_counts"] == {"A": 10, "B": 10, "C": 10}
    assert "CMI" in result["methods"] and "CMI" not in result["rank_consensus_methods"]


# ---------------------------------------------------------------------------
# Roster accounting: ``row_cts`` is a DISPLAY subset, and counting membership
# over it conditions on selection. These pin the full-roster emission against
# the real deployed inputs, because a synthetic 3-cell-type fixture cannot
# exhibit a truncation at all.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cohort,region,artifact",
    [
        ("rosmap", None, "outputs/canonical/interpretability/figures/consensus_heatmap"),
        ("seaad", "DFC", "outputs/replication/seaad/interpretability/DFC/figures/consensus_heatmap"),
        ("seaad", "HIP", "outputs/replication/seaad/interpretability/HIP/figures/consensus_heatmap"),
    ],
)
def test_widening_does_not_move_a_deployed_display_row(cohort, region, artifact):
    """The widening must not move a plotted row, anchored on the DEPLOYED artifact.

    The comparison has to be against a file on disk rather than against the same
    call's own output: ``row_cts`` is derived as ``full_roster_cts[:top_n]``, so
    asserting one against the other inside a single result is a tautology that
    no ordering defect can fail. The deployed artifact is the independent record
    of which rows the figure actually draws.

    HIP is included because it truncates hardest (eight hidden cell types), so a
    roster ordering that mixed voters with non-voters would surface there first.

    THE ASSERTION IS A PREFIX, NOT AN EQUALITY, and that is deliberately STRONGER
    here rather than weaker. Extending the cut through a tied group (#446) makes
    the displayed set intentionally LONGER than what the deployed artifacts carry,
    so an equality would now fail for the right reason and tell us nothing. What
    must still hold is that the change only ever APPENDS: every row the figure
    already drew is still drawn, in the same order, and no count or rank value
    moves. Those are the properties a reordering or a dropped row would break, and
    they are still checked against a FILE rather than against the same call's own
    output, so the anti-tautology anchor survives.
    """
    deployed = json.loads(
        (WORKTREE_ROOT / artifact / "consensus_heatmap_data.json").read_text()
    )
    result = mod.compute_consensus(
        mod.resolve_method_json_paths(cohort, region), 10, cohort=cohort, region=region
    )
    n_dep = len(deployed["row_cts"])
    assert result["row_cts"][:n_dep] == deployed["row_cts"], (
        "a deployed display row moved or was dropped; the tie extension may only APPEND"
    )
    assert len(result["row_cts"]) >= n_dep == 10
    assert result["full_roster_cts"][: len(result["row_cts"])] == result["row_cts"]
    assert result["n_display_rows"] == len(result["row_cts"])
    assert result["n_full_roster"] == len(result["full_roster_cts"]) == 31
    # Every ADDED row is tied with the last deployed one, which is the only reason
    # this test tolerates a longer set at all. A row appended for any other reason
    # is a defect wearing the tie extension's clothes.
    cutoff = result["top5_counts"][deployed["row_cts"][-1]]
    for ct in result["row_cts"][n_dep:]:
        assert result["top5_counts"][ct] == cutoff, (
            f"{ct} was appended but is not tied with the cut at count {cutoff}"
        )
    # Widening ADDS keys and changes no value the deployed artifact carried.
    for ct, v in deployed["top5_counts"].items():
        assert result["top5_counts"][ct] == v
    for ct, per_m in deployed["ranks"].items():
        assert result["ranks"][ct] == per_m


def test_counts_span_the_full_roster_and_include_a_hidden_voter():
    """``top5_counts`` must cover cell types the figure does not display.

    Thalamic excitatory receives exactly one vote, from Wasserstein, and is NOT
    a displayed row. A count keyed on the display subset omits it, which is what
    made 'only N cell types receive any vote' understate the roster.
    """
    result = mod.compute_consensus(mod.resolve_method_json_paths("rosmap"), 10)
    assert len(result["top5_counts"]) == 31
    assert len(result["ranks"]) == 31
    assert "Thalamic excitatory" not in result["row_cts"]
    assert result["top5_counts"]["Thalamic excitatory"] == 1
    assert result["hidden_voting_cts"]["Thalamic excitatory"] == 1
    assert result["n_cts_with_any_vote"] == 14
    # Every voter, displayed or not, carries a positive count; every non-voter zero.
    for ct, n in result["top5_counts"].items():
        assert (n > 0) == (ct in result["voting_cts"])


def test_hidden_placements_counts_votes_not_cell_types_SYNTHETIC():
    """Hidden CELL TYPES and hidden VOTES are different numbers, guarded BY CONSTRUCTION.

    THIS USED TO BE PINNED ON ITG, WHICH HID FIVE CELL TYPES CARRYING SIX VOTES. Extending
    the cut through the tied group (#446) revealed the cell type holding two, and a sweep of
    all eleven deployed artifacts found that NO region separates the two quantities any more:
    every remaining hidden voter holds exactly one vote.

    That is STRUCTURAL rather than a coincidence, which is why chasing another live witness
    would be chasing a moving target. The extension reveals every cell type AT the cutoff
    count, so whatever stays hidden sits strictly BELOW it; with the cutoff at 1 or 2 in
    every current artifact, the hidden set is all ones and the two counts coincide. A cutoff
    of 3 or more with a two-vote entry below it would separate them again, and nothing in the
    data guarantees that will ever occur.

    So the distinction is guarded on a CONSTRUCTED case instead. A guard tied to a contingent
    property of today's data evaporates the moment the data legitimately changes, which is
    exactly what happened here.
    """
    rankings = {
        # Ranks are 1-based and only a placement in a method's TOP FIVE counts as a vote,
        # so each method contributes exactly 5 votes and the tally below sums to 15.
        #   A 3   (top-5 in all three)
        #   B 3
        #   C 3
        #   D 2   (captum 4, gshap 4; smoothgrad ranks it 6, outside the top five)
        #   E 2   (captum 5, smoothgrad 4)
        #   F 1   (gshap 5)
        #   G 1   (smoothgrad 5)
        # With top_n_rows=3 the cut sits on the three-vote group, so rows = A, B, C, and
        # the hidden set holds FOUR cell types carrying SIX votes because two of them
        # hold two apiece. That inequality is the whole point of the fixture.
        "captum_ig":    {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7},
        "gradientshap": {"A": 1, "B": 2, "C": 3, "D": 4, "F": 5, "E": 6, "G": 7},
        "smoothgrad":   {"A": 1, "B": 2, "C": 3, "E": 4, "G": 5, "D": 6, "F": 7},
    }
    # From the REGISTRY, which owns both helpers. The figure module re-exports
    # ``_rank_all_cts`` but not ``_extend_to_tie``, so reaching through it would test the
    # re-export rather than the selection rule.
    from src.analysis.whole_model import method_registry as registry

    roster, freq = registry._rank_all_cts(rankings, tuple(rankings))
    rows = registry._extend_to_tie(roster, freq, 3)
    hidden = {ct: freq[ct] for ct in roster[len(rows):] if freq.get(ct, 0) > 0}

    assert set(rows) == {"A", "B", "C"}, rows
    assert hidden == {"D": 2, "E": 2, "F": 1, "G": 1}, hidden
    # THE POINT: four hidden cell types, six hidden votes. Code that reported either
    # quantity as the other would pass a test where they happened to be equal, which is
    # precisely the state every deployed artifact is now in.
    assert len(hidden) == 4
    assert sum(hidden.values()) == 6
    assert len(hidden) != sum(hidden.values())


def test_hidden_placement_accounting_holds_on_a_deployed_artifact():
    """The accounting identities still ride on a real artifact, where the quantities coincide.

    Kept separate from the synthetic case above because these two assertions are about
    ARITHMETIC CONSISTENCY of the emitted fields, which must hold on live data whether or not
    the two hidden counts happen to differ there.
    """
    itg = mod.compute_consensus(
        mod.resolve_method_json_paths("seaad", "ITG"), 10, cohort="seaad", region="ITG"
    )
    assert itg["n_placements_shown"] + itg["n_hidden_placements"] == itg["n_placements_total"]
    assert itg["n_hidden_placements"] == sum(itg["hidden_voting_cts"].values())
    assert itg["n_hidden_voting_cts"] == len(itg["hidden_voting_cts"])


def test_selection_note_travels_with_the_artifact():
    """The hazard must ride on the artifact that HAS it.

    The warning previously lived only on the sibling artifact that already
    counted correctly, so the one with the truncation shipped unannotated.
    """
    result = mod.compute_consensus(mod.resolve_method_json_paths("rosmap"), 10)
    note = result["selection_note"]
    assert "DISPLAY subset" in note
    assert "conditions on selection" in note
    assert "full_roster_cts" in note and "row_cts" in note


# ---------------------------------------------------------------------------
# rank_methods: the voting set is a property of the TARGET, not a global
# ---------------------------------------------------------------------------
def test_rank_methods_parameter_is_LIVE_and_changes_the_counts():
    """Passing a different voting set must move the counts, not just be accepted.

    THE DEFECT THIS NAMES. `RANK_CONSENSUS_METHODS` excludes CMI because its
    per-cell-type ordering is not identifiable at this N on the COMPOSITE target
    (implied true between-CT variance -2.69e-04, 0 of 465 pairs separating). On the
    multi_axis RESIDUAL target it IS identifiable (+2.92e-04, 71 of 465), so the same
    exclusion is right for one target and wrong for the other (D357). A `rank_methods`
    parameter that were accepted and ignored would silently keep deleting CMI's votes
    from a consensus that should carry them.
    """
    paths = mod.resolve_method_json_paths("rosmap")
    default = mod.compute_consensus(paths, top_n_rows=10)
    with_cmi = mod.compute_consensus(
        paths, top_n_rows=10, rank_methods=tuple(mod.METHOD_ORDER)
    )
    assert default["n_rank_methods"] == len(mod.RANK_CONSENSUS_METHODS)
    assert with_cmi["n_rank_methods"] == len(mod.METHOD_ORDER)
    assert with_cmi["n_rank_methods"] > default["n_rank_methods"], (
        "METHOD_ORDER must be wider than the voting set, else this test proves nothing"
    )
    assert default["top5_counts"] != with_cmi["top5_counts"], (
        "widening the voting set did not change a single count, so rank_methods is "
        "accepted and ignored"
    )
    # the extra method can only ADD placements, never remove them
    assert with_cmi["n_placements_total"] > default["n_placements_total"]
    assert with_cmi["n_cts_with_any_vote"] >= default["n_cts_with_any_vote"]


def test_rank_methods_defaults_to_the_registry_set():
    """Omitting the parameter must reproduce the deployed behaviour exactly."""
    paths = mod.resolve_method_json_paths("rosmap")
    a = mod.compute_consensus(paths, top_n_rows=10)
    b = mod.compute_consensus(
        paths, top_n_rows=10, rank_methods=mod.RANK_CONSENSUS_METHODS
    )
    assert a["top5_counts"] == b["top5_counts"]
    assert a["row_cts"] == b["row_cts"]
    assert a["rank_consensus_methods"] == list(mod.RANK_CONSENSUS_METHODS)
