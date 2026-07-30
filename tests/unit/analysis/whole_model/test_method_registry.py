"""Unit tests for the shared per-method registry.

Every expected path is a LITERAL string. Recomputing them with the same join the
registry uses would make the test agree with itself forever, which is how the
thirteen divergent copies this module replaces went unnoticed.

The ROSMAP paths pinned here are the DEPLOYED ones. Two of them are known to be
superseded, and repointing them changes the conditional-MI ranking, so that change
belongs to a separate plan and must FAIL here if it arrives early.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import WORKTREE_ROOT

from src.analysis.whole_model import method_registry as reg

_SEAAD_REGIONS = (
    "AnG", "DFC", "FI", "HIP", "ITG", "LEC", "MEC", "MTG", "STG", "V1C",
)


def test_rosmap_paths_are_the_deployed_defaults_unchanged():
    """The seven ROSMAP paths, byte-for-byte as the deployed script resolves them."""
    assert reg.resolve_method_paths("rosmap") == {
        "captum_ig":
            "outputs/canonical/interpretability/captum_ig/"
            "composite_attribution_summary.json",
        "gradientshap":
            "outputs/canonical/interpretability/captum_robustness/"
            "gradientshap_attribution_summary.json",
        "smoothgrad":
            "outputs/canonical/interpretability/captum_robustness/"
            "smoothgrad_attribution_summary.json",
        "attention":
            "outputs/canonical/interpretability/attention_attribution/"
            "attention_attribution_summary.json",
        "wasserstein":
            "outputs/canonical/interpretability/distributional_resilience/"
            "wasserstein_per_celltype_pseudobulk.json",
        "cmi":
            "outputs/canonical/interpretability/"
            "conditional_mi_per_celltype_raw_max.json",
        "loco":
            "outputs/canonical/interpretability/loco_zero_out/"
            "loco_per_celltype.json",
    }


def test_seaad_paths_are_pinned_literally_for_one_region():
    """MTG, chosen because it is not the region any default falls back to."""
    assert reg.resolve_method_paths("seaad", region="MTG") == {
        "captum_ig":
            "outputs/replication/seaad/interpretability/MTG/captum_ig/"
            "composite_attribution_summary.json",
        "gradientshap":
            "outputs/replication/seaad/interpretability/MTG/captum_robustness/"
            "gradientshap_attribution_summary.json",
        "smoothgrad":
            "outputs/replication/seaad/interpretability/MTG/captum_robustness/"
            "smoothgrad_attribution_summary.json",
        "attention":
            "outputs/replication/seaad/interpretability/MTG/attention_attribution/"
            "attention_attribution_summary.json",
        "wasserstein":
            "outputs/replication/seaad/interpretability/MTG/"
            "distributional_resilience/wasserstein_per_celltype_pseudobulk.json",
        "cmi":
            "outputs/replication/seaad/interpretability/MTG/"
            "conditional_mi_per_celltype_raw_max.json",
        "loco":
            "outputs/replication/seaad/whole_model/loco/MTG/loco_per_celltype.json",
    }


def test_loco_alone_does_not_mirror_the_rosmap_layout_on_seaad():
    """The asymmetry the table exists to express: six methods sit under the
    per-region interpretability dir, LOCO sits in a sibling tree at another depth.
    Asserted as a DIFFERENCE, so a table that quietly re-mirrored LOCO fails."""
    sea = reg.resolve_method_paths("seaad", region="DFC")
    region_base = "outputs/replication/seaad/interpretability/DFC/"
    mirrored = [n for n, p in sea.items() if p.startswith(region_base)]
    assert sorted(mirrored) == [
        "attention", "captum_ig", "cmi", "gradientshap", "smoothgrad", "wasserstein",
    ]
    assert not sea["loco"].startswith(region_base)


def test_seaad_requires_a_region():
    with pytest.raises(ValueError, match="region is required"):
        reg.resolve_method_paths("seaad")


def test_unknown_cohort_is_refused():
    with pytest.raises(ValueError, match="unknown cohort"):
        reg.resolve_method_paths("bogus")


def test_rosmap_root_override_moves_every_rosmap_path():
    """The override exists so the three transport drivers can declare their own
    ROSMAP root once instead of restating a private table. Pinned literally."""
    got = reg.resolve_method_paths(
        "rosmap", rosmap_root="outputs/canonical/interpretability/whole_model/x/rosmap"
    )
    assert got["cmi"] == (
        "outputs/canonical/interpretability/whole_model/x/rosmap/"
        "conditional_mi_per_celltype_raw_max.json"
    )
    assert got["loco"] == (
        "outputs/canonical/interpretability/whole_model/x/rosmap/loco_zero_out/"
        "loco_per_celltype.json"
    )
    # The SEA-AD side must be untouched by a ROSMAP-root override.
    assert reg.resolve_method_paths("seaad", region="MTG", rosmap_root="/nope") == \
        reg.resolve_method_paths("seaad", region="MTG")


def test_every_resolved_path_exists_on_disk_for_every_region():
    """70 files. A literal pin cannot catch a path that is correct in form and
    absent in fact, which is the defect that blocked the per-region consensus."""
    missing = []
    for region in _SEAAD_REGIONS:
        for name, rel in reg.resolve_method_paths("seaad", region=region).items():
            if not (WORKTREE_ROOT / rel).is_file():
                missing.append(f"{region}/{name}: {rel}")
    for name, rel in reg.resolve_method_paths("rosmap").items():
        if not (WORKTREE_ROOT / rel).is_file():
            missing.append(f"rosmap/{name}: {rel}")
    assert missing == []


def test_the_registry_imports_nothing_heavy():
    """The whole point of inverting the dependency is that this module is cheap to
    import from a CPU-only driver. matplotlib at module scope is what stopped the
    figure module being importable from src/."""
    source = Path(reg.__file__).read_text()
    for banned in ("import matplotlib", "import torch", "import captum"):
        assert banned not in source, f"{banned} must not be imported by the registry"


# ---------------------------------------------------------------------------
# Scorers. The bar is BIT-EQUALITY, not a tolerance: moving a pure-Python
# reduction over a fixed JSON reassociates nothing, touches no device and draws
# no RNG, so equality is reachable and anything less would absorb a real change.
# ---------------------------------------------------------------------------


def _load(rel: str) -> dict:
    import json
    return json.loads((WORKTREE_ROOT / rel).read_text())


def _deployed_module():
    """The module the scorers are being moved OUT of, for the equality reference."""
    import sys
    scripts = str(WORKTREE_ROOT / "scripts" / "resdec_mhe" / "interpretability")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import make_consensus_heatmap_figure as deployed
    return deployed


@pytest.mark.parametrize(
    "method",
    ["captum_ig", "gradientshap", "smoothgrad", "wasserstein", "cmi", "loco"],
)
def test_registry_scorer_is_bit_equal_to_the_deployed_scorer(method):
    """One assertion per method so a failure names which scorer moved."""
    deployed = _deployed_module()
    reference_scorer = {
        "captum_ig": deployed._ct_score_from_captum,
        "gradientshap": deployed._ct_score_from_captum,
        "smoothgrad": deployed._ct_score_from_captum,
        "wasserstein": deployed._ct_score_from_wasserstein,
        "cmi": deployed._ct_score_from_cmi,
        "loco": deployed._ct_score_from_loco,
    }[method]
    summary = _load(deployed.resolve_method_json_paths("rosmap")[method])
    assert reg.score(method, summary) == reference_scorer(summary)


@pytest.mark.parametrize(
    "readout", ["attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf"]
)
def test_registry_attention_scorer_is_bit_equal_per_readout(readout):
    """The attention summary carries five readouts in one file, so the registry
    takes the readout name and must agree on each independently."""
    deployed = _deployed_module()
    summary = _load(deployed.resolve_method_json_paths("rosmap")["attention"])
    assert reg.score_attention(summary, readout) == \
        deployed._ct_score_from_attention(summary[readout])


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="unknown method"):
        reg.score("no_such_method", {})


def test_every_scored_field_names_its_refused_alternative():
    """The docstrings that name the WRONG field for each method are the only
    written record of the estimand decision. A tidy-up that deletes them removes
    the reason, so their presence is asserted rather than trusted."""
    for fn in (reg.score_captum, reg.score_wasserstein, reg.score_cmi,
               reg.score_loco, reg.score_attention):
        doc = fn.__doc__ or ""
        assert "NOT" in doc, f"{fn.__name__} must record what it refuses to read"
