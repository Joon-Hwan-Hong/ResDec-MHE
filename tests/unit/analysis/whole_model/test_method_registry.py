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

import numpy as np
import pytest

from tests.conftest import WORKTREE_ROOT

from src.analysis.whole_model import method_registry as reg

_SEAAD_REGIONS = (
    "AnG", "DFC", "FI", "HIP", "ITG", "LEC", "MEC", "MTG", "STG", "V1C",
)


def test_rosmap_paths_are_pinned_literally():
    """The seven ROSMAP paths. Five are the deployed locations; wasserstein and cmi
    read the refreshed tree, because their deployed artifacts were computed against a
    superseded model and both methods consume model-defined labels."""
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
        # The two model-label-consuming methods read the REFRESHED tree: their
        # deployed artifacts were computed against a superseded model.
        "wasserstein":
            "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap/distributional_resilience/wasserstein_per_celltype_pseudobulk.json",
        "cmi":
            "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap/conditional_mi_per_celltype_raw_max.json",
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
        "whole_model/consensus_refresh/rosmap/"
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


def test_the_registry_declares_no_heavy_import_of_its_own():
    """The registry's OWN import statements must stay light, checked by AST rather
    than by scanning source text so a conditional or aliased import cannot slip past.

    Scope, stated because the obvious stronger claim is FALSE here: this does NOT
    show that importing the registry is cheap. ``src/analysis/__init__.py`` eagerly
    imports eleven submodules and pulls torch and matplotlib, so ANY
    ``src.analysis.*`` import is heavy regardless of what this module declares. That
    is a pre-existing property of the package, not of the registry, and the three
    transport drivers already pay it through their own ``src.analysis`` imports.
    What this test protects is the registry never ADDING to that cost.
    """
    import ast

    tree = ast.parse(Path(reg.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    # `json` and `pathlib` joined when the consensus computation moved here from the
    # plotting script (it reads cached ranking JSON off disk). Both are stdlib and cost
    # nothing; the point of this allowlist is to keep a SCIENCE stack out, not to freeze
    # the stdlib set. The heavy dependency that came with that move,
    # `src.analysis.resilience_distributional` at +1429 modules, is imported INSIDE
    # `_load_all_rankings` rather than declared here, which is why this list stays short.
    allowed = {"__future__", "collections", "typing", "numpy", "src", "json", "pathlib"}
    assert roots <= allowed, f"registry declares unexpected imports: {roots - allowed}"


def test_importing_the_registry_is_cheap():
    """Importing the registry must not drag in the plotting or model stack.

    THIS TEST REPLACED ITS OWN PREDECESSOR, EXACTLY AS THAT ONE ASKED. The previous version
    asserted the opposite -- that the import DOES pull matplotlib and torch -- so that nobody
    would misread it as a cheapness claim, and its message said: if ``src/analysis/__init__.py``
    is ever slimmed, fail, and replace this with a real cheapness assertion. On 2026-08-06 the
    package was stripped of its eager re-exports and this fired with ``Observed: False False``.
    Failing on an improvement is what made the stale expectation visible, which is the whole
    reason it was written that way.

    A registry is a lookup table of names and small callables. Nothing about consulting one
    requires a plotting library, and the reason it used to was never the registry itself: a
    submodule import executes its package ``__init__``, and that file eagerly re-exported 34
    names from 11 modules.
    """
    import subprocess
    import sys

    probe = (
        "import sys; before = set(sys.modules); "
        "from src.analysis.whole_model import method_registry; "
        "new = set(sys.modules) - before; "
        "print('matplotlib' in sys.modules, 'torch' in sys.modules, len(new))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=WORKTREE_ROOT,
        capture_output=True, text=True, env={"PYTHONPATH": str(WORKTREE_ROOT)},
    )
    assert out.returncode == 0, out.stderr
    mpl, torch_, n_new = out.stdout.split()
    assert (mpl, torch_) == ("False", "False"), (
        "importing the registry pulls the plotting or model stack again "
        f"(matplotlib={mpl}, torch={torch_}). Something under src/analysis is importing "
        "eagerly; a package must not re-export its submodules."
    )
    # A module COUNT rather than a timing: this box is shared and its load moved between 4.5
    # and 89 while these numbers were being taken, so no wall-clock figure here would be a
    # property of the code. The ceiling is generous because the point is to catch the model
    # stack coming back, not to police a module or two of drift.
    assert int(n_new) <= 400, (
        f"importing the registry pulled {n_new} modules, which is the shape of a heavy "
        "transitive import creeping back in."
    )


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
    "method,field,sign",
    [
        ("wasserstein", "wasserstein_per_gene_mean", 1.0),
        ("cmi", "conditional_mi_given_pathology", 1.0),
        ("loco", "delta_r2_vs_canonical", -1.0),
    ],
)
def test_list_shaped_scorers_read_their_field_and_nothing_else(method, field, sign):
    """Pinned against the INPUT records, not against a second implementation of the
    same reduction. The deployed copies these were moved out of no longer exist, and
    comparing two live copies of one reduction could not fail anyway."""
    summary = _load(reg.resolve_method_paths("rosmap")[method])
    expected = {
        record["cell_type"]: sign * record[field]
        for record in summary["per_cell_type"]
    }
    assert reg.score(method, summary) == expected
    assert len(expected) == 31


@pytest.mark.parametrize("method", ["captum_ig", "gradientshap", "smoothgrad"])
def test_captum_scorer_averages_each_cell_types_own_retained_gene_list(method):
    """The P6 estimand: a mean over each cell type's OWN top-K list, so there is no
    common divisor relating it to a panel-wide sum. Pinned against numpy's mean
    because Python's sequential sum disagrees with numpy's pairwise sum in the last
    bits, which would make the substitution a reassociation rather than a rename."""
    summary = _load(reg.resolve_method_paths("rosmap")[method])
    expected = {
        ct: float(np.mean([g["mean_abs_attribution"] for g in genes]))
        for ct, genes in summary["top_genes_per_cell_type"].items()
        if genes
    }
    assert reg.score(method, summary) == expected
    assert len(expected) == 31


@pytest.mark.parametrize(
    "readout", ["attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf"]
)
def test_attention_scorer_reads_mean_importance_per_readout(readout):
    summary = _load(reg.resolve_method_paths("rosmap")["attention"])
    expected = {
        item["cell_type"]: item["mean_importance"]
        for item in summary[readout]["rank_by_mean_importance"]
    }
    assert reg.score_attention(summary, readout) == expected


def test_a_duplicate_cell_type_is_refused_rather_than_last_wins():
    """The guard inherited from the transport scorers: two records for one cell type
    carry different scores, so silently keeping one makes the result depend on file
    order."""
    summary = {"per_cell_type": [
        {"cell_type": "Astrocyte", "conditional_mi_given_pathology": 0.1},
        {"cell_type": "Astrocyte", "conditional_mi_given_pathology": 0.2},
    ]}
    with pytest.raises(ValueError, match="duplicate cell type"):
        reg.score("cmi", summary)


def test_a_missing_per_cell_type_block_names_the_keys_present():
    with pytest.raises(KeyError, match="per_cell_type"):
        reg.score("cmi", {"config": {}})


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


# --------------------------------------------------------------------------- #
# _extend_to_tie: written, measured, and deliberately not wired in yet
# --------------------------------------------------------------------------- #
# The helper has NO call site, so nothing else in the suite exercises it. Its
# correctness currently rests on a one-off check against a live artifact, which is a
# record rather than a guard: it cannot fail again if the helper regresses. These tests
# make it a guard, and they can land before the figure rebuild because they depend on the
# helper alone and not on any of the 13 deployed consensus artifacts.
from src.analysis.whole_model.method_registry import _extend_to_tie  # noqa: E402


def test_a_group_tied_with_the_nth_entry_is_returned_WHOLE():
    # THE DEFECT THIS EXISTS FOR. Ranked by a tally of small integers, the boundary at a
    # fixed n is routinely tied, and a plain slice keeps whichever member `sorted` happened
    # to put first. On the live composite artifact that dropped Upper-layer
    # intratelencephalic, which the moderation consensus ranks fourth, while showing a cell
    # type on the SAME count.
    roster = ["a", "b", "c", "d", "e"]
    freq = {"a": 5, "b": 3, "c": 3, "d": 3, "e": 1}
    assert _extend_to_tie(roster, freq, 2) == ["a", "b", "c", "d"]


def test_an_untied_boundary_returns_exactly_n():
    # The row count must stay data-dependent rather than always growing: an implementation
    # that appends unconditionally, or compares with >= instead of ==, fails here.
    roster = ["a", "b", "c"]
    freq = {"a": 5, "b": 3, "c": 1}
    assert _extend_to_tie(roster, freq, 2) == ["a", "b"]


def test_a_ZERO_VOTE_member_past_the_cut_does_not_raise():
    # The bug the live artifact caught and a hand-built fixture would not: `roster` spans
    # the FULL cell-type set while `freq` holds only cell types that received a vote, so a
    # bare `freq[ct]` raises KeyError on the first zero-vote entry past the cut. A zero-vote
    # cell type has a frequency and it is 0.
    roster = ["a", "b", "c", "d"]
    freq = {"a": 5, "b": 3}          # c and d never voted
    assert _extend_to_tie(roster, freq, 2) == ["a", "b"]


def test_a_cut_landing_on_a_ZERO_VOTE_entry_extends_across_the_other_zeros():
    # The same lookup read from the other side: when the n-th entry itself has no votes,
    # every other zero-vote member ties with it. Distinguishes `freq.get(ct, 0)` from an
    # implementation that treats "absent" as "not tied".
    roster = ["a", "b", "c", "d"]
    freq = {"a": 5}                  # b, c, d all at 0
    assert _extend_to_tie(roster, freq, 2) == ["a", "b", "c", "d"]


def test_n_at_or_past_the_roster_length_returns_the_whole_roster():
    roster = ["a", "b", "c"]
    freq = {"a": 2, "b": 1, "c": 1}
    assert _extend_to_tie(roster, freq, 3) == roster
    assert _extend_to_tie(roster, freq, 99) == roster


def test_the_input_roster_is_not_mutated():
    # The helper is called on a caller's ordering that other code still reads.
    roster = ["a", "b", "c"]
    before = list(roster)
    _extend_to_tie(roster, {"a": 2, "b": 2, "c": 1}, 1)
    assert roster == before
