"""Refuse a second definition of any method's path, scorer, or refused alternative.

No test compared any two of the path-table copies before this file existed,
and that absence is why every divergence between them survived: an artifact resolved
to a different class in one module, a csv with no provenance stamps in another, two
consumers reading a same-shaped file computed on a different quantity, and two
incompatible estimands for the gradient trio.

The scan-based assertions carry EXPLICIT allowlists rather than being written loosely
enough to pass. Each entry names why the module is exempt, so the list doubles as the
record of what is still to migrate: a module drops off it when it is migrated, and a
module that is NOT on it and reintroduces a private definition fails here.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

import pytest

from tests.conftest import WORKTREE_ROOT

from src.analysis.whole_model import method_registry as reg

# Modules that still carry their own per-method path table. Migrating one means
# deleting its entry here. This is a work list, not a permanent exemption.
# The label-based driver is NOT merely unmigrated: its ROSMAP entries point at the
# refreshed distributional tree rather than the deployed one, per method, so it cannot
# derive from the registry's ROSMAP paths without changing which files it reads. That
# repointing changes reported numbers and belongs to the estimand-decisions plan.
_PATH_TABLE_NOT_YET_MIGRATED = {
    "scripts/resdec_mhe/whole_model/run_label_based_transport.py",
}

# Modules that score a per-cell-type vector on a PANEL SUM rather than on the P6
# mean over each cell type's own retained gene list. The registry names that field as
# a departure from the P6 definition; these consumers read it anyway. Measured, the
# two rank cell types differently (Spearman about 0.93 to 0.95, top-5 overlap 3/5 to
# 4/5), so this is an estimand divergence and not a rescaling. Resolving it changes
# reported numbers and belongs to the estimand-decisions plan.
# The modules that still read the panel SUM, and why each one legitimately does.
# Ranking on it is what the registry refuses; reporting it as a magnitude is not.
_PANEL_SUM_SCORERS = {
    # Reports total_abs_attribution as a magnitude COLUMN on both targets, while its
    # ranks come from the registry. A sum is the honest quantity for that column.
    "scripts/resdec_mhe/resilience_ops/build_supp_table_s6.py",
    # The sunburst's arc LENGTH is proportional to the panel sum, an attribution mass.
    # A top-K mean is not a mass, so migrating the arcs would make them meaningless.
    "scripts/resdec_mhe/interpretability/make_readme_fig3_methods_grid.py",
}

# Scorers that legitimately live outside the registry, named ONE AT A TIME rather than
# by module. Allowlisting a whole module is what previously hid eight local scorers:
# two modules were listed for their panel-sum use and that silently exempted every
# other scorer they defined.
_LOCAL_SCORERS_WITH_A_REASON = {
    # These two DRAW a field rather than score it. The tornado plots the SIGNED
    # delta, whose sign is the thing the panel is about, and the slope chart plots
    # the raw conditional MI on its own axis. Routing either through a registry
    # scorer would discard exactly what is being displayed.
    "scripts/resdec_mhe/interpretability/make_readme_fig3_methods_grid.py::_draw_loco_tornado",
    "scripts/resdec_mhe/interpretability/make_readme_fig3_methods_grid.py::_draw_cmi_slope",
}

_REGISTRY_RELPATH = "src/analysis/whole_model/method_registry.py"

# How many labels a string sequence must share with the registry display order before
# it counts as a restatement. The largest LEGITIMATE subset in the scanned set shares
# 5 of 11, so 8 separates a copy from a subset without tuning to any one module.
_OVERLAP_MIN = 8

# The modules that CONSUME the eleven-method consensus. The invariant is scoped to
# this set on purpose: outside it, reading one of these fields is legitimate. The
# PRODUCERS write the same field names (``conditional_mi.py`` emits
# ``conditional_mi_given_pathology``, ``run_loco_zero_out.py`` emits
# ``delta_r2_vs_canonical``, the captum producers emit ``mean_abs_attribution``), and
# other analyses read them for their own purposes. A scan over all production code
# cannot tell a producer from a duplicated scorer, so it is not attempted.
_CONSENSUS_CONSUMERS = {
    "scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py",
    "scripts/resdec_mhe/interpretability/make_readme_fig3_consensus_causal.py",
    "scripts/resdec_mhe/interpretability/make_readme_figbeta_bars.py",
    "scripts/resdec_mhe/interpretability/make_readme_fig3_methods_grid.py",
    "scripts/resdec_mhe/interpretability/make_readme_fig4_upset.py",
    "scripts/resdec_mhe/interpretability/run_11method_gene_jaccard.py",
    "scripts/resdec_mhe/resilience_ops/fig_s3_interpretability_panel.py",
    "scripts/resdec_mhe/resilience_ops/build_supp_table_s6.py",
    "scripts/resdec_mhe/whole_model/run_fidelity_anchor.py",
    "scripts/resdec_mhe/whole_model/run_gradient_trio_transport.py",
    "scripts/resdec_mhe/whole_model/run_attention_family_transport.py",
    "scripts/resdec_mhe/whole_model/run_label_based_transport.py",
    "src/analysis/whole_model/transport_concordance.py",
}


@lru_cache(maxsize=None)
def _parsed(rel: str) -> ast.Module:
    """Parse one scanned module once. Five scans walk the same set of files."""
    return ast.parse((WORKTREE_ROOT / rel).read_text())


def _fields_actually_read(path: Path) -> set[str]:
    """Field names the module SUBSCRIPTS, not ones it merely mentions.

    A docstring naming the alternative it refuses is the opposite of reading it, so a
    substring scan cannot be used: the registry and two drivers name
    ``total_abs_attribution`` precisely to record that they do NOT read it.
    """
    read: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if isinstance(node.slice.value, str):
                read.add(node.slice.value)
        elif isinstance(node, ast.Call):
            # ``.get("field")`` and ``record.get("field", default)``
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "get" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    read.add(first.value)
    return read


def _production_python() -> list[Path]:
    """Every production module, tests and archives excluded."""
    out: list[Path] = []
    for root in ("src", "scripts"):
        for path in (WORKTREE_ROOT / root).rglob("*.py"):
            parts = set(path.parts)
            if "__pycache__" in parts or "archive" in parts:
                continue
            out.append(path)
    return sorted(out)


def _string_constants(path: Path) -> set[str]:
    """Every string CONSTANT in the module, docstrings excluded.

    A path shape named in prose is a description; one built as a literal is a second
    definition, and only the latter can drift from the registry.
    """
    tree = ast.parse(path.read_text())
    docstrings = {
        ast.get_docstring(n) for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
    }
    # Strings passed as ``help=`` are user-facing description, not a definition that
    # can be joined into a path. WHAT THIS THEREFORE DOES NOT COVER: help text can
    # still go STALE against the registry, and has, having once claimed that all seven
    # SEA-AD summaries sit under the per-region interpretability dir when LOCO does
    # not. Nothing here catches that; it needs a reader.
    help_strings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "help" and isinstance(kw.value, ast.Constant):
                    if isinstance(kw.value.value, str):
                        help_strings.add(kw.value.value)
                elif kw.arg == "help" and isinstance(kw.value, ast.JoinedStr):
                    for v in kw.value.values:
                        if isinstance(v, ast.Constant) and isinstance(v.value, str):
                            help_strings.add(v.value)
    skip = docstrings | help_strings
    return {
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and n.value not in skip
    }


def _rel(path: Path) -> str:
    return str(path.relative_to(WORKTREE_ROOT))


def test_no_module_outside_the_registry_defines_a_per_cell_type_scorer():
    """The scorers exist ONCE. Checked by AST for a top-level ``def`` whose body reads
    a known scored field, so a renamed copy is caught as well as a verbatim one."""
    fields = {
        "mean_abs_attribution",
        "wasserstein_per_gene_mean",
        "conditional_mi_given_pathology",
        "delta_r2_vs_canonical",
        "mean_importance",
    }
    offenders: list[str] = []
    for path in _production_python():
        rel = _rel(path)
        if rel == _REGISTRY_RELPATH or rel not in _CONSENSUS_CONSUMERS:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            literals = {
                n.value for n in ast.walk(node)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            }
            hits = literals & fields
            # A function naming a scored field AND building a dict keyed by cell type
            # is a scorer. Reading one field for another purpose is not.
            builds_ct_map = any(
                isinstance(n, ast.Constant) and n.value == "cell_type"
                for n in ast.walk(node)
            )
            if hits and builds_ct_map:
                if rel in _PANEL_SUM_SCORERS and hits <= {"mean_abs_attribution"}:
                    continue
                offenders.append(f"{rel}::{node.name} reads {sorted(hits)}")
    unexpected = [
        o for o in offenders
        if o.split(" reads ")[0] not in _LOCAL_SCORERS_WITH_A_REASON
    ]
    assert unexpected == [], (
        "a per-cell-type scorer is defined outside the registry:\n  "
        + "\n  ".join(unexpected)
    )


def test_the_panel_sum_allowlist_is_exactly_the_modules_that_still_use_it():
    """The allowlist must not rot in either direction. A module that stops reading the
    panel sum has to leave the list, and one that starts has to be a deliberate
    addition rather than a silent pass."""
    scoring = {
        rel for rel in _CONSENSUS_CONSUMERS
        if "total_abs_attribution" in _fields_actually_read(WORKTREE_ROOT / rel)
    }
    assert _PANEL_SUM_SCORERS <= scoring, (
        "these modules are allowlisted as panel-sum scorers but no longer read the "
        f"field: {sorted(_PANEL_SUM_SCORERS - scoring)}"
    )
    assert scoring <= _PANEL_SUM_SCORERS, (
        "a consensus consumer reads total_abs_attribution and is not allowlisted: "
        f"{sorted(scoring - _PANEL_SUM_SCORERS)}"
    )


def test_the_migrated_consumers_import_the_registry_rather_than_restating_it():
    """The modules Task 3 and Task 4 migrated must resolve through the registry."""
    migrated = [
        "scripts/resdec_mhe/interpretability/make_consensus_heatmap_figure.py",
        "scripts/resdec_mhe/interpretability/make_readme_fig3_consensus_causal.py",
        "src/analysis/whole_model/transport_concordance.py",
        "scripts/resdec_mhe/whole_model/run_fidelity_anchor.py",
    ]
    for rel in migrated:
        source = (WORKTREE_ROOT / rel).read_text()
        assert "method_registry" in source, f"{rel} does not import the registry"
        assert "_ct_score_from_" not in source, (
            f"{rel} still references a private scorer name; the registry owns them"
        )


@pytest.mark.parametrize(
    "scorer,refused",
    [
        ("score_captum", "total_abs_attribution"),
        ("score_wasserstein", "provenance.source"),
        ("score_cmi", "unconditional_mi"),
        ("score_loco", "base_delta_r2"),
    ],
)
def test_each_scorer_still_records_the_alternative_it_refuses(scorer, refused):
    """Those refusals ARE the estimand decision. Every one of the alternatives would
    produce a plausible per-cell-type vector that ranks differently, so a tidy-up
    deleting the docstring removes the only record of which was chosen."""
    doc = getattr(reg, scorer).__doc__ or ""
    assert refused in doc, (
        f"{scorer} no longer records that it refuses {refused!r}; that sentence is "
        "the estimand decision and cannot be dropped as boilerplate"
    )


def test_no_consensus_consumer_restates_the_method_display_order():
    """The display order existed in four copies and one of them had DRIFTED, so a
    reader comparing two figures was comparing two different method sets.

    Matching is deliberately fuzzy and walks the WHOLE tree. An exact, top-level-only
    comparison catches the verbatim copy, which is the harmless one, and misses every
    copy that can actually cause the drift the docstring names: a reordered copy, one
    returned from a function, or one nested inside a conditional. So any string
    sequence overlapping the registry order in at least ``_OVERLAP_MIN`` of its labels
    counts, which clears every legitimate subset in the scanned set (the largest is
    5 of 11) by a wide margin.
    """
    offenders: list[str] = []
    for rel in sorted(_CONSENSUS_CONSUMERS):
        tree = _parsed(rel)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.List, ast.Tuple)):
                continue
            labels = [
                e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(labels) != len(node.elts):
                continue
            overlap = len(set(labels) & set(reg.METHOD_ORDER))
            if overlap >= _OVERLAP_MIN:
                offenders.append(f"{rel}:{node.lineno} {labels}")
    assert offenders == [], (
        "the method display order is restated outside the registry at:\n  "
        + "\n  ".join(offenders)
        + "\nimport METHOD_ORDER instead; a reordered or nested copy drifts exactly "
        "as a verbatim one does"
    )


def test_the_display_order_scan_still_clears_the_legitimate_subsets():
    """The fuzzy threshold is only safe while it stays clear of the real subsets, and
    those grow as methods are added. Pinning the largest legitimate overlap here means
    a future subset that creeps up on the threshold fails HERE, naming the tuning
    decision, rather than surfacing as a mystery failure in the scan above."""
    largest = 0
    for rel in sorted(_CONSENSUS_CONSUMERS):
        tree = _parsed(rel)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.List, ast.Tuple)):
                continue
            labels = [
                e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(labels) != len(node.elts):
                continue
            overlap = len(set(labels) & set(reg.METHOD_ORDER))
            if overlap < _OVERLAP_MIN:
                largest = max(largest, overlap)
    assert largest < _OVERLAP_MIN, "unreachable: the scan above would have caught it"
    assert largest <= _OVERLAP_MIN - 3, (
        f"a legitimate method subset now overlaps the registry order in {largest} of "
        f"{len(reg.METHOD_ORDER)} labels, leaving only {_OVERLAP_MIN - largest} of "
        "margin under the scan threshold; raise _OVERLAP_MIN deliberately or give the "
        "subset its own registry constant"
    )


def test_the_consensus_panel_counts_only_the_votes_of_the_rank_methods():
    """BEHAVIOUR, not constants. An earlier version of this test asserted only that
    three module-level names had the right values, and it passed when the counting
    LOOP was changed to iterate every displayed panel: the constants stayed correct
    while the figure counted the wrong set. That is the wrong-conclusion failure class,
    a published count over eleven methods under an axis reading "of 10".

    So the summaries are built here and driven through the real loader. Conditional MI
    is given a top-5 of cell types no other method ranks, which is the only
    construction under which a vote from it is visible in the output at all.
    """
    import importlib

    figbeta = importlib.import_module(
        "scripts.resdec_mhe.interpretability.make_readme_figbeta_bars"
    )
    # The voting methods rank only THREE cell types between them, leaving two of
    # the five drawn slots open. Without that headroom a conditional-MI vote is
    # invisible whether or not it is counted, because five cell types at ten
    # votes each would fill the panel and a cell type at one vote could never
    # appear. A fixture that cannot expose the defect cannot test for it.
    cmi_only = [f"CMI_ONLY_{i}" for i in range(5)]
    shared = [f"SHARED_{i}" for i in range(3)]
    top5 = {m: [(ct, 1.0) for ct in shared] for m in reg.METHOD_ORDER}
    top5["CMI"] = [(ct, 1.0) for ct in cmi_only]

    consensus = figbeta.consensus_from_method_top5(top5)
    assert len(consensus) == 3, (
        "the fixture leaves two slots open on purpose; if they filled, the "
        f"panel counted a non-voting method. got {consensus}"
    )
    drawn = {ct for ct, _ in consensus}
    assert not (drawn & set(cmi_only)), (
        "a cell type ranked ONLY by a non-voting method reached the consensus panel, "
        f"so the count is taken over every displayed panel rather than over "
        f"{len(reg.RANK_CONSENSUS_METHODS)} voting methods; got {sorted(drawn)}"
    )
    assert all(
        count <= len(reg.RANK_CONSENSUS_METHODS) for _, count in consensus
    ), "a consensus count exceeds the number of methods entitled to vote"
    assert figbeta.X_AXIS_LABELS["Consensus"].endswith(
        f"(of {len(reg.RANK_CONSENSUS_METHODS)})"
    ), "the consensus axis label disagrees with the set it counts over"


def test_the_consensus_tie_break_is_deterministic_and_not_insertion_order():
    """The last consensus slot is routinely a tie, because the counts are small
    integers over few methods. Resolving it by ``Counter`` insertion order would let
    the voting set's iteration order decide a published bar, so the tie-break must not
    move when the vote arrives in a different order."""
    import importlib

    figbeta = importlib.import_module(
        "scripts.resdec_mhe.interpretability.make_readme_figbeta_bars"
    )
    tied = ["Zebra", "Alpha", "Mango", "Delta", "Kilo", "Bravo"]
    forward = {m: [(ct, 1.0) for ct in tied[:5]] for m in reg.METHOD_ORDER}
    forward["IG"] = [(ct, 1.0) for ct in tied[1:6]]
    reverse = {m: [(ct, 1.0) for ct in reversed(tied[:5])] for m in reg.METHOD_ORDER}
    reverse["IG"] = [(ct, 1.0) for ct in reversed(tied[1:6])]

    assert (
        figbeta.consensus_from_method_top5(forward)
        == figbeta.consensus_from_method_top5(reverse)
    ), (
        "the consensus panel changed when the same votes arrived in a different "
        "order, so an arbitrary tie-break is deciding a drawn bar"
    )


def test_the_bar_figure_loco_panel_agrees_with_the_registry_scorer():
    """Nothing else pins this. The bar panel's LOCO values used to be taken as a
    MAGNITUDE, which agrees with the registry's signed score for every cell type whose
    removal hurts and disagrees for every cell type whose removal helps. A summary
    containing at least one positive delta is therefore the only input that separates
    the two, and a fixture without one would make this test vacuous."""
    import importlib

    figbeta = importlib.import_module(
        "scripts.resdec_mhe.interpretability.make_readme_figbeta_bars"
    )
    summary = {
        "per_cell_type": [
            {"cell_type": "load_bearing", "delta_r2_vs_canonical": -0.03},
            {"cell_type": "neutral", "delta_r2_vs_canonical": -0.001},
            {"cell_type": "adversarial", "delta_r2_vs_canonical": 0.02},
        ]
    }
    positive = [
        e for e in summary["per_cell_type"] if e["delta_r2_vs_canonical"] > 0
    ]
    assert positive, "fixture cannot separate the two estimands"
    expected = sorted(reg.score_loco(summary).items(), key=lambda kv: -kv[1])
    assert figbeta._loco_ct_values(summary) == expected
    assert figbeta._loco_ct_values(summary)[-1][1] < 0, (
        "the adversarial cell type must carry a NEGATIVE value; a magnitude would "
        "rank it as though its removal had hurt the model"
    )


def test_the_registry_is_the_only_place_the_seaad_loco_asymmetry_is_expressed():
    """LOCO's SEA-AD path sits in a sibling tree at another depth. If a second module
    hardcodes that shape, the two can drift, which is the defect that blocked the
    per-region consensus in the first place."""
    offenders = [
        rel for rel in _CONSENSUS_CONSUMERS
        if any(
            "whole_model/loco/" in c
            for c in _string_constants(WORKTREE_ROOT / rel)
        )
        and rel not in _PATH_TABLE_NOT_YET_MIGRATED
    ]
    assert offenders == [], (
        "the SEA-AD leave-one-cell-type-out path shape is hardcoded outside the "
        f"registry in: {offenders}"
    )
