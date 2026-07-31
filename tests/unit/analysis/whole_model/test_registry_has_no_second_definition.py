"""Refuse a second definition of any method's path, scorer, or refused alternative.

No test compared any two of the thirteen path-table copies before this file existed,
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
    """The display order existed in three copies and one of them had drifted, so a
    reader comparing two figures was comparing two different method sets. A copy is
    detectable as a module-level list of string constants that equals the registry's
    order, which catches a verbatim restatement under any variable name."""
    offenders: list[str] = []
    for rel in sorted(_CONSENSUS_CONSUMERS):
        path = WORKTREE_ROOT / rel
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name, value = node.targets[0].id, node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name, value = node.target.id, node.value
            else:
                continue
            try:
                literal = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(literal, (list, tuple)) and (
                tuple(literal) == reg.METHOD_ORDER
            ):
                offenders.append(f"{rel}::{name}")
    assert offenders == [], (
        "the method display order is restated outside the registry in: "
        f"{offenders}; import METHOD_ORDER instead"
    )


def test_the_consensus_panel_votes_on_the_rank_methods_not_on_every_panel():
    """The bar figure draws one panel per displayed method and a derived consensus
    panel. Those two sets are NOT the same, and equating them would let a method
    whose per-cell-type ordering is unidentifiable cast a vote in a published count.
    The denominator on the axis must be the voting set's size, not the panel count."""
    import importlib

    figbeta = importlib.import_module(
        "scripts.resdec_mhe.interpretability.make_readme_figbeta_bars"
    )
    assert tuple(figbeta.CONSENSUS_METHODS) == reg.RANK_CONSENSUS_METHODS
    assert len(figbeta.PANEL_ORDER) > len(figbeta.CONSENSUS_METHODS), (
        "every drawn panel now votes, so the figure can no longer display a "
        "method whose ordering is not identifiable without counting it"
    )
    assert figbeta.X_AXIS_LABELS["Consensus"].endswith(
        f"(of {len(reg.RANK_CONSENSUS_METHODS)})"
    ), "the consensus axis label disagrees with the set it counts over"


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
