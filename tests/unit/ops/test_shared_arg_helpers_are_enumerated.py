"""A helper that takes ``args`` and is imported by another driver couples their parsers.

THE HAZARD THIS NAMES (found 2026-08-06, D382). ``run_structural_floor._target_deltas``
takes an ``args`` namespace and is imported by ``run_matched_degradation``. Adding an
``args.predict_chunk_size`` read inside it, while giving the flag to only one of the two
parsers, makes it raise ``AttributeError`` the moment the other driver calls it. That is
the D374 failure mode, a caller whose namespace lacks a field the callee reads, except at
RUNTIME in a real job rather than in a test fixture, so nothing catches it until the job
dies partway through.

WHY A TEST RATHER THAN A NOTE. The set of such helpers is not obvious from reading any one
file, and a ``grep`` for the helper's name MISSES multi-line ``from ... import (...)``
blocks, which is exactly how ``_target_deltas`` was absent from the first sweep of this.
The enumeration has to come from the AST, and it has to be re-derived rather than recalled.

WHAT THIS TEST DOES AND DOES NOT DO. It does not forbid the pattern; sharing a helper is
often right. It PINS the set, so that adding a new cross-driver ``args`` helper, or making
an existing one read a new field, is a deliberate act that updates this list and thinks
about every caller's parser. It also asserts the specific invariant that matters today:
no SHARED helper reads a field that only some drivers declare.
"""

from __future__ import annotations

import ast
import collections
import functools
import pathlib

from tests.conftest import WORKTREE_ROOT

_ROOT = WORKTREE_ROOT / "scripts/resdec_mhe"

# Every helper that (a) takes an `args` parameter and (b) is imported by another module.
# Value is the set of importing modules. Re-derive with the scan below, never by hand.
_EXPECTED_SHARED_ARG_HELPERS: dict[tuple[str, str], frozenset[str]] = {
    ("captum_composite_attribution.py", "seaad_encoder_chunk_size"): frozenset(
        {"ccc_composite_attribution.py", "run_attention_attribution.py"}
    ),
    ("captum_composite_attribution.py", "stamp_encoder_chunk"): frozenset(
        {"ccc_composite_attribution.py", "run_attention_attribution.py"}
    ),
    # Added by c5e728d, which gave attribution a reference-point stamp, and pinned here
    # 2026-09-03 when a full-suite run caught the drift. Checked before pinning, which is what
    # this list is for: the two helpers that read a field read `args.splits_path` and
    # `args.ig_baseline`, and `gradient_shap_smoothgrad_attribution.py`'s parser declares both,
    # so no caller can reach them with a namespace that lacks one.
    ("captum_composite_attribution.py", "_fold_donor_mean_baseline"): frozenset(
        {"gradient_shap_smoothgrad_attribution.py"}
    ),
    ("captum_composite_attribution.py", "_require_shuffle_baseline_choice"): frozenset(
        {"gradient_shap_smoothgrad_attribution.py"}
    ),
    ("captum_composite_attribution.py", "stamp_ig_baseline"): frozenset(
        {"gradient_shap_smoothgrad_attribution.py"}
    ),
    ("captum_composite_attribution.py", "stamp_shuffle_baseline"): frozenset(
        {"gradient_shap_smoothgrad_attribution.py"}
    ),
    ("compute_oof.py", "process_oof_fold"): frozenset(
        {"build_tabpfn_cache_cogn_residual.py"}
    ),
    ("compute_outer.py", "process_outer_fold"): frozenset(
        {"build_tabpfn_cache_cogn_residual.py"}
    ),
    ("run_occlusion.py", "_load_base_context"): frozenset({"run_structural_floor.py"}),
    ("run_occlusion.py", "_seaad_chunk_batches"): frozenset({"run_structural_floor.py"}),
    ("run_structural_floor.py", "_target_deltas"): frozenset(
        {"run_matched_degradation.py"}
    ),
}

# Fields declared by only SOME drivers. A shared helper reading one of these breaks every
# caller whose parser lacks it. `predict_chunk_size` is the live example: it exists on
# run_occlusion.py and run_per_gene_faithfulness.py and nowhere else (#444).
_PARTIALLY_DECLARED_FIELDS = frozenset({"predict_chunk_size"})


@functools.lru_cache(maxsize=1)
def _scan() -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]]]:
    """Return ({(module, helper): importers}, {(module, helper): args fields read}).

    AST-based on both sides: `ast.ImportFrom` sees multi-line import blocks that a regex
    over `from X import Y` does not.

    CACHED because all three tests in this file ask the same question of an unchanging tree.
    Measured 2026-08-07: the scan walks 185 files under scripts/resdec_mhe and parses each
    TWICE (a takes_args pass and an importers pass), so three independent calls cost about
    1110 `ast.parse` invocations per run against 370 for one. That is a 3x reduction with no
    assertion weakened, which is the only kind of test speedup worth taking: it removes
    duplicated work, it does not remove coverage.

    Safe because nothing in this file writes to the tree it scans. If a future test ever
    mutates a script under `scripts/resdec_mhe`, it must call `_scan.cache_clear()`.
    """
    files = sorted(_ROOT.rglob("*.py"))
    takes_args: dict[tuple[str, str], set[str]] = {}
    for f in files:
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:  # pragma: no cover - a broken file is another test's problem
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            params = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
            if "args" not in params:
                continue
            takes_args[(f.stem, node.name)] = {
                x.attr for x in ast.walk(node)
                if isinstance(x, ast.Attribute)
                and isinstance(x.value, ast.Name)
                and x.value.id == "args"
            }

    importers: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for f in files:
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:  # pragma: no cover
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module.split(".")[-1]
                for alias in node.names:
                    importers[(mod, alias.name)].add(f.name)

    shared: dict[tuple[str, str], set[str]] = {}
    fields: dict[tuple[str, str], set[str]] = {}
    for (mod, name), read in takes_args.items():
        imps = importers.get((mod, name))
        if imps:
            key = (f"{mod}.py", name)
            shared[key] = set(imps)
            fields[key] = read
    return shared, fields


def test_the_set_of_cross_driver_args_helpers_is_the_pinned_one() -> None:
    """FAILS ON: a new shared `args` helper appearing without anyone noticing.

    Not a prohibition. Adding one is fine and often right; adding one SILENTLY is how a
    per-driver change becomes a cross-driver break.
    """
    shared, _ = _scan()
    got = {k: frozenset(v) for k, v in shared.items()}
    assert got == _EXPECTED_SHARED_ARG_HELPERS, (
        "the set of helpers taking `args` and imported across modules changed.\n"
        f"  added:   {sorted(set(got) - set(_EXPECTED_SHARED_ARG_HELPERS))}\n"
        f"  removed: {sorted(set(_EXPECTED_SHARED_ARG_HELPERS) - set(got))}\n"
        "Update the pinned dict, and for each ADDED entry check that EVERY importing "
        "module's parser declares every args field the helper reads."
    )


def test_no_shared_helper_reads_a_field_only_some_drivers_declare() -> None:
    """FAILS ON: the D382 bug, a shared helper reading a partially-declared field.

    This is the invariant, not the enumeration: `_target_deltas` may read `args.seed`
    because every caller declares it, and may NOT read `args.predict_chunk_size` unless
    every caller does.
    """
    _, fields = _scan()
    offenders = {
        key: sorted(read & _PARTIALLY_DECLARED_FIELDS)
        for key, read in fields.items()
        if read & _PARTIALLY_DECLARED_FIELDS
    }
    assert not offenders, (
        f"shared `args` helper(s) read a field only some drivers declare: {offenders}. "
        "Either declare it in EVERY importing driver's parser, or pass it as an explicit "
        "keyword argument instead of widening the helper's args dependency."
    )


def test_the_scan_finds_the_helper_that_motivated_it() -> None:
    """The scan must not pass vacuously.

    A regex sweep over `from X import Y` missed `_target_deltas` entirely, because its
    import is a multi-line parenthesised block, and reported "only two helpers" while the
    AST finds seven. A scan-based guard that cannot see its own motivating case is worse
    than none, so this pins that case explicitly.
    """
    shared, fields = _scan()
    key = ("run_structural_floor.py", "_target_deltas")
    assert key in shared, "the scan lost the helper this guard exists for"
    assert "run_matched_degradation.py" in shared[key]
    assert "seed" in fields[key], "expected _target_deltas to read args.seed"
