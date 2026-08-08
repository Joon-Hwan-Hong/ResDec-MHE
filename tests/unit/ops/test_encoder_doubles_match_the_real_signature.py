"""Every test double for ``forward_with_cached_cell_emb`` must accept what the real one does.

THE DEFECT THIS NAMES, and it fired TWICE on 2026-08-08 (D442). A test double is a SECOND
DEFINITION of a producer-facing interface. When a producer starts passing a keyword the real
method has, every double that does not accept it raises ``TypeError`` -- in a file nobody
opened, so a targeted run on the edited file cannot see it.

    run_counterfactuals.py started passing ``return_attention_weights=False``
    -> ``_FakeEncoder`` in test_counterfactuals_region_slot.py had signature
       ``(self, batch, cell_emb)``
    -> TypeError, in a file untouched by that change

That is the same shape as the args-fixture defect ``tests/support/driver_args.py`` exists to
remove, one layer down: there it was a hand-copied DEST LIST, here it is a hand-copied
SIGNATURE. Its docstring records why a narrow guard is not enough: "A guard whose scope does
not match its defect's scope is a note, not prevention." NINE classes define this method
across ``tests/``, so the guard is written over all of them rather than over the one that
broke.

WHAT IS AND IS NOT REQUIRED. A double does NOT have to declare every keyword: it has to be
CALLABLE with them, which is why this binds arguments with ``inspect.signature`` rather than
comparing parameter names. A double that legitimately absorbs extras via ``**kwargs``
therefore passes. The rule is about what a caller can do, not about how the double spells it.

SCOPED TO KEYWORD-ONLY INTERPRETABILITY OPTIONS. The real method's first two parameters,
``batch`` and ``cell_emb``, are the load-bearing positional contract and every double already
matches them. The keyword options are the drifting part, because they are added one at a time
as new attribution paths need them.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from src.models.full_model import CognitiveResilienceModel

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_METHOD = "forward_with_cached_cell_emb"


def _real_keyword_options() -> list[str]:
    """The keyword-only-style options the real method offers, minus the two positionals."""
    params = inspect.signature(getattr(CognitiveResilienceModel, _METHOD)).parameters
    return [
        name for name, p in params.items()
        if name not in ("self", "batch", "cell_emb")
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]


def _doubles() -> list[tuple[Path, str, ast.FunctionDef]]:
    """Every class under ``tests/`` that DEFINES the method itself, by AST.

    Found by parsing rather than by importing: several of these modules pull in torch,
    captum or a real encoder at import time, and a signature check must not depend on
    whether an unrelated module is importable on this box.

    Classes that INHERIT the method from ``tests.support.encoder_double`` are correct by
    construction and do not appear here; the shared base's own definition does, because
    ``tests/support`` is inside this tree, so the one definition everything else relies on
    is itself checked.
    """
    found: list[tuple[Path, str, ast.FunctionDef]] = []
    for path in sorted(_TESTS_ROOT.rglob("*.py")):
        if path == Path(__file__):          # this file only MENTIONS the name, in prose
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:  # pragma: no cover - a broken test file is its own failure
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == _METHOD:
                        found.append((path, node.name, item))
    return found


def _accepts(fn: ast.FunctionDef, keyword: str) -> bool:
    """Can ``fn`` be called with ``keyword=...``?"""
    if fn.args.kwarg is not None:          # **kwargs absorbs anything, legitimately
        return True
    names = (
        [a.arg for a in fn.args.posonlyargs]
        + [a.arg for a in fn.args.args]
        + [a.arg for a in fn.args.kwonlyargs]
    )
    return keyword in names


def test_the_real_method_still_declares_keyword_options():
    """Guard the guard: if the real signature loses its options, the scan below is vacuous."""
    options = _real_keyword_options()
    assert "return_attention_weights" in options, (
        f"{_METHOD} no longer declares return_attention_weights; this guard's premise is "
        f"gone. Declared options: {options}"
    )


def test_the_scan_finds_the_shared_base_that_everything_else_inherits():
    """Guard the guard: a scan matching nothing would pass for the wrong reason.

    NOT a count. Most doubles now INHERIT the method, so counting definitions would fall
    as the duplication this guard exists to remove gets removed, and the threshold would
    have to be lowered every time -- a check that weakens itself. The invariant that does
    not drift is that the ONE shared definition is in the search space.
    """
    names = {f"{p.name}::{cls}" for p, cls, _ in _doubles()}
    assert "encoder_double.py::CachedCellEmbDouble" in names, (
        "the scan did not find the shared base's own definition, so it is looking in the "
        f"wrong place or matching the wrong name. Found: {sorted(names)}"
    )


@pytest.mark.parametrize(
    "source, keyword, expected",
    [
        ("def f(self, batch, cell_emb): ...", "return_attention_weights", False),
        ("def f(self, batch, cell_emb, *, return_attention_weights=None): ...",
         "return_attention_weights", True),
        ("def f(self, batch, cell_emb, **kw): ...", "return_attention_weights", True),
        ("def f(self, batch, cell_emb, return_attention_weights=None): ...",
         "return_hgt_attention", False),
    ],
)
def test_the_acceptance_check_itself_detects_a_bad_signature(source, keyword, expected):
    """MUTATION PROBE, built in: the check must FAIL on its own named defect.

    A guard is unverified until it fails on the thing it exists to catch. The first case
    is the exact signature that raised TypeError in test_counterfactuals_region_slot.py,
    and the last is a double that accepts ONE option and would still break on the next.
    """
    fn = ast.parse(source).body[0]
    assert isinstance(fn, ast.FunctionDef)
    assert _accepts(fn, keyword) is expected


@pytest.mark.parametrize("keyword", _real_keyword_options())
def test_every_double_accepts_every_real_keyword_option(keyword):
    """A double a producer cannot call the way it calls the real encoder is a latent TypeError."""
    offenders = [
        f"{path.relative_to(_TESTS_ROOT)}::{cls}"
        for path, cls, fn in _doubles()
        if not _accepts(fn, keyword)
    ]
    assert not offenders, (
        f"these {_METHOD} doubles cannot be called with {keyword!r}, so a producer that "
        f"starts passing it raises TypeError in files nobody edited:\n  "
        + "\n  ".join(offenders)
        + f"\n\nAccept it explicitly (preferred: the next unknown keyword then still fails "
        f"loudly) or via **kwargs. Real options: {_real_keyword_options()}"
    )
