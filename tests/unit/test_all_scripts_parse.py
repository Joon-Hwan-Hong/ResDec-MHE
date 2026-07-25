"""Every ``*.py`` under ``scripts/`` and ``src/`` must at least PARSE.

``scripts/resdec_mhe/cogn_residual/run_differential_analysis.py`` did not parse from
commit ``7b0c614`` (2026-05-04) until it was repaired 214 commits and roughly twelve
weeks later. The whole suite was green throughout, because no test imported that
script and nothing else in the repo did either. A syntactically broken entry point is
invisible to a test suite that only covers what it imports, and it fails at the worst
possible moment: when an operator finally runs it.

Parse, do NOT import. Importing executes module-level code, which in this repo means
pulling torch, captum, lightning and cuML, opening config files and in some modules
touching the GPU. ``ast.parse`` needs none of that, so this guard stays fast and
dependency-free, and it covers entry points no test will ever import.

What it does NOT cover, deliberately: an ImportError, a NameError at module scope, or
any other runtime failure. Those need a real import or a real run. This is the
cheapest guard that would have caught the twelve-week defect, not a substitute for
the ones that catch the rest.
"""
from __future__ import annotations

import ast
from pathlib import Path

_WORKTREE_ROOT = Path(__file__).resolve().parents[2]
_SCANNED_ROOTS = ("scripts", "src")


def _python_files() -> list[Path]:
    return sorted(
        path
        for root in _SCANNED_ROOTS
        for path in (_WORKTREE_ROOT / root).rglob("*.py")
        if "__pycache__" not in path.parts
    )


def test_the_scan_actually_reaches_both_trees():
    """A guard that silently scanned nothing would pass forever."""
    files = _python_files()
    roots = {path.relative_to(_WORKTREE_ROOT).parts[0] for path in files}
    assert roots == set(_SCANNED_ROOTS)
    assert len(files) > 100, f"only {len(files)} python file(s) found; expected the repo"


def test_every_script_and_source_file_parses():
    broken: list[str] = []
    for path in _python_files():
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            broken.append(
                f"{path.relative_to(_WORKTREE_ROOT)}:{exc.lineno}: "
                f"{type(exc).__name__}: {exc.msg}"
            )

    assert not broken, (
        f"{len(broken)} file(s) under {list(_SCANNED_ROOTS)} do not parse:\n  "
        + "\n  ".join(broken)
    )
