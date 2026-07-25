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
from collections import Counter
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


# Floor per root, well under the measured counts (scripts 237, src 177 as of
# 2026-07-25). A single total would be met by either tree alone, which is exactly the
# regression this pins: dropping one root from the scan halves the coverage silently.
_MIN_FILES_PER_ROOT = 100


def test_the_scan_actually_reaches_both_trees():
    """A guard that silently scanned nothing, or only one tree, would pass forever.

    The expected roots are written out as a LITERAL rather than taken from
    ``_SCANNED_ROOTS``, which is the same constant that drove the discovery: comparing
    a result against its own input holds by construction and cannot see a root being
    removed from both places at once.
    """
    files = _python_files()
    per_root = Counter(path.relative_to(_WORKTREE_ROOT).parts[0] for path in files)

    assert set(per_root) == {"scripts", "src"}
    for root, count in per_root.items():
        assert count >= _MIN_FILES_PER_ROOT, (
            f"only {count} python file(s) found under {root}/; expected at least "
            f"{_MIN_FILES_PER_ROOT}"
        )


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
        except UnicodeDecodeError as exc:
            # A non-UTF-8 file is a broken entry point for the same reason a
            # syntactically invalid one is, and it must be REPORTED in the list rather
            # than raised out of the test, where it would mask every file after it.
            broken.append(
                f"{path.relative_to(_WORKTREE_ROOT)}: "
                f"{type(exc).__name__}: {exc.reason}"
            )

    assert not broken, (
        f"{len(broken)} file(s) under {list(_SCANNED_ROOTS)} do not parse:\n  "
        + "\n  ".join(broken)
    )
