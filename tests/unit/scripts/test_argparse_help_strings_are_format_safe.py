"""No driver's --help may crash on an unescaped percent sign.

argparse runs every help string through %-formatting, so a literal percent that is not
doubled is read as a format specifier and `--help` raises instead of printing. This is
invisible to every other test: the flag parses, the driver runs, the analysis is
correct, and only `--help` dies.

It happened here. A `--k-detected-frac` help string containing "5.8% ubiquity" made
argparse read "% u" as a %u specifier, and `run_ccc_moderation.py --help` crashed with
`TypeError: %u format: a real number is required, not dict`. The flag had been added and
its `--help` never invoked.

Static, over the source, so it costs no imports: these drivers pull in torch, lightning
and TabPFN, and importing every one of them to call format_help() would be slower than
the rest of the unit suite combined.
"""
from __future__ import annotations

import ast
import re

import pytest

from tests.conftest import WORKTREE_ROOT

# Legal in an argparse help string: a doubled percent, or a mapping key like
# %(default)s. Anything else is a format specifier argparse will try to satisfy.
#
# Doubled percents are STRIPPED FIRST rather than matched with a lookahead. A naive
# `%(?![%(])` matches the SECOND character of a `%%` pair and flags correctly-escaped
# text, which is how the first version of this detector failed its own unit test.
def _has_bad_percent(text: str) -> bool:
    return bool(re.search(r"%(?!\()", text.replace("%%", "")))

_SCRIPT_ROOT = WORKTREE_ROOT / "scripts"


def _help_strings(path):
    """Yield (lineno, text) for every literal `help=` in an add_argument call."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):  # pragma: no cover - not our concern here
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        for kw in node.keywords:
            if kw.arg != "help":
                continue
            # Literal strings only, including implicit concatenation and explicit
            # `"a" + "b"`, which ast.literal_eval resolves; anything computed at run
            # time is out of scope for a static check and is left alone.
            try:
                val = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(val, str):
                yield node.lineno, val


def _all_scripts():
    return sorted(p for p in _SCRIPT_ROOT.rglob("*.py") if p.is_file())


def test_the_scan_actually_finds_help_strings():
    """Guard the guard: a walker that matched nothing would pass everything."""
    total = sum(len(list(_help_strings(p))) for p in _all_scripts())
    assert total > 100, f"expected the scripts tree to carry many help strings, found {total}"


def test_the_detector_catches_the_real_defect():
    """The exact text that crashed --help must be flagged, and legal forms must not."""
    assert _has_bad_percent("30 of 516 donors is 5.8% ubiquity")
    assert not _has_bad_percent("5.8%% ubiquity")
    assert not _has_bad_percent("default: %(default)s")
    assert not _has_bad_percent("a %% b %(default)s c")
    assert _has_bad_percent("%% then a bare % here")


@pytest.mark.parametrize("path", _all_scripts(), ids=lambda p: p.name)
def test_help_strings_have_no_unescaped_percent(path):
    offenders = [
        (lineno, text) for lineno, text in _help_strings(path)
        if _has_bad_percent(text)
    ]
    assert not offenders, "\n".join(
        f"{path.relative_to(WORKTREE_ROOT)}:{ln} has an unescaped '%' in a help string "
        f"(double it as '%%'): {t[:120]!r}"
        for ln, t in offenders
    )
