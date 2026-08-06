"""No launch script may read ``$?`` after a command substitution has already run.

THE DEFECT THIS NAMES (measured 2026-08-06). ``echo "$(date -Is) job rc=$?"`` reports
the exit status of ``date``, not the job: bash expands the command substitution first,
which resets ``$?``. ``.scratchpad/matched_deg/run.log`` recorded ``rc=0`` directly
beneath the traceback that killed the #428 run.

It matters because the sentinel workflow reads these logs. A sentinel signals that a
RESOURCE was released, so a failed arm still correctly releases its GPU, and the log
line is then the only record of whether the arm produced anything. With ``rc`` pinned to
0 a crashed run and a clean one are indistinguishable in the artifact that outlives the
process.

Scoped to ``.scratchpad``, which is where this project's launch scripts live. The check
is TEXTUAL because the defect is textual: ``$?`` appearing to the right of a ``$(...)``
inside one double-quoted string. Comment lines are skipped, because the fix's own
explanatory comments quote the broken form and would otherwise flag every fixed file.

DO NOT WIDEN THE PATTERN TO DROP THE QUOTES. The obvious "improvement" is to match a
``$(...)`` followed by ``$?`` anywhere on a line, on the theory that quoting is
incidental. It is not, and the wider pattern would flag CORRECT code::

    out=$(cmd); rc=$?      # rc IS cmd's status: `;` ends the command, so $? is cmd's

The defect requires both to sit inside ONE expansion, where the substitution completes
during that expansion and overwrites ``$?`` before it is read. Separated by ``;`` or by a
newline they are the standard, correct idiom. Swept the tree 2026-08-06: zero unquoted
same-line occurrences exist, so the narrower pattern currently loses nothing and the
wider one would only add false positives on the idiom the fix itself uses.
"""
from __future__ import annotations

import re

import pytest

from tests.conftest import WORKTREE_ROOT

# `$?` anywhere after a `$(...)` within the same double-quoted string.
_BROKEN = re.compile(r'"[^"\n]*\$\([^)\n]*\)[^"\n]*\$\?[^"\n]*"')


def _scripts() -> list:
    root = WORKTREE_ROOT / ".scratchpad"
    return sorted(root.rglob("*.sh")) if root.is_dir() else []


def _offenders() -> list[str]:
    out = []
    for p in _scripts():
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if _BROKEN.search(line):
                out.append(f"{p.relative_to(WORKTREE_ROOT)}:{i}: {line.strip()}")
    return out


@pytest.mark.skipif(not _scripts(), reason="no launch scripts on this checkout")
def test_no_launch_script_reads_rc_after_a_command_substitution():
    offenders = _offenders()
    assert not offenders, (
        "these lines read $? after a command substitution, so the logged rc is the "
        "substitution's status and is always 0. Capture `rc=$?` on its own line "
        "immediately after the command:\n  " + "\n  ".join(offenders)
    )


def test_the_detector_matches_the_broken_form_and_not_the_fix():
    """Guard the guard.

    A scan-based check passes trivially if its pattern matches nothing, which is how
    this class of test goes quietly vacuous. This pins both directions on the exact
    strings involved.
    """
    assert _BROKEN.search('echo "$(date -Is) $R rc=$?" >> $LOG'), "must catch the real idiom"
    assert not _BROKEN.search('echo "$(date -Is) $R rc=$rc" >> $LOG'), "must not flag the fix"
    assert not _BROKEN.search("rc=$?"), "a bare capture on its own line is correct"
