"""The living documents must agree on every headline number, and the guard must fail on its own defect.

Each test names a specific wrong implementation and fails on it.

1. **Flagging a retraction as a stale value.** A document that corrects a number MUST contain the old
   one: "X was wrong, it is now Y" is the correct way to retract. A checker that flags it pushes writers
   toward deleting the history, which is the opposite of what the record is for.
2. **Whitelisting by a fixed character window.** The first version scanned +/-200 characters for
   retraction language. A mutation probe planted a BARE superseded value a hundred characters from a
   real correction and the guard stayed silent, because both occurrences shared one window. Scoping to
   the clause the match sits in is what makes the guard able to fail.
3. **Scanning the append-only files.** MASTER-INFO and the decision log keep a superseded number in the
   entry that first recorded it, by design. Reporting those would be reporting the archive working.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/audit/verify_headline_agreement.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("verify_headline_agreement", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_retracted_value_is_not_flagged(mod):
    t = "The figure this section previously carried, 0.00364, appeared in no artifact."
    assert not mod.is_bare(t, "0.00364")


def test_a_bare_value_is_flagged(mod):
    t = "Against a chance probability of 0.00364 this is the one result that survives."
    assert mod.is_bare(t, "0.00364")


def test_a_bare_value_beside_a_retraction_is_still_flagged(mod):
    """The defect in (2): the fixed-window version passed this and should not have."""
    t = ("The figure this section previously carried, 0.00364, appeared in no artifact. "
         "Against a chance probability of 0.00364 this holds.")
    assert mod.is_bare(t, "0.00364")


def test_strikethrough_counts_as_a_retraction(mod):
    assert not mod.is_bare("- ~~**R2 0.4436**, the 7.1.1 base~~ CLOSED 2026-08-20.", "0.4436")


def test_live_handoff_takes_only_the_newest_block(mod):
    t = "\n".join(["> LATEST-74 newest", "> current 0.0037",
                   "> LATEST-73 older", "> stale 0.00364"])
    live = mod.live_handoff(t)
    assert "0.0037" in live and "0.00364" not in live


def test_append_only_files_are_excluded_by_name(mod):
    """The exclusion in (3) is deliberate and must stay visible in the module, not implicit."""
    src = SCRIPT.read_text()
    assert "MASTER-INFO.md" in src and "whole-model-goal-decisions.md" in src
    assert "append-only" in src


def test_the_real_documents_carry_no_bare_superseded_value(mod):
    docs = {"control": ROOT / "docs/results/2026-08-19-state-of-the-evidence.md",
            "provenance": ROOT / "docs/results/2026-08-24-results-provenance-index.md"}
    offenders = []
    for _, current, superseded, _ in mod.CLAIMS:
        for name, p in docs.items():
            t = p.read_text()
            offenders += [(name, s) for s in superseded if mod.is_bare(t, s)]
    assert not offenders, f"bare superseded values in living docs: {offenders}"
