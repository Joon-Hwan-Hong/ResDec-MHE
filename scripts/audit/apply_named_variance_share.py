"""Name the fraction Results paragraph 49 currently calls "most of the variance".

WHY THIS IS PRECISION AND NOT A NEW CLAIM. The sentence already asserts that one component carries
most of the variance across the middle temporal gyrus channels, and that the effective number of
independent channels is therefore far below the nominal count. Naming the fraction adds no claim; it
removes a vague quantifier in front of a measured one.

IT MAKES THE SENTENCE WEAKER, WHICH IS THE POINT. "Most of the variance" reads as a large majority.
The measured share is 53.98 percent, a bare one. A reader who takes "most" at face value and later
meets the number would find the prose had flattered it.

WHERE THE NUMBER COMES FROM, AND WHY IT COULD NOT BE NAMED UNTIL NOW. The producer lived in
`.scratchpad/ccc_manifest/`, which `.gitignore` excludes and which tracks no files, so the artifact
had no durable path and the number ledger could not point at it. It now sits at
`scripts/audit/effective_channel_independence.py` writing
`outputs/canonical/effective_independence.json`, and re-running it from there reproduced all 27
fields of the scratchpad output unchanged.

WHICH ARM THE SENTENCE MEANS. The preceding sentence ends on "after adjusting for composition", so
the row is the composition-adjusted one, `seaad_copath_MTG`. Its uncorrected sibling gives the
identical 0.5398, so the choice does not move the figure and the ledger note records that.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_named_variance_share.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        49,
        "name the variance share the sentence calls 'most'",
        "a single component carried most of the variance",
        "a single component carried 54 percent of the variance",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
