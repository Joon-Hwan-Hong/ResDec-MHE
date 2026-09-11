"""A null I wrote without saying what its donors could see, which is RES-08 at MUST level.

THE RULE, from the Standard: "RES-08 Treat null results precisely", STATUS MUST. A null has to be
quoted against what the design could resolve, or a reader cannot tell an absence from a design that
could not have seen the effect.

THE SENTENCE. "Chromatin accessibility was assayed in 111 of these donors across six regions, and it
reached cognitive resilience in none of them, from -0.2019 in middle temporal cortex to 0.0980 in
entorhinal cortex." The range is there and the bound is not. Those six regions carry 92, 57, 54, 54,
48 and 31 donors and resolve between 0.2885 and 0.4850, so most of the band the residual arms in this
paper occupy would have been invisible in most of them. Saying so is the difference between a null
and a statement about power.

A sweep over every null-shaped sentence added this week found this one and no other missing its
bound; the rest carry a detectable r, a permutation p, an interval or a named sample-size limit.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_chromatin_null_carries_its_bound.py [--dry-run]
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
        56,
        "the chromatin null, quoted against what those donors could resolve",
        "and it reached cognitive resilience in none of them, from -0.2019 in middle temporal "
        "cortex to 0.0980 in entorhinal cortex.",
        "and it reached cognitive resilience in none of them, from -0.2019 in middle temporal "
        "cortex to 0.0980 in entorhinal cortex, where those regions resolve between 0.2885 and "
        "0.4850.",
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
