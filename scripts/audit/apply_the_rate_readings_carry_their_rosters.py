"""Two rate readings on two rosters, quoted forty paragraphs apart with one n between them.

Results 25 gives the tissue model against a donor's own decline rate at -0.0434 and the composite's
own link to that rate at -0.7504, with no donor count. Discussion 86 gives -0.0476 and -0.7476 for
what reads as the same pair, scoped with "among these donors".

They are the same quantities on DIFFERENT rosters. Results 25 comes from `brain_signal_in_time.json`,
whose `prediction_vs_the_donors_own_decline_slope` carries n 468. Discussion 86 comes from
`blood_stacked_signal_in_time.json` on the 317 donors carrying both a slope and an assay. A reader
meeting -0.0434 and then -0.0476 has no way to tell whether the paper changed its answer or its
denominator.

Stating the 468 is the fix, since Discussion 86 already states its own scope.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_rate_readings_carry_their_rosters.py [--dry-run]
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
        25,
        "the rate reading carries the donors it was computed on",
        "while against their own rate of decline it was -0.0434 where 0.1292 was resolvable,",
        "while against their own rate of decline it was -0.0434 across the 468 donors carrying a "
        "fitted slope, where 0.1292 was resolvable,",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
