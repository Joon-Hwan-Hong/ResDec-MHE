"""Three places a reader can take one quantity for another, named apart.

ONE. Results 54 says the five-platform score "reached the cohort's own decline rate as well, at a
Spearman of 0.1632", and Results 61 says "against their own rate of decline it was 0.0014". Seven
paragraphs apart, those read as a contradiction. They are two quantities: 0.1632 is a RAW Spearman
against `cogng_path_slope`, the pathology-adjusted decline rate this cohort's investigators compute,
and 0.0014 is a PARTIAL against each donor's own raw slope holding the composite at death fixed. The
reconciliation exists only in Discussion 78, which is too late for a reader who met both in Results.
Naming each where it appears costs two clauses.

TWO. Results 53 now reports the residual read at a lag inside tertiles of the death-time pathology
burden. Inside a third that burden is held to a narrow range, so the reading is close to the
prediction against cognition among donors matched on pathology. That is the more interesting
statement of the two and the paper should make it rather than leave a reader to decide which was
meant.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_name_the_two_decline_quantities.py [--dry-run]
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
        54,
        "name the decline rate this figure is against",
        "A five-platform score built from all five assays reached the cohort's own decline rate as "
        "well, at a Spearman of 0.1632",
        "A five-platform score built from all five assays reached the pathology-adjusted decline "
        "rate this cohort's investigators compute, at a Spearman of 0.1632",
    ),
    (
        61,
        "say why the two decline readings differ, where the second one appears",
        "and against their own rate of decline it was 0.0014 across the 317 with the three or more "
        "dated visits a slope needs, where 0.1568 was resolvable.",
        "and against their own rate of decline it was 0.0014 across the 317 with the three or more "
        "dated visits a slope needs, where 0.1568 was resolvable. That figure and the 0.1632 above "
        "are different quantities, since this one was computed holding the composite at death "
        "fixed and that one was not, and the two constructions share that level.",
    ),
    (
        53,
        "say what a within-tertile reading is a reading of",
        "In the third carrying the most it ran from 0.5508 in the last year of life to 0.4414 ten "
        "to fifteen years before death,",
        "Within a third the burden is held to a narrow range, so each of these is the prediction "
        "read against cognition among donors matched on how much pathology they carried. In the "
        "third carrying the most it ran from 0.5508 in the last year of life to 0.4414 ten to "
        "fifteen years before death,",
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
