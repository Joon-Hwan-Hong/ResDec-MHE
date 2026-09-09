"""Remove a Discussion sentence duplicated verbatim from the Results, and a Methods description of
an analysis the Results never report.

WHY THESE TWO ARE CLEANUP AND NOT CLAIMS.

ONE, the duplicate. "Every SEA-AD region resolved its own ordering more stably than ROSMAP resolved
its own" is character-identical at paragraph 42 (Results) and paragraph 69 (Discussion). The
Standard's anti-pattern table already decides which copy goes: "The Discussion repeats the Results"
maps to DIS-01 and DIS-03, so the Results keeps it. Deleting a verbatim duplicate removes no
information, and the sentence survives at 42 unchanged.

The next sentence at 69 leans on the deleted one through "either", so the deletion is paired with a
repair that lets it stand alone. Without that repair the paragraph reads as answering an objection
that is no longer there.

TWO, the unreported method. Paragraph 128 describes a sparse-autoencoder patch, "the single learned
feature that reconstructs this population more than any other was set to a fixed value", and closes
on "A shift would be convergent evidence at the representational level". No Results paragraph reports
that shift. A Methods description with no corresponding result tells a reader an analysis decided
something when the paper never says what.

It is also now known that the patch as run clamps to a percentile pooled across five separately
trained encoders, so the same nominal intervention is 33 times one fold's own 99th percentile and
below another's. So the choice is to report a result that is not interpretable as run, or to stop
describing an analysis the paper does not report. This removes the description. The neurofibrillary
check in the same paragraph IS reported and moves to paragraph 127, because 129 is a heading and a
paragraph carrying only that check is one or two sentences, which `PAR-1` refuses as an orphaned
assertion. It refused this script twice before the merge was written, which is the guard working.

The manuscript's treatment of this population is otherwise untouched and was never at issue: the
zeroing ordering at paragraphs 4 and 12 is assessed per model with no pooling, and the marker
identity at 34 and 67 comes from expression profiles with no model at all.

RUN --dry-run first; it gates every edit through the shared whole-document gate and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_duplicate_and_unreported_method.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"

# 128 held one reported check and one unreported one. The unreported description goes, the reported
# check moves to 127, and 128 is dropped: with only one sentence left it is an orphaned assertion and
# PAR-1 refuses the save, which it did twice while this script was written.
DROP_INDEX = 128

# (paragraph, label, old, new, expected count IN THE WHOLE DOCUMENT). The duplicate is expected to
# match twice, which is the defect; every other span must be unique. A single uniqueness rule would
# refuse exactly the edit this script exists to make.
EDITS = (
    (
        69,
        "the Discussion's verbatim copy of a Results sentence",
        " Every SEA-AD region resolved its own ordering more stably than ROSMAP resolved its own.",
        "",
        2,
    ),
    (
        69,
        "'either' loses its antecedent once the duplicate goes",
        "The shared vocabulary is not cleared either, since",
        "The shared vocabulary is not the explanation, since",
        1,
    ),
    (
        127,
        "the surviving disease-axis check moves here, since 129 is a heading and 128 cannot stand",
        "since the two are collinear across the roster.",
        "since the two are collinear across the roster. Separately, whether the ordering is a "
        "disguised disease axis was tested by using it as a proxy for neurofibrillary stage across "
        "the full cohort with Benjamini-Hochberg correction.",
        1,
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    bad = False
    for idx, label, old, new, want_doc in EDITS:
        t = _text(doc.paras[idx])
        n_here = t.count(old)
        n_doc = sum(_text(p).count(old) for p in doc.paras)
        print(f"  [{idx:4d}] {label}")
        print(f"        matches {n_here} here / {n_doc} in the document (expected {want_doc})")
        print(f"        -  {old.strip()[:100]}")
        print(f"        +  {(new.strip() or '(deleted)')[:100]}")
        if n_here != 1 or n_doc != want_doc:
            print(f"        REFUSED: expected 1 here and {want_doc} in the document")
            bad = True
    if bad:
        raise SystemExit("nothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for idx, label, old, new, _want in EDITS:
        doc.edit(idx, old, new)
        print(f"  [{idx:4d}] applied  {label}")
    dropped = doc.drop_paragraph(DROP_INDEX)
    print(f"  [{DROP_INDEX:4d}] dropped  {dropped[:70]}...")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
