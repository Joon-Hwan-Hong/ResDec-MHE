"""Three defect-class instances found by probing the manuscript against the author's own classes.

Each was found by naming a class, running a probe over all 849 body sentences, and reading every
hit. The counts are in the reply that commissioned this; what survived reading is here.

ONE, the imaginary reviewer (class 11). "The analyses reported here therefore restrict to the
longer-read batch, which is a choice made for that split rather than a limitation of the assay."
The trailing clause argues against an objection nobody raised. The next sentence already carries the
evidence: batch is unassociated with resilience in these donors and the pooled fit reaches the same
conclusion. Probe returned 6 hits and 5 are the shape the corpus says survives, a sentence stating
what a control would show if it fired.

TWO, the history of the work (class 12). "An earlier construction added the visit number to age at
study baseline" is lab-notebook content. Both facts it carries are kept and the autobiography goes.

THREE, the analogy phrase used as a sentence frame (class 14). "published work makes that concrete
by" is verbatim on the author's own probe list. The citation states a correlation; the announcement
that an example is coming adds nothing.

The replacements are written to pass STY-1 through STY-6, so none introduces a negation antithesis,
a semicolon or a colon.

RUN --dry-run first. It gates every replacement and touches no document.
RUN: .venv/bin/python scripts/audit/apply_defect_class_fixes.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_numbers, check_style  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        "class 11, the imaginary reviewer",
        "The analyses reported here therefore restrict to the longer-read batch, which is a choice "
        "made for that split rather than a limitation of the assay.",
        "The analyses reported here therefore restrict to the longer-read batch.",
    ),
    (
        "class 12, the history of the work",
        "An earlier construction added the visit number to age at study baseline; the two agree at "
        "a Pearson of 0.9987, and the recorded one places no donor at or after death where that sum "
        "placed two.",
        "The alternative, age at study baseline plus the visit number, agrees at a Pearson of 0.9987 "
        "and places two donors at or after death.",
    ),
    (
        "class 14, the analogy phrase as a sentence frame",
        "Counting genes that reach a threshold rewards whichever cell type was sampled most deeply, "
        "and published work makes that concrete by reporting a correlation of 0.7782 between a cell "
        "population's cell count and its predictive performance",
        "Counting genes that reach a threshold rewards whichever cell type was sampled most deeply. "
        "Published work reports a correlation of 0.7782 between a cell population's cell count and "
        "its predictive performance",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    bad = False
    for label, old, new in EDITS:
        findings = check_style(new) + check_numbers(new, LEDGER, ROOT)
        hits = [i for i, p in enumerate(doc.paras) if old in _text(p)]
        print(f"  {label}")
        print(f"    matches {len(hits)} paragraph(s), {len(findings)} gate finding(s)")
        for f in findings:
            print(f"      {f}")
            bad = True
        if len(hits) != 1:
            print(f"      the span must match exactly one paragraph, not {len(hits)}")
            bad = True
    if bad:
        raise SystemExit("nothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for label, old, new in EDITS:
        i = [j for j, p in enumerate(doc.paras) if old in _text(p)][0]
        doc.edit(i, old, new)
        print(f"  [{i:3d}] {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
