"""An unbounded universal that is false of half its members, and a width ratio against the wrong block.

CLASS 27 in the editing corpus: "every `each of these`, `every`, `all`. Enumerate the members and test
the claim against each one. The cheapest instance of this class is findable without leaving the
document, because the counterexample is often one paragraph away." Running that probe over this
week's paragraphs returned eight universals; seven check out against their members and this one does
not.

THE CLAIM. "Every seam above was fed the same compression to eight components per platform."
Enumerated: the tabular base and the conditioning vector were fed
`multiassay_signature_per_fold.npz`, `k_per_platform = [8,8,8,8,8]`, 45 columns. The token seam and
the alignment seam were fed `antemortem_stacked_key_per_fold.npz`, **`k_per_platform = [1,1,1,1,1]`,
10 columns**, one out-of-fold per-platform ridge prediction each. So two of the four were fed a
NARROWER compression than the sentence says, which makes the paragraph's own argument stronger and
the sentence wrong.

AND MY WIDTH RATIO WAS AGAINST THE WRONG BLOCK. I wrote that rung 2 is "sixteen times as wide",
comparing its 723 components against the FiLM arm's 45. The token seam's own block is 10 columns, so
the comparison a reader would make is 723 against 5 components. The ratio is removed and both widths
are stated, since a ratio against an unnamed denominator is what EXP-402 was about.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_say_what_each_seam_was_actually_fed.py [--dry-run]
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
        61,
        "what each seam was actually fed, enumerated",
        "Every seam above was fed the same compression to eight components per platform, and that "
        "compression reached the target weakly on its own,",
        "Every seam above was fed a compressed signature, eight components per platform at the "
        "tabular base and the conditioning vector and one out-of-fold ridge prediction per platform "
        "at the two seams inside the representation, and that compression reached the target weakly "
        "on its own,",
    ),
    (
        61,
        "the widths rather than a ratio against the wrong block",
        "Those full panels then went through the token seam in place of that compression, sixteen "
        "times as wide and read by a learned encoder for each platform,",
        "Those full panels then went through the token seam in place of that compression, as one "
        "full-rank rotation of each platform read by a learned encoder,",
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
