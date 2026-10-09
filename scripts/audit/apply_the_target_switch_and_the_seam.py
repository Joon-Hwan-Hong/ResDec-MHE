"""The target changes at Results 53 and the reader is not told it is a change.

WHAT THREE INDEPENDENT READERS FOUND, and they found the same sentence. Everything above Results 53
predicts the cognitive composite, at an R2 of 0.4266. From its first sentence onward every figure is
against the resilience residual, on different donors, many outside the modelling cohort. The
sentence names the new target and never says a switch has happened, so a reader carries 0.4266
forward and reads 0.3897 against it. One of them put it exactly: "I did not register the switch on
first pass, and for the next several paragraphs I was silently comparing 0.3897 against 0.4266 as if
they were the same kind of thing."

The fix is one added sentence stating what was predicted above and one clause saying the figures
below are read against a different quantity. No claim changes and no number moves.

"SEAM" IS USED TEN TIMES, from the Abstract onward, and is never defined. The Abstract has no room
at its 289-word ceiling, so the definition goes where a reader first meets the word in the body, in
the Introduction's preview of what was done.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_the_target_switch_and_the_seam.py [--dry-run]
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
        53,
        "the target switch, said as a switch",
        "The remaining analyses target cognitive resilience, meaning cognition after the effects of "
        "the measured neuropathologies have been regressed out (Methods, Outcome variables and the "
        "resilience target).",
        "Every accuracy above was against the cognitive composite. The remaining analyses target "
        "cognitive resilience, meaning cognition after the effects of the measured neuropathologies "
        "have been regressed out, so every figure below is read against a different quantity from "
        "those accuracies and on donors who often sit outside the modelling cohort (Methods, "
        "Outcome variables and the resilience target).",
    ),
    (
        12,
        "what a seam is, where a reader first meets the word in the body",
        " The same assays were offered to the model at five seams,",
        " The same assays were offered to the model at five seams, meaning five points in the "
        "architecture where a donor's blood can enter it,",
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
