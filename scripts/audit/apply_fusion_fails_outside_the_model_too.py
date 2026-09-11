"""The seam nulls gain their second, model-free depth.

WHAT WAS RUN. Each layer's out-of-fold prediction of one shared target, combined by a plain linear
combiner fitted out of fold itself, with no model between them. Against the best single layer on the
same donors, the tissue model with the brain panel gained 0.0125 over 487 donors with an interval
from -0.0132 to 0.0382, and three wider combinations gained less (EXP-413 addendum).

WHY IT BELONGS BESIDE THE SEAMS. Six seams put a modality inside the model and returned bounded
nulls, and EXP-416 showed the seam carries. A reader can still ask whether the failure is the
architecture at some depth. This asks the same question with no architecture in the way, so the two
readings together are much harder to attribute to the model.

WHERE IT GOES. The Discussion's seam paragraph, which already carries the brain-panel control and the
plumbing result, rather than Results, since it is an interpretation of a family of arms and not a new
arm of the ante-mortem series.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_fusion_fails_outside_the_model_too.py [--dry-run]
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
        84,
        "the same question with no architecture in the way",
        "so what these arms bound is what the blocks carried.",
        "so what these arms bound is what the blocks carried. Combining the layers outside the model "
        "behaved the same way, where a linear combiner over their own out-of-fold predictions gained "
        "0.0125 over the best of them across 487 donors, with an interval from -0.0132 to 0.0382.",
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
