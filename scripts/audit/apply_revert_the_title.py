"""Put the title back to the settled wording while the replacement is decided.

Three replacements in one session were each refused on the same ground, that they named the
dissociation as a relation between unnamed sets, "separate cell types", "one set of cell types,
moderated by another", "a different set". No title in this paper's own bibliography is built that
way; they name the entity.

RUN: .venv/bin/python scripts/audit/apply_revert_the_title.py [--dry-run]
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
        0,
        "revert to the settled title",
        "Cognitive resilience to Alzheimer's disease is predicted and moderated by separate cell "
        "types and reached by serum drawn before death",
        "Cognitive resilience to Alzheimer's disease is moderated by neuronal cell types in the "
        "single-nucleus transcriptome and predicted from serum drawn before death",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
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
