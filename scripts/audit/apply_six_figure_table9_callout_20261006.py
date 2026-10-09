"""Historical rejected patch: the full-form Table9 callout already existed.

The incomplete checker overlooked 'Supplementary Table 9' in P178. The
redundant added sentence was removed, restoring the reviewed package exactly.
This script is retained as a record and refuses execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from apply_author_review_20261004 import native
from docx_lib import Docx, EditRefused, _text
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE = "d6ed17b681ef3a6b158cf28323a0c16ac40572b93789dee4bb4a1813eedc10fe"
OLD = "other statistics used the libraries named above."
NEW = OLD + " Reporting software versions and analysis-specific seed scope are listed in Table S9."


def main():
    raise EditRefused("Retired false-positive patch: P178 already references Supplementary Table 9")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE:
        raise EditRefused("Six-figure master changed before final callout closure")
    doc = Docx(MASTER)
    before = native(doc)
    index = next(i for i, p in enumerate(doc.paras) if OLD in _text(p))
    edits = [(index, "Reference the reporting environment/seed table", OLD, NEW)]
    if not preview(doc, edits, MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Final callout preview refused")
    doc.edit(index, OLD, NEW)
    doc.bold_span(index, "Table S9")
    after = native(doc)
    for field in ("citations", "sources", "math", "hyperlinks", "bibliography", "noncitation_sdts", "drawings"):
        if before[field] != after[field]:
            raise EditRefused(f"Protected content changed: {field}")
    if args.apply:
        doc.save()
        record = {"baseline": BASELINE, "paragraph": index, "old": OLD, "new": NEW,
                  "saved_master_sha256": hashlib.sha256(MASTER.read_bytes()).hexdigest(),
                  "protected_native_content_exact": True}
        path = ROOT / ".scratchpad/six_figure_revision_20261006/table9_callout_readback.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
