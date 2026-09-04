"""The manuscript's last sentence pointed at work that is not in the manuscript.

"The tests that follow are a rebuild on each cohort's native annotation and the same
abundance-preserving comparison run inside the external cohort." In a paper, "that follow" names
what appears below, and what follows the Discussion is the Methods, which describes neither. Both
are future work. A reader who takes the sentence at its word goes looking.

RUN: .venv/bin/python scripts/audit/apply_closing_sentence_fix.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

FRAGMENT = "What this study adds is a pair of estimates"
OLD = "The tests that follow are a rebuild"
NEW = "The tests this leaves open are a rebuild"


def main() -> None:
    doc = Docx(DOC)
    hits = [i for i, p in enumerate(doc.paras) if FRAGMENT in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"the closing paragraph matched {len(hits)} times, not one")
    doc.edit(hits[0], OLD, NEW)
    print(f"  [{hits[0]:3d}] {OLD} -> {NEW}")

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
