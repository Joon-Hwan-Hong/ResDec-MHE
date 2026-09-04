"""Give the manuscript a title.

WHY IT HAD NONE. `docs/manuscript/abstract-v1-staging.md` recorded that the title was the
operator's call and no candidate was ever written down, so the file opened straight into the
Abstract heading while the PI's own manuscripts carry a `Title`-styled paragraph above theirs.

THE TITLE, AND WHY IT IS BUILT THIS WAY. Both verbs take one subject, cognitive resilience, so
the ante-mortem clause is coordinate rather than appended: the two arms of this paper share their
outcome and nothing else, so the outcome is the only thing that can hold a title together without
a comma. "Moderated" names the estimand in the statistical term for what was fitted, which is what
the PI's editing asks for and what his own title on the companion paper uses. Each clause names its
own material, the single-nucleus transcriptome against serum drawn before death, so neither arm is
left implicit. It opens on the phrase the nearest prior work uses, and every word after that phrase
is what this paper adds to it.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_title.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

TITLE = ("Cognitive resilience to Alzheimer's disease is moderated by neuronal cell types in the "
         "single-nucleus transcriptome and predicted from serum drawn before death")


def main() -> None:
    doc = Docx(DOC)
    first = doc.listing()[0]
    if first.style == "Title":
        raise SystemExit(f"a Title paragraph already stands at index 0: {first.prose[:80]!r}")
    if first.prose.strip() != "Abstract":
        raise SystemExit(f"expected the document to open on the Abstract heading, found "
                         f"{first.style} {first.prose[:80]!r}")

    idx = doc.add_paragraph("Title", TITLE, before=0)
    print(f"  inserted at index {idx} in style Title")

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
