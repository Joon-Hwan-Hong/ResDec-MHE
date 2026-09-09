"""Apply the staged manuscript pass to a COPY here and run the full save-time review on it.

The master is never opened for writing. This exists because the shared dry-run gate runs
`check_style` and `check_numbers` only, while `Docx.save` also runs `review`, which carries
PAR-1, the Results tense rule, the canonical-term rule, the heading rules and the citation
checks. A pass that clears the gate can still be refused by those, so they are rehearsed here
before anything is applied.

RUN: .venv/bin/python analysis/manuscript-edit-rehearsal/rehearse.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "rehearsal.docx"
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))

from apply_intro_question_paragraph_seams_and_absences import (  # noqa: E402
    DOC, EDITS, plan_splits, restyle)
from checks import (REFUSE, check_citation_store, check_citations, check_numbers,  # noqa: E402
                    check_style)
from docx_lib import Docx  # noqa: E402
from review import review  # noqa: E402

doc = Docx(DOC)
deletions, additions, bad = plan_splits(doc)
if bad:
    raise SystemExit("the seams do not resolve; nothing rehearsed")
for edit in EDITS + deletions:
    index, label, old, new = edit[:4]
    doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
for anchor in sorted({a for a, _w, _t, _l in additions}, reverse=True):
    original = doc.paras[anchor]
    preceding = original
    for _a, where, text, label in [x for x in additions if x[0] == anchor]:
        new_index = (doc.add_paragraph("BodyText", text, after=doc.paras.index(preceding))
                     if where == "after" else
                     doc.add_paragraph("BodyText", text, before=doc.paras.index(original)))
        print(f"  [{new_index:4d}] added {where} {anchor}: {restyle(doc, doc.paras[new_index])}")
        preceding = doc.paras[new_index]
doc.skip_review = True
doc.save(OUT)
print(f"wrote {OUT}")

edited = Docx(OUT)
body = edited.body_prose() + "\n\n" + "\n\n".join(edited.footnote_text())
ledger = ROOT / "docs/manuscript/number_ledger.json"
found = (review(OUT) + check_style(body) + check_numbers(body, ledger, ROOT)
         + check_citations(edited.field_keys(), ROOT / "docs/manuscript/references.ris")
         + check_citation_store(edited.citation_tags(), edited.bibliography()))
refusals = [f for f in found if f.severity == REFUSE]
print(f"\n{len(found)} finding(s) on the rehearsal, {len(refusals)} at REFUSE")
for f in refusals:
    print("  REFUSE", f)
print("\nWARN by rule:")
from collections import Counter  # noqa: E402
print("  ", dict(sorted(Counter(f.rule for f in found if f.severity != REFUSE).items())))

# READ THE SPLIT PARAGRAPHS BACK IN DOCUMENT ORDER. An insertion that puts chunks in the wrong
# order changes no paragraph the gate compares, so nothing but reading them in sequence sees it.
from docx_lib import _text  # noqa: E402
print("\nthe split runs, in document order:")
opens = {56: "Of 67 brain proteins measured", 73: "Everything above is measured after death.",
         159: "Four circulating assays and one cell-type-specific assay"}
for was, head in opens.items():
    at = next(i for i, p in enumerate(edited.paras) if _text(p).startswith(head))
    n = 1 + sum(1 for a, _w, _t, _l in additions if a == was)
    for i in range(at, at + n):
        print(f"  was {was}, now [{i:4d}] {len(_text(edited.paras[i]).split()):4d}w  "
              f"{_text(edited.paras[i])[:92]}")
    print()
