"""Write the author line and the affiliation list from the roster the operator supplied.

THE ROSTER, given as Google Scholar profiles and resolved one at a time. Each affiliation below is
the string that person's own recent work prints, not a paraphrase:

    Joon Hwan Hong        the first author, affiliations already sourced from this lab's own
                          manuscript at .scratchpad/docx_probe/final.docx
    Jun Ding              McGill; the five lines come from his 2026 papers, which print
                          "Meakins-Christie Laboratories, Research Institute of McGill University
                          Health Centre ... Department of Medicine, Division of Experimental
                          Medicine ... School of Computer Science ... Quantitative Life Sciences
                          ... Mila-Quebec AI Institute"
    Jo Anne Stratton      McGill; her August 2026 paper prints "Department of Neurology and
                          Neurosurgery, Montreal Neurological Institute, McGill University"
    David A. Bennett      Rush University Medical Center, and the Rush Alzheimer's Disease Center
                          line is the one this manuscript already uses for the cohort
    Yasser Iturria-Medina the principal investigator and corresponding author, Montreal
                          Neurological Institute, sharing the first author's three affiliations

ONE JUDGEMENT, logged rather than asked. Stratton's printed line names the Montreal Neurological
Institute where the first author's names the McConnell Brain Imaging Centre inside it, so the two
are not the same affiliation and the Institute gets its own number rather than being folded into
the Centre. Merging them would put her at a centre her own papers do not claim.

WHAT STAYS MARKED. The operator said this is the minimum list and the principal investigator will
likely add to it, so the line ends with a marker for further authors. Contribution roles and each
author's competing-interests declaration also stay marked, because those are statements each
person makes and no roster resolves them.

RUN: .venv/bin/python scripts/audit/apply_author_roster.py
"""

from __future__ import annotations

import re
import sys
from copy import deepcopy
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SP = "{http://www.w3.org/XML/1998/namespace}space"
MARK = "TO BE SUPPLIED"

AUTHORS = ("Joon Hwan Hong1,2,3, Jun Ding4,5,6,7,8, Jo Anne Stratton1,9, David A. Bennett10, "
           "Yasser Iturria-Medina1,2,3,*. Further authors " + MARK + ". "
           "*Corresponding author.")

AFFILIATIONS = (
    "1 Department of Neurology and Neurosurgery, McGill University, Montreal, Canada. "
    "2 McConnell Brain Imaging Centre, Montreal Neurological Institute, Montreal, Canada. "
    "3 Ludmer Centre for Neuroinformatics and Mental Health, Montreal, Canada. "
    "4 Meakins-Christie Laboratories, Research Institute of the McGill University Health Centre, "
    "Montreal, Canada. "
    "5 Department of Medicine, Division of Experimental Medicine, McGill University, Montreal, "
    "Canada. "
    "6 School of Computer Science, McGill University, Montreal, Canada. "
    "7 Quantitative Life Sciences, Faculty of Medicine and Health Sciences, McGill University, "
    "Montreal, Canada. "
    "8 Mila, Quebec Artificial Intelligence Institute, Montreal, Canada. "
    "9 Montreal Neurological Institute, McGill University, Montreal, Canada. "
    "10 Rush Alzheimer's Disease Center, Rush University Medical Center, Chicago, Illinois, USA. "
    "The corresponding author's postal address, electronic mail address and ORCID " + MARK + "."
)

# A superscript key is a digit run, possibly comma-separated, sitting directly after a letter.
KEY = re.compile(r"(?<=[A-Za-z])(\d+(?:,\d+)*)")


def superscript_keys(doc: Docx, at: int) -> int:
    p, done = doc.paras[at], 0
    for run in list(p.iter(W + "r")):
        text = "".join(t.text or "" for t in run.iter(W + "t"))
        hits = list(KEY.finditer(text))
        if not hits:
            continue
        pieces, pos = [], 0
        for m in hits:
            if m.start() > pos:
                pieces.append((text[pos:m.start()], False))
            pieces.append((m.group(0), True))
            pos = m.end()
        if pos < len(text):
            pieces.append((text[pos:], False))

        parent, k = run.getparent(), list(run.getparent()).index(run)
        new = []
        for seg, mark in pieces:
            r = deepcopy(run)
            for old in list(r.iter(W + "t")):
                old.getparent().remove(old)
            if mark:
                rpr = r.find(W + "rPr")
                if rpr is None:
                    rpr = etree.Element(W + "rPr")
                    r.insert(0, rpr)
                va = rpr.find(W + "vertAlign")
                if va is None:
                    va = etree.SubElement(rpr, W + "vertAlign")
                va.set(W + "val", "superscript")
                done += 1
            t = etree.SubElement(r, W + "t")
            t.text = seg
            t.set(SP, "preserve")
            new.append(r)
        parent.remove(run)
        for j, r in enumerate(new):
            parent.insert(k + j, r)
    return done


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    a_at = next(i for i, r in enumerate(raws) if r.startswith("Joon Hwan Hong"))
    f_at = next(i for i, r in enumerate(raws) if r.startswith("1 Department of Neurology"))

    doc.edit(a_at, raws[a_at], AUTHORS, allow_restyle=True)
    print(f"  para {a_at}: five authors written, the corresponding author marked")
    doc.edit(f_at, raws[f_at], AFFILIATIONS, allow_restyle=True)
    print(f"  para {f_at}: ten affiliations written")

    n = superscript_keys(doc, a_at)
    print(f"  para {a_at}: {n} affiliation keys set as superscripts")
    for at in (a_at, f_at):
        doc.format_span(at, MARK, highlight="yellow")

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
