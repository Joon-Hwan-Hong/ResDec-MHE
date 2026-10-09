"""Extend the Version 1.2 standard's navigation, symptom catalogue, checklists and source register.

New table rows copy an existing row's XML so cell formatting matches; checklist items copy an
existing checklist paragraph. The seven Version 1.2 rules cite the new source S29.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document

STANDARD = Path("/host/milan/tank/Joon/writing-style/Scientific_Manuscript_Writing_and_Editing_Standard.docx")
NEW_RULES = ("TIT-01", "EPI-07", "VIS-11", "VIS-12", "VIS-13", "VIS-14", "AGT-07")


def append_row(table, values, template_index=-1):
    row = copy.deepcopy(table.rows[template_index]._tr)
    table._tbl.append(row)
    new = table.rows[-1]
    for cell, value in zip(new.cells, values):
        paragraphs = cell.paragraphs
        for extra in paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        runs = paragraphs[0].runs
        runs[0].text = value
        for run in runs[1:]:
            run._r.getparent().remove(run._r)


def append_checklist_item(doc, heading, text):
    paras = doc.paragraphs
    start = next(i for i, p in enumerate(paras) if p.style.name == "Heading 2" and p.text == heading)
    last = start + 1
    while last + 1 < len(paras) and paras[last + 1].style.name == paras[start + 1].style.name:
        last += 1
    node = copy.deepcopy(paras[last]._p)
    paras[last]._p.addnext(node)
    item = next(p for p in doc.paragraphs if p._p is node)
    item.runs[0].text = text
    for run in item.runs[1:]:
        run._r.getparent().remove(run._r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STANDARD)
    args = parser.parse_args()
    doc = Document(STANDARD)
    navigation, symptoms, sources = doc.tables[3], doc.tables[6], doc.tables[7]
    assert navigation.rows[0].cells[0].text == "Need" and symptoms.rows[0].cells[0].text == "Symptom"
    assert sources.rows[0].cells[0].text == "ID"
    append_row(navigation, ["Write or revise the title", "Part III.A: TIT",
                            "Does the title state the whole contribution at the level the evidence supports?"])
    for row in symptoms.rows:
        if row.cells[0].text.startswith("Figures look polished but feel uninformative"):
            row.cells[2].paragraphs[0].runs[0].text = row.cells[2].text + ", VIS-14"
            for run in row.cells[2].paragraphs[0].runs[1:]:
                run._r.getparent().remove(run._r)
            break
    else:
        raise SystemExit("symptom row not found")
    append_row(symptoms, ["Figures are crowded with notes, statistics or labelled seeds",
                          "Explanation placed in the plot; technical replicates drawn as categories.",
                          "VIS-11, VIS-12", "Move explanation to the caption; draw replicates as identical marks."])
    append_row(symptoms, ["The author keeps finding overlaps and misalignment",
                          "Figures were reviewed as files or code, not as embedded.",
                          "VIS-13", "Inspect every figure at final width before handing it over."])
    append_row(symptoms, ["The headline estimate is withheld, or reported without its selection rule",
                          "The selection-free estimate is treated as the only reportable one, or the label is lost.",
                          "EPI-07", "Lead with the labelled best estimate; give the selection-free estimate and use it for margins."])
    append_row(symptoms, ["An agent keeps asking the author to decide what the source already determines",
                          "AGT-05 read as licence to defer owned fixes.",
                          "AGT-07", "Fix determined items; escalate only real choices, with a concrete proposal."])
    append_row(sources, ["S29", "Author editing record: writing-style/figures.md and joon-hong-editing.md, verbatim author directives from the 2026 manuscript revisions.",
                         "Author-stated rules behind TIT-01, EPI-07, VIS-11 to VIS-14 and AGT-07.", "Expert-practice record"])
    for p in doc.paragraphs:
        if p.style.name == "Rule Meta" and "author editing record" in p.text:
            run = p.runs[0]
            run.text = p.text.replace("author editing record", "S29")
            for extra in p.runs[1:]:
                extra._r.getparent().remove(extra._r)
    for p in doc.paragraphs:
        if p.style.name == "Heading 1" and p.text == "Part III.A. Abstract specification":
            p.runs[0].text = "Part III.A. Abstract and title specification"
            for extra in p.runs[1:]:
                extra._r.getparent().remove(extra._r)
            break
    else:
        raise SystemExit("Part III.A heading not found")
    append_checklist_item(doc, "Before finalizing the Abstract and title",
                          "[ ] Was the title rebuilt from the final contribution rather than patched (TIT-01)?")
    append_checklist_item(doc, "Before submission",
                          "[ ] Has every figure been inspected at final size, with explanation in captions and technical replicates drawn as identical marks (VIS-11 to VIS-13)?")
    append_checklist_item(doc, "Before submission",
                          "[ ] Is every headline estimate labelled with its selection rule, with the selection-free estimate reported (EPI-07)?")
    append_checklist_item(doc, "Before accepting an agent edit",
                          "[ ] Did the agent fix determined defects itself rather than defer them as decisions (AGT-07)?")
    doc.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
