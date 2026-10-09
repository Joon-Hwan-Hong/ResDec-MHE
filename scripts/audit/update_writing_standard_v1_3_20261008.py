"""Add the Version 1.3 figure rules to the shared writing standard.

Reuses the Version 1.2 cloning routines, so each new rule copies an existing rule's six-paragraph
formatting and each apparatus row copies an existing row.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document

import update_writing_standard_v1_2_20261008 as v12
import update_writing_standard_v1_2_apparatus_20261008 as app

STANDARD = v12.STANDARD

RULES = [
    ("VIS-14", "VIS-15 - Draw a magnitude against its reference",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S15, S18; S29",
     "A size is judged against something: a null distribution, a detection limit, between-run spread or a matched control. Without that reference in the panel, the eye ranks raw lengths and can promote an effect that sits below detection.",
     "For each panel whose claim rests on a magnitude, ask what the reader should compare it with and whether that comparison is visible in the panel.",
     ["[1] Draw the reference as a band, line or matched mark and decode it in the caption.",
      "[2] Use the same reference construction for every element of the panel.",
      "[3] Report in the text where an element falls relative to its reference."],
     "Purely descriptive panels with no comparison claim need no reference."),
    ("VIS-15", "VIS-16 - Draw a fitted relationship over data that carry its stratifier",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S16, S17; S29",
     "Lines from an interaction or stratified model can diverge where the data are thin. Points that do not carry the stratifier hide where the divergence is supported.",
     "Check whether the observations under each fitted line are coded by the variable that separates the lines.",
     ["[1] Colour or bin the observations by the stratifier.",
      "[2] Show where the data thin out along the axis, for example with marginal counts.",
      "[3] Keep fitted lines within the observed range."],
     "None."),
    ("VIS-16", "VIS-17 - Give a panel only to content a sentence cannot carry",
     "STATUS: PREFER   |   LEVEL: Figures / portfolio   |   BASIS: S15; ARC-06; S29",
     "A panel holding two estimates or a few near-identical marks costs the reader decoding effort for information a sentence states directly.",
     "Count the values a panel displays. If a sentence can state them with their uncertainty, the panel is a candidate for removal.",
     ["[1] Move the values into the Results text.",
      "[2] Or join them to a panel that shares their axis and question."],
     "A panel may hold few values when it must be compared visually with an adjacent panel."),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STANDARD)
    args = parser.parse_args()
    v12.RULES[:] = RULES
    doc = Document(STANDARD)
    for after, title, meta, principle, diagnostic, apply, exceptions in RULES:
        paras = doc.paragraphs
        start = next(i for i, p in enumerate(paras) if p.style.name == "Heading 2" and p.text.startswith(after + " "))
        block = paras[start:start + 6]
        assert [p.style.name for p in block[:2]] == ["Heading 2", "Rule Meta"], after
        anchor = block[-1]._p
        clones = [copy.deepcopy(p._p) for p in block]
        for node in clones:
            anchor.addnext(node)
            anchor = node
        new = [p for p in doc.paragraphs if p._p in clones]
        new.sort(key=lambda p: clones.index(p._p))
        new[0].runs[0].text = title
        for run in new[0].runs[1:]:
            run._r.getparent().remove(run._r)
        new[1].runs[0].text = meta
        for run in new[1].runs[1:]:
            run._r.getparent().remove(run._r)
        v12.set_runs(new[2], "Principle. ", principle)
        v12.set_runs(new[3], "Diagnostic. ", diagnostic)
        apply_p = new[4]
        runs = apply_p.runs
        runs[0].text = "Apply. "
        template = runs[2]._r if len(runs) > 2 else runs[-1]._r
        for run in runs[1:]:
            run._r.getparent().remove(run._r)
        W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        for k, item in enumerate(apply):
            node = copy.deepcopy(template)
            for t in node.iter(W):
                t.text = ""
            ts = list(node.iter(W))
            ts[0].text = (" " if k == 0 else "  ") + item
            ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            apply_p._p.append(node)
        v12.set_runs(new[5], "Exceptions / boundary conditions. ", exceptions)
    for p in doc.paragraphs[:6]:
        for run in p.runs:
            if "Version 1.2 | October 2026" in run.text:
                run.text = run.text.replace("Version 1.2 | October 2026", "Version 1.3 | October 2026")
            if run.text.startswith("Version 1.2 adds"):
                run.text += " Version 1.3 adds VIS-15 to VIS-17 from the author-approved portfolio meta-review of 8 October 2026."
    symptoms = doc.tables[6]
    app.append_row(symptoms, ["A small effect reads as the leading result",
                              "The panel shows raw magnitudes with no reference to judge them by.",
                              "VIS-15", "Draw the null band, detection limit or matched control in the panel."])
    app.append_row(symptoms, ["Fitted lines diverge where few observations lie",
                              "Observations are not coded by the variable that separates the lines.",
                              "VIS-16", "Code the points by the stratifier and keep lines within the data."])
    for row in doc.tables[7].rows:
        if row.cells[0].text == "S29":
            cell = row.cells[2].paragraphs[0]
            cell.runs[0].text = row.cells[2].text.replace("VIS-11 to VIS-14", "VIS-11 to VIS-17")
            for run in cell.runs[1:]:
                run._r.getparent().remove(run._r)
    app.append_checklist_item(doc, "Before submission",
                              "[ ] Does every magnitude panel show its reference, and does every fitted line sit over data coded by its stratifier (VIS-15, VIS-16)?")
    doc.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
