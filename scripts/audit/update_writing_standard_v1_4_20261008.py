"""Version 1.4 of the shared writing standard: every figure rule in one place.

Folds the author's figure applications into the existing VIS rules (new Apply items, sharper
diagnostics), adds the rules with no earlier counterpart (VIS-18 to VIS-25, CAP-06), and states the
study-framework figure rules generally so they hold for any project. After this, figures.md is
retired. New rules clone an existing rule's formatting through the Version 1.2 routines.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document

import update_writing_standard_v1_2_20261008 as v12
import update_writing_standard_v1_2_apparatus_20261008 as app

STANDARD = v12.STANDARD
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"

APPLY_ADDITIONS = {
    "VIS-05": ["Offer more than one well-behaved palette rather than defaulting to one, and give a matrix "
               "shown as an object a lowest colour distinct from the page so its edge is visible.",
               "Prove every figure, changed in the revision or not, under colour-vision simulations and "
               "greyscale at final width."],
    "VIS-06": ["Draw generic data in neutral ink and reserve hue for named categories, one entry each in "
               "a written colour dictionary kept with the figure code.",
               "Mark the subject of a claim the same way (label weight and its dictionary colour) in every "
               "figure that shows it."],
    "VIS-09": ["Give each main figure one primary panel, first and largest; controls are smaller but "
               "readable.",
               "Before giving a finding a main panel, check its support in its natural units (subjects, "
               "cells, share of the source); thin support invites scrutiny of everything near it."],
    "VIS-11": ["Search the plotting code for every free text call (for example ax.text, ax.annotate, "
               "fig.text, suptitle, free SVG text) and the figure strings for code vocabulary (config, "
               "arm and column names)."],
    "VIS-13": ["Keep one typographic scale, line weight and panel spacing across the portfolio, and "
               "re-render figures carried over from earlier rounds in the shared style."],
}
TEXT_REPLACEMENTS = {
    "VIS-11": [("[2] Omit panel titles that restate the caption.",
                "[2] Omit panel titles; the caption says what each panel shows.")],
}

RULES = [
    ("VIS-17", "VIS-18 - Do not relocate a rejected display",
     "STATUS: MUST   |   LEVEL: Figures / portfolio   |   BASIS: S29",
     "A display the author rejects for the paper's argument is not satisfied by moving it to the "
     "Supplement. A raw performance comparison between models receives a panel only when improvement "
     "is the paper's question.",
     "For each rejected or removed panel, check whether it reappears elsewhere in the portfolio, and "
     "whether every model-comparison panel serves the paper's question.",
     ["[1] Report a rejected comparison's estimate once in text or a table if a claim needs it.",
      "[2] Remove it from every figure, main and supplementary."],
     "A comparison is the content of a panel when the paper's question is which method is better."),
    ("VIS-18", "VIS-19 - Make the direction of better readable from the axis",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S29",
     "Negated ratings, losses and differences make the reader decode a sign before reading the result.",
     "Find axes whose sign or orientation is not self-evident.",
     ["[1] Add a short direction cue to the axis label, for example (+ = better).",
      "[2] Orient related axes the same way across figures."],
     "None; an axis label is not explanatory text under VIS-11."),
    ("VIS-19", "VIS-20 - Scope a study-framework figure to inputs, method and readout kinds",
     "STATUS: SHOULD   |   LEVEL: Framework figure   |   BASIS: S29",
     "A framework figure, usually Figure 1, orients the reader to what was measured, how it was analysed "
     "and what kinds of answer follow. Panels that repeat each other, show standard procedures or "
     "preview results spend the reader's first look on nothing new.",
     "Count the panels and ask, for each, what it shows that no other panel does. Check that every data "
     "source, including independent validation cohorts, appears in the inputs panel and that no panel "
     "states a result.",
     ["[1] Use at most four panels.",
      "[2] Put every data source, discovery and validation, in one inputs panel.",
      "[3] Show readout kinds schematically, never findings."],
     "A journal format may require a graphical abstract with different rules."),
    ("VIS-20", "VIS-21 - Draw real data objects with named dimensions",
     "STATUS: SHOULD   |   LEVEL: Framework figure   |   BASIS: S29",
     "Text boxes and drawn tables ask the reader to imagine the data. Small crops of the actual objects "
     "(matrices, embeddings, images, traces) and toy versions of the readout plots show its shape.",
     "Find boxes of text or drawn tables standing in for data, and data objects whose dimensions are not "
     "named.",
     ["[1] Use small display-only crops of real data, computed for the figure where needed.",
      "[2] Name each dimension along its edge, rotated with it, without numeric extents.",
      "[3] Use the logos of public resources where they exist."],
     "Data that cannot be shown for privacy reasons are drawn schematically and said to be."),
    ("VIS-21", "VIS-22 - Keep framework-figure text and arrows minimal and local",
     "STATUS: SHOULD   |   LEVEL: Framework figure   |   BASIS: S29",
     "Labels and arrows compete with the objects they annotate; most framework figures carry far more of "
     "both than a reader needs.",
     "For each label ask whether a reader would misread the drawing without it; for each arrow, whether "
     "reading order already implies the flow and whether it crosses a panel boundary.",
     ["[1] Keep labels to one to three words, with no sentences and nothing obvious.",
      "[2] Draw arrows only within a panel, only where order is not implied, never across panels."],
     "None."),
    ("VIS-22", "VIS-23 - Draw each modality and route as the analysis actually ran",
     "STATUS: MUST   |   LEVEL: Framework figure   |   BASIS: S29",
     "A framework figure that gives one data type rich visuals and another a text label, or draws routes "
     "the analysis did not take, misstates the study.",
     "Check every modality's visual weight against its role, every assay or source against its name, and "
     "every drawn route against the experiment record rather than the previous figure.",
     ["[1] Give each modality weight in proportion to its role and name each assay or source.",
      "[2] Draw every route each input takes through the method, and no other.",
      "[3] Show the method as one method named by its function, with no product names and no \"X + Y\" "
      "taglines; write field terms in full."],
     "Methods may name the implementation."),
    ("VIS-23", "VIS-24 - Count and show units as the source does",
     "STATUS: SHOULD   |   LEVEL: Framework figure   |   BASIS: S29",
     "Units the source distinguishes (regions, sites, batches, cohorts) mislead when merged, and units "
     "the analysis treats as one mislead when split.",
     "Compare every labelled unit with the source's own list and with how the analysis used it, and check "
     "that every labelled unit is visible in the chosen view.",
     ["[1] Label separately what the source lists separately; count as one what the analysis treats as "
      "one, with finer sampling detail in Methods.",
      "[2] Choose a view in which every labelled unit is visible, with short standard labels and leader "
      "lines."],
     "None."),
    ("VIS-24", "VIS-25 - Build framework figures as editable vector sources",
     "STATUS: SHOULD   |   LEVEL: Framework figure   |   BASIS: S29",
     "A framework figure is revised many times and finished by hand; a raster or a figure built only in "
     "code cannot be edited by its author.",
     "Check that a vector source exists, that it was inspected at final width, and that an editable copy "
     "with native text and real data images exists.",
     ["[1] Author in a vector source (for example HTML and SVG), inspected in a browser at final width.",
      "[2] Deliver an editable presentation copy with native text and shapes.",
      "[3] Mark author-supplied artwork with a symbol and a short named placeholder.",
      "[4] Never overwrite a copy the author has edited; deliver a new one."],
     "None."),
    ("CAP-05", "CAP-06 - Format captions and place items as the paper sets",
     "STATUS: MUST   |   LEVEL: Captions / supplement   |   BASIS: S29",
     "Caption length, supplement size and numbering are constraints the author or journal sets per paper; "
     "breaking them is a defect, not a style choice.",
     "Check each caption against the paper's word ceiling, its first-line indent and its panel order; "
     "check that figures, tables and supplementary items are numbered by first mention and each is cited.",
     ["[1] Describe each panel in order with letter labels, decoding locally; say what was done and "
      "shown, never what was found, as a title.",
      "[2] Keep every caption within the paper's word ceiling, with no first-line indent.",
      "[3] Number by first mention, cite every item, and keep supplementary tables as sheets of one "
      "workbook.",
      "[4] Treat the paper's caps on supplementary items as hard constraints."],
     "A journal's own format governs where it differs."),
]


def append_apply(doc, rule_id, items):
    paras = doc.paragraphs
    start = next(i for i, p in enumerate(paras) if p.style.name == "Heading 2" and p.text.startswith(rule_id + " "))
    apply_p = paras[start + 4]
    assert apply_p.text.startswith("Apply."), rule_id
    existing = apply_p.text.count("[")
    template = apply_p.runs[-1]._r
    for k, item in enumerate(items, start=existing + 1):
        node = copy.deepcopy(template)
        ts = list(node.iter(W))
        for t in ts:
            t.text = ""
        ts[0].text = f"  [{k}] {item}"
        ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        apply_p._p.append(node)


def replace_text(doc, rule_id, old, new):
    paras = doc.paragraphs
    start = next(i for i, p in enumerate(paras) if p.style.name == "Heading 2" and p.text.startswith(rule_id + " "))
    for p in paras[start:start + 6]:
        for r in p.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                return
    raise SystemExit(f"{rule_id}: {old!r} not found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STANDARD)
    args = parser.parse_args()
    doc = Document(STANDARD)
    for rule_id, items in APPLY_ADDITIONS.items():
        append_apply(doc, rule_id, items)
    for rule_id, pairs in TEXT_REPLACEMENTS.items():
        for old, new in pairs:
            replace_text(doc, rule_id, old, new)
    for after, title, meta, principle, diagnostic, apply, exceptions in RULES:
        paras = doc.paragraphs
        start = next(i for i, p in enumerate(paras) if p.style.name == "Heading 2" and p.text.startswith(after + " "))
        block = paras[start:start + 6]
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
        runs = new[4].runs
        runs[0].text = "Apply. "
        template = runs[-1]._r
        for run in runs[1:]:
            run._r.getparent().remove(run._r)
        for k, item in enumerate(apply):
            node = copy.deepcopy(template)
            ts = list(node.iter(W))
            for t in ts:
                t.text = ""
            ts[0].text = (" " if k == 0 else "  ") + item
            ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            new[4]._p.append(node)
        v12.set_runs(new[5], "Exceptions / boundary conditions. ", exceptions)
    for p in doc.paragraphs[:6]:
        for run in p.runs:
            if "Version 1.3 | October 2026" in run.text:
                run.text = run.text.replace("Version 1.3 | October 2026", "Version 1.4 | October 2026")
            if run.text.startswith("Version 1.2 adds"):
                run.text = run.text.replace("(writing-style/figures.md and joon-hong-editing.md)",
                                            "(writing-style/joon-hong-editing.md)")
                run.text += (" Version 1.4 gathers every figure rule here: the author's applications join "
                             "VIS-05, VIS-06, VIS-09, VIS-11 and VIS-13, and VIS-18 to VIS-25 and CAP-06 are "
                             "added, with the study-framework figure rules stated for any project.")
    for row in doc.tables[7].rows:
        if row.cells[0].text == "S29":
            for idx, old, new in ((1, "writing-style/figures.md and joon-hong-editing.md",
                                   "writing-style/joon-hong-editing.md"),
                                  (2, "VIS-11 to VIS-17", "VIS-11 to VIS-25, CAP-06")):
                cell = row.cells[idx].paragraphs[0]
                cell.runs[0].text = row.cells[idx].text.replace(old, new)
                for run in cell.runs[1:]:
                    run._r.getparent().remove(run._r)
    app.append_checklist_item(doc, "Before submission",
                              "[ ] Does the framework figure show only inputs, method and readout kinds, with "
                              "real data objects and every route as run (VIS-20 to VIS-25)?")
    doc.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
