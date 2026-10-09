"""Add the Version 1.2 rules to the shared writing standard, cloning an existing rule's formatting.

Each new rule is inserted after the last paragraph of a named existing rule, using that rule's
own six paragraphs as the formatting template, so styles and bold lead-ins match exactly.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document

STANDARD = Path("/host/milan/tank/Joon/writing-style/Scientific_Manuscript_Writing_and_Editing_Standard.docx")

RULES = [
    ("ABS-05", "TIT-01 - Make the title a calibrated statement of the whole contribution",
     "STATUS: SHOULD   |   LEVEL: Title   |   BASIS: S5, S10; AUT-05; author editing record",
     "The title is the first claim a reader meets. It should name what was measured, what was found or enabled and the outcome, for the whole paper rather than one of its parts.",
     "Check whether the title names the measurement types concretely, covers every major component, and could be judged true or false against the Results. Flag sample sizes, internal labels, negation frames, phrases whose referent the reader must supply, appended second clauses and claims obvious in hindsight.",
     ["[1] Draft candidates late, from the final contribution and from the structure of strong titles in the cited literature.",
      "[2] Calibrate the verb to the evidence (EPI-01).",
      "[3] Rebuild rather than patch the previous title when the contribution has changed."],
     "Journal conventions may require descriptive titles."),
    ("EPI-06", "EPI-07 - Report the best achieved estimate with its selection rule",
     "STATUS: MUST   |   LEVEL: Performance claims   |   BASIS: S10; synthesis",
     "Where the model is a tool rather than the contribution, the best estimate obtained, for example at a selected training epoch, is a legitimate quantity when its selection rule is stated. The estimate that withholds selection is reported where the evaluation is described.",
     "Check that every optimistic estimate carries its selection rule, that the selection-free estimate appears, and that no comparison pairs a selection-optimistic estimate with a quantity that had no comparable selection.",
     ["[1] Label the headline estimate with how it was obtained.",
      "[2] Report the selection-free estimate and use it for margins and paired tests.",
      "[3] Do not build a figure panel whose only job is to set a headline against its stricter counterpart."],
     "Where predictive improvement is the research question, the selection-free estimate leads."),
    ("VIS-10", "VIS-11 - Keep explanatory text out of the plotting area",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S14, S15; author editing record",
     "Text inside a plot labels marks. Explanations of those marks belong in the legend or caption, where they do not compete with the data.",
     "List every text element that is not an axis, tick, legend, colourbar or panel-letter label, and every panel title. Ask whether a reader would misread the mark without that text on the plot itself.",
     ["[1] Move threshold descriptions, method notes, test names, correction procedures and summary statistics to the caption, leaving at most a short label on the mark.",
      "[2] Omit panel titles that restate the caption.",
      "[3] Use compact standard forms (%, R², Δ, n=40) and state the counted unit in the caption.",
      "[4] Use the reader's vocabulary, never variable names, analysis codes or internal model names."],
     "A short row or column header may be needed to decode a grid of panels. A label naming one plotted element is not explanatory text."),
    ("VIS-11", "VIS-12 - Draw technical replicates as identical marks",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S16, S17; RES-07; synthesis",
     "Seeds, runs and folds of one model are repeated measurements of the same procedure. Giving each its own colour, symbol or labelled category implies a distinction the argument does not use and adds decoding cost.",
     "Find legends, palettes, marker maps or axes whose categories are seed, run, fold or replicate identifiers.",
     ["[1] Draw replicates as same-styled points beside their summary.",
      "[2] Where variation across replicates matters, show its spread.",
      "[3] Record replicate identities in Methods or a source table rather than in the figure."],
     "A replicate is distinguished when the argument concerns that replicate."),
    ("VIS-12", "VIS-13 - Inspect every figure at its final size",
     "STATUS: SHOULD   |   LEVEL: Figures   |   BASIS: S15; synthesis",
     "Collisions, crowding and misalignment are properties of the embedded figure and are often invisible in a full-resolution file or in code review.",
     "Render at the width the figure will occupy and look for text touching marks, other panels or panel letters, legends over data, uneven panel spacing, unused regions, and composite rows or columns that do not align.",
     ["[1] Inspect each figure at final width before handing it over.",
      "[2] Align shared rows and columns of composite displays exactly.",
      "[3] Reclaim large empty regions and separate panels evenly.",
      "[4] Supplement automated overlap checks with visual inspection."],
     "None."),
    ("VIS-13", "VIS-14 - Choose displays from the reader's expectation and the result's dimensions",
     "STATUS: SHOULD   |   LEVEL: Figures / portfolio   |   BASIS: S15, S16; ARC-06; synthesis",
     "A display that reduces a multi-dimensional result to one scalar per group, or a portfolio that repeats one chart type, can be legible and still uninformative.",
     "For each panel, record the claim it serves, the dimensions its source result holds (for example donors, genes, cell types, regions, time) and the dimensions it shows. Ask what readers of this analysis type expect to see. Count chart types across the portfolio and flag panels that only re-express another panel's estimate.",
     ["[1] Show the dimensions the claim depends on, using observations, distributions, matrices or composite panels where they reveal structure.",
      "[2] Remove a panel that only re-expresses another.",
      "[3] Vary chart types where the data differ while keeping shared styling.",
      "[4] Adopt a richer plot type only when it reveals a pattern the simpler display hides."],
     "A deliberately uniform display is appropriate when panels must be compared directly."),
    ("AGT-06", "AGT-07 - Fix owned defects; escalate only genuine decisions",
     "STATUS: MUST   |   LEVEL: Agent workflow   |   BASIS: Synthesis; author editing record",
     "An internal inconsistency, a duplication, a contradiction with one answer in the source, or an approved correction is the agent's to fix. Deferring it to the author as a decision transfers work and delays the manuscript.",
     "For each item an agent proposes to escalate, ask whether the source or an approved decision already determines the answer.",
     ["[1] Fix determined items and report the fix.",
      "[2] Escalate only choices among scientific interpretations or changes of direction, with a concrete proposal (AGT-05).",
      "[3] Treat a status report as a checkpoint, not a stopping point, while approved work remains.",
      "[4] Propose the content and order of a section before drafting it when no approved plan covers them."],
     "An explicit author instruction to stop or to wait governs."),
]


def set_runs(paragraph, lead, body_parts):
    """Keep the template's first (bold) run for the lead and its next run format for the body."""
    runs = paragraph.runs
    runs[0].text = lead
    body_run = runs[1] if len(runs) > 1 else None
    for run in runs[2:]:
        run._r.getparent().remove(run._r)
    if body_run is not None:
        body_run.text = "  ".join(body_parts) if isinstance(body_parts, list) else body_parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STANDARD)
    args = parser.parse_args()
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
        set_runs(new[2], "Principle. ", principle)
        set_runs(new[3], "Diagnostic. ", diagnostic)
        apply_p = new[4]
        runs = apply_p.runs
        runs[0].text = "Apply. "
        template = runs[2]._r if len(runs) > 2 else runs[-1]._r
        for run in runs[1:]:
            run._r.getparent().remove(run._r)
        for k, item in enumerate(apply):
            node = copy.deepcopy(template)
            for t in node.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"):
                t.text = ""
            ts = list(node.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))
            ts[0].text = (" " if k == 0 else "  ") + item
            ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            apply_p._p.append(node)
        set_runs(new[5], "Exceptions / boundary conditions. ", exceptions)
    version = doc.paragraphs[2]
    for run in version.runs:
        if "Version 1.1 | August 2026" in run.text:
            run.text = run.text.replace("Version 1.1 | August 2026", "Version 1.2 | October 2026")
            break
    else:
        raise SystemExit("version run not found")
    note = copy.deepcopy(doc.paragraphs[2]._p)
    doc.paragraphs[2]._p.addnext(note)
    note_p = next(p for p in doc.paragraphs if p._p is note)
    for run in note_p.runs[1:]:
        run._r.getparent().remove(run._r)
    for child in list(note_p.runs[0]._r):
        if child.tag.endswith("}br"):
            note_p.runs[0]._r.remove(child)
    note_p.runs[0].text = ("Version 1.2 adds TIT-01, EPI-07, VIS-11 to VIS-14 and AGT-07, distilled from the "
                           "author's editing record of August to October 2026 (writing-style/figures.md and "
                           "joon-hong-editing.md). Version 1.1 rules are unchanged.")
    doc.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
