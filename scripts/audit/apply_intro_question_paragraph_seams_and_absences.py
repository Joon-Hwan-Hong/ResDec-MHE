"""Four staged changes: one unsupported clause out, the Introduction's question moved up, three
overlong paragraphs split, and the two bounded absences at paragraphs 9 and 10 recast against the
papers they cover.

ONE, the state-versus-trait clause at Results paragraph 59. It reads "What the assay measures is
therefore closer to a state than to a trait, and its value depends on drawing near the time of
interest." The SECOND clause rests on the draw-to-death interaction the same paragraph already
reports, -0.1198 at p 0.0104 across 441 donors, and stands. The FIRST reads the decay as a state
marker, and a separate reading on 346 donors runs the other way: the partial at 2.46 years is
+0.0572 with an interval covering zero while at 8.34 years it is +0.2807 at z +3.50, surviving
education, age and sex. That unpublished reading is NOT added here. The clause is removed because
the document does not support it, and the surviving clause is given back its referent, which the
deleted clause had been carrying. "The assay" appears nowhere else in the paragraph; "the serum
score" is the paragraph's own first noun for the same object and is what replaces it.

Probed over the whole document for the class rather than the instance: one sentence carries a
state-or-trait reading of an assay, and it is this one.

TWO, the Introduction states its question at 78 percent, word 970 of 1,244, paragraph 7 of 7. The
style corpus's own worked instance of that defect sat at 82 percent and drew seven separate "and so
what?" complaints; its remedy is to MOVE THE QUESTION, never to patch the sentences above it. The
three absence statements here sit at 49.8, 64.6 and 72.8 percent, all above the question.

`move_paragraph` is the wrong instrument for it. Paragraph 12 carries the design and the headline
findings as well as the question, and placing all of that above the four paragraphs that say what
prior work has and has not established would make those four read as defence after the fact. The
question sentence alone moves, to the end of paragraph 7, which lands it at word 319 of 1,258,
25.4 percent, above all three absences.

Paragraph 7's last clause, "so a model that predicts a donor's cognition from those populations can
be asked which of them it depends on", is the first third of that question said twice, so it goes
with the move rather than sitting above its own restatement. Paragraph 12 then opens on the cohort,
and "We tested this" becomes "We tested all three questions", because "this" pointed at the sentence
that has moved.

THREE, three paragraphs far above the document's own median of 151 words. Paragraph 159 at 599
words, 73 at 431 and 56 at 329. Each is split at its own topic boundaries and no sentence is
rewritten, reordered or removed.

The seams were verified against the sentences rather than taken from an earlier read. Paragraph
159's suggested seams, "Of the 516 donors, 348 carry at least one" and "Serum peak areas are raw",
both hold: the first opens donor coverage and the timing of the draw after the assay roster and its
one read-level quantification, the second opens preprocessing. A THIRD seam is added at "Each assay
was related to cognitive resilience", because preprocessing a reading and fitting it are different
procedures, and the four resulting paragraphs run 217, 149, 99 and 134 words. Paragraph 73 becomes
94, 97, 99 and 141, and paragraph 56 becomes 148, 109 and 72.

WHICH CHUNK KEEPS THE ORIGINAL PARAGRAPH ELEMENT IS NOT COSMETIC. A citation is a `w:sdt` field,
and `add_paragraph` builds a paragraph from plain text, so any chunk moved into a new paragraph
loses the fields it carried. Paragraph 159's three citation fields sit in its FIRST chunk and
paragraph 56 carries none, so both keep the head and append. Paragraph 73's Kitani field sits in its
LAST chunk, so it keeps the tail and the earlier chunks are inserted before it.

Paragraph 73's field carried a second defect when this pass was first staged: its cached result
held the citation AND the two sentences after it, so refreshing it in Word would have deleted
them. That is fixed, in the write path at `docx_lib.replace_span`, in a save-time rule at
`checks.CIT-4`, and in the document by `scripts/audit/repair_citation_field_results.py`. This
pass was re-gated against the repaired document and every span still matches exactly once.

`PAR-1` refuses a paragraph of one or two sentences, so every chunk here is three or more and the
dry run counts them.

FOUR, the two bounded absences at paragraphs 9 and 10, which the previous pass left alone because a
positive recast needed properties of specific papers it could not verify. They are verified now.

Paragraph 9's absence covers the four nitric oxide synthase reports. Kowall and Beal 1988 (PMID
2897822) counted somatostatin, neuropeptide Y and NADPH-diaphorase neurons in nine cortical regions
and report greater than 90 percent co-localisation of the three markers. Thorns and colleagues 1998
(PMID 9514829) assessed nNOS-expressing neurons by single and double immunolabelling against nNOS
and PHF-tau. Yew and colleagues 1999 (PMID 10199604) identified the neurons by in situ hybridisation
for the messenger RNA and by immunohistochemistry for the protein, in paraffin sections from 13
autopsy cases. Hyman and colleagues 1992 (PMID 1281971) is a three-page brief communication behind a
subscription and its abstract does not name a stain, so nothing here asserts one; what its title and
abstract do state is that the neurons are identified by containing the enzyme. The recast therefore
names the enzyme, its activity and its messenger RNA as a disjunction, which every one of the four
satisfies, and asserts no method for any single paper.

Paragraph 10's absence covers the five resilience studies named in paragraph 8, and the estimand of
each was read from its own text. Castanho and colleagues 2025 (PMC12487324) place donors in AD,
Resilient, Control and Presymptomatic groups on cognition and plaque and Braak stage, then compare
them with moderated t-tests in limma. Berson and colleagues 2025 (PMC12404794) quantify differences
between two groups. O'Neill and colleagues 2024 (PMC12060125) deconvolve cell-type abundance in 434
AD, 318 cognitively resilient AD and 188 control donors; the words "moderat" and "interaction" do
not occur anywhere in that full text. Liu and colleagues 2025 (PMC12573303) sort donors into three
quantile groups on a cognitive resilience score. Spencer and colleagues 2026 classify 687 donors as
Control, Resilient or AD dementia, in both posted versions. No pathology-by-cell-measure product
term on cognition appears in any of the five.

TWO THINGS FOUND WHILE VERIFYING AND NOT FIXED HERE, because both move a number or a reference and
neither is in this pass's scope. Paragraph 9 says Spencer's taxonomy holds twenty-seven cell types.
Version 1 of that preprint, posted 2026-02-26 under the title "Decoding Pathogenic and Resilient
Gene Regulatory Interactions in Alzheimer's Disease", says 27; version 2, posted 2026-05-13 under
the title the reference library carries, says 26 in its abstract, its results and its methods. The
manuscript cites version 2's title and quotes version 1's number. The five inhibitory subclasses
keyed to SST, VIP, PVALB and LAMP5 are correct in both versions, which name IN_SST, IN_VIP,
IN_PVALB, IN_PVALB_CHC and IN_LAMP5_LHX6.

RUN --dry-run first. The gate is `scripts/manuscript/edit_gate.py`, shared rather than copied, and
it compares the WHOLE document before against after under the same rule, keyed on the sentence a
finding sits in. The paragraphs this pass ADDS are not in that comparison by construction, so they
are checked here against the same `check_style` and against `PAR-1` and printed in full.

RUN: .venv/bin/python scripts/audit/apply_intro_question_paragraph_seams_and_absences.py --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from apply_typography import (BARE_REF, BOLD_REF, ITALIC_REF, RAISED,  # noqa: E402
                              italicise_in_runs, raise_in_runs)
from checks import check_style  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402
from edit_gate import findings, preview, rebuild  # noqa: E402
from review import check_paragraph_size  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

QUESTION = ("In this study, we ask which cell populations a model of cognition depends on, "
            "whether those populations also moderate the pathology-to-cognition slope, and "
            "whether cognitive resilience is reachable from blood drawn while the donor was "
            "alive.")

# (paragraph index, label, old span, new span[, pure deletion])
EDITS = [
    # ---- ONE, the clause the document does not support
    (59, "job 1, the state-or-trait reading goes and the surviving clause is given its referent",
     "What the assay measures is therefore closer to a state than to a trait, and its value "
     "depends on drawing near the time of interest.",
     "The serum score's value therefore depends on drawing near the time of interest."),

    # ---- TWO, the question moves from paragraph 12 to the end of paragraph 7
    (7, "job 2, the question lands at 25.4 percent, and its restatement above it goes",
     ", so a model that predicts a donor's cognition from those populations can be asked which "
     "of them it depends on.",
     ". " + QUESTION),
    (12, "job 2, the moved sentence leaves, and 'this' is replaced by what it pointed at",
     QUESTION + " We tested this in ROSMAP",
     "We tested all three questions in ROSMAP"),

    # ---- FOUR, the two bounded absences, recast against the papers they cover
    (9, "job 4, what the four nitric oxide synthase reports measure, and on what",
     ", and we found no study matching a transcriptomically defined population to it.",
     ". Those four reports identify these neurons in post-mortem tissue by the enzyme, its "
     "activity or its messenger RNA, and no transcriptomically defined cell type has yet been "
     "matched to them."),
    (10, "job 4, what the five resilience studies estimate",
     "We found no cell-type study in human brain that estimates moderation of the "
     "pathology-to-cognition slope, so a population can lead a model's ranking and still have "
     "no bearing on what pathology costs a donor.",
     "Each of the five resilience studies above contrasts a cell measure between donors grouped "
     "by cognition at a given pathology burden, and none estimates moderation of the "
     "pathology-to-cognition slope. A population can therefore lead a model's ranking and still "
     "have no bearing on what pathology costs a donor."),
]

# ---- THREE, the three splits.
# (paragraph, which chunk keeps the original element, [(seam, label), ...])
# A seam is the opening of the chunk it starts and must occur exactly once in the paragraph.
SPLITS = [
    (56, "head", [
        ("Tryptophan metabolism was the leading pathway",
         "job 3, which metabolites carry the serum association"),
        ("One analytic choice reverses the answer.",
         "job 3, the stratification that reverses the answer"),
    ]),
    (73, "tail", [
        ("The clinical question was asked at Braak stage IV to VI.",
         "job 3, the clinical question inside the high-pathology stratum"),
        ("Adding the serum score improves the fit on those 113 donors",
         "job 3, what the serum score adds to a fit that already carries the model"),
        ("Whether the same measurement forecasts who will decline is open.",
         "job 3, what the arm leaves open"),
    ]),
    (159, "head", [
        ("Of the 516 donors, 348 carry at least one",
         "job 3, donor coverage and when the blood was drawn"),
        ("Serum peak areas are raw",
         "job 3, how a reading became a feature"),
        ("Each assay was related to cognitive resilience by cross-validated ridge prediction",
         "job 3, the fits and the brain comparator"),
    ]),
]

_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def plan_splits(doc):
    """Resolve every seam against the live text.

    Returns the deletion edits the gate needs and, per split, the chunks that become new
    paragraphs with the index they attach to and whether they go before or after it.
    """
    deletions, additions, bad = [], [], False
    for index, keeps, seams in SPLITS:
        whole = _text(doc.paras[index])
        cuts = []
        for seam, _label in seams:
            n = whole.count(seam)
            if n != 1:
                print(f"  [{index:4d}] REFUSED: seam {seam[:48]!r} occurs {n} times, expected 1")
                bad = True
            cuts.append(whole.find(seam))
        if bad or any(c < 0 for c in cuts) or cuts != sorted(cuts):
            print(f"  [{index:4d}] REFUSED: the seams are not in document order")
            bad = True
            continue
        bounds = [0] + cuts + [len(whole)]
        chunks = [whole[a:b].strip() for a, b in zip(bounds, bounds[1:])]
        labels = ["the paragraph's own opening"] + [lab for _s, lab in seams]
        if keeps == "head":
            # Everything from the first seam to the end leaves, including the space before it.
            deletions.append((index, f"job 3, paragraph {index} loses what moves out of it",
                              whole[cuts[0] - 1:], "", True))
            for chunk, label in zip(chunks[1:], labels[1:]):
                additions.append((index, "after", chunk, label))
        else:
            deletions.append((index, f"job 3, paragraph {index} loses what moves out of it",
                              whole[:cuts[-1]], "", True))
            for chunk, label in zip(chunks[:-1], labels[:-1]):
                additions.append((index, "before", chunk, label))
    return deletions, additions, bad


def report_new_paragraphs(additions) -> bool:
    """Every added paragraph, in full, against the same style rules and against PAR-1."""
    ok = True
    print("\n  PARAGRAPHS THIS PASS ADDS, which the whole-document gate cannot see")
    for anchor, where, text, label in additions:
        sentences = [s for s in _SENTENCES.split(text) if s.strip()]
        findings = check_style(text) + check_paragraph_size([text])
        print(f"\n    {where} paragraph {anchor}: {label}")
        print(f"      {len(text.split())} words, {len(sentences)} sentences")
        print(f"      {text}")
        for f in findings:
            print(f"      {f}")
            if getattr(f, "severity", "") == "REFUSE":
                ok = False
    return ok


def report_shortened(doc, deletions) -> None:
    """What each split paragraph looks like after the chunks that move have gone."""
    print("\n  PARAGRAPHS THIS PASS SHORTENS")
    for index, _label, old, _new, _deletion in deletions:
        whole = _text(doc.paras[index])
        after = whole.replace(old, "", 1).strip()
        sentences = [s for s in _SENTENCES.split(after) if s.strip()]
        print(f"\n    paragraph {index}: {len(whole.split())} words before, "
              f"{len(after.split())} after, {len(sentences)} sentences")
        print(f"      {after}")


def reconcile(doc, edits, additions) -> bool:
    """Account for every finding the whole-document gate reports as REMOVED.

    A SPLIT MOVES SENTENCES OUT OF THE DOCUMENT THE GATE COMPARES. The gate rebuilds paragraphs
    in place, so a sentence carried into a new paragraph reads as removed and its finding reads
    as fixed, when nothing about it changed. Three STY-5 warnings do exactly that here. Reporting
    the count move without this line would say the pass cleared three findings it never touched,
    which is the shape `edit_gate`'s own docstring exists to prevent.
    """
    before, after = ({i: _text(p) for i, p in enumerate(doc.paras)}, rebuild(doc, edits))
    removed = list((findings(before) - findings(after)).elements())
    carried = {(f.rule, " ".join(s.split())[:110])
               for _a, _w, text, _l in additions
               for s in _SENTENCES.split(text) for f in check_style(s)}
    unexplained = [r for r in removed if (r[1], r[2]) not in carried]
    print(f"\n  RECONCILING the {len(removed)} finding(s) the gate calls REMOVED")
    for i, rule, sent in removed:
        seen = "moved into a new paragraph, unchanged" if (rule, sent) in carried else "GONE"
        print(f"    [{i:4d}] {rule}  {seen}  {sent[:80]}")
    print(f"    {len(removed) - len(unexplained)} of {len(removed)} are relocations, "
          f"so this pass changes {len(unexplained)} finding(s)")
    return True


def report_par1(doc, edits, additions) -> bool:
    """PAR-1 over every paragraph this pass touches, edited, shortened and added alike."""
    after = rebuild(doc, edits)
    ok = True
    print("\n  PAR-1 over every paragraph this pass touches")
    for index in sorted({e[0] for e in edits}):
        n = len([s for s in _SENTENCES.split(after[index]) if s.strip()])
        bad = check_paragraph_size([after[index]])
        print(f"    [{index:4d}] {n} sentence(s){'  REFUSED' if bad else ''}")
        ok = ok and not bad
    for anchor, where, text, _label in additions:
        n = len([s for s in _SENTENCES.split(text) if s.strip()])
        bad = check_paragraph_size([text])
        print(f"    [new, {where} {anchor}] {n} sentence(s){'  REFUSED' if bad else ''}")
        ok = ok and not bad
    return ok


def report_introduction(doc, edits) -> None:
    """The Introduction after the move: where the question sits, and how each paragraph opens."""
    after = rebuild(doc, edits)
    body = list(range(6, 13))
    words = [len(after[i].split()) for i in body]
    total = sum(words)
    at = sum(words[:body.index(7)]) + len(after[7][:after[7].find(QUESTION)].split())
    print(f"\n  THE INTRODUCTION AFTER THE MOVE, {total} words in {len(body)} paragraphs")
    print(f"    the question now begins at word {at} of {total}, {at / total:.1%}")
    for i, w in zip(body, words):
        first = next(s for s in _SENTENCES.split(after[i]) if s.strip())
        print(f"    [{i:4d}] {w:4d}w  {' '.join(first.split())}")


def restyle(doc, node) -> dict:
    """Re-apply the typography a plain-text paragraph cannot carry.

    A chunk moved into a new paragraph arrives as one plain run, so the bold figure callout, the
    italic Methods callout and the raised 2 of R2 that it carried in the paragraph it came from
    are gone. These are the same passes `apply_typography.py` runs and they are idempotent.
    """
    did = {"superscript": 0, "italic": 0, "bold": 0}
    for spec in RAISED:
        while True:
            n = raise_in_runs(doc, node, spec)
            did["superscript"] += n
            if not n:
                break
    did["italic"] += italicise_in_runs(node, ITALIC_REF)
    did["bold"] += italicise_in_runs(node, BOLD_REF, prop="b")
    did["bold"] += italicise_in_runs(node, BARE_REF, prop="b")
    return did


def main(args) -> None:
    doc = Docx(DOC)
    deletions, additions, bad = plan_splits(doc)
    edits = EDITS + deletions
    bad = not preview(doc, edits, LEDGER, ROOT) or bad
    reconcile(doc, edits, additions)
    report_shortened(doc, deletions)
    bad = not report_new_paragraphs(additions) or bad
    bad = not report_par1(doc, edits, additions) or bad
    report_introduction(doc, edits)

    if bad:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return

    for edit in edits:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")

    # Descending, so that inserting paragraphs never moves an anchor still to be used.
    #
    # THE ANCHOR ADVANCES WHEN APPENDING AND STAYS PUT WHEN PREPENDING, and getting that wrong is
    # silent. Inserting every chunk after the SAME paragraph puts them in the document in reverse
    # order, which the gate cannot see because it compares paragraphs in place. The rehearsal in
    # `analysis/manuscript-edit-rehearsal/` caught it by reading the paragraphs back in order.
    for anchor in sorted({a for a, _w, _t, _l in additions}, reverse=True):
        original = doc.paras[anchor]
        preceding = original
        for _a, where, text, label in [x for x in additions if x[0] == anchor]:
            new_index = (
                doc.add_paragraph("BodyText", text, after=doc.paras.index(preceding))
                if where == "after" else
                doc.add_paragraph("BodyText", text, before=doc.paras.index(original)))
            did = restyle(doc, doc.paras[new_index])
            print(f"  [{new_index:4d}] added    {label}  {did}")
            preceding = doc.paras[new_index]
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
