"""Round two of the style conformance pass: 29 edits, no number and no claim moves but one.

The one exception is named where it sits, at paragraph 64, and it is flagged rather than buried.

WHAT CHANGED IN THE INSTRUMENT FIRST. `checks.py` now masks reference fields and URL schemes
inside `check_style` itself and fires STY-3 only on a semicolon welding two long clauses. The
sweep's own suppression, which compared findings by (rule, context) against the NUMBER mask, was
hiding three findings that sat in no citation at all. The document therefore reads 27 findings
today where it read 24, and the three that surfaced are all correct prose. This script is gated
against the fixed rule.

ONE, the two prose semicolons, paragraphs 21 and 162. The earlier pass kept both on the corpus
statistic that the PI adds semicolons joining short adjacent sentences. Measured, paragraph 21
joins a 15-word clause to a 27-word one and paragraph 162 joins 13 to 23, so neither is the
construction that statistic describes. Both are split.

TWO, the long form of one quantity, 15 sites. Operator decision. "coefficient of determination"
becomes R2 at 14 of them, and "a proportion of variance explained" at the fifteenth, which the
phrase sweep missed and the new canonical_terms entry caught by refusing a save. Both match the
8 short forms already in the document. THE SHORT FORM IS R WITH A
SUPERSCRIPT 2, so a plain-text replacement alone would leave a mixed rendering; this script runs
the same raise `apply_typography.py` uses, over the whole document, immediately after saving the
text. The decision is recorded in `docs/manuscript/canonical_terms.json`.

THREE, two bounded absences recast, and two reported instead. Paragraph 70 states what the cited
rebuttal does and drops both the hedge and the uniqueness claim. Paragraph 64 loses "every source
we read that ranks cell types carries one ranking", an unbounded universal that the same
paragraph already states in bounded form with its four citations attached. Paragraphs 9 and 10
are NOT touched: in both the assertion IS the absence, and every positive recast available
requires asserting a property of specific papers this pass cannot verify, which AGT-02 forbids.
Paragraph 12's "To our knowledge, this is the first study" is not in this class at all; it is the
primacy form the PI writes himself.

FOUR, paragraph 64's "Several designs" becomes "Three designs", which is the number the sentence
already enumerates. THIS IS THE ONE EDIT THAT NARROWS A LITERATURE CLAIM: "several, among them"
asserts an open set and "three, namely" closes it. Reject this edit alone if the set is open.

FIVE, four constructions that are not claims. The garden-path at 35, where "Thinning the data
heavily moved" parses first as "heavily moved" and inverts its own result. The 69-word weld of
three studies at 8, in the paragraph whose job is to show that prior work names different
populations. The 70-word two-procedure sentence at 112. The stacked double parenthetical at 26,
unique in 196 paragraphs. The 112 split makes explicit that Benjamini-Hochberg covers both fits,
which the trailing clause carried implicitly, and that is the only scope this pass decides.

THE FORMATTED CALLOUTS AT 26. "(Fig. 2B)" is bold and "(Methods, ...)" is italic, with the
brackets plain, so any span covering either crosses run formats. The figure callout is therefore
inserted as plain text at its new position and the old one removed as a pure deletion, and the
typography pass at the end re-bolds it where it now sits.

RUN --dry-run first. The gate is `scripts/manuscript/edit_gate.py`, shared rather than copied,
because a gate copied into each apply script acquired a different hole in each of two consecutive
passes. It compares the WHOLE document before against after under the same rule, keyed on the
sentence a finding sits in, and names what each edit removes and introduces rather than reporting
a count that moved.

RUN: .venv/bin/python scripts/audit/apply_style_conformance_round_two.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from apply_typography import RAISED, raise_in_runs  # noqa: E402
from docx_lib import Docx  # noqa: E402
from edit_gate import preview, rebuild  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"
TERMS = ROOT / "docs/manuscript/canonical_terms.json"

LONG, SHORT = "coefficient of determination", "R2"


def _r2(index: str, before: str, after: str, article: str = "the"):
    """One long-form site. `article` is what precedes it, since "a" becomes "an" before R."""
    return (index, "R2 sweep, one quantity one surface form",
            f"{before}{article} {LONG}{after}",
            f"{before}{'an' if article == 'a' else article} {SHORT}{after}")


# (paragraph index, label, old span, new span)
EDITS = [
    # ---- ONE, the two semicolons the earlier pass wrongly kept
    (21, "STY-3, a 15-word clause welded to a 27-word one",
     "above; the encoder", "above. The encoder"),
    (162, "STY-3, a 13-word clause welded to a 23-word one",
     "fewer of them; every group", "fewer of them. Every group"),

    # ---- TWO, the long form of one quantity, every prose site
    _r2(4, "global cognitive composite at ", " of 0.4550 at its ", "a"),
    _r2(57, " to the tabular base raised ", " by 0.0203 across "),
    _r2(57, " representation forms moved ", " by -0.0024, with "),
    _r2(59, "d on the same donors, reached ", " of 0.342 against ", "a"),
    _r2(63, "oss-attention encoder reached ", " of 0.4550 at its ", "a"),
    _r2(65, "llected and processed reached ", " of -0.0013 agains", "a"),
    _r2(73, "est on matched donors reached ", " of 0.342 against ", "a"),
    _r2(75, " absolute scale did not, so ", " is a quantity of "),
    (97, "R2 sweep, one quantity one surface form",
     "ve training seeds, by 0.0343 in coefficient of determination across 25 paired ",
     "ve training seeds, by 0.0343 in R2 across 25 paired "),
    _r2(102, "chs, stopping when the held-out ".replace("the held-out ", ""), " had not improved ",
        "the held-out"),
    (107, "R2 sweep, one quantity one surface form",
     "igned-rank test on the per-fold coefficient of determination. Five paired fold",
     "igned-rank test on the per-fold R2. Five paired fold"),
    (115, "R2 sweep, one quantity one surface form",
     "t a fixed seed. Its out-of-fold coefficient of determination was compared agai",
     "t a fixed seed. Its out-of-fold R2 was compared agai"),
    _r2(120, "eported cost is the drop in ", " when that cell ty"),
    (163, "R2 sweep, one quantity one surface form",
     "gures are means of the per-fold coefficient of determination, not correlations",
     "gures are means of the per-fold R2, not correlations"),
    # THE FIFTEENTH SITE, and the phrase sweep did not find it. The quantity carries a third
    # surface form here, and the canonical_terms entry written for this decision REFUSED a save
    # until it was included. Paragraph 19 already says the same thing in the same words.
    (138, "R2 sweep, the third surface form of the same quantity",
     "reported as a proportion of variance explained and the SEA-AD result",
     "reported as an R2 and the SEA-AD result"),

    # ---- THREE, the bounded absence and the unbounded universal
    (70, "class 17, states what the cited rebuttal does",
     "The one published rebuttal to the depth objection that we found names a counterexample pair",
     "One published rebuttal to the depth objection names a counterexample pair"),
    (64, "class 27, an unbounded universal the same paragraph states in bounded form",
     "We found no study that fits such a product term in neuropathology and cell-type expression, "
     "and every source we read that ranks cell types carries one ranking.",
     "We found no study that fits such a product term in neuropathology and cell-type expression."),

    # ---- FOUR, the number the sentence already enumerates. NARROWS A LITERATURE CLAIM.
    (64, "class 16, gives the number, and closes an open set",
     "Several designs approach effect modification without estimating it, among them a residual "
     "outcome with donors sorted into latent classes or quantile groups, and a decline slope",
     "Three designs approach effect modification without estimating it, namely a residual "
     "outcome with donors sorted into latent classes, the same outcome with donors in quantile "
     "groups, and a decline slope"),

    # ---- FIVE, four constructions that are not claims
    (35, "garden path, the adverb reads as modifying the wrong verb",
     "Thinning the data heavily moved", "Heavily thinning the data moved"),
    (8, "class 9, three studies welded into one sentence, first split",
     "(O'Neill et al., 2024), chromatin state", "(O'Neill et al., 2024). Chromatin state"),
    (8, "class 9, second split",
     "resilient donors (Liu et al., 2025), and, in a preprint, transcription-factor",
     "resilient donors (Liu et al., 2025). In a preprint, transcription-factor"),
    (112, "two procedures in one sentence, the shared scope hoisted to the front",
     "Per gene, expression was contrasted", "Per gene and per cell type, expression was contrasted"),
    (112, "two procedures in one sentence, split at the second instrument",
     "error, per cell type, by Wilcoxon rank-sum through scipy and again by DESeq2",
     "error by Wilcoxon rank-sum through scipy. The same contrast was run again by DESeq2"),
    (112, "the quartile contrast is now carried by 'the same contrast'",
     "design contrasting those quartiles, with Cook's", "design, with Cook's"),
    (112, "the correction covers both fits, which the trailing clause carried implicitly",
     "(Love et al., 2014), with Benjamini-Hochberg",
     "(Love et al., 2014), and both carry Benjamini-Hochberg"),
    (26, "stacked double parenthetical, each callout onto the clause it documents",
     "using all features, and the single strongest pattern",
     "using all features (Fig. 2B), and the single strongest pattern"),
    (26, "stacked double parenthetical, the old callout removed",
     " (Fig. 2B).", ".", True),
]


def main(args) -> None:
    doc = Docx(DOC)
    bad = not preview(doc, EDITS, LEDGER, ROOT)

    # THE TERM LEDGER IS THE AUTHORITY ON WHAT COUNTS AS A SECOND NAME, not a phrase in this
    # script. The R2 entry caught a fifteenth site that the phrase sweep missed, by refusing a
    # save, so this check reads the same list rather than re-deriving it.
    rebuilt = rebuild(doc, EDITS)
    banned = next((t["never"] for t in json.loads(TERMS.read_text())["terms"]
                   if t["canonical"] == SHORT), [])
    print()
    for phrase in banned:
        left = [i for i, t in rebuilt.items() if phrase.lower() in t.lower()]
        print(f"  after all edits, {phrase!r} survives in {len(left)} paragraph(s)"
              + (f": {left}" if left else ""))
        if left:
            bad = True

    if bad:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return

    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    # The short form is R with a SUPERSCRIPT 2, so the text edits above leave 14 baseline 2s
    # beside 8 raised ones. This is the same raise `apply_typography.py` runs, it is idempotent,
    # and running it here means the document is never saved in a mixed rendering.
    raised = 0
    for spec in RAISED:
        while True:
            n = sum(raise_in_runs(doc, node, spec) for node in list(doc.paras))
            raised += n
            if not n:
                break
    print(f"  raised {raised} superscript(s)")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
