"""Ten style edits from a whole-document conformance pass. No number and no claim moves.

WHAT THIS IS. `style_sweep_manuscript.py` reported 31 STY findings and a 30-class probe over 707
body sentences reported the author's own defect classes. Every finding was read inside its own
paragraph. Twenty-four of the thirty-one STY findings were judged correct prose and are left alone;
the seven below are the ones where the construction, and not the punctuation mark, is the offence.
Three further edits come from the defect-class probe.

THE SEVEN STY EDITS.

STY-4, three of ten. The corpus's own split of the PI's colon sweep is that a caption label and an
enumeration are not a register choice, and that what he cuts is the shape `claim, colon, evidence`,
which packages a conclusion before the data that earns it. Paragraphs 20, 56 and 73 carry that
shape in Results and Discussion prose. The other seven colons are two caption labels, one
enumeration of a named count, and four Methods colons of the shape `procedure, colon,
specification`, where there is no conclusion to front-run. Those stay.

STY-5, four of nineteen. Fifteen of the nineteen carry a contrast whose denied half is load-bearing:
the label the taxonomy did not use, the procedure that was not run, the donors the fit did not use.
Deleting those halves would remove method. The four below deny something the reader was never going
to assume, or deny it where the sentence after already carries the measurement.

  25   the trailing clause is answered by the next sentence, which gives both partial correlations
       with what each design resolves, so the tail states a verdict the numbers already carry.
  74   position-in-a-list metaphor for membership. The plain negative is shorter and says it.
  127  the paragraph's own fourth sentence already uses `or` for the same two-alternative question.
  194  denies the lazy alternative nobody proposed, which the corpus calls asserting your own rigour.

THE THREE DEFECT-CLASS EDITS.

Class 29, the meta-clause that announces an evidence relation instead of giving it. One hit in 707
sentences. "The mechanism is worth stating" announces an explanation that then arrives.

Class 1, the restated tail. 157 probe hits, of which all but two name a consequence and are content.
The two are one shape, `which is a property of X`, where X is what the clause before it just said.

WHAT IS DELIBERATELY NOT HERE. The two STY-3 semicolons, because the measured corpus has the PI
adding semicolons in both passes and joining short adjacent sentences as his single most frequent
edit. The bounded-absence phrasings, the acronym and terminology inconsistencies, and the position
of the Introduction's question, because each of those changes a claim or a structure and is escalated
instead.

RUN --dry-run first. It gates every replacement through check_style and check_numbers, checks that
each span matches exactly one paragraph at the index named, checks the span sits in one run format so
`edit` cannot refuse on a restyle, and touches no document.

RUN: .venv/bin/python scripts/audit/apply_style_conformance_pass.py --dry-run
"""

from __future__ import annotations

import argparse
from collections import Counter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_numbers, check_style  # noqa: E402
from docx_lib import Docx, _text, spanned_runs  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

# (paragraph index, label, old span, new span)
EDITS = (
    (
        20, "STY-4, claim before its evidence, Results",
        "is unsettled: against the 128 donors",
        "is unsettled. Against the 128 donors",
    ),
    (
        56, "STY-4, claim before its evidence, Results",
        "The lipid fraction carried markedly less: 576 of the 1565 metabolites are lipids and "
        "together they reached 0.1950 where a size-matched random set reached 0.3079.",
        "Of the 1565 metabolites 576 are lipids, and together they reached 0.1950 where a "
        "size-matched random set reached 0.3079, so the lipid fraction carried markedly less.",
    ),
    (
        73, "STY-4, claim before its evidence, Discussion",
        "who will decline is open: following donors",
        "who will decline is open. Following donors",
    ),
    (
        25, "STY-5, verdict the next sentence already carries in numbers",
        " rather than how fast they fell",
        "",
    ),
    (
        74, "STY-5, position metaphor for membership",
        "so it sits alongside the circulating assays rather than among them,",
        "so it is not one of the circulating assays,",
    ),
    (
        127, "STY-5, two-alternative question, matched to the paragraph's own fourth sentence",
        "a labelling artefact rather than tissue was tested",
        "a labelling artefact or absent tissue was tested",
    ),
    (
        194, "STY-5, denies the alternative nobody proposed",
        " rather than written by hand",
        "",
    ),
    (
        7, "class 29, the meta-clause that announces instead of giving",
        "estimates. The mechanism is worth stating. Fitting",
        "estimates. Fitting",
    ),
    (
        107, "class 1, restated tail, 'which is a property of X'",
        "one in thirty-two, which is a property of the test at that sample size.",
        "one in thirty-two.",
    ),
    (
        138, "class 1, restated tail, 'which is a property of X'",
        "cannot estimate them, which is a property of that cohort's size.",
        "cannot estimate them.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    bad = False
    for index, label, old, new in EDITS:
        print(f"  [{index:4d}] {label}")
        whole = _text(doc.paras[index])
        here = whole.count(old)
        everywhere = sum(_text(p).count(old) for p in doc.paras)
        # The replacement is what a reader sees, so the gates run on the SENTENCE the edit
        # produces and not on the span in isolation, or a number left standing beside the
        # edited words would go unchecked.
        #
        # COMPARE THE COUNT PER RULE, NEVER THE CONTEXT STRING. A finding's context is a window
        # of surrounding characters, so an edit that changes neighbouring text moves the window
        # of a finding it did not touch and that finding reads as introduced. The first draft of
        # this gate did exactly that and reported a pre-existing STY-5 as new.
        probe = whole.replace(old, new)
        after = Counter(f.rule for f in check_style(probe) + check_numbers(probe, LEDGER, ROOT))
        before = Counter(f.rule for f in check_style(whole) + check_numbers(whole, LEDGER, ROOT))
        introduced = [f"{rule} {before[rule]} -> {n}" for rule, n in sorted(after.items())
                      if n > before[rule]]
        cleared = [f"{rule} {n} -> {after[rule]}" for rule, n in sorted(before.items())
                   if after[rule] < n]
        nodes, sigs = (spanned_runs(doc.paras[index], old) if here == 1 else ([], set()))
        print(f"        matches {here} here / {everywhere} in the document, "
              f"{len(nodes)} text node(s), {len(sigs)} run format(s)")
        print(f"        -  {old.strip()[:96]}")
        print(f"        +  {new.strip()[:96] or '(deleted)'}")
        print(f"        paragraph gate: cleared {cleared or 'none'}, introduced "
              f"{introduced or 'none'}")
        for f in introduced:
            print(f"          INTRODUCED {f}")
            bad = True
        if here != 1 or everywhere != 1:
            print("          the span must match exactly one paragraph, once")
            bad = True
        if len(sigs) > 1:
            print("          the span spans more than one run format, so edit would refuse")
            bad = True
    if bad:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
