#!/usr/bin/env python
"""Gene symbols italic, protein symbols roman, and real superscripts.

WHY IT IS A SEPARATE PASS. Formatting is a property of runs and prose is a property of text, so
a formatting pass run before the words are settled is undone by the next edit. This runs last,
is idempotent, and can be re-run after any prose change.

THE DISTINCTION THAT CARRIES INFORMATION. A gene symbol is italic and the protein it encodes is
roman, which is how a reader tells which was measured. This manuscript needs both: SST and NPY
are read as transcripts in a pseudobulk row, while VGF is read as a protein by mass spectrometry
in serum and brain. Getting it backwards would say the wrong thing about what was assayed, so
each symbol is classified here rather than matched by pattern.

CELL TYPE NAMES ARE NOT GENE SYMBOLS. "LAMP5-LHX6 and Chandelier" names a population, and the
LAMP5 inside it stays roman. Those contexts are listed and skipped.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lxml import etree                                                   # noqa: E402
from docx_lib import SP, Docx, EditRefused, W                            # noqa: E402

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")

# Measured as TRANSCRIPTS in this manuscript, so italic.
GENES = [
    "SST", "NPY", "NOS1", "CHODL", "PVALB", "VIP", "LAMP5", "PLP1", "CSF1R",
    "SCN3B", "NPY2R", "TUBA1B", "SNAP25", "MEG3", "SNTG1", "CNTNAP5", "NRXN1", "APOE",
    # Not measured here. These four key another study's inhibitory subtypes, and they are set
    # the same way as the subclass keys already italic in the Introduction, so a symbol keeping
    # its meaning across a citation boundary keeps its face too.
    "RELN", "CUX2", "ENOX2", "MAFB",
]
# Measured as PROTEIN by mass spectrometry, so roman. Listed to record the decision, since an
# unlisted symbol is easier to italicise by reflex than to leave alone deliberately.
PROTEINS = ["VGF"]

# A symbol inside one of these is part of a name, not a gene being measured.
NOT_A_GENE_IN = ["LAMP5-LHX6", "SynGO", "GO_Cellular"]

# Cross-references carry their own weight. A figure callout is BOLD so the eye finds it while
# scanning; a section reference is ITALIC so it stays quiet in the sentence. Both name where
# they point, and the panel letters and subsection names are placeholders until the figures and
# the Methods exist.
# The lookarounds keep the BRACKETS unformatted and mark only what they contain, which is how
# a reference is set in print: the parentheses belong to the sentence, the callout does not.
BOLD_REF = re.compile(
    r"(?<=\()(?:Figure|Fig\.|Supplementary Figure|Supplementary Table|Table)\s+[^)]{1,60}(?=\))")
ITALIC_REF = re.compile(r"(?<=\()(?:Methods|Discussion|Results)(?:,\s*[^)]{1,60})?(?=\))")
# A callout carries the same weight whether or not it sits in brackets. "listed in Supplementary
# Table 6" is the same cross-reference as "(Supplementary Table 6)" and was left plain, because
# the bracketed pattern is the only one that ran. This runs AFTER it, and `italicise_in_runs`
# skips a run already marked bold, so a bracketed callout is not touched twice.
BARE_REF = re.compile(
    r"\b(?:Supplementary\s+(?:Figure|Table)|Figure|Table)\s+\d+[a-z]?\b")


def raise_in_runs(d, para, spec) -> int:
    """Split runs directly so a raised character can be applied without rewriting text twice.

    THE LOOP THIS REPLACES. The first version replaced "R2" with "R" plus "2", which leaves the
    text identical, then looked for "R2" again and found it, forever. Formatting is a property
    of runs, so it has to be done by run surgery rather than by a text edit followed by a
    lookup: there is nothing in the text to look up.

    `spec` is (pattern, head_from_match, raised_from_match). Returns how many were raised.
    """
    from copy import deepcopy
    pattern, head_of, raised_of = spec
    n = 0
    for t in list(para.iter(W + "t")):
        s = t.text or ""
        m = pattern.search(s)
        if not m:
            continue
        run = next(a for a in t.iterancestors() if a.tag == W + "r")
        parent, at = run.getparent(), list(run.getparent()).index(run)
        before, after = s[:m.start()], s[m.end():]
        head, raised = head_of(m), raised_of(m)

        def clone(text, sup):
            r = deepcopy(run)
            for old in list(r.iter(W + "t")):
                old.getparent().remove(old)
            if sup:
                rpr = r.find(W + "rPr")
                if rpr is None:
                    rpr = etree.Element(W + "rPr")
                    r.insert(0, rpr)
                va = rpr.find(W + "vertAlign")
                if va is None:
                    va = etree.SubElement(rpr, W + "vertAlign")
                va.set(W + "val", "superscript")
            nt = etree.SubElement(r, W + "t")
            nt.text = text
            nt.set(SP, "preserve")
            return r

        pieces = [(before + head, False), (raised, True), (after, False)]
        new_runs = [clone(x, sup) for x, sup in pieces if x]
        parent.remove(run)
        for k, r in enumerate(new_runs):
            parent.insert(at + k, r)
        n += 1
    return n


def italicise_in_runs(para, pattern, prop="i") -> int:
    """Italicise every match in a paragraph, splitting runs, skipping what is already italic.

    A cell type NAMED after a gene keeps its symbol roman, because the name is not a
    measurement: "LAMP5-LHX6 and Chandelier" is a population and italicising the LAMP5 inside
    it would tell the reader a transcript was assayed.
    """
    from copy import deepcopy
    n = 0
    again = True
    while again:
        again = False
        for t in list(para.iter(W + "t")):
            s = t.text or ""
            run = next((a for a in t.iterancestors() if a.tag == W + "r"), None)
            if run is None:
                continue
            rpr = run.find(W + "rPr")
            if rpr is not None and rpr.find(W + prop) is not None:
                continue                                   # already marked: idempotent
            for m in pattern.finditer(s):
                if any(ctx in s and m.start() >= s.find(ctx)
                       and m.end() <= s.find(ctx) + len(ctx) for ctx in NOT_A_GENE_IN):
                    continue
                parent, at = run.getparent(), list(run.getparent()).index(run)
                before, sym, after = s[:m.start()], m.group(0), s[m.end():]

                def clone(text, mark):
                    r = deepcopy(run)
                    for old in list(r.iter(W + "t")):
                        old.getparent().remove(old)
                    if mark:
                        rp = r.find(W + "rPr")
                        if rp is None:
                            rp = etree.Element(W + "rPr")
                            r.insert(0, rp)
                        if rp.find(W + prop) is None:
                            etree.SubElement(rp, W + prop)
                    nt = etree.SubElement(r, W + "t")
                    nt.text = text
                    nt.set(SP, "preserve")
                    return r

                new_runs = [clone(x, mk) for x, mk in
                            ((before, False), (sym, True), (after, False)) if x]
                parent.remove(run)
                for k, r in enumerate(new_runs):
                    parent.insert(at + k, r)
                n += 1
                again = True
                break
            if again:
                break
    return n


# R squared, and a power of ten written for print. Both raise exactly one span.
RAISED = [
    (re.compile(r"\bR2\b"), lambda m: "R", lambda m: "2"),
    (re.compile(r"(\d+(?:\.\d+)?)e([-+])0*(\d+)"),
     lambda m: f"{m.group(1)} \u00d7 10",
     lambda m: ("\u2212" if m.group(2) == "-" else "") + m.group(3)),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    d = Docx(a.docx)
    did = {"italic": 0, "superscript": 0, "bold": 0}
    refused = []

    # Raised characters first: they change text, and doing that after italicising would move
    # the spans the italic runs were split around. One pass, no re-scan.
    # raise_in_runs handles the first match per text node, so a paragraph carrying two of them
    # needs another sweep. Loop until a sweep changes nothing, which is what makes re-running
    # the whole pass a no-op.
    for spec in RAISED:
        while True:
            n = sum(raise_in_runs(d, node, spec) for node in list(d.paras))
            did["superscript"] += n
            if not n:
                break

    # Gene symbols repeat inside a paragraph, so a single-match helper refuses them all. Run
    # surgery marks every occurrence and skips any run already italic, which is what makes the
    # pass idempotent.
    gene = re.compile(r"\b(" + "|".join(sorted(GENES, key=len, reverse=True)) + r")\b")
    for node in list(d.paras):
        did["italic"] += italicise_in_runs(node, gene)
    for node in list(d.paras):
        did["italic"] += italicise_in_runs(node, ITALIC_REF)
        did["bold"] += italicise_in_runs(node, BOLD_REF, prop="b")
    for node in list(d.paras):
        did["bold"] += italicise_in_runs(node, BARE_REF, prop="b")

    print(f"{did['superscript']} superscript(s), {did['italic']} italic(s), {did['bold']} bold")
    if refused:
        print(f"\n{len(refused)} not applied, each because the target repeats in its paragraph "
              f"or spans runs; these need a narrower target:")
        for x in refused[:20]:
            print(f"    {x[:150]}")
    if a.dry_run:
        print("\n[DRY RUN] nothing written")
        return 0
    print("\nsaved", d.save())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
