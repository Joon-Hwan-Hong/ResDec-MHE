#!/usr/bin/env python
"""Which rules in the three style sources are ENFORCED, and which are only written down.

WHY THIS EXISTS, and it is the same failure four times over. Every rule compiled into a check
held on the first attempt. Every rule left in prose failed, and kept failing until it was
compiled. The record from one session:

    dashes, number provenance, sentence geometry   encoded first    never violated
    subheader register, tense, referent, coverage  prose only       all four failed
    "X rather than Y"                              4 of 6 forms     the 2 dropped were 21 of 21
    paragraph size 5.63 to 6.80                    prose only       shipped at 3.06

The mechanism is that a green check gets read as compliance with the whole standard, so a
PARTIAL checker is worse than none: it substitutes a subset for the reading. This makes the
subset visible. It does not enforce anything and it is not meant to.

Rule text comes from the sources themselves, so a rule added upstream shows up here as
uncovered rather than being silently missed.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
STANDARD = Path("/host/milan/tank/Joon/writing-style/"
                "Scientific_Manuscript_Writing_and_Editing_Standard.docx")

# What each check actually tests, keyed by the rule it enforces. A rule is COVERED only when a
# check fails on its violation; "the drafter reads it" is not coverage, which is the whole point.
COVERED = {
    # the Standard
    "SEN-07": "STY-6, two or more hedge tokens in one sentence",
    "SEN-09": "NUM-1 and NUM-2, every number re-read from its artifact",
    "AGT-03": "NUM-2, plus the ledger rebuild on every edit",
    "AGT-02": "a reference enters only through Crossref, so a DOI that does not resolve "
              "refuses; CIT-0/1/2/3 then hold the fields, the store and the .ris in step",
    "RES-05": "YAS-1, a subheader carrying a finite verb",
    "TER-03": "YAS-3, one surface form per construct",
    "TER-04": "YAS-3 via canonical_terms.json's define_at_first_use",
    "PAR-01": "PAR-1, paragraphs of one or two sentences",
    "ARC-05": "HED-1, a heading asserting a finding its section does not measure",
    # the PI
    "no em dash": "STY-1, refuses",
    "no dash as sentence punctuation": "STY-2, refuses",
    "semicolons only where necessary": "STY-3, warns",
    "colons only where necessary": "STY-4, warns",
    "Results in the past tense": "YAS-2, present-tense reporting verbs",
    "subheaders are noun phrases": "YAS-1",
    "the most complete name, every time": "YAS-3",
    "paragraph size 5.63 to 6.80 sentences": "PAR-1",
    # llm-speak
    "no negation antithesis, all six forms": "STY-5, all six forms since 2026-08-28",
    "22 to 24 words per sentence, median 23": "measured on every build, not yet a check",
    "about a quarter of sentences under 15 words": "measured on every build, not yet a check",
    # coverage
    "every inventory finding appears or is deferred": "COV-1",
    "a claim written without its figure is a debt": "COV-2",
}

# Rules the sources state that NOTHING checks. Naming them is the point of the file.
UNCOVERED = {
    "GOV-01": "language must not outrun the design; needs a claim-by-claim read",
    "ARC-02": "Results ordered by logical dependency, not chronology",
    "ARC-03": "Introduction, Results, Discussion and Abstract describe one contribution",
    "ARC-04": "no orphan background, analysis, claim or figure",
    "RES-01": "each subsection is a question plus an evidence-supported answer",
    "RES-02": "observation stated before interpretation",
    "RES-03": "direction and magnitude, never a p value as the conclusion",
    "RES-06": "denominators and observational units explicit",
    "RES-07": "biological against technical replication distinguished",
    "RES-08": "null results stated without false equivalence",
    "PAR-02": "local context established before interpretation is demanded",
    "PAR-03": "paragraph exits on its local consequence",
    "PAR-04": "topic continuity across sentences",
    "PAR-06": "a caveat sits next to the claim it constrains",
    "SEN-01": "the grammatical skeleton is recoverable early",
    "SEN-08": "comparisons are grammatically explicit",
    "EPI-01": "observation, association, prediction and mechanism kept distinct",
    "EPI-04": "interpretability output described as model behaviour",
    "EPI-06": "the validation regime named every time",
    "no conclusion before its data": "the PI's most repeated comment, four separate times",
    "every method and transition motivated aloud": "his second most repeated",
    "one integrated caveat per section, at a paragraph's end": "caveat DENSITY across a section",
    "assertion-to-evidence ratio": "named as unmeasured in llm-speak.md itself",
    "syntactic construction diversity": "grade 1 and real, uncheckable by eye",
}


def standard_rules() -> dict[str, str]:
    """Every rule id and title declared by the Standard, read from the file rather than listed."""
    if not STANDARD.exists():
        return {}
    root = etree.fromstring(zipfile.ZipFile(STANDARD).read("word/document.xml"))
    out = {}
    for p in root.iter(W + "p"):
        text = "".join(t.text or "" for t in p.iter(W + "t")).strip()
        m = re.match(r"^([A-Z]{3}-\d{2})\s*[-–]\s*(.+)$", text)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uncovered-only", action="store_true")
    a = ap.parse_args()

    rules = standard_rules()
    covered = {k for k in COVERED if k in rules}
    named_uncovered = {k for k in UNCOVERED if k in rules}
    unclassified = sorted(set(rules) - covered - named_uncovered)

    if not a.uncovered_only:
        print(f"ENFORCED  {len(COVERED)} rules across the three sources")
        for k in sorted(COVERED):
            print(f"    {k:38} {COVERED[k]}")
        print()
    print(f"WRITTEN DOWN, NOT ENFORCED  {len(UNCOVERED)}")
    for k in sorted(UNCOVERED):
        print(f"    {k:38} {UNCOVERED[k]}")
    print()
    print(f"The Standard declares {len(rules)} rules with ids. {len(covered)} have a check, "
          f"{len(named_uncovered)} are named above as unenforced, and {len(unclassified)} are "
          f"neither, which means nobody has decided about them:")
    for k in unclassified:
        print(f"    {k:10} {rules[k][:74]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
