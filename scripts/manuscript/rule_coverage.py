#!/usr/bin/env python
"""The scope and severity of mechanical checks, and the requirements that need a reader.

A passing checker establishes its listed checks only. Artifact values and citation records
can agree while a sentence names the wrong outcome or makes an unsupported interpretation.
The four ordered writing-style sources require that argument and evidence be reviewed before
polish; paragraph coherence and scientific support are not sentence-count properties.

Rule text comes from the primary Standard. A new rule appears as unclassified until its
mechanical reach and reading requirement have been assessed. This report itself enforces nothing.
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
STANDARD = Path("/host/milan/tank/Joon/writing-style/"
                "Scientific_Manuscript_Writing_and_Editing_Standard.docx")

# Retain the public name for consumers. Entries describe checked aspects, not certification of
# an entire Standard rule; a rule can also appear in UNCOVERED for its semantic requirements.
COVERED = {
    # the Standard
    "SEN-07": "WARN STY-6: multiple hedge tokens; a reader decides whether they constrain "
              "different dimensions",
    "SEN-09": "REFUSE NUM-1/2/3: checked prose/math numeric tokens bind to reproducing artifacts; "
              "units, referents, aggregation and direction still need reading",
    "AGT-03": "REFUSE NUM-1/2/3: numeric source bindings; technical names and semantic fidelity "
              "still need comparison with the source",
    "TER-03": "REFUSE YAS-3: declared variants in canonical_terms.json; undeclared ambiguity "
              "and justified distinctions need reading",
    # the PI
    "no em dash": "REFUSE STY-1: em-dash characters",
    "no dash as sentence punctuation": "REFUSE STY-2: hyphens/en dashes with surrounding spaces",
    "semicolons only where necessary": "WARN STY-3: joins outside its short-clause exemption; "
                                       "necessity requires reading",
    "colons only where necessary": "WARN STY-4: prose colons; necessity requires reading",
    "Results in the past tense": "REFUSE YAS-2: listed present-tense reporting verbs unless "
                                 "the exact sentence is allowlisted as a standing truth",
    "neutral published subheaders": "REFUSE YAS-1: listed finite verbs; semantic support and "
                                   "claim-level purpose require reading",
    "the most complete name, every time": "REFUSE YAS-3: declared variants only; WARN if the "
                                         "canonical-term file is missing",
    "bold Methods, figure and table callouts": "REFUSE YAS-5: parenthetical interiors and running "
                                              "numbered figure/table references in body prose, "
                                              "inspected across Word runs",
    # llm-speak
    "negation antithesis candidates": "WARN STY-5: declared forms; scientific negatives and "
                                     "actual comparisons require reading",
    # coverage
    "citation metadata and field integrity": "REFUSE CIT-0/1/2/3/4: field, store, RIS and cached "
                                             "rendering consistency; DOI metadata resolution "
                                             "at import does not establish claim support",
    "heading measurement presence": "REFUSE HED-1: a listed claim verb with no numeric token "
                                    "under it; a number's presence does not establish the claim",
    "inventory finding appears or is deferred": "WARN COV-1: bounded numeric-token presence "
                                               "against the declared inventory",
    "declared figure debt": "WARN COV-2: inventory findings recorded in figures_owed; actual "
                            "figure completeness requires inspection",
    "literature finding disposition": "WARN COV-3: declared disposition and citation presence; "
                                      "source content requires reading",
    "allowlist entry still present": "WARN YAS-4: an exact declared exemption missing from prose",
}

# No mechanical result certifies these requirements. Some have a partial check above.
UNCOVERED = {
    "GOV-01": "language must not outrun the design; needs a claim-by-claim read",
    "AGT-01": "understand the argument and evidence before sentence polishing",
    "AGT-02": "support must exist for citations, analyses, samples, mechanisms and controls; "
              "metadata resolution and record integrity are insufficient",
    "AGT-03": "preserve technical terms, units, signs and direction by comparing edited claims "
              "with their source, beyond numeric-token reproduction",
    "ARC-02": "Results ordered by logical dependency, not chronology",
    "ARC-03": "Introduction, Results, Discussion and Abstract describe one contribution",
    "ARC-04": "no orphan background, analysis, claim or figure",
    "ARC-05": "each Results unit establishes its claim-level purpose",
    "RES-01": "each subsection is a question plus an evidence-supported answer",
    "RES-02": "observation stated before interpretation",
    "RES-03": "direction and magnitude, never a p value as the conclusion",
    "RES-05": "heading wording stays within the design and subsection evidence",
    "RES-06": "denominators and observational units explicit",
    "RES-07": "biological against technical replication distinguished",
    "RES-08": "null results stated without false equivalence",
    "PAR-01": "one dominant intellectual job; short transitions may bridge units and paragraph "
              "length neither certifies nor refuses coherence",
    "PAR-02": "local context established before interpretation is demanded",
    "PAR-03": "paragraph exits on its local consequence",
    "PAR-04": "topic continuity across sentences",
    "PAR-06": "a caveat sits next to the claim it constrains",
    "SEN-01": "the grammatical skeleton is recoverable early",
    "SEN-08": "comparisons are grammatically explicit",
    "SEN-09": "values name the correct targets, groups, units, signs, thresholds and definitions",
    "TER-03": "operationally distinct constructs keep distinct names; undeclared synonym drift "
              "and ambiguous referents need a reader",
    "TER-04": "overloaded terms are defined operationally at first substantive use",
    "EPI-01": "observation, association, prediction and mechanism kept distinct",
    "EPI-04": "interpretability output described as model behaviour",
    "EPI-06": "the validation regime named every time",
    "no conclusion before its data": "the PI's most repeated comment, four separate times",
    "every method and transition motivated aloud": "his second most repeated",
    "integrated limitations": "state the design bound and how it was handled; distinguish "
                              "scope information from defensive caveat stacking",
    "claim support": "read the primary source or artifact for what each material assertion says",
    "syntactic construction diversity": "a writing disposition, not a document-quality certificate",
}


def standard_rules() -> dict[str, str]:
    """Normative headings with adjacent STATUS metadata, excluding prose references."""
    if not STANDARD.exists():
        return {}
    root = etree.fromstring(zipfile.ZipFile(STANDARD).read("word/document.xml"))
    out = {}
    paragraphs = ["".join(t.text or "" for t in p.iter(W + "t")).strip()
                  for p in root.iter(W + "p")]
    for index, text in enumerate(paragraphs[:-1]):
        m = re.match(r"^([A-Z]{3}-\d{2})\s+[-–]\s+(.+)$", text)
        status = re.match(r"^STATUS:\s*(?:MUST\s+NOT|MUST|SHOULD|PREFER|CONSIDER)\b",
                          paragraphs[index + 1])
        if m and status:
            if m.group(1) in out:
                raise ValueError(f"Duplicate normative rule heading: {m.group(1)}")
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
        print(f"MECHANICAL CHECKS  {len(COVERED)} checked aspects, with actual severity and scope")
        for k in sorted(COVERED):
            print(f"    {k:38} {COVERED[k]}")
        print()
    print(f"REQUIRES READING  {len(UNCOVERED)} requirements not certified by a mechanical check")
    for k in sorted(UNCOVERED):
        print(f"    {k:38} {UNCOVERED[k]}")
    print()
    print(f"The Standard declares {len(rules)} rules with ids. {len(covered)} have a partial "
          f"mechanical check, {len(named_uncovered)} are named above as reading requirements "
          f"(these sets can overlap), and {len(unclassified)} remain unclassified:")
    for k in unclassified:
        print(f"    {k:10} {rules[k][:74]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
