#!/usr/bin/env python
"""Checks on the manuscript that read STRUCTURE and COVERAGE, not just prose.

WHY THIS EXISTS. `checks.py` enforces punctuation, hedging, negation antithesis and number
provenance, and the first Results draft passed every one of them. What it failed was
everything nothing enforced: subheaders written as declarative sentences where the PI writes
noun phrases, findings reported in the present tense where he edits them to the past, the lead
population referred to by four different surface forms across seven paragraphs, and a third of
the findings inventory simply absent. The rules that were machine-checked held. The rules that
were eyeballed did not, uniformly.

So these run on the assembled document rather than on a paragraph, because coverage and
referent stability are properties no single edit can be checked against.

SEVERITY, AND WHY IT CHANGED. These began as warnings on the argument that a hard block trains
evasion. The evidence went the other way: YAS-1 fired seven times, YAS-3 fourteen and PAR-1
seventeen, across two drafts, and each time the count was read and the draft shipped anyway. A
warning is what I evaded. So the rules with no legitimate exception now REFUSE, and the one
with a real exception, present tense for a standing truth, stays a warning but requires every
instance to be listed in canonical_terms.json under `present_tense_allowed`. Unlisted means
refused.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import (REFUSE, WARN, Finding, _masked, _NUMBER, _norm,  # noqa: E402
                    check_field_results)
from docx_lib import CHECKED_STYLES, Docx                            # noqa: E402

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
TERMS = ROOT / "docs/manuscript/canonical_terms.json"
INVENTORY = ROOT / "docs/results/2026-08-26-findings-inventory.md"

# Reporting verbs, present against past. The PI edits Results findings into the past
# ("withstands" to "withstood", "We test" to "We tested"), so a present-tense reporting verb
# inside Results is a flag. A general methodological truth in the present is legitimate, which
# is why this warns and quotes the sentence rather than refusing.
_PRESENT_REPORTING = re.compile(
    r"\b(reaches|leads|shows|holds|carries|survives|clears|separates|predicts|transports|"
    r"agrees|exceeds|replicates|recovers|explains|localises|localizes|beats|adds|tracks|"
    r"reproduces|correlates|spans)\b")

# A finite verb turns a topic label into a claim. His own Results subheaders carry none:
# "Cell-type molecular causal drivers of AD dementia subtypes".
_FINITE_VERB = re.compile(
    r"\b(is|are|was|were|has|have|had|does|do|did|can|cannot|will|would|may|might|should|"
    r"carries|clears|reaches|leads|shows|holds|survives|separates|predicts|replicates|"
    r"transports|recovers|explains|beats|adds|exceeds|expresses|indicates|suggests)\b", re.I)


def check_headings(headings: list[str]) -> list[Finding]:
    """YAS-1. A Results subheader names its topic; it does not assert its finding."""
    out = []
    for h in headings:
        m = _FINITE_VERB.search(h)
        if m:
            out.append(Finding(REFUSE, "YAS-1",
                               f"subheader reads as a claim rather than a topic (finite verb "
                               f"{m.group(0)!r}); the PI's own are noun phrases such as "
                               f"'Cell-type molecular causal drivers of AD dementia subtypes'",
                               h[:90]))
    return out


def check_heading_promises(sections: list[tuple[str, str]]) -> list[Finding]:
    """HED-1. A heading that names a finding whose section does not contain a number.

    This is the defect that shipped: two headings claimed results whose paragraphs had been
    dropped, and every other check passed. A section asserting something in its title and
    carrying no measurement under it is the shape that produced it.
    """
    out = []
    for head, body in sections:
        if not _FINITE_VERB.search(head):
            continue                                    # a topic label promises nothing
        if not _NUMBER.search(_masked(body)):
            out.append(Finding(REFUSE, "HED-1",
                               "this subheader asserts a finding and its section reports no "
                               "measurement at all, so the heading promises what the text does "
                               "not show", head[:90]))
    return out


def check_tense(paragraphs: list[str]) -> list[Finding]:
    """YAS-2. A finding goes in the past; a standing truth may stay present, if it is declared.

    The allowlist is the whole mechanism. A present-tense sentence is legitimate when it states
    a general truth ("a count at a threshold inherits power"), and illegitimate when it reports
    this study's result. Nothing can tell those apart automatically, so each one is a decision
    recorded in canonical_terms.json rather than a count nobody reads.

    SCOPE. The caller passes RESULTS paragraphs only, and that is the rule's actual reach. It
    comes from the PI editing his Results into the past, "withstands" to "withstood" and "We
    test" to "We tested". Methods has no such rule and the procedural present is its convention:
    "the design matrix carries fifteen columns", "the first graded statistic holds the decision
    rule fixed". Run over a Methods section this fired twelve times, eleven of them on
    definitions, and an allowlist of eleven definitions is a rule nobody reads.
    """
    allowed = set()
    if TERMS.exists():
        allowed = {" ".join(x.split()) for x in
                   json.loads(TERMS.read_text()).get("present_tense_allowed", [])}
    out = []
    for p in paragraphs:
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p):
            m = _PRESENT_REPORTING.search(s)
            flat = " ".join(s.split())
            if m and flat not in allowed:
                out.append(Finding(REFUSE, "YAS-2",
                                   f"finding in the present tense ({m.group(0)!r}). Put it in the "
                                   f"past, or add the sentence to present_tense_allowed in "
                                   f"canonical_terms.json if it states a standing truth",
                                   flat[:100]))
    return out


# Back matter, where a one-sentence paragraph is the correct form rather than a thin one. Adding a
# section here is a decision that its paragraphs make declarations instead of arguments.
DECLARATION_SECTIONS = {"Ethics", "Acknowledgements", "Author contributions", "Funding",
                        "Competing interests"}


def check_paragraph_size(paragraphs: list[str]) -> list[Finding]:
    """PAR-1. A paragraph carries a whole intellectual job, and one or two sentences rarely do.

    MEASURED, not preferred. The PI's two editing passes moved sentences per paragraph to 5.63
    and 6.80 (llm-speak.md, "Caution on double-counting"). A first Results draft ran at 3.06
    with a third of its paragraphs at one or two sentences, which reads as a list of assertions
    with white space between them. A short bridging paragraph is legitimate, so this warns.
    """
    out = []
    for p in paragraphs:
        n = len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p) if s.strip()])
        if n <= 2:
            out.append(Finding(REFUSE, "PAR-1",
                               f"{n}-sentence paragraph; the PI's own passes land at 5.6 to 6.8, "
                               f"so this reads as an orphaned assertion",
                               " ".join(p.split())[:96]))
    return out


def check_terms(text: str) -> list[Finding]:
    """YAS-3. One construct, one surface form, repeated.

    "It is always going to be confusing when we mention circuit, it can be many things", and
    "I think you have to repeat this more and more". A construct declared in
    canonical_terms.json must not appear under any of its listed variants.
    """
    if not TERMS.exists():
        return [Finding(WARN, "YAS-3", f"no canonical term list at {TERMS.name}, so referent "
                                       "stability is unchecked")]
    blob = json.loads(TERMS.read_text())
    # A taxonomy label is a pointer to a data object, and Methods has to give it once or the
    # result cannot be looked up in the atlas it came from. Naming it in a claim is the thing the
    # rule forbids, so the exemption is per SENTENCE and each one is written down, exactly as
    # present_tense_allowed is: a listed sentence is a decision on the record, not a hole.
    excused = {" ".join(x.split()) for x in blob.get("label_mentions_allowed", [])}
    out = []
    for entry in blob.get("terms", []):
        canonical, variants = entry["canonical"], entry.get("never", [])
        exempt = entry.get("not_when_followed_by", [])
        tail = ("(?!\\s+(?:" + "|".join(re.escape(x) for x in exempt) + ")\\b)") if exempt else ""
        for v in variants:
            # A variant that is a PREFIX of a different construct is not a second name for this
            # one: "the residual-arm ordering" and "the residual structure" are their own things.
            for m in re.finditer(rf"\b{re.escape(v)}\b(?![-\w]){tail}", text, re.I):
                if _sentence_at(text, m.start()) in excused:
                    continue
                out.append(Finding(REFUSE, "YAS-3",
                                   f"{v!r} is a second surface form for {canonical!r}; "
                                   f"use the full name every time",
                                   " ".join(text[max(0, m.start()-45):m.end()+35].split())))
    return out


def _sentence_at(text: str, i: int) -> str:
    """The whitespace-normalised sentence containing offset `i`.

    A paragraph boundary ends a sentence as surely as a full stop does. Without the newline on
    the RIGHT the span ran past the end of the paragraph and swallowed the first sentence of the
    next one, so the allowlist entry would have had to quote two paragraphs to match.
    """
    lo = max(text.rfind(". ", 0, i), text.rfind("\n", 0, i)) + 1
    stop = text.find(". ", i)
    brk = text.find("\n", i)
    ends = [x + 1 for x in (stop,) if x >= 0] + [x for x in (brk,) if x >= 0]
    hi = min(ends) if ends else len(text)
    return " ".join(text[lo:hi].split())


def check_coverage(text: str) -> list[Finding]:
    """COV-1. Every REPORTABLE inventory finding either appears or is declared deferred.

    The first draft carried 29 of 71 checkable findings and nothing said so. Coverage is a
    property of the whole manuscript, so it cannot be checked one edit at a time.
    """
    if not INVENTORY.exists():
        return [Finding(WARN, "COV-1", f"no inventory at {INVENTORY.name}")]
    deferred, owed = set(), {}
    if TERMS.exists():
        blob = json.loads(TERMS.read_text())
        deferred = set(blob.get("deferred_findings", []))
        owed = {k: v for k, v in blob.get("figures_owed", {}).items() if not k.startswith("_")}
    rows = re.findall(r"^\| ((?:\d+\.\d+|[ABC]\.\d+)) \| (.*?) \| (.*?) \|", INVENTORY.read_text(), re.M)
    num = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)+")
    missing = []
    for fid, name, nums in rows:
        if fid in deferred:
            continue
        vals = {v.lstrip("+") for v in num.findall(nums)}
        vals = {v for v in vals if len(v.replace("-", "").replace(".", "")) >= 3}
        # Bounded, because substring containment marked a finding covered by an unrelated
        # number: the vocabulary crosswalk's 99.9 was satisfied by the Methods' 99.99, and the
        # finding dropped off the owed list while appearing nowhere in the manuscript.
        if vals and not any(re.search(rf"(?<![\d.]){re.escape(v)}(?![\d.])", text) for v in vals):
            missing.append((fid, re.sub(r"\*+", "", name).strip()[:60]))
    out = []
    # A claim present without its figure is a DEBT; a claim absent altogether is a GAP. Reporting
    # them as one number hid fourteen owed figures inside a coverage count.
    absent = [m for m in missing if m[0] not in owed]
    debt = [m for m in missing if m[0] in owed]
    if absent:
        out.append(Finding(WARN, "COV-1",
                           f"{len(absent)} inventory finding(s) appear nowhere and are not listed "
                           f"as deferred: " + ", ".join(f"{a} ({b})" for a, b in absent[:8])
                           + (f" and {len(absent) - 8} more" if len(absent) > 8 else "")))
    if debt:
        out.append(Finding(WARN, "COV-2",
                           f"{len(debt)} finding(s) are written as claims with their figure owed: "
                           + ", ".join(a for a, _ in debt)))
    return out


def prose_units(listing) -> list[tuple[str, str, str]]:
    """(top-level section, subheading, text) for each prose unit.

    A DISPLAY EQUATION DOES NOT END A PARAGRAPH. It is set in its own `BlockText` block because
    that is how a display equation is typeset, and the prose on either side of it is one
    paragraph interrupted, not two paragraphs. Counting the halves separately made PAR-1 refuse
    seven times on a Methods section whose paragraphs were all long, which is the checker
    mis-measuring rather than the writing being thin.
    """
    units: list[tuple[str, str, str]] = []
    top = sub = ""
    pending: list[str] = []
    after_equation = False

    def flush():
        if pending:
            units.append((top, sub, " ".join(pending)))
            pending.clear()

    for p in listing:
        if p.style == "Heading1":
            flush(); top, sub, after_equation = p.prose, "", False
        elif p.style.startswith("Heading"):
            flush(); sub, after_equation = p.prose, False
        elif p.style == "BlockText":
            pending.append(p.prose); after_equation = True
        elif p.style == "BodyText":
            if not after_equation:
                flush()
            pending.append(p.prose); after_equation = False
    flush()
    return units


LIT_COVERAGE = Path(__file__).resolve().parents[2] / "docs/manuscript/literature_coverage.json"


def check_literature_coverage(cited_dois) -> list[Finding]:
    """COV-3. Every literature-research finding carries a disposition, and a cited one is cited.

    COV-1 and COV-2 cover this project's OWN results inventory. Nothing covered the LITERATURE, so
    eleven research passes could sit on disk while the Introduction used a fraction of them and
    every gate still reported green. A finding that is deliberately left out is a decision and is
    recorded as one here; a finding with no entry at all is the failure this rule exists to catch.
    """
    if not LIT_COVERAGE.exists():
        return [Finding(WARN, "COV-3", f"no literature coverage file at {LIT_COVERAGE.name}")]
    blob = json.loads(LIT_COVERAGE.read_text())
    have = {d.lower() for d in cited_dois}
    out, undisposed, promised = [], [], []
    for key, e in blob.get("findings", {}).items():
        disp = e.get("disposition")
        if disp not in ("cited", "methods", "discussion", "excluded", "unciteable"):
            undisposed.append(key)
        elif disp == "cited":
            doi = str(e.get("doi", "")).lower()
            if not doi or doi not in have:
                promised.append(f"{key} ({doi or 'no doi'})")
    if undisposed:
        out.append(Finding(WARN, "COV-3", f"{len(undisposed)} research finding(s) carry no "
                                          f"disposition: {', '.join(sorted(undisposed)[:8])}"))
    if promised:
        out.append(Finding(WARN, "COV-3", f"{len(promised)} finding(s) marked cited whose DOI is "
                                          f"not in the document: {', '.join(promised[:6])}"))
    return out


def check_allowlist_orphans(text: str) -> list[Finding]:
    """YAS-4. An allowlisted sentence that no longer appears in the document.

    WHY THIS EXISTS, AND IT COST TWO DEBUGGING ROUNDS IN ONE NIGHT. `present_tense_allowed` and
    `label_mentions_allowed` match a sentence VERBATIM after whitespace flattening. So editing an
    exempt sentence silently voids its exemption, and the next save refuses under YAS-2 or YAS-3
    naming a sentence that was fine an hour earlier. The refusal is correct and its cause is
    invisible: nothing said the allowlist had gone stale.

    Rewriting 26 figure callouts from "Figure 3b" to "Fig. 3B" did exactly this, twice, because
    two allowlisted sentences carry a callout. This check names the cause instead of leaving it to
    be inferred from a confusing refusal.

    WARN rather than REFUSE. An orphaned entry breaks nothing on its own; it is a decision record
    that has gone stale. The rule it guards already refuses.
    """
    if not TERMS.exists():
        return []
    blob = json.loads(TERMS.read_text())
    flat = " ".join(text.split())
    out = []
    for key in ("present_tense_allowed", "label_mentions_allowed"):
        for entry in blob.get(key, []):
            if " ".join(entry.split()) not in flat:
                out.append(Finding(WARN, "YAS-4",
                                   f"an entry in {key} matches no sentence in the document, so its "
                                   f"exemption is void and the rule it excused will refuse",
                                   " ".join(entry.split())[:104]))
    return out


def review(docx: Path) -> list[Finding]:
    d = Docx(docx)
    listing = d.listing()
    headings = [p.prose for p in listing if p.style.startswith("Heading") and p.style != "Heading1"]
    text = "\n\n".join(p.prose for p in listing)

    lit = check_literature_coverage(d.field_keys())

    units = prose_units(listing)
    # PAR-1 measures whether a paragraph carries an intellectual job. A declaration does not have
    # one: an ethics statement, a funding line or a competing-interests declaration is correct at
    # one sentence, and padding it to five would be writing filler to satisfy a checker. Scoped
    # the same way YAS-2 is scoped to Results, by the section the unit sits under.
    # An empty top means the unit sits before the first Heading1, which is the title block. That is
    # front matter for the same reason: an affiliation line is a declaration, not an argument.
    paragraphs = [t for top, _, t in units
                  if top.strip() and top.strip() not in DECLARATION_SECTIONS]
    # YAS-2 is a Results rule, taken from the PI editing his Results into the past. Methods uses
    # the procedural present by convention and is not held to it.
    results_paragraphs = [t for top, _, t in units if top.strip().lower().startswith("results")]

    sections, head, buf = [], None, []
    for p in listing:
        if p.style.startswith("Heading") and p.style != "Heading1":
            if head is not None:
                sections.append((head, "\n".join(buf)))
            head, buf = p.prose, []
        elif p.style in CHECKED_STYLES and head is not None:
            buf.append(p.prose)
    if head is not None:
        sections.append((head, "\n".join(buf)))

    # CIT-4 LIVES HERE RATHER THAN BESIDE CIT-0/1/2/3 IN `save`, and that placement is the
    # rule. `save` and the standalone `docx_guard` hook are two write paths, and the hook calls
    # `review` while it does not call the citation checks. A field-integrity rule wired into
    # `save` alone would leave the backstop blind to exactly the damage it exists to catch,
    # which is the shape a duplicated rule always fails in.
    return (check_heading_promises(sections) + check_headings(headings)
            + check_tense(results_paragraphs) + check_paragraph_size(paragraphs)
            + check_terms(text) + check_coverage(text)
            + check_field_results(d.citation_field_results())
            + check_allowlist_orphans(text) + lit)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--rule", action="append", help="report only these rule ids")
    a = ap.parse_args()
    found = review(a.docx)
    if a.rule:
        found = [f for f in found if f.rule in a.rule]
    by = {}
    for f in found:
        by.setdefault(f.rule, []).append(f)
    for rule in sorted(by):
        print(f"\n{rule}  ({len(by[rule])})")
        for f in by[rule][:14]:
            print(f"    {f.message[:110]}")
            if f.context:
                print(f"        {f.context[:104]}")
        if len(by[rule]) > 14:
            print(f"    ... {len(by[rule]) - 14} more")
    hard = [f for f in found if f.severity == REFUSE]
    print(f"\n{len(found)} finding(s), {len(hard)} refusal(s)")
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
