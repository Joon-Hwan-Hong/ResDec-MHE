"""Checks the edit tool runs on its own output before it is allowed to save.

Ordered by what they protect. NUM guards the claims, CIT guards reference
integrity, STY guards the operator's voice. Only STY is cosmetic, and only STY
contains warnings; everything else refuses.

REFUSE vs WARN is a real distinction and conflating them is how a guardrail
becomes noise that gets routed around. A rule refuses only when it is always
wrong. Semicolons and colons are a judgment the operator and the PI both phrased
as "unless necessary", so they warn and name their rule ID.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

REFUSE, WARN = "REFUSE", "WARN"


@dataclass
class Finding:
    severity: str
    rule: str
    message: str
    context: str = ""

    def __str__(self):
        c = f"  |  {self.context}" if self.context else ""
        return f"[{self.severity}] {self.rule}: {self.message}{c}"


# --------------------------------------------------------------------------- style
_EM_DASH = "—"
_EN_DASH = "–"
# a dash with whitespace on both sides is punctuation; cell-type is not
_SPACED_DASH = re.compile(r"(?<=\s)[-–](?=\s)")


def check_style(text: str) -> list[Finding]:
    # The punctuation rules read the MASKED text so a reference field and a URL cannot be
    # mistaken for a register choice, and every context is taken from the ORIGINAL so a finding
    # still reads as the author wrote it. The mask blanks in place and never deletes, which is
    # what keeps the two aligned.
    marks = _style_masked(text)
    out = []
    for m in re.finditer(re.escape(_EM_DASH), text):
        out.append(Finding(REFUSE, "STY-1", "em dash", _ctx(text, m.start())))
    for m in _SPACED_DASH.finditer(text):
        out.append(Finding(REFUSE, "STY-2", "hyphen or en dash used as sentence punctuation",
                           _ctx(text, m.start())))
    for m in re.finditer(";", marks):
        before, after = _clause_words(marks, m.start())
        if max(before, after) <= _SHORT_CLAUSE or _GLOSSARY_ENTRY.match(marks, m.end()):
            continue
        out.append(Finding(WARN, "STY-3",
                           "semicolon welding two long clauses, allowed only where necessary; "
                           "joining two short ones is the operator's own edit and is not flagged",
                           _ctx(text, m.start())))
    for m in re.finditer(":", marks):
        out.append(Finding(WARN, "STY-4", "colon, allowed only where necessary",
                           _ctx(text, m.start())))
    for m in _ANTITHESIS.finditer(text):
        out.append(Finding(WARN, "STY-5",
                           "negation antithesis: state the identity directly",
                           _ctx(text, m.start())))
    pos = 0
    for sent in _SENT.split(text):
        hedges = _HEDGE.findall(sent)
        if len(hedges) >= 2:
            out.append(Finding(WARN, "STY-6",
                               f"stacked hedging ({', '.join(h.lower() for h in hedges)}), "
                               f"standard SEN-07: one qualifier carries the uncertainty",
                               _ctx(text, pos)))
        pos += len(sent) + 1
    return out


# --- what the punctuation rules must not read as the author's choice ------
# A semicolon inside "(Yao et al., 2020; Mathys et al., 2023)" is the reference style and a
# colon inside "s3://bucket" is an address. Neither is a register choice, which is the same
# distinction the style corpus draws for the PI's own colon sweep, where 48 of 101 hits were
# caption and table labels.
#
# THIS USED TO LIVE IN `style_sweep_manuscript.py` AND THAT WAS TWO DEFECTS. First, `docx_edit`
# checks only the span being edited and called `check_style` directly, so editing a sentence
# carrying a citation warned on the reference style. Second, the sweep suppressed by comparing
# findings by (rule, context) against a run over `_masked`, which is the NUMBER mask: it blanks
# years, versions, figure callouts and ordinals, and `_sci_to_e` even changes the string's
# length. A context is a 38-character window, so any real prose mark sitting near a masked
# token had its window shift and was dropped as "citation-internal". Measured on the manuscript
# of 2026-09-09 that hid three findings which were not in a citation at all: two prose
# antitheses, one beside "95th" and one beside "TabPFN-2.6", and one prose colon beside a grant
# number. Masking has to be a property of the RULE, by span, not a property of a report.
_CITATION_FIELD = re.compile(
    r"\([^()]*?[A-Z][A-Za-z'’\-]+[^()]*?\b(?:19|20)\d{2}[a-z]?[^()]*?\)")
_URL_SCHEME = re.compile(r"\b[a-z][a-z0-9+.\-]*://\S*")
# A caption glossary "CDR, clinical dementia rating; DFC, dorsolateral" lists abbreviations.
_GLOSSARY_ENTRY = re.compile(r"\s+[A-Z][A-Za-z0-9]*(?:[/\-][A-Za-z0-9]+)*, ")
# "(Fig. 1A; Table S1; Methods, Cohorts)" separates callouts with semicolons by house style.
_CALLOUT_GROUP = re.compile(
    r"\((?=[^()]*\b(?:Figs?\.|(?:Figures?|Tables?|Methods|Supplementary)\b))[^()]*\)")


def _style_masked(text: str) -> str:
    """Blank reference fields, callout groups and addresses IN PLACE, so offsets match `text`."""
    out = text
    for pat in (_CITATION_FIELD, _CALLOUT_GROUP, _URL_SCHEME):
        out = pat.sub(lambda m: " " * len(m.group(0)), out)
    return out


# --- STY-3, and why it counts words --------------------------------------
# A bare semicolon is not the defect. The operator's own editing ADDS semicolons, in both
# measured passes and against no cuts, because his single most frequent edit joins two short
# adjacent sentences with whatever connector fits. What the standard objects to is a semicolon
# welding two LONG clauses, which asks a reader to hold the first while parsing the second.
#
# WHERE THE BOUNDARY COMES FROM, AND WHAT IT IS NOT. `writing-style/llm-speak.md` defines a
# short sentence, for the one structural axis that survives measurement, as fifteen tokens or
# fewer, and states that the local instrument counts word tokens. That is a CATEGORY BOUNDARY
# and it is the only figure in that file which survived both purges; the sentence-length means
# and the short-sentence shares were deleted, twice, because a figure on the page is a figure
# to write toward. Nothing here reintroduces one: this is the edge of the category "short", it
# is applied to a clause rather than to a sentence, and the finding's message carries no count
# so that no number reaches a draft or a report.
_SHORT_CLAUSE = 15


def _clause_words(text: str, at: int) -> tuple[int, int]:
    """Word counts of the two clauses the mark at `at` joins, bounded by sentence ends."""
    lo, hi = 0, len(text)
    for m in _SENT.finditer(text):
        if m.end() <= at:
            lo = m.end()
        else:
            hi = m.start()
            break
    return _words(text[lo:at]), _words(text[at + 1:hi])


def _words(s: str) -> int:
    """Whitespace tokens carrying a letter, so "SEA-AD" and "Follow-up" count once each."""
    return len([t for t in s.split() if re.search(r"[A-Za-z]", t)])


# --- STY-5 negation antithesis -------------------------------------------
# Defining a thing by first denying a different one. A scientific negative
# ("no gene survived correction") states a result and must survive; this
# construction asserts an identity by making the reader discard a clause.
#
# One branch per surface form listed in llm-speak.md. The comma before "but" is optional,
# because the construction is just as common without one and a required comma silently
# exempts the plainest version of the form.
_ANTITHESIS = re.compile(
    r"\b(?:is|are|was|were|do|does|did)\s+not\s+[^.;]{2,70}?[,;]?\s*(?:but|it\s+is|they\s+are|rather)\b"
    r"|\bnot\s+(?:merely|just|only|simply)\s+[^.;]{2,70}?\s+but\b"
    r"|\bnot\s+(?:a|an|the)\s+[^.;,]{2,45},\s*but\b"
    r"|\b(?:is|are|was|were)\s+(?:a|an|the)?\s*[^.;,]{2,45}?\s+and\s+not\s+(?:a|an|the)\s"
    r"|\bnever\s+[^.;,]{2,45},\s*always\b"
    r"|\brather\s+than\b"
    r"|\bsomething\s+other\s+than\b"
    r"|\binstead\s+of\s+(?:a|an|the)\b",
    re.I)

# --- STY-6 stacked hedging, the standard's SEN-07 ------------------------
_HEDGE = re.compile(
    r"\b(?:may|might|could|possibly|potentially|perhaps|arguably|somewhat|"
    r"appears?\s+to|seems?\s+to|tends?\s+to|suggests?\s+that|likely)\b", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _ctx(text, i, w=38):
    return "..." + re.sub(r"\s+", " ", text[max(0, i - w):i + w]) + "..."


# --------------------------------------------------------------------------- numbers
# Numbers that are not claims. Each is a structural reference, not a measurement.
_CITATION_PAREN = re.compile(r"\((?:\s*\d+\s*[,;–-]?\s*)+\)")
_STRUCTURAL = re.compile(
    r"(?:(?:Section|Panel|Eq\.?|Equation)"
    r"\s*[A-Za-z]?\s*\d+[a-zA-Z]?)", re.I)
_FIGURE_TABLE_REFERENCE = re.compile(
    r"(?<![\w/])(?:Supplementary\s+)?(?:Fig(?:ure)?s?\.?|Tables?)\s+"
    r"S?\d+[A-Za-z]?(?!\w)(?:(?:\s*[,–-]\s*|\s+(?:and|to|through)\s+)"
    r"(?:S?\d+[A-Za-z]?|(?-i:[A-Z]))(?!\w))*", re.IGNORECASE)


def figure_table_spans(text: str) -> list[tuple[int, int]]:
    """Only labelled reference lists/ranges; surrounding scientific quantities stay outside."""
    masked_urls = _URL_SCHEME.sub(lambda match: " " * len(match.group()), text)
    return [match.span() for match in _FIGURE_TABLE_REFERENCE.finditer(masked_urls)]
# A four-digit year is a citation, not a measurement. The lookaround is load-bearing: without
# it this matched the FRACTIONAL part of any number whose decimals begin 19 or 20, so the
# co-pathology gap 0.1942 was masked down to a bare "0" that then had no source, and a real
# count of 1942 would have passed unchecked. A bare four-digit integer in running text is
# still read as a year, which is the residual ambiguity this rule accepts.
# The trailing guard rejects a following DIGIT, and a period only when a digit follows it. The
# earlier `(?![\d.])` rejected any period at all, so a year ending a sentence went unmasked and
# "released in June 2026." demanded an artifact for the number 2026.
_YEAR = re.compile(r"(?<![\d.])(?:19|20)\d{2}(?!\d)(?!\.\d)")
# A digit glued to a letter with no space is a superscript marker: an author
# affiliation (Hong1,2,3), a reference callout (cognition22), a footnote. Word
# renders these as superscripts and they are never measurements.
_SUPERSCRIPT = re.compile(r"(?<=[A-Za-z\u00C0-\u024F])\d+(?:\s*[,\u2013-]\s*\d+)*")
# A version attached to a name by a hyphen is a label, not a measurement. "TabPFN-2.6" names
# a model the way "Figure 3" names a display, and demanding an artifact for the 2.6 would send
# an author looking for a quantity that was never measured.
#
# TWO letters are required before the hyphen, and that is the whole point of the rule rather
# than a detail. With one letter it matched the exponent of 1.56e-05, blanked the "e-05", and
# left "1.56" behind as a number with no source: a mask meant to remove a false refusal
# manufactured a false claim instead.
_VERSION = re.compile(r"(?<=[A-Za-z]{2})-\d+(?:\.\d+)*\b")
# A digit followed immediately by a letter is part of a name, not a measurement. The cell
# type "Deep-layer corticothalamic and 6b" made the checker demand an artifact for the
# number 6, which no producer will ever hold.
# The lookbehind is the third time a mask has had to learn this: without it "56e" inside
# 1.56e-05 matched, and the exponent was blanked out from the middle of a number.
# One trailing letter covered "6b" and missed "95th", so an ordinal in prose demanded
# an artifact for the number 95. Up to three letters covers 1st, 2nd, 3rd and 95th.
# The lookahead is the THIRD time this mask has eaten the mantissa of a number in scientific
# notation. "1e-15" matched as the label "1e", leaving "-15" behind as a number with no source.
# A digit followed by e or E and then a signed exponent is never a label.
_LABEL = re.compile(r"(?<![\d.])\b\d+(?![eE][-+]?\d)[a-zA-Z]{1,3}\b")
_NUMBER = re.compile(r"(?<![\w.])[-+\u2212]?\d+(?:[.,]\d+)*(?:[eE][-+\u2212]?\d+)?%?")


# A power of ten set as "1.56 x 10" with a superscript exponent is the SAME NUMBER as
# 1.56e-05, and the ledger holds it in the second form. Without this the checker sees three
# unrelated numbers where the prose shows one, and the provenance of the exponent is lost.
_SCI = re.compile(r"(\d+(?:\.\d+)?)\s*[x\u00d7]\s*10\s*([\u2212-])?\s*(\d+)")


def _sci_to_e(text: str) -> str:
    return _SCI.sub(lambda m: f"{m.group(1)}e{'-' if m.group(2) else '+'}{int(m.group(3)):02d}",
                    text)


def _masked(text: str) -> str:
    """Blank out numbers that are references rather than claims."""
    text = _sci_to_e(text)
    for start, end in figure_table_spans(text):
        text = text[:start] + " " * (end - start) + text[end:]
    for pat in (_CITATION_PAREN, _STRUCTURAL, _YEAR, _VERSION, _LABEL, _SUPERSCRIPT):
        text = pat.sub(lambda m: " " * len(m.group(0)), text)
    return text


def _norm(tok: str) -> str:
    return tok.replace("\u2212", "-").replace(",", "").rstrip("%").lstrip("+")


def load_ledger(path) -> dict:
    """{normalised number: {"artifact":..., "key":..., "note":...}}"""
    p = Path(path)
    if not p.exists():
        return {}
    return {_norm(str(k)): v for k, v in json.loads(p.read_text()).items()}


# How far either side of an occurrence a context-scoped entry's phrase may sit. A sentence's worth:
# wide enough for "the 128 donors whose impairment has another primary cause", narrow enough that a
# phrase in a different paragraph cannot rebind this occurrence.
_CONTEXT_WINDOW = 120


def _bind(tok: str, ledger: dict, scoped: dict, text: str, at: int):
    """The ledger entry this OCCURRENCE means, preferring a context-scoped one.

    A value-keyed ledger cannot hold two quantities that share a value, and this project has that
    case: 128 names upper-layer intratelencephalic consensus genes in one Results paragraph and the
    PsychAD specificity comparator in another. Binding by value alone certified the second sentence
    against the first one's artifact while passing the gate, and the visible remedy was to stop
    quoting the number, which cost the manuscript a scientifically better comparator. An entry keyed
    by a phrase near the occurrence binds the occurrence instead.
    """
    window = text[max(0, at - _CONTEXT_WINDOW): at + _CONTEXT_WINDOW]
    for cand in scoped.get(tok, ()):
        if cand.get("phrase") and cand["phrase"] in window:
            return {k: v for k, v in cand.items() if k != "phrase"}, cand["phrase"]
    return ledger.get(tok), None


def check_numbers(text: str, ledger_path, root: Path) -> list[Finding]:
    """Every number in the prose traces to a named artifact, or this refuses.

    A ledger entry is not taken on trust: the artifact is opened and the value at
    its key re-read, so an entry whose artifact moved or changed fails here too.

    Occurrences are deduplicated by the BINDING they resolve to rather than by the number, so a
    value that means two things in two places is checked twice, once against each artifact.
    """
    ledger = load_ledger(ledger_path)
    raw_scoped = ledger.pop("__context__", None)
    scoped = ({_norm(str(k)): v for k, v in raw_scoped.items()}
              if isinstance(raw_scoped, dict) else {})
    out, seen = [], set()
    for m in _NUMBER.finditer(_masked(text)):
        tok = _norm(m.group(0))
        entry, phrase = _bind(tok, ledger, scoped, text, m.start())
        mark = (tok, phrase)
        if mark in seen:
            continue
        seen.add(mark)
        if entry is None:
            out.append(Finding(REFUSE, "NUM-1",
                               f"{m.group(0)!r} has no artifact in the number ledger",
                               _ctx(text, m.start())))
            continue
        ok, detail = _reproduces(entry, tok, root)
        if not ok:
            where = f" (bound by context {phrase!r})" if phrase else ""
            out.append(Finding(REFUSE, "NUM-2",
                               f"{m.group(0)!r} is in the ledger but does not reproduce"
                               f"{where}: {detail}",
                               _ctx(text, m.start())))
    return out


def _printed_tol(tok: str) -> float:
    """Half a unit in the last printed place.

    A proportion stored as 0.8256880733944955 is written as 82.6 percent, and a fixed
    tolerance rejects that as a mismatch. Rounding is not a discrepancy, so the bar is
    the precision the author actually printed: 82.6 admits 0.05, 0.4266 admits 5e-05,
    and a figure written to more digits is held to more digits automatically.
    """
    body = tok.split("e")[0].split("E")[0]
    decimals = len(body.split(".")[1]) if "." in body else 0
    exp = tok[len(body):]
    return 0.5 * 10 ** (-decimals) * (float("1" + exp) if exp else 1.0)


def _reproduces(entry: dict, tok: str, root: Path):
    # A number QUOTED FROM A PAPER has no artifact on this disk and never will, so the
    # artifact rule would either refuse it or push the prose into vagueness. Its provenance is
    # the citation, and that is checkable: the DOI has to be in the library the document cites,
    # which CIT-0/1/2/3 already hold in step with the document's own citation fields. The
    # Introduction's motivation is built from figures like this and there is no honest way to
    # write it without them.
    if "literature" in entry:
        doi = str(entry["literature"]).strip().lower()
        ris = Path(root) / "docs/manuscript/references.ris"
        if not ris.exists():
            return False, f"literature number cites {doi} but {ris} does not exist"
        if doi not in ris.read_text(errors="ignore").lower():
            return False, (f"literature number cites {doi}, which is not a record in "
                           f"references.ris; cite the source before quoting its figure")
        return True, f"quoted from {doi}"
    art = root / entry["artifact"]
    if not art.exists():
        return False, f"artifact missing: {entry['artifact']}"
    try:
        blob = json.loads(art.read_text())
    except Exception as e:                                    # noqa: BLE001
        return False, f"artifact unreadable: {e}"
    cur = blob
    for k in entry["key"]:
        try:
            cur = cur[int(k)] if isinstance(cur, list) else cur[k]
        except (KeyError, IndexError, ValueError, TypeError):
            return False, f"key path {entry['key']} not in {entry['artifact']}"
    try:
        want, got = float(tok), float(cur) * float(entry.get("scale", 1))
    except (TypeError, ValueError):
        return (str(cur) == tok, f"stored {cur!r} vs written {tok!r}")
    # `scale` carries the unit change between artifact and prose: a share stored as a
    # proportion and written as a percentage is scale 100. It is declared per entry so
    # the conversion is inspectable rather than inferred from the size of the number.
    tol = float(entry["tol"]) if "tol" in entry else _printed_tol(tok)
    scaled = f" x{entry['scale']}" if "scale" in entry else ""
    return abs(want - got) <= tol, f"stored {cur!r}{scaled} vs written {want!r} (tol {tol})"


def check_math_numbers(math: str, ledger_path, root: Path) -> list[Finding]:
    """NUM-3. Inside an equation, only a bare single digit is notation.

    An index, an exponent and an integration limit are notation and trace to nothing. A
    REPORTED constant is a different object, and an equation is a good place for one to hide,
    because the prose checks read `w:t` and math lives in `m:t`. So the rule inverts: a single
    digit passes, and anything else has to reproduce from the ledger exactly as prose does.

    The convention that follows is worth stating once. Equations carry symbols and the prose
    carries the values, which is also how a Methods section reads best: the normalisation
    constant is a kappa in the equation and 10,000 in the sentence beside it.
    """
    ledger = load_ledger(ledger_path)
    out, seen = [], set()
    for m in _NUMBER.finditer(math):
        tok = _norm(m.group(0))
        if tok in seen:
            continue
        seen.add(tok)
        if re.fullmatch(r"\d", tok):
            continue                                   # notation: index, exponent, limit
        entry = ledger.get(tok)
        if entry is None:
            out.append(Finding(REFUSE, "NUM-3",
                               f"{m.group(0)!r} sits inside an equation and is not a single "
                               f"digit, so it reads as a reported constant with no artifact. "
                               f"Put the value in the prose and a symbol in the equation.",
                               _ctx(math, m.start())))
            continue
        ok, detail = _reproduces(entry, tok, root)
        if not ok:
            out.append(Finding(REFUSE, "NUM-3",
                               f"{m.group(0)!r} is in the ledger but does not reproduce: {detail}",
                               _ctx(math, m.start())))
    return out


# --------------------------------------------------------------------------- citations
_RIS_ID = re.compile(r"^(?:ID|UR|DO)\s+-\s+(.+)$", re.M)
_RIS_REC = re.compile(r"^TY\s+-\s+", re.M)


def ris_records(ris_path) -> list[set]:
    """One entry per RIS record: every identifier that record answers to.

    A record normally carries several. Flattening them into one set made a record
    with both a DOI and a URL look like two uncited references, so a real 122-record
    library reported 243 CIT-2 refusals and the check could never pass.
    """
    p = Path(ris_path)
    if not p.exists():
        return []
    txt = p.read_text(errors="ignore")
    return [{m.group(1).strip() for m in _RIS_ID.finditer(rec)}
            for rec in _RIS_REC.split(txt)[1:]]


def ris_keys(ris_path) -> set:
    """Every identifier in the file, flattened. Aliases of one record are not distinguished."""
    return {k for rec in ris_records(ris_path) for k in rec}


def check_citations(field_keys, ris_path, stored_keys=None) -> list[Finding]:
    """Deterministic sync only. No network, runs on every save.

    Every used field must resolve in the RIS. An unused record is valid when its
    identifier remains in the document's native source library. Removing a claim
    can leave its library record intact without forcing the claim into the paper.
    This checks binding, not literature support.

    A field may name any one of a record's identifiers, and one record satisfied by
    one field is in step. Both directions are checked per RECORD, never per alias.
    """
    records, want = ris_records(ris_path), set(field_keys)
    stored = set(stored_keys or ())
    out = []
    if not records and not want:
        return out                     # no citations yet, nothing to be out of step with
    if not records:
        out.append(Finding(REFUSE, "CIT-0",
                           f"{len(want)} citation field(s) but no records at {ris_path}"))
        return out
    known = {k for rec in records for k in rec}
    for k in sorted(want - known):
        out.append(Finding(REFUSE, "CIT-1", f"citation field {k!r} has no record in references.ris"))
    for rec in records:
        if not rec & (want | stored):
            name = sorted(rec)[0] if rec else "<record with no identifier>"
            out.append(Finding(REFUSE, "CIT-2", f".ris record {name!r} is cited by no field"))
    return out


# CIT-4. What a citation field's cached result is allowed to be.
#
# The earlier manuscript used parenthetical author-date results. Joon generated Word's native
# numbered bibliography in the author baseline of 2026-10-04; its intact citation results are
# bracketed numbers. Accept both complete renderings, while continuing to refuse prose in or
# after a numeric rendering. Citation identity/source bindings are checked separately.
_RENDERED_CITATION = re.compile(r"^\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*$")
_RENDERED_NUMERIC_CITATION = re.compile(
    r"\s*\[\s*[1-9]\d*(?:\s*(?:[,;]|[-–])\s*[1-9]\d*)*\s*\]\s*"
)


def check_field_results(results) -> list[Finding]:
    """CIT-4. A citation field's cached result is its rendering and nothing else.

    WHY THIS IS A REFUSAL AND NOT A WARNING. A field's cached result is regenerated by Word
    whenever a reader updates fields, which Word does on print and on any bibliography refresh.
    Prose that has been written into a result is therefore DELETED at a moment nobody is
    watching, and a rendering that has been moved out of one comes back doubled. Neither shape
    changes the text this document extracts, so `check_style`, `check_numbers`, `review` and
    the package validator all pass a corrupted field; nothing else in the gate can see it.

    MEASURED, 2026-09-09. Four of sixty-two fields in the master were corrupt, and the backup
    taken at 11:47 the same day had none, so all four were produced within one afternoon of
    editing. The worst carried 78 words, two whole sentences of the Discussion, inside a
    citation. The cause was `replace_span` writing across a field boundary and is fixed at
    `docx_lib.replace_span`; this rule exists because that fix cannot see a field that is
    already broken, and because the next way in will not be the same one.

    Two shapes, each with its own message, because the repair differs.
    """
    out = []
    for index, tag, text in results:
        if not text.strip():
            out.append(Finding(REFUSE, "CIT-4",
                               f"citation field {tag!r} in paragraph {index} has an EMPTY cached "
                               f"result, so Word renders nothing there until the field refreshes "
                               f"and its brackets are sitting in ordinary text that will then be "
                               f"shown twice"))
        elif not (
            _RENDERED_CITATION.fullmatch(text)
            or _RENDERED_NUMERIC_CITATION.fullmatch(text)
        ):
            extra = " ".join(text.split())
            out.append(Finding(REFUSE, "CIT-4",
                               f"citation field {tag!r} in paragraph {index} carries "
                               f"{len(extra.split())} word(s) of text past its rendering, which a "
                               f"field refresh in Word would delete", extra[:96]))
    return out


def check_citation_store(tags, bibliography) -> list[Finding]:
    """CIT-3. Every Word CITATION tag has a record in the document's own bibliography store.

    CIT-0/1/2 compare the document against `references.ris`, and the .ris carries each tag as
    an identifier of its own. So a field whose STORE record had been deleted still matched a
    .ris record by tag and the whole set read as in step, while Word, which renders from the
    store and not from the .ris, would show a broken field and an empty bibliography.
    """
    missing = sorted({t for t in tags if t not in bibliography})
    return [Finding(REFUSE, "CIT-3",
                    f"citation field {t!r} names no source in the document's bibliography "
                    f"store, so Word would render it as a broken field")
            for t in missing]
