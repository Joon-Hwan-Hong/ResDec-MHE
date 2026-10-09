"""In-place .docx editing that leaves everything it does not touch byte-identical.

The .docx is the master here, so an edit has no rebuild behind it to wash a mistake
out. Two properties follow. Every save writes a timestamped backup first and refuses
if it cannot. And the repack rewrites the zip from the original `infolist`, which
preserves member order and per-member `compress_type`: this manuscript carries 27
stored and 26 deflated members, and a shell `zip -r` would recompress the stored ones.

`replace_span` is lifted from the sibling project's `apply_claim_verbs.py:30-50`,
which is proven on a real manuscript version.
"""
from __future__ import annotations

import re
import shutil
import sys
import copy
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
SP = "{http://www.w3.org/XML/1998/namespace}space"
OM = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
DOC_PART = "word/document.xml"

PROSE_STYLES = {"Title", "FirstParagraph", "BodyText", "Heading1", "Heading2", "Heading3"}

# Styles whose CONTENT is a claim, so STY and NUM must read them.
#
# THE RULE IS INCLUSION, NOT EXCLUSION, because every version of this set that named what to
# skip left something unread. `BodyText` alone missed display equations. `BodyText` plus
# `BlockText` missed all 26 HEADINGS, and a heading carrying an em dash and the number 0.99999
# saved clean through every gate: STY-1 refuses an em dash and never saw one.
#
# What stays out, and why each is a decision rather than an oversight. `Caption` and
# `Bibliography` carry numbers that are labels and reference records, not measurements; an
# earlier scoping function that checked them produced 221 refusals, which is the volume at
# which a guardrail stops being read. `Title`, `Author` and `Date` are front matter.
#
# PAR-1 and YAS-2 keep a narrower scope of their own, `BodyText` only: an equation is not a
# paragraph with an intellectual job, and a heading has no tense.
CHECKED_STYLES = {"BodyText", "BlockText", "Heading1", "Heading2", "Heading3"}

WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
PIC = "{http://schemas.openxmlformats.org/drawingml/2006/picture}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


class EditRefused(Exception):
    """Raised instead of guessing. The caller has to narrow the target."""


def _attrs(node, **kw):
    """Set attributes by keyword. `_Attrib.update` takes a mapping, never keywords."""
    for k, v in kw.items():
        node.set(k, v)
    return node


def project_root(start: Path) -> Path:
    """The repository the file lives in, found by walking up for `.git`.

    The root used to be `path.parents[2]`, which is correct for the master and wrong for
    anything else. A copy of the manuscript one directory shallower made every artifact
    lookup fail, and the gate reported 228 NUM-2 refusals reading "artifact missing" rather
    than saying the file was outside the project. A wrong answer dressed as a finding is
    worse than an error, so this raises instead of guessing a depth.
    """
    for d in [start.resolve()] + list(start.resolve().parents):
        if (d / ".git").exists():
            return d
    raise EditRefused(f"{start} is not inside a git repository, so the artifact root that "
                      f"number provenance resolves against cannot be found")


@dataclass
class Para:
    index: int
    style: str
    text: str
    n_runs: int
    math: str = ""      # concatenated m:t content, empty for an ordinary paragraph
    prose: str | None = None   # `text` minus citation renderings; what the style checks read

    def __post_init__(self):
        # UNSUPPLIED FALLS BACK TO `text`, and the distinction is why this is None and not "".
        # Test fixtures build Para positionally, and defaulting to the empty string silently
        # emptied every rule that reads `prose`: two review tests went from a finding to none
        # and passed, which is the shape where an unchecked run looks like a clean one.
        if self.prose is None:
            self.prose = self.text


def _style(p) -> str:
    ppr = p.find(W + "pPr")
    if ppr is None:
        return ""
    st = ppr.find(W + "pStyle")
    return st.get(W + "val") if st is not None else ""


def _text(p) -> str:
    """Prose only. Math lives in the m: namespace and is read by `_math_text`.

    Keeping the two apart is what lets NUM hold prose to the ledger while NUM-3 holds an
    equation to the narrower rule that only a bare single digit is notation.
    """
    return "".join(t.text or "" for t in p.iter(W + "t"))


def _prose_text(p) -> str:
    """Paragraph text with every citation field's CACHED RESULT removed.

    A Word citation renders from the bibliography and its visible text is regenerated whenever
    the field refreshes, so it is not prose the author wrote and the style rules do not govern
    it. Read as prose, `(Siletti et al., 2023; Daniel et al., 2026)` reported a semicolon under
    STY-3, which would recur on every multi-source citation in the manuscript.

    Removing it leaves the separating space stranded in front of the following comma, so the
    whitespace is normalised afterwards; the sentence otherwise reads as it did before the
    citation was inserted, which is what the rules are meant to see.

    THE SKIP IS STRUCTURAL, NEVER BY `id()`. lxml builds an element proxy on demand and frees
    it as soon as nothing refers to it, so ids from one traversal are reused by the next. A
    version of this that collected `id(t)` for the citation nodes and then tested membership on
    a second pass returned the EXACT COMPLEMENT for five of six paragraphs: the checks read the
    citation brackets and nothing else, and reported clean.
    """
    def walk(node):
        for child in node:
            if child.tag == W + "sdt":
                pr = child.find(W + "sdtPr")
                if pr is not None and pr.find(W + "citation") is not None:
                    continue
            if child.tag == W + "t":
                yield child.text or ""
            else:
                yield from walk(child)

    s = "".join(walk(p))
    return re.sub(r" {2,}", " ", re.sub(r"\s+([,.;:)])", r"\1", s)).strip()


def _math_text(p) -> str:
    """Math content, one space between runs.

    Joining with no separator merged structurally separate numbers into one token: an
    integral from zero to one came out as the constant "01", which NUM-3 then demanded an
    artifact for. A run boundary is a token boundary and the separator preserves it.
    """
    return " ".join(t.text or "" for t in p.iter(OM + "t"))


def has_math(p) -> bool:
    return next(p.iter(OM + "oMath"), None) is not None


def _rpr_key(t) -> str:
    """Formatting signature of the run owning this text node."""
    for anc in t.iterancestors():
        if anc.tag == W + "r":
            rpr = anc.find(W + "rPr")
            return "" if rpr is None else etree.tostring(rpr, encoding="unicode")
    return ""


def retag_field(p, old_tags: list[str], new_tags: list[str], shown: str) -> None:
    """Point the citation field citing exactly `old_tags` at `new_tags`, showing `shown`.

    The instruction keeps its trailing switches (`\\l 1033`); several sources are joined with
    Word's `\\m`. Text outside the field must be character-identical afterwards.
    """
    def tags_of(instr: str) -> tuple[list[str], str]:
        words = instr.split()
        if not words or words[0] != "CITATION":
            return [], ""
        tags, k = [words[1]], 2
        while k + 1 < len(words) and words[k] == "\\m":
            tags.append(words[k + 1])
            k += 2
        return tags, " ".join(words[k:])

    hits = []
    for sdt in p.iter(W + "sdt"):
        instr = "".join(x.text or "" for x in sdt.iter(W + "instrText"))
        tags, switches = tags_of(instr)
        if tags == list(old_tags):
            hits.append((sdt, switches))
    if len(hits) != 1:
        raise EditRefused(f"no citation field cites exactly {old_tags} ({len(hits)} match)")
    sdt, switches = hits[0]
    current = "".join(t.text or "" for t in sdt.iter(W + "t"))
    was = _text(p)
    nodes = list(sdt.iter(W + "instrText"))
    nodes[0].text = " CITATION " + " \\m ".join(new_tags) + (f" {switches} " if switches else " ")
    nodes[0].set(SP, "preserve")
    for extra in nodes[1:]:
        extra.text = ""
    results = list(sdt.iter(W + "t"))
    if not results:
        raise EditRefused(f"the field citing {old_tags} has no result node")
    results[0].text = shown
    results[0].set(SP, "preserve")
    for extra in results[1:]:
        extra.text = ""
    if _text(p).replace(shown, "", 1) != was.replace(current, "", 1):
        raise EditRefused(f"retagging {old_tags} changed text outside the field")


def field_result_nodes(p) -> set:
    """Every `w:t` sitting in a field's CACHED RESULT, which Word regenerates on refresh.

    A Word field is five runs: `fldChar begin`, the `instrText` instruction, `fldChar
    separate`, the cached result, `fldChar end`. The result is Word's rendering of the
    instruction and is not text an author wrote. Anything written into it is DELETED the next
    time the field refreshes, and anything taken out of it comes back when it does.

    WHY THIS EXISTS. `replace_span` used to write the replacement into the first `w:t` the
    match touched, whichever element that node belonged to. A span beginning inside a
    citation's rendering therefore pulled the new prose INTO the field, and a span covering a
    whole citation moved its rendering out into the preceding run and left the field empty.
    Measured on the manuscript of 2026-09-09: four of sixty-two fields, one of them carrying 78
    words of Discussion that a field refresh in Word would have deleted. The extracted text was
    correct in every case, so every text-level check and the package validator passed.

    Detection is STRUCTURAL, by walking `fldChar` in document order, so it covers a field that
    is not wrapped in an `sdt` as well as one that is. `w:fldSimple` carries its result as its
    own content and is covered too.
    """
    out, showing = set(), []
    for node in p.iter():
        if node.tag == W + "fldChar":
            kind = node.get(W + "fldCharType")
            if kind == "begin":
                showing.append(False)
            elif kind == "separate" and showing:
                showing[-1] = True
            elif kind == "end" and showing:
                showing.pop()
        elif node.tag == W + "t" and showing and showing[-1]:
            out.add(node)
    for simple in p.iter(W + "fldSimple"):
        out.update(simple.iter(W + "t"))
    return out


def trim_to_the_difference(old: str, new: str) -> tuple[int, int, str]:
    """Shrink an edit to the characters that actually differ.

    Returns how many characters at the front of `old` are also at the front of `new`, how many
    at the back likewise, and what `new` says in between.

    A minimal write is not tidiness here, it is the fix. The span an author writes almost
    always carries a citation's rendering as CONTEXT, identical on both sides of the edit, and
    trimming that context off is what keeps the write out of the field. Every one of the four
    corrupting edits measured on 2026-09-09 trims clean: the changed characters lie wholly in
    ordinary runs and the field is never touched.
    """
    lead = 0
    while lead < len(old) and lead < len(new) and old[lead] == new[lead]:
        lead += 1
    tail = 0
    while (tail < len(old) - lead and tail < len(new) - lead
           and old[len(old) - 1 - tail] == new[len(new) - 1 - tail]):
        tail += 1
    return lead, tail, new[lead:len(new) - tail]


def _insertion_target(nodes, spans, protected, at):
    """Which `w:t` receives text inserted at offset `at`, and at what offset inside it.

    An insertion has no node to overwrite, and a node BOUNDARY has two neighbours or none. The
    node ENDING at `at` is preferred, so inserted text joins the prose before it rather than
    the prose after. Returns (node, offset) or (None, None) when both neighbours are field
    results and a new run has to be built instead.

    THIS IS NOT A NEW EDGE CASE, IT IS ONE THE TRIM MAKES COMMON. The old loop skipped a node
    when `b <= at` and when `a >= at`, so an insertion landing exactly on a boundary touched
    nothing and was silently dropped. Trimming an edit down to its difference puts many more
    writes on a boundary, so the case has to be handled rather than avoided.
    """
    ending = [(t, at - a) for t, (a, b) in zip(nodes, spans)
              if b == at and t not in protected]
    if ending:
        return ending[-1]
    inside = [(t, at - a) for t, (a, b) in zip(nodes, spans)
              if a < at < b and t not in protected]
    if inside:
        return inside[0]
    starting = [(t, 0) for t, (a, b) in zip(nodes, spans) if a == at and t not in protected]
    if starting:
        return starting[0]
    return None, None


def _new_run_beside(p, nodes, spans, at, text):
    """Insert `text` as a fresh run at offset `at`, when no ordinary run is adjacent to it.

    Reached only when the text on both sides of `at` belongs to field results, so there is
    nothing to append to. The run is placed beside the paragraph-level element carrying the
    neighbour, which is the `w:sdt` for a citation.
    """
    from copy import deepcopy

    before = [t for t, (a, b) in zip(nodes, spans) if b <= at]
    after = [t for t, (a, b) in zip(nodes, spans) if a >= at]
    anchor = before[-1] if before else (after[0] if after else None)
    if anchor is None:
        run = etree.SubElement(p, W + "r")
    else:
        donor = next(a for a in anchor.iterancestors() if a.tag == W + "r")
        top = next(a for a in anchor.iterancestors() if a.getparent() is p)
        run = deepcopy(donor)
        for stale in list(run.iter(W + "t")):
            stale.getparent().remove(stale)
        for stale in list(run.iter(W + "fldChar")) + list(run.iter(W + "instrText")):
            stale.getparent().remove(stale)
        top.addnext(run) if before else top.addprevious(run)
    node = etree.SubElement(run, W + "t")
    node.text = text
    node.set(SP, "preserve")


def replace_span(p, old: str, new: str) -> bool:
    """Write `new` over `old` across whichever <w:t> nodes the difference spans.

    The write is narrowed to the characters that differ and is refused outright if any of them
    fall inside a field's cached result. See `field_result_nodes` for what that protects and
    what it cost when nothing did.
    """
    nodes, spans, pos = [], [], 0
    for t in p.iter(W + "t"):
        s = t.text or ""
        nodes.append(t)
        spans.append((pos, pos + len(s)))
        pos += len(s)
    whole = "".join(n.text or "" for n in nodes)
    start = whole.find(old)
    if start < 0:
        return False
    lead, tail, middle = trim_to_the_difference(old, new)
    i, j = start + lead, start + len(old) - tail
    if i == j and not middle:
        return True                                  # old and new are the same string

    protected = field_result_nodes(p)
    blocked = [t for t, (a, b) in zip(nodes, spans)
               if t in protected and a < b and not (b <= i or a >= j)]
    if blocked:
        rendered = "".join((t.text or "") for t in blocked)
        raise EditRefused(
            f"the edit would write into the cached result of a field, {rendered[:60]!r}. That "
            f"text is Word's own rendering and is regenerated whenever the field refreshes, so "
            f"anything written there is deleted the next time a reader updates fields. Narrow "
            f"the span so the characters that CHANGE lie outside it.")

    if i == j:
        target, offset = _insertion_target(nodes, spans, protected, i)
        if target is None:
            _new_run_beside(p, nodes, spans, i, middle)
        else:
            s = target.text or ""
            target.text = s[:offset] + middle + s[offset:]
            target.set(SP, "preserve")
        return True

    first = True
    for t, (a, b) in zip(nodes, spans):
        if b <= i or a >= j:
            continue
        head = (t.text or "")[:max(0, i - a)]
        rest = (t.text or "")[max(0, j - a):] if b > j else ""
        t.text = head + (middle if first else "") + rest
        t.set(SP, "preserve")
        first = False
    return True


def spanned_runs(p, old: str, new: str | None = None):
    """Formatting signatures of the text nodes the WRITE crosses.

    More than one distinct signature means collapsing the write into the first run would
    silently restyle it, which is the case the tool refuses rather than guess.

    `new` narrows the report to the characters that differ, which is what `replace_span`
    actually writes. Reading the whole matched span instead reported a restyle for context an
    edit merely quotes, and a span quoting a citation almost always crosses a run boundary, so
    the check refused edits that touch nothing formatted. A guard that refuses what is safe
    gets worked around, which is how `allow_restyle` ends up set on edits that do not need it.
    """
    nodes, spans, pos = [], [], 0
    for t in p.iter(W + "t"):
        s = t.text or ""
        nodes.append(t)
        spans.append((pos, pos + len(s)))
        pos += len(s)
    whole = "".join(n.text or "" for n in nodes)
    start = whole.find(old)
    if start < 0:
        return None
    lead, tail = (0, 0) if new is None else trim_to_the_difference(old, new)[:2]
    i, j = start + lead, start + len(old) - tail
    touched = [t for t, (a, b) in zip(nodes, spans) if not (b <= i or a >= j)]
    return touched, {_rpr_key(t) for t in touched}


class Docx:
    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as z:
            self.infos = z.infolist()
            self.payload = {i.filename: z.read(i.filename) for i in self.infos}
        self.doc = etree.fromstring(self.payload[DOC_PART])
        self.paras = list(self.doc.iter(W + "p"))

    def listing(self, prose_only=False):
        out = []
        for n, p in enumerate(self.paras):
            t, mt = _text(p), _math_text(p)
            if not (t.strip() or mt.strip()):
                continue
            st = _style(p)
            if prose_only and st not in PROSE_STYLES:
                continue
            out.append(Para(n, st, t, len(list(p.iter(W + "r"))), mt, _prose_text(p)))
        return out

    def text(self, prose_only=False) -> str:
        return "\n".join(p.text for p in self.listing(prose_only=prose_only))

    def body_prose(self) -> str:
        """Checked prose from the first Heading1 onward.

        FRONT MATTER IS NOT PROSE THAT CARRIES MEASUREMENTS. An affiliation list numbers
        institutions, and those keys are labels: the number check read them as unsourced
        quantities and refused an author block for saying an author sits at institution 10.

        `save()` and the standalone `docx_guard` hook both read this. They previously built the
        checked text separately, so fixing the rule in one left the other refusing, which is the
        shape a duplicated rule always fails in.
        """
        seen, out = False, []
        for p in self.listing():
            if p.style == "Heading1":
                seen = True
            if seen and p.style in CHECKED_STYLES:
                out.append(p.prose)
        return "\n\n".join(out)

    def move_paragraph(self, index: int, after: int) -> int:
        """Relocate a paragraph, keeping every run, hyperlink and equation it carries.

        Merging two subsections means moving prose, and rebuilding the paragraph from its text
        would drop what is not text: the twenty external hyperlinks in the availability section,
        the highlighted placeholder, the bold callouts, the OMML in an equation. Moving the
        element itself keeps all of them.
        """
        if not (0 <= index < len(self.paras)) or not (0 <= after < len(self.paras)):
            raise EditRefused(f"move {index} after {after}: index out of range "
                              f"({len(self.paras)} paragraphs)")
        if index == after:
            raise EditRefused("a paragraph cannot be moved after itself")
        node, anchor = self.paras[index], self.paras[after]
        node.getparent().remove(node)
        anchor.addnext(node)
        self.paras = list(self.doc.iter(W + "p"))
        return self.paras.index(node)

    def split_paragraph(self, index: int, at: str) -> int:
        """Split one paragraph in two at the start of `at`, returning the new paragraph's index.

        WHY THE CHILDREN MOVE RATHER THAN THE TEXT BEING DELETED. A Discussion paragraph carrying
        four claims has to become several, and its tail holds citation fields whose result text is
        Word's own rendering. `replace_span` refuses to write there, correctly, so a split built out
        of two deletions cannot work on any paragraph that cites anything. This moves the paragraph's
        CHILD ELEMENTS instead: every run, hyperlink, field and equation after the split point is
        reparented into a new paragraph, so each arrives whole.

        The paragraph's own properties are copied to the new one, so both halves keep the style. `at`
        must appear exactly once, and a split point falling inside a field is refused rather than
        splitting that field across two paragraphs.
        """
        if not (0 <= index < len(self.paras)):
            raise EditRefused(f"no paragraph at index {index}")
        if not at.strip():
            raise EditRefused("a split point cannot be blank")
        node = self.paras[index]
        text = _text(node)
        if text.count(at) != 1:
            raise EditRefused(
                f"split {index}: {text.count(at)} occurrences of {at[:48]!r}; a split point has to "
                f"be unique in the paragraph")
        cut = text.index(at)

        protected = field_result_nodes(node)
        seen, split_child, offset = 0, None, 0
        for child in list(node):
            if child.tag == W + "pPr":
                continue
            length = sum(len(t.text or "") for t in child.iter(W + "t"))
            if seen + length > cut:
                split_child, offset = child, cut - seen
                break
            seen += length
        if split_child is None:
            raise EditRefused(f"split {index}: the split point is at the very end of the paragraph")

        if offset > 0:
            if any(t in protected for t in split_child.iter(W + "t")):
                raise EditRefused(
                    f"split {index}: the split point falls inside a field, which would leave half a "
                    f"field on each side. Move it to a sentence boundary outside the citation.")
            if split_child.tag != W + "r":
                raise EditRefused(
                    f"split {index}: the split point falls inside a {split_child.tag.split('}')[-1]}"
                    f", which this cannot divide. Move it to a run boundary.")
            head = copy.deepcopy(split_child)
            run_seen = 0
            for t in list(head.iter(W + "t")):
                n = len(t.text or "")
                if run_seen >= offset:
                    t.getparent().remove(t)
                elif run_seen + n > offset:
                    t.text = (t.text or "")[: offset - run_seen]
                    t.set(XML_SPACE, "preserve")
                run_seen += n
            run_seen = 0
            for t in list(split_child.iter(W + "t")):
                n = len(t.text or "")
                if run_seen + n <= offset:
                    t.getparent().remove(t)
                elif run_seen < offset:
                    t.text = (t.text or "")[offset - run_seen:]
                    t.set(XML_SPACE, "preserve")
                run_seen += n
            split_child.addprevious(head)

        tail = etree.SubElement(node.getparent(), W + "p")
        node.addnext(tail)
        pPr = node.find(W + "pPr")
        if pPr is not None:
            tail.append(copy.deepcopy(pPr))
        moving = False
        for child in list(node):
            if child is split_child:
                moving = True
            if moving and child.tag != W + "pPr":
                node.remove(child)
                tail.append(child)
        self.paras = list(self.doc.iter(W + "p"))
        return self.paras.index(tail)

    def drop_paragraph(self, index: int) -> str:
        """Remove one paragraph, returning its text so the caller can report what went."""
        if not (0 <= index < len(self.paras)):
            raise EditRefused(f"no paragraph at index {index}")
        node = self.paras[index]
        text = _text(node)
        node.getparent().remove(node)
        self.paras = list(self.doc.iter(W + "p"))
        return text

    def hyperlink_span(self, para_index: int, target: str, url: str) -> dict:
        """Turn `target` inside one paragraph into an external hyperlink.

        A .docx hyperlink is a `w:hyperlink` wrapping the run, pointing at a relationship in the
        part's `.rels` with `TargetMode="External"`. Both halves are needed: a `w:hyperlink`
        whose `r:id` is undeclared is a package Word refuses to open, which `docx_validate`
        already checks for, so this writes the relationship and the element together or not at
        all.

        Refuses on absence, on ambiguity, and when the target spans runs of different
        formatting, for the same reason `edit` does.
        """
        from copy import deepcopy

        if not (0 <= para_index < len(self.paras)):
            raise EditRefused(f"no paragraph at index {para_index}")
        p = self.paras[para_index]
        n = _text(p).count(target)
        if n != 1:
            raise EditRefused(f"{target!r} occurs {n} times in paragraph {para_index}; "
                              f"a hyperlink needs exactly one occurrence")
        hit = next((t for t in p.iter(W + "t") if target in (t.text or "")), None)
        if hit is None:
            raise EditRefused(f"{target!r} spans more than one run in paragraph {para_index}; "
                              f"narrow it to a span inside a single run")

        run = next(a for a in hit.iterancestors() if a.tag == W + "r")
        parent, at = run.getparent(), list(run.getparent()).index(run)
        s = hit.text
        i = s.index(target)
        before, after = s[:i], s[i + len(target):]

        def clone(text, link=False):
            r = deepcopy(run)
            for old in list(r.iter(W + "t")):
                old.getparent().remove(old)
            if link:
                rpr = r.find(W + "rPr")
                if rpr is None:
                    rpr = etree.Element(W + "rPr")
                    r.insert(0, rpr)
                if rpr.find(W + "rStyle") is None:
                    etree.SubElement(rpr, W + "rStyle").set(W + "val", "Hyperlink")
            nt = etree.SubElement(r, W + "t")
            nt.text = text
            nt.set(SP, "preserve")
            return r

        rid = self._add_external_relationship(url)
        link = etree.Element(W + "hyperlink")
        link.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", rid)
        link.append(clone(target, link=True))

        pieces = ([clone(before)] if before else []) + [link] + ([clone(after)] if after else [])
        parent.remove(run)
        for k, node in enumerate(pieces):
            parent.insert(at + k, node)
        return {"para": para_index, "rid": rid, "url": url}

    _REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    _CT_NS = "{http://schemas.openxmlformats.org/package/2006/content-types}"

    def add_part(self, name: str, data: bytes, content_type: str | None = None) -> None:
        """Register a NEW package member, with its content-type override if it needs one.

        `save()` writes `self.payload[info.filename]` for each entry of the original
        `infolist`, so a payload key with no ZipInfo behind it never reaches the file and
        nothing says so. Adding a part therefore has to extend both, which is what this does.
        A `.xml` member is covered by the package's Default extension rule and needs no
        override; a member Word looks up by part name does.
        """
        from docx_validate import opc_name_key

        equivalent = [old for old in self.payload if opc_name_key(old) == opc_name_key(name)]
        if equivalent:
            raise EditRefused(f"{name} is equivalent to existing OPC part {equivalent[0]}; "
                              "use replace_part with that existing name to change it")
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o600 << 16
        self.infos.append(info)
        self.payload[name] = data
        if content_type:
            ct = etree.fromstring(self.payload["[Content_Types].xml"])
            part = "/" + name
            for node in ct:
                if node.get("PartName") == part:
                    return
            ov = etree.SubElement(ct, self._CT_NS + "Override")
            ov.set("PartName", part)
            ov.set("ContentType", content_type)
            self.payload["[Content_Types].xml"] = etree.tostring(
                ct, xml_declaration=True, encoding="UTF-8", standalone=True)

    def replace_part(self, name: str, data: bytes) -> None:
        """Overwrite an existing member. Refuses on absence rather than creating one."""
        if name not in self.payload:
            raise EditRefused(f"{name} is not in the package; use add_part to create it")
        self.payload[name] = data

    def _add_relationship(self, part: str, kind: str, target: str, external=False) -> str:
        """Declare a relationship in `part`, reusing an identical one."""
        root = etree.fromstring(self.payload[part])
        for rel in root:
            if rel.get("Target") == target and rel.get("Type") == kind:
                return rel.get("Id")
        used = {int(r.get("Id")[3:]) for r in root if (r.get("Id") or "rId0")[3:].isdigit()}
        rid = f"rId{max(used, default=0) + 1}"
        rel = etree.SubElement(root, self._REL_NS + "Relationship")
        rel.set("Id", rid)
        rel.set("Type", kind)
        rel.set("Target", target)
        if external:
            rel.set("TargetMode", "External")
        self.payload[part] = etree.tostring(root, xml_declaration=True, encoding="UTF-8",
                                            standalone=True)
        return rid

    def _add_external_relationship(self, url: str) -> str:
        """Declare an external target in word/_rels/document.xml.rels, reusing an identical one."""
        part = "word/_rels/document.xml.rels"
        root = etree.fromstring(self.payload[part])
        kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
        for rel in root:
            if rel.get("Target") == url and rel.get("Type") == kind:
                return rel.get("Id")
        used = {int(r.get("Id")[3:]) for r in root if (r.get("Id") or "rId0")[3:].isdigit()}
        rid = f"rId{max(used, default=0) + 1}"
        rel = etree.SubElement(root, self._REL_NS + "Relationship")
        rel.set("Id", rid)
        rel.set("Type", kind)
        rel.set("Target", url)
        rel.set("TargetMode", "External")
        self.payload[part] = etree.tostring(root, xml_declaration=True, encoding="UTF-8",
                                            standalone=True)
        return rid

    def text_width_in(self) -> float:
        """Usable text width of the section, in inches.

        The template declares no `w:pgSz` or `w:pgMar`, so Word applies its own defaults, which
        are Letter with one-inch margins. That fallback is stated rather than silent because a
        picture placed wider than the column is one Word will shrink on its own.
        """
        sect = next(iter(self.doc.iter(W + "sectPr")), None)
        size = sect.find(W + "pgSz") if sect is not None else None
        mar = sect.find(W + "pgMar") if sect is not None else None
        if size is None or size.get(W + "w") is None:
            return 6.5
        width = int(size.get(W + "w"))
        left = int(mar.get(W + "left", 1440)) if mar is not None else 1440
        right = int(mar.get(W + "right", 1440)) if mar is not None else 1440
        return (width - left - right) / 1440.0

    def insert_image(self, para_index: int, path, width_in: float | None = None,
                     name: str | None = None) -> dict:
        """Replace paragraph `para_index`'s content with an inline picture.

        The paragraph is kept rather than replaced because its style, and its position relative
        to the caption below it, are what put the figure in the right place. Only the runs go.

        RE-PLACING IS HOW A FIGURE IS REFRESHED. Every run in the paragraph is removed first, so
        a second call cannot stack two copies, and the media part is overwritten rather than
        added twice. Refusing the second call would leave the document showing a render the
        builder has since replaced, with nothing saying so.
        """
        from PIL import Image
        from docx_validate import opc_name_key

        path = Path(path)
        if not path.exists():
            raise EditRefused(f"{path} does not exist")
        p = self.paras[para_index]
        with Image.open(path) as im:
            px_w, px_h = im.size
        width_in = min(width_in or self.text_width_in(), self.text_width_in())
        emu = 914400
        cx = int(round(width_in * emu))
        cy = int(round(width_in * px_h / px_w * emu))

        member = f"word/media/{path.name}"
        equivalent = [old for old in self.payload if opc_name_key(old) == opc_name_key(member)]
        if len(equivalent) > 1:
            raise EditRefused(f"ambiguous OPC image parts {equivalent}; repair the package first")
        if equivalent:
            member = equivalent[0]
        if member in self.payload:
            self.replace_part(member, path.read_bytes())
        else:
            self.add_part(member, path.read_bytes(), f"image/{path.suffix.lstrip('.').lower()}")
        rid = self._add_relationship(
            "word/_rels/document.xml.rels",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            member.removeprefix("word/"))

        # Every id in the document has to be unique, and Word silently drops a picture that
        # reuses one, so the counter is taken from what the document already holds.
        used = {int(d.get("id")) for d in self.doc.iter(WP + "docPr") if (d.get("id") or "").isdigit()}
        pic_id = max(used, default=0) + 1
        label = name or path.stem

        for run in list(p.findall(W + "r")):
            p.remove(run)
        run = etree.SubElement(p, W + "r")
        drawing = etree.SubElement(run, W + "drawing")
        inline = etree.SubElement(drawing, WP + "inline")
        for k in ("distT", "distB", "distL", "distR"):
            inline.set(k, "0")
        _attrs(etree.SubElement(inline, WP + "extent"), cx=str(cx), cy=str(cy))
        _attrs(etree.SubElement(inline, WP + "effectExtent"), l="0", t="0", r="0", b="0")
        _attrs(etree.SubElement(inline, WP + "docPr"), id=str(pic_id), name=label)
        frame = etree.SubElement(inline, WP + "cNvGraphicFramePr")
        etree.SubElement(frame, A + "graphicFrameLocks").set("noChangeAspect", "1")
        graphic = etree.SubElement(inline, A + "graphic")
        data = etree.SubElement(graphic, A + "graphicData")
        data.set("uri", "http://schemas.openxmlformats.org/drawingml/2006/picture")
        pic = etree.SubElement(data, PIC + "pic")
        nv = etree.SubElement(pic, PIC + "nvPicPr")
        _attrs(etree.SubElement(nv, PIC + "cNvPr"), id="0", name=path.name)
        etree.SubElement(nv, PIC + "cNvPicPr")
        fill = etree.SubElement(pic, PIC + "blipFill")
        etree.SubElement(fill, A + "blip").set(R + "embed", rid)
        etree.SubElement(etree.SubElement(fill, A + "stretch"), A + "fillRect")
        sppr = etree.SubElement(pic, PIC + "spPr")
        xfrm = etree.SubElement(sppr, A + "xfrm")
        _attrs(etree.SubElement(xfrm, A + "off"), x="0", y="0")
        _attrs(etree.SubElement(xfrm, A + "ext"), cx=str(cx), cy=str(cy))
        etree.SubElement(etree.SubElement(sppr, A + "prstGeom",
                                          prst="rect"), A + "avLst")
        return {"para": para_index, "rid": rid, "member": member,
                "width_in": width_in, "height_in": cy / emu}

    def footnote_text(self) -> list[str]:
        """Text of each real footnote, so a claim placed in one is not unchecked.

        A footnote is a separate package part and the checks read the document part, so a
        number in a footnote traced to nothing and nothing said so. The separator and
        continuation-separator footnotes are Word's own furniture and carry no prose.
        """
        part = self.payload.get("word/footnotes.xml")
        if not part:
            return []
        root = etree.fromstring(part)
        out = []
        for fn in root.iter(W + "footnote"):
            if fn.get(W + "type") in ("separator", "continuationSeparator",
                                      "continuationNotice"):
                continue
            t = "".join(x.text or "" for x in fn.iter(W + "t")).strip()
            if t:
                out.append(t)
        return out

    def bibliography(self) -> dict:
        """Tag to DOI, read from the `b:Sources` store Word keeps in `customXml/item1.xml`.

        A tag with no DOI maps to itself, so an incomplete record surfaces under its own name
        at CIT-1 instead of vanishing from the comparison.
        """
        B = "{http://schemas.openxmlformats.org/officeDocument/2006/bibliography}"
        out = {}
        for name, data in self.payload.items():
            if not (name.startswith("customXml/item") and name.endswith(".xml")):
                continue
            try:
                root = etree.fromstring(data)
            except etree.XMLSyntaxError:
                continue
            if not root.tag.endswith("}Sources"):
                continue
            for src in root.iter(B + "Source"):
                tag = src.findtext(B + "Tag")
                if tag:
                    out[tag] = (src.findtext(B + "DOI") or "").strip() or tag
        return out

    def repair_field_result(self, para_index: int, tag: str, rendering: str) -> str:
        """Put one citation field's cached result back to exactly `rendering`, moving no prose.

        This is run surgery, not an edit. `replace_span` now refuses to write inside a field
        result, which is right for an author's edit and useless for repairing one that is
        already wrong, so the repair has its own path and its own post-condition: THE
        PARAGRAPH'S EXTRACTED TEXT MUST BE CHARACTER-IDENTICAL AFTERWARDS. A repair that moves
        a single character of prose is a worse problem than the one it fixes, so the check is
        an assertion here rather than a note for the caller.

        Two shapes, because the damage has two shapes.

        The result carries the rendering AND prose after it, which is what an edit beginning
        inside the field produced. The prose moves out into a new run placed immediately after
        the field, cloned from the result's own run so it carries the same formatting.

        The result is EMPTY and the rendering is sitting in an ordinary run, which is what an
        edit covering the whole field produced. The run is split at the rendering, the field is
        moved between the halves, and the rendering goes back inside it. The field MOVES rather
        than the text, because the rendering is not where the field is.
        """
        from copy import deepcopy

        p = self.paras[para_index]
        was = _text(p)
        sdt = next((s for s in p.iter(W + "sdt")
                    if any(re.search(rf"\bCITATION\s+{re.escape(tag)}\b", x.text or "")
                           for x in s.iter(W + "instrText"))), None)
        if sdt is None:
            raise EditRefused(f"no citation field for {tag!r} in paragraph {para_index}")
        result = next(iter(sdt.iter(W + "t")), None)
        if result is None:
            raise EditRefused(f"the {tag!r} field in paragraph {para_index} has no result node")
        current = "".join(t.text or "" for t in sdt.iter(W + "t"))

        def clone(donor, text):
            run = deepcopy(donor)
            for stale in list(run.iter(W + "t")) + list(run.iter(W + "fldChar")) \
                    + list(run.iter(W + "instrText")):
                stale.getparent().remove(stale)
            node = etree.SubElement(run, W + "t")
            node.text = text
            node.set(SP, "preserve")
            return run

        if current.strip():
            if not current.startswith(rendering):
                raise EditRefused(
                    f"the {tag!r} field in paragraph {para_index} holds {current[:60]!r}, which "
                    f"does not begin with the rendering {rendering!r} it is being repaired to; "
                    f"repairing it would change what the field says")
            extra = current[len(rendering):]
            result.text = rendering
            result.set(SP, "preserve")
            for other in list(sdt.iter(W + "t"))[1:]:
                other.text = ""
            owner = next(a for a in result.iterancestors() if a.tag == W + "r")
            sdt.addnext(clone(owner, extra))
            moved = f"{len(extra.split())} word(s) moved out of the field"
        else:
            hits = [(t, (t.text or "").index(rendering)) for t in p.iter(W + "t")
                    if rendering in (t.text or "")]
            if len(hits) != 1:
                raise EditRefused(
                    f"the rendering {rendering!r} occurs {len(hits)} times as ordinary text in "
                    f"paragraph {para_index}; the repair needs exactly one to move the field to")
            node, at = hits[0]
            if node in field_result_nodes(p):
                raise EditRefused(f"the rendering {rendering!r} in paragraph {para_index} is "
                                  f"already inside a field result")
            owner = next(a for a in node.iterancestors() if a.tag == W + "r")
            if owner.getparent() is not p:
                raise EditRefused(
                    f"the rendering {rendering!r} in paragraph {para_index} sits inside a "
                    f"{etree.QName(owner.getparent()).localname!r}, and splitting that container "
                    f"to move a field into it is not something this repair will guess at")
            s = node.text or ""
            head, tail = s[:at], s[at + len(rendering):]
            # The sdt comes out FIRST, then the insertion point is read, because removing an
            # element that sits earlier in the paragraph shifts every index after it.
            sdt.getparent().remove(sdt)
            place = list(p).index(owner)
            pieces = ([clone(owner, head)] if head else []) + [sdt] \
                + ([clone(owner, tail)] if tail else [])
            p.remove(owner)
            for k, piece in enumerate(pieces):
                p.insert(place + k, piece)
            result.text = rendering
            result.set(SP, "preserve")
            moved = "the field moved to where its rendering was sitting"

        self.paras = list(self.doc.iter(W + "p"))
        now = _text(self.paras[para_index])
        if now != was:
            raise EditRefused(
                f"repairing {tag!r} changed the text of paragraph {para_index}, which a field "
                f"repair must never do:\n  was {was[:120]!r}\n  now {now[:120]!r}")
        return moved

    def retag_citation(self, para_index: int, old_tags: list[str], new_tags: list[str],
                       shown: str) -> None:
        """Point one citation field at other sources already in the document's library."""
        missing = [t for t in new_tags if t not in self.bibliography()]
        if missing:
            raise EditRefused(f"{missing} not in the document's source library")
        retag_field(self.paras[para_index], old_tags, new_tags, shown)

    def citation_field_results(self) -> list[tuple[int, str, str]]:
        """(paragraph, tag, cached result) for every Word CITATION field, in document order.

        The cached result is what CIT-4 holds to the field's own rendering. Reading it needs the
        XML, so it is gathered here and judged in `checks.py`, the way `field_keys` and
        `citation_tags` already are.
        """
        out = []
        for index, p in enumerate(self.paras):
            for sdt in p.iter(W + "sdt"):
                pr = sdt.find(W + "sdtPr")
                if pr is None or pr.find(W + "citation") is None:
                    continue
                tag = next((m.group(1) for x in sdt.iter(W + "instrText")
                            for m in re.finditer(r"\bCITATION\s+(\S+)", x.text or "")), "?")
                out.append((index, tag,
                            "".join(t.text or "" for t in sdt.iter(W + "t"))))
        return out

    def citation_tags(self) -> list[str]:
        """Every tag named by a Word CITATION field, unresolved, in document order."""
        tags = []
        for node in self.doc.iter(W + "instrText"):
            for m in re.finditer(r"\bCITATION\s+(\S+)((?:\s+\\m\s+\S+)*)", node.text or ""):
                tags.append(m.group(1))
                tags.extend(re.findall(r"\\m\s+(\S+)", m.group(2)))
        return tags

    def field_keys(self) -> list[str]:
        """Citation identifiers carried by field codes, for CIT-0/1/2.

        A reference manager writes its citation as a `w:instrText` field rather than as
        prose, which is why the ordinary text extraction cannot see one.

        Word's own citation field names a TAG, not a DOI, and the DOI lives in the
        bibliography store beside the rest of the record. Reading only the field text found
        nothing in a document full of Word-native citations, so every `.ris` record read as
        uncited and CIT-2 refused the whole library.
        """
        keys, bib = [], self.bibliography()
        for node in self.doc.iter(W + "instrText"):
            text = node.text or ""
            # A field citing several sources at one point names the first after CITATION and
            # each of the rest after a `\m` switch. Reading only the first left the others
            # looking uncited, and CIT-2 would then refuse the very references they carry.
            for m in re.finditer(r"\bCITATION\s+(\S+)((?:\s+\\m\s+\S+)*)", text):
                for tag in [m.group(1)] + re.findall(r"\\m\s+(\S+)", m.group(2)):
                    keys.append(bib.get(tag, tag))
            # A reference manager wraps the identifier in JSON, so the DOI arrives glued to a
            # quote and a brace. Stripping only sentence punctuation left `10.1016/x"}` and CIT
            # would then hunt the .ris for a key that does not exist in either file.
            for m in re.finditer(r"(10\.\d{4,}/[^\s\"'}\],]+|https?://[^\s\"'}\],]+)", text):
                keys.append(m.group(0).rstrip(".,;)"))
        return keys

    def edit(self, para_index: int, old: str, new: str, allow_restyle=False) -> dict:
        """Replace `old` with `new` inside exactly one paragraph.

        Refuses when the target paragraph does not exist, when `old` is absent or
        occurs more than once in it, or when the match crosses runs whose formatting
        differs and `allow_restyle` is not set.
        """
        if not (0 <= para_index < len(self.paras)):
            raise EditRefused(f"no paragraph at index {para_index}; the document has {len(self.paras)}")
        p = self.paras[para_index]
        if has_math(p):
            # `replace_span` walks w:t nodes and an equation's content is in m:t, so a string
            # edit here would report success and change nothing. Equations are rewritten by
            # replacing the paragraph, not by patching text inside it.
            raise EditRefused(f"paragraph {para_index} is a display equation; rewrite it with "
                              f"add_equation rather than by replacing text inside it")
        whole = _text(p)
        n = whole.count(old)
        if n == 0:
            raise EditRefused(f"{old!r} does not occur in paragraph {para_index}")
        if n > 1:
            raise EditRefused(f"{old!r} occurs {n} times in paragraph {para_index}; narrow the match")
        touched, sigs = spanned_runs(p, old, new)
        if len(sigs) > 1 and not allow_restyle:
            raise EditRefused(
                f"{old!r} spans {len(touched)} text nodes with {len(sigs)} different formats in "
                f"paragraph {para_index}; replacing would restyle it. Narrow the match to one "
                f"format, or pass --allow-restyle if the restyle is intended."
            )
        if not replace_span(p, old, new):
            raise EditRefused(f"{old!r} matched the paragraph text but not its runs")
        return {"para": para_index, "nodes_touched": len(touched), "formats_spanned": len(sigs)}

    def format_span(self, para_index: int, target: str, *, italic=False,
                    superscript=False, subscript=False, highlight: str | None = None) -> dict:
        """Apply run formatting to exactly `target` inside one paragraph, splitting runs as needed.

        A gene symbol is italic and the protein it encodes is roman, which is how a reader tells
        them apart; R squared and a power of ten need a real superscript rather than a digit
        sitting on the baseline. Both are run properties, so the run holding the target has to be
        split into the part before, the target, and the part after.

        Refuses on absence or ambiguity for the same reason `edit` does. It also refuses when the
        target already spans more than one run, because splitting across a formatting boundary
        would silently restyle the neighbours.
        """
        from copy import deepcopy

        if not (0 <= para_index < len(self.paras)):
            raise EditRefused(f"no paragraph at index {para_index}")
        p = self.paras[para_index]
        whole = _text(p)
        n = whole.count(target)
        if n == 0:
            raise EditRefused(f"{target!r} does not occur in paragraph {para_index}")
        if n > 1:
            raise EditRefused(f"{target!r} occurs {n} times in paragraph {para_index}; narrow it")

        pos = 0
        for t in list(p.iter(W + "t")):
            s = t.text or ""
            i = s.find(target)
            if i < 0:
                pos += len(s)
                continue
            run = next(a for a in t.iterancestors() if a.tag == W + "r")
            head, tail = s[:i], s[i + len(target):]
            parent, at = run.getparent(), list(run.getparent()).index(run)

            def clone(text, mark):
                r = deepcopy(run)
                for old in list(r.iter(W + "t")):
                    old.getparent().remove(old)
                rpr = r.find(W + "rPr")
                if mark:
                    if rpr is None:
                        rpr = etree.Element(W + "rPr")
                        r.insert(0, rpr)
                    if italic and rpr.find(W + "i") is None:
                        etree.SubElement(rpr, W + "i")
                    if superscript or subscript:
                        va = rpr.find(W + "vertAlign")
                        if va is None:
                            va = etree.SubElement(rpr, W + "vertAlign")
                        va.set(W + "val", "superscript" if superscript else "subscript")
                    if highlight:
                        # A placeholder the authors must replace before submission. Highlight
                        # is a run property, so it travels with the text and is visible in
                        # Word without a comment or a tracked change.
                        hl = rpr.find(W + "highlight")
                        if hl is None:
                            hl = etree.SubElement(rpr, W + "highlight")
                        hl.set(W + "val", highlight)
                nt = etree.SubElement(r, W + "t")
                nt.text = text
                nt.set(SP, "preserve")
                return r

            new_runs = [clone(x, m) for x, m in ((head, False), (target, True), (tail, False)) if x]
            parent.remove(run)
            for k, r in enumerate(new_runs):
                parent.insert(at + k, r)
            return {"para": para_index, "runs_written": len(new_runs)}
        raise EditRefused(f"{target!r} spans more than one run in paragraph {para_index}; "
                          f"it must sit inside a single run to be formatted")

    def bold_span(self, para_index: int, target: str) -> dict:
        """Bold a unique text span across plain runs, preserving its neighbours and fields."""
        from copy import deepcopy

        if not target or not (0 <= para_index < len(self.paras)):
            raise EditRefused("bold_span requires a nonempty target and an existing paragraph")
        paragraph = self.paras[para_index]
        text = _text(paragraph)
        if text.count(target) != 1:
            raise EditRefused(f"{target!r} must occur exactly once in paragraph {para_index}")
        start, end = text.index(target), text.index(target) + len(target)
        protected = field_result_nodes(paragraph)
        changes = []
        position = 0
        for node in paragraph.iter(W + "t"):
            content = node.text or ""
            first, last = position, position + len(content)
            position = last
            if last <= start or first >= end:
                continue
            if node in protected:
                raise EditRefused("bold_span cannot format a field's cached result")
            run = next((r for r in node.iterancestors() if r.tag == W + "r"), None)
            if run is None or len(run.findall(W + "t")) != 1 or any(
                child.tag not in {W + "rPr", W + "t"} for child in run
            ):
                raise EditRefused("bold_span requires plain text runs without other content")
            left, right = max(0, start - first), min(len(content), end - first)
            changes.append((run, content[:left], content[left:right], content[right:]))

        written = 0
        for run, head, marked, tail in changes:
            parent = run.getparent()
            offset = parent.index(run)
            replacements = []
            for content, bold in ((head, False), (marked, True), (tail, False)):
                if not content:
                    continue
                replacement = deepcopy(run)
                replacement.find(W + "t").text = content
                replacement.find(W + "t").set(SP, "preserve")
                if bold:
                    properties = replacement.find(W + "rPr")
                    if properties is None:
                        properties = etree.Element(W + "rPr")
                        replacement.insert(0, properties)
                    flag = properties.find(W + "b")
                    if flag is None:
                        flag = etree.SubElement(properties, W + "b")
                    flag.set(W + "val", "1")
                replacements.append(replacement)
            parent.remove(run)
            for index, replacement in enumerate(replacements):
                parent.insert(offset + index, replacement)
            written += len(replacements)
        return {"para": para_index, "runs_written": written}

    def defined_styles(self) -> set[str]:
        """Paragraph style ids declared in word/styles.xml, whether or not any paragraph uses one."""
        root = etree.fromstring(self.payload["word/styles.xml"])
        return {s.get(W + "styleId") for s in root.iter(W + "style")
                if s.get(W + "type") == "paragraph" and s.get(W + "styleId")}

    # Anything here carries content or points at another part of the package. None of it may
    # ride into a new paragraph on the back of a style lookup.
    _CARRIES_CONTENT = (
        "hyperlink", "footnoteReference", "endnoteReference", "commentReference",
        "commentRangeStart", "commentRangeEnd", "drawing", "pict", "object",
        "fldChar", "instrText", "fldSimple", "bookmarkStart", "bookmarkEnd",
    )

    def add_paragraph(self, style: str, text: str, after: int | None = None,
                      before: int | None = None) -> int:
        """Insert a new paragraph carrying `style`, returning its index.

        `before` exists because `after=None` appends at the end of the body, so the API had
        no way to say "at the top", which is where a title goes.

        Only the donor's PARAGRAPH PROPERTIES are taken and the run is built fresh. Cloning the
        donor whole was the earlier design, and it carried the donor's content with it: the
        template's only BodyText example is pandoc's sampler, "Body Text. Hyperlink. Footnote.",
        so thirty-four inserted paragraphs each arrived with an empty hyperlink and a reference
        to footnote 31, which Word renders as a superscript marker on every one.

        Run properties reach a bare run through `w:pStyle`, so a paragraph holding one plain run
        is both correct and what Word itself writes. A style with no example in the document is
        refused, because a paragraph naming an undefined style renders as Normal and the loss is
        silent.
        """
        from copy import deepcopy

        # The style has to be DEFINED, which is a fact about styles.xml. Requiring an example
        # paragraph instead forced the template's placeholder scaffold to be kept alive purely
        # as a donor pool, and that scaffold is itself junk sitting above the manuscript.
        if style not in self.defined_styles():
            raise EditRefused(f"style {style!r} is not defined in word/styles.xml; "
                              f"defined are {sorted(self.defined_styles())}")

        body = next(iter(self.doc.iter(W + "body")))
        node = etree.SubElement(body, W + "p")
        node.getparent().remove(node)                       # built detached, placed below
        donors = [q for q in self.paras if _style(q) == style]
        ppr = donors[0].find(W + "pPr") if donors else None
        if ppr is not None:
            # An existing example carries numbering, indentation and spacing overrides that the
            # style alone does not; a synthesised pPr is the fallback when there is no example.
            node.append(deepcopy(ppr))
        else:
            p = etree.SubElement(node, W + "pPr")
            etree.SubElement(p, W + "pStyle").set(W + "val", style)
        run = etree.SubElement(node, W + "r")
        t = etree.SubElement(run, W + "t")
        t.text = text
        t.set(SP, "preserve")

        # Post-condition rather than a comment. The defect this replaces was invisible in the
        # extracted text and only showed up in Word, so the check has to run on the XML.
        strays = sorted({e.tag.split("}")[-1] for e in node.iter()
                         if e.tag.split("}")[-1] in self._CARRIES_CONTENT})
        if strays:
            raise EditRefused(f"the new {style!r} paragraph carries {strays}, which belong to the "
                              f"donor rather than to this text")
        if len(list(node.iter(W + "t"))) != 1:
            raise EditRefused(f"the new {style!r} paragraph holds "
                              f"{len(list(node.iter(W + 't')))} text nodes, expected one")

        return self._place(node, after, before)

    def add_equation(self, spec: str, after: int | None = None, style: str = "BlockText") -> int:
        """Insert a Word-native display equation, returning its index.

        The equation is OMML in the m: namespace, which the template already declares on the
        document root, so this needs no change to the package. It carries a paragraph style so
        `review.prose_units` still glues the prose on either side into one paragraph, and its
        content is read by `_math_text` rather than `_text`, so NUM-3 governs its numbers.
        """
        import omml

        if style not in self.defined_styles():
            raise EditRefused(f"style {style!r} is not defined in word/styles.xml")
        node = etree.Element(W + "p")
        ppr = etree.SubElement(node, W + "pPr")
        etree.SubElement(ppr, W + "pStyle").set(W + "val", style)
        node.append(omml.display_equation(spec))
        if not _math_text(node).strip():
            raise EditRefused(f"the equation spec {spec!r} produced no math content")
        return self._place(node, after)

    def _place(self, node, after: int | None, before: int | None = None) -> int:
        if before is not None:
            if after is not None:
                raise EditRefused("pass after or before, not both")
            self.paras[before].addprevious(node)
        elif after is not None:
            self.paras[after].addnext(node)
        else:
            # Appending after the LAST PARAGRAPH is wrong twice over: the last paragraph may
            # live inside a table cell, which would put body text in the table, and the body's
            # final child is w:sectPr, which must stay last. Append at body level, before it.
            body = next(iter(self.doc.iter(W + "body")))
            sect = body.find(W + "sectPr")
            body.insert(len(body) - 1, node) if sect is not None else body.append(node)
        self.paras = list(self.doc.iter(W + "p"))
        return self.paras.index(node)

    def drop_before(self, para_index: int) -> int:
        """Remove every body-level block before the block containing paragraph `para_index`.

        Deletion works on BODY CHILDREN, not on paragraphs, and that distinction is the whole
        point. Deleting paragraph indices reached inside a table's cells and removed the four
        `w:p` elements they each require, leaving the table standing and empty; a body-level
        deletion takes the `w:tbl` whole. Returns the number of blocks removed.
        """
        body = next(iter(self.doc.iter(W + "body")))
        target = self.paras[para_index]
        top = target
        while top.getparent() is not None and top.getparent() is not body:
            top = top.getparent()
        if top.getparent() is not body:
            raise EditRefused(f"paragraph {para_index} has no body-level ancestor")

        removed = 0
        for child in list(body):
            if child is top:
                break
            body.remove(child)
            removed += 1
        self.paras = list(self.doc.iter(W + "p"))
        return removed

    def backup(self) -> Path:
        """Timestamped copy, in an archive subdirectory so it does not crowd the working file."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        arch = self.path.parent / "archive"
        arch.mkdir(exist_ok=True)
        dest = arch / f"{self.path.stem}.{stamp}.bak{self.path.suffix}"
        shutil.copy2(self.path, dest)
        if not dest.exists() or dest.stat().st_size != self.path.stat().st_size:
            raise EditRefused(f"backup to {dest} did not land; refusing to save")
        return dest

    skip_review = False   # set deliberately and visibly; never a default

    def save(self, dest=None) -> Path:
        """Repack, preserving member order and per-member compression.

        The package is written to a temporary file and STRUCTURALLY VALIDATED before it is
        moved into place. Deleting a run of paragraphs once emptied four table cells, which
        every text-level check passed and Word refused to open; the file has to be inspected
        as a package, and the only way to inspect the package is to build it first.
        """
        from docx_validate import validate

        dest = Path(dest) if dest else self.path
        self.payload[DOC_PART] = etree.tostring(
            self.doc, xml_declaration=True, encoding="UTF-8", standalone=True)
        # A payload key with no ZipInfo behind it would be dropped and the save would report
        # success, which is the shape of failure this project keeps hitting: an unchecked pass
        # and a clean pass that look identical.
        orphans = sorted(set(self.payload) - {i.filename for i in self.infos})
        if orphans:
            raise EditRefused(f"{len(orphans)} part(s) carry content but are not registered in "
                              f"the package and would be dropped silently: {', '.join(orphans)}. "
                              f"Add them with add_part rather than by assigning to payload.")
        tmp = dest.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp, "w") as out:
            for info in self.infos:
                out.writestr(info, self.payload[info.filename])

        problems = validate(tmp)
        if problems:
            tmp.unlink(missing_ok=True)
            raise EditRefused("the edited package is structurally invalid and Word would refuse "
                              "it, so nothing was written:\n  " + "\n  ".join(problems))

        # The STYLE review runs here rather than in the caller, because every path that writes
        # the master goes through save(). Reporting these to a caller that could ignore them is
        # what let four drafts ship against rules that were already written down.
        # Structural validity is a property of any .docx. Style and number provenance are
        # properties of THIS MANUSCRIPT, so they run where its ledger lives and nowhere else;
        # applying them to a scratch copy demanded artifacts for numbers in a test fixture.
        ledger = dest.parent / "number_ledger.json"
        # A SKIP MUST BE VISIBLE. This used to read `if not skip_review and ledger.exists()`,
        # so deleting or renaming the ledger disabled every style, number and citation check
        # and the save reported success. An unchecked pass and a clean pass looked identical,
        # which is the failure shape this project has hit repeatedly in other places.
        if self.skip_review:
            print(f"[UNCHECKED SAVE] {dest.name}: skip_review is set, so no style, number, "
                  f"citation or structure-review check ran on this write.", file=sys.stderr)
        elif not ledger.exists():
            tmp.unlink(missing_ok=True)
            raise EditRefused(
                f"no number ledger at {ledger}, so nothing can check the numbers in this "
                f"document and it will not be written unchecked. Build one with "
                f"build_number_ledger.py --write, or construct Docx(..., skip_review=True) "
                f"if this file is deliberately outside the ledger's scope.")
        else:
            try:
                from checks import (REFUSE, check_citation_store, check_citations,
                                    check_math_numbers, check_numbers, check_style)
                from review import review
                root = project_root(dest)
                edited = Docx(tmp)
                listing = edited.listing()
                # `prose`, not `text`: a citation field's cached rendering is Word's, and
                # reading it as prose reported the semicolon inside a multi-source bracket.
                #
                body = edited.body_prose()
                body += "\n\n" + "\n\n".join(edited.footnote_text())
                math = "\n".join(x.math for x in listing if x.math)
                bad = [f for f in review(tmp) if f.severity == "REFUSE"]
                bad += [f for f in check_style(body) if f.severity == REFUSE]
                bad += [f for f in check_numbers(body, ledger, root) if f.severity == REFUSE]
                bad += [f for f in check_math_numbers(math, ledger, root)
                        if f.severity == REFUSE]
                # Citations gated HERE rather than only in docx_edit, which is the one write
                # path of four. The importer and the stop gate never ran this, so a citation
                # field could enter the master and never be matched against the library.
                bad += [f for f in check_citations(edited.field_keys(),
                                                   dest.parent / "references.ris",
                                                   edited.bibliography().values())
                        if f.severity == REFUSE]
                bad += [f for f in check_citation_store(edited.citation_tags(),
                                                        edited.bibliography())
                        if f.severity == REFUSE]
            except EditRefused:
                tmp.unlink(missing_ok=True)
                raise
            except Exception as e:                                 # noqa: BLE001
                tmp.unlink(missing_ok=True)
                raise EditRefused(f"the style review could not run ({e}); refusing to save "
                                  f"rather than saving unchecked")
            if bad:
                tmp.unlink(missing_ok=True)
                lines = "\n  ".join(f"{f.rule}: {f.message[:110]}" for f in bad[:12])
                more = f"\n  ... {len(bad) - 12} more" if len(bad) > 12 else ""
                raise EditRefused(f"{len(bad)} style refusal(s); nothing was written:\n  "
                                  + lines + more)

        if dest == self.path:
            self.backup()
        shutil.move(str(tmp), str(dest))
        return dest
