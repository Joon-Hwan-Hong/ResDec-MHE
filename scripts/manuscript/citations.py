#!/usr/bin/env python
"""Word-native citations, backed by the bibliography store Word itself reads.

WHY NOT A TYPED BRACKET. `(Siletti et al., 2023)` typed as prose is a string. Word cannot
renumber it, a reference manager cannot resolve it, and nothing checks that the reference
exists. Word keeps its own bibliography in a `customXml` part under the
`.../2006/bibliography` schema and cites it with a `CITATION` field, which is what a
reference manager writes and what a co-author's Word will open and edit.

THE PACKAGE SIDE, all four pieces or none. A citation needs `customXml/item1.xml` holding
`b:Sources`, an `itemProps1.xml` declaring the schema so Word associates the two, a
relationship from the props to the item, and a relationship from the document to the item.
Word silently ignores a store it cannot reach through that chain, so the citation renders
as its cached text and the bibliography comes up empty.

METADATA COMES FROM CROSSREF, NEVER FROM MEMORY. `record_from_doi` fetches the registered
metadata for a DOI and fails loudly if the DOI does not resolve, so a fabricated or
mistyped reference cannot enter the store. `references.ris` is exported from the store, so
the two describe one set by construction and CIT-0/1/2 is left to catch the case that
construction cannot prevent: a source added inside Word after the last export.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from copy import deepcopy

from lxml import etree

from docx_lib import SP, W, EditRefused, _text

B = "{http://schemas.openxmlformats.org/officeDocument/2006/bibliography}"
BIB_NS = "http://schemas.openxmlformats.org/officeDocument/2006/bibliography"
DS = "{http://schemas.openxmlformats.org/officeDocument/2006/customXml}"

SOURCES_PART = "customXml/item1.xml"
PROPS_PART = "customXml/itemProps1.xml"
PROPS_RELS = "customXml/_rels/item1.xml.rels"
DOC_RELS = "word/_rels/document.xml.rels"

_CUSTOM_XML_REL = ("http://schemas.openxmlformats.org/officeDocument/2006/"
                   "relationships/customXml")
_PROPS_REL = ("http://schemas.openxmlformats.org/officeDocument/2006/"
              "relationships/customXmlProps")
_PROPS_CT = "application/vnd.openxmlformats-officedocument.customXmlProperties+xml"

# Word's field locale. 1033 is en-US, which is what every reference manager writes and what
# the style resolver expects; a missing or unknown value makes Word render the field code.
LCID = "1033"

_ORDERED = ["Tag", "SourceType", "Guid", "Author", "Title", "JournalName", "Year",
            "Volume", "Issue", "Pages", "DOI", "RefOrder"]


# ------------------------------------------------------------------ the store

def _sources_root(docx):
    """The `b:Sources` element, or None when the document has no store yet."""
    data = docx.payload.get(SOURCES_PART)
    if data is None:
        return None
    root = etree.fromstring(data)
    if not root.tag.endswith("}Sources"):
        raise EditRefused(f"{SOURCES_PART} is not a bibliography store; its root is {root.tag}")
    return root


def ensure_store(docx):
    """Create the four package pieces if absent, and return the `b:Sources` element."""
    root = _sources_root(docx)
    if root is not None:
        return root
    root = etree.Element(B + "Sources", nsmap={"b": BIB_NS, None: BIB_NS})
    root.set("SelectedStyle", "")
    root.set("StyleName", "APA")
    root.set("Version", "6")
    docx.add_part(SOURCES_PART, _ser(root))

    props = etree.Element(DS + "datastoreItem",
                          nsmap={"ds": "http://schemas.openxmlformats.org/officeDocument/"
                                       "2006/customXml"})
    props.set(DS + "itemID", "{" + str(uuid.uuid5(uuid.NAMESPACE_URL,
                                                  "proj_ml_snrna/manuscript")).upper() + "}")
    refs = etree.SubElement(props, DS + "schemaRefs")
    etree.SubElement(refs, DS + "schemaRef").set(DS + "uri", BIB_NS)
    docx.add_part(PROPS_PART, _ser(props), content_type=_PROPS_CT)

    rels = etree.Element("{http://schemas.openxmlformats.org/package/2006/relationships}"
                         "Relationships",
                         nsmap={None: "http://schemas.openxmlformats.org/package/2006/"
                                      "relationships"})
    docx.add_part(PROPS_RELS, _ser(rels))
    docx._add_relationship(PROPS_RELS, _PROPS_REL, "itemProps1.xml")
    docx._add_relationship(DOC_RELS, _CUSTOM_XML_REL, "../customXml/item1.xml")
    return _sources_root(docx)


def _ser(node) -> bytes:
    return etree.tostring(node, xml_declaration=True, encoding="UTF-8", standalone=True)


def sources(docx) -> list[dict]:
    """Every stored record as a flat dict, in document order."""
    root = _sources_root(docx)
    if root is None:
        return []
    out = []
    for src in root.iter(B + "Source"):
        rec = {}
        for field in _ORDERED:
            if field == "Author":
                rec["authors"] = [(p.findtext(B + "Last") or "", p.findtext(B + "First") or "")
                                  for p in src.iter(B + "Person")]
                continue
            v = src.findtext(B + field)
            if v is not None:
                rec[field] = v
        out.append(rec)
    return out


def add_source(docx, rec: dict) -> str:
    """Append one record. Refuses a duplicate tag or DOI rather than storing two of a paper."""
    root = ensure_store(docx)
    tag = rec["Tag"]
    have = sources(docx)
    for existing in have:
        if existing.get("Tag") == tag:
            raise EditRefused(f"tag {tag!r} is already in the bibliography")
        if rec.get("DOI") and existing.get("DOI", "").lower() == rec["DOI"].lower():
            raise EditRefused(f"DOI {rec['DOI']} is already stored under tag "
                              f"{existing.get('Tag')!r}")
    src = etree.SubElement(root, B + "Source")
    for field in _ORDERED:
        if field == "Author":
            if not rec.get("authors"):
                continue
            outer = etree.SubElement(src, B + "Author")
            inner = etree.SubElement(outer, B + "Author")
            names = etree.SubElement(inner, B + "NameList")
            for last, first in rec["authors"]:
                person = etree.SubElement(names, B + "Person")
                etree.SubElement(person, B + "Last").text = last
                etree.SubElement(person, B + "First").text = first
            continue
        if field == "Guid":
            etree.SubElement(src, B + "Guid").text = (
                "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, "bib/" + tag)).upper() + "}")
            continue
        if field == "RefOrder":
            etree.SubElement(src, B + "RefOrder").text = str(len(have) + 1)
            continue
        v = rec.get(field)
        if v:
            etree.SubElement(src, B + field).text = str(v)
    docx.replace_part(SOURCES_PART, _ser(root))
    return tag


def remove_source(docx, tag: str) -> str:
    """Delete one record from the store. Refuses if the document still cites it.

    A reference can stop being needed: a claim is rewritten, or the citation moves to the paper
    that actually supports it. CIT-2 then refuses every save until the record goes, and without
    this the only ways out were to leave a wrong citation standing or to hand-edit the package.
    """
    root = _sources_root(docx)
    if root is None:
        raise EditRefused("this document has no bibliography store")
    if tag in docx.citation_tags():
        raise EditRefused(f"{tag!r} is still cited in the document; move or remove the citation "
                          f"field before deleting its record")
    for src in root.iter(B + "Source"):
        if src.findtext(B + "Tag") == tag:
            root.remove(src)
            docx.replace_part(SOURCES_PART, _ser(root))
            return tag
    raise EditRefused(f"no record tagged {tag!r} in the bibliography")


# ------------------------------------------------------------------ Crossref

_UA = {"User-Agent": "proj_ml_snrna manuscript build (mailto:hong.joonhwan@gmail.com)"}


def _datacite(doi: str, timeout: int) -> dict:
    """DataCite metadata, mapped onto the Crossref shape this module already consumes.

    arXiv mints its DOIs under the 10.48550 prefix with DataCite, and Crossref returns 404 for
    every one of them. Without this an ML reference could not enter the bibliography at all,
    which on a paper that cites Captum and integrated gradients is most of the methods column.
    """
    url = "https://api.datacite.org/dois/" + urllib.parse.quote(doi.strip(), safe="")
    with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=timeout) as r:
        a = json.load(r)["data"]["attributes"]
    titles = a.get("titles") or [{}]
    return {
        "type": "posted-content",
        "DOI": a.get("doi", doi),
        "title": [titles[0].get("title", "")],
        "container-title": [],
        "publisher": a.get("publisher", ""),
        "issued": {"date-parts": [[a.get("publicationYear")]]},
        "author": [{"family": c.get("familyName") or c.get("name", ""),
                    "given": c.get("givenName", "")}
                   for c in a.get("creators", []) if c.get("familyName") or c.get("name")],
    }


def record_from_doi(doi: str, tag: str | None = None, timeout: int = 30) -> dict:
    """Registered metadata for `doi`, as a store record. Raises if the DOI does not resolve."""
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi.strip(), safe="")
    req = urllib.request.Request(url, headers=_UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.load(r)["message"]
    except urllib.error.HTTPError as e:
        try:
            msg = _datacite(doi, timeout)
        except Exception:                                               # noqa: BLE001
            raise EditRefused(f"neither Crossref nor DataCite has a record for {doi!r} "
                              f"(Crossref returned {e.code}), so this DOI does not resolve to a "
                              f"registered work and no record was created") from e
    except Exception as e:                                              # noqa: BLE001
        raise EditRefused(f"could not reach Crossref for {doi!r} ({e}); refusing to write a "
                          f"reference from memory") from e

    # A consortium author is registered under `name` with no `family`, so filtering on `family`
    # alone drops it. ADNI and PsychAD both require that credit in the author line.
    authors = [(a["family"], a.get("given", "")) if a.get("family")
               else (_clean(a.get("name", "")), "")
               for a in msg.get("author", [])]
    authors = [a for a in authors if a[0]]
    parts = (msg.get("issued", {}).get("date-parts") or [[None]])[0]
    year = str(parts[0]) if parts and parts[0] else ""
    kind = {"journal-article": "JournalArticle", "posted-content": "InternetSite",
            "book-chapter": "BookSection", "proceedings-article": "ConferenceProceedings"}
    if not tag:
        first = authors[0][0].lower() if authors else re.sub(r"\W", "", doi)[-8:]
        tag = re.sub(r"\W", "", first) + year
    container = msg.get("container-title") or []
    return {
        "Tag": tag,
        "SourceType": kind.get(msg.get("type", ""), "JournalArticle"),
        "authors": [(_clean(last), _clean(first)) for last, first in authors],
        "Title": _clean((msg.get("title") or [""])[0]),
        "JournalName": _clean(container[0] if container else _preprint_server(msg)),
        "Year": year,
        "Volume": msg.get("volume", ""),
        "Issue": msg.get("issue", ""),
        "Pages": msg.get("page", "") or msg.get("article-number", ""),
        "DOI": msg.get("DOI", doi).strip(),
    }


def _clean(s: str) -> str:
    """Crossref metadata as plain text.

    Registered titles carry publisher markup and pretty-printing whitespace, and container
    names carry HTML entities. Taken verbatim, MapMyCells arrived as `<i>MapMyCells:</i>` on
    one line and its subtitle on the next, and Alzheimer's Research & Therapy arrived with
    `&amp;`. Both would have shipped into the reference list exactly as written.
    """
    import html
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def _preprint_server(msg) -> str:
    inst = msg.get("institution") or []
    if isinstance(inst, list) and inst and isinstance(inst[0], dict):
        return inst[0].get("name", "")
    return msg.get("publisher", "")


def display_text(rec: dict) -> str:
    """What the field shows until Word refreshes it: author-year, in the sibling's convention."""
    a = rec.get("authors") or []
    year = rec.get("Year", "n.d.")
    if not a:
        return f"({rec.get('Tag', '?')}, {year})"
    if len(a) == 1:
        return f"({a[0][0]}, {year})"
    if len(a) == 2:
        return f"({a[0][0]} & {a[1][0]}, {year})"
    return f"({a[0][0]} et al., {year})"


# ------------------------------------------------------------------ the field

def _field(tags: list[str], shown: str):
    """One `w:sdt` citation field naming `tags`, with `shown` as its cached result."""
    sdt = etree.Element(W + "sdt")
    pr = etree.SubElement(sdt, W + "sdtPr")
    etree.SubElement(pr, W + "id").set(W + "val", str(
        800000000 + int(uuid.uuid5(uuid.NAMESPACE_URL, "|".join(tags)).int % 90000000)))
    etree.SubElement(pr, W + "citation")
    content = etree.SubElement(sdt, W + "sdtContent")

    def run(child):
        r = etree.SubElement(content, W + "r")
        r.append(child)
        return r

    run(_fld("begin"))
    instr = etree.Element(W + "instrText")
    instr.set(SP, "preserve")
    extra = "".join(f" \\m {t}" for t in tags[1:])
    instr.text = f" CITATION {tags[0]}{extra} \\l {LCID} "
    run(instr)
    run(_fld("separate"))
    t = etree.Element(W + "t")
    t.text = shown
    t.set(SP, "preserve")
    run(t)
    run(_fld("end"))
    return sdt


def _fld(kind: str):
    e = etree.Element(W + "fldChar")
    e.set(W + "fldCharType", kind)
    return e


def cite_after(docx, para_index: int, anchor: str, tags: list[str], shown: str) -> dict:
    """Insert a citation field immediately after `anchor` inside one paragraph.

    Refuses on absence, on ambiguity, and when the anchor is split across runs, for the same
    reason `edit` and `hyperlink_span` do: a text match that crosses a formatting boundary
    cannot be relocated without restyling what it touches.
    """
    if not (0 <= para_index < len(docx.paras)):
        raise EditRefused(f"no paragraph at index {para_index}")
    p = docx.paras[para_index]
    n = _text(p).count(anchor)
    if n != 1:
        raise EditRefused(f"{anchor!r} occurs {n} times in paragraph {para_index}; a citation "
                          f"needs exactly one occurrence")
    hit = next((t for t in p.iter(W + "t") if anchor in (t.text or "")), None)
    if hit is None:
        raise EditRefused(f"{anchor!r} spans more than one run in paragraph {para_index}; "
                          f"narrow it to a span inside a single run")
    # A citation must not land inside a word. An anchor ending mid-word splits it around the
    # field, so the prose reads "accumulate (Siletti, 2023) s in most ageing brains" and the
    # checked text keeps the separator where the word was. Nothing refused this.
    i_end = _text(p).index(anchor) + len(anchor)
    whole = _text(p)
    if anchor[-1:].isalnum() and i_end < len(whole) and whole[i_end].isalnum():
        raise EditRefused(f"anchor {anchor[-24:]!r} ends inside the word "
                          f"{anchor.split()[-1] + whole[i_end:].split()[0]!r}; extend it to a "
                          f"word boundary so the citation does not split the word")
    known = docx.bibliography()
    missing = [t for t in tags if t not in known]
    if missing:
        raise EditRefused(f"no bibliography record for {', '.join(missing)}; add the source "
                          f"before citing it")

    run = next(a for a in hit.iterancestors() if a.tag == W + "r")
    parent, at = run.getparent(), list(run.getparent()).index(run)
    s = hit.text
    # Split after the anchor's last NON-SPACE character, so trailing space stays with the text
    # that follows. Consuming it put the field between the space and the next word instead,
    # giving "is common (Siletti et al., 2023)in the ageing brain".
    i = s.index(anchor) + len(anchor.rstrip())
    before, after = s[:i], s[i:]

    def clone(text):
        r = deepcopy(run)
        for old in list(r.iter(W + "t")):
            old.getparent().remove(old)
        nt = etree.SubElement(r, W + "t")
        nt.text = text
        nt.set(SP, "preserve")
        return r

    # A separating space, in its own run, when the anchor does not already end in one. Without
    # it the field renders flush against the preceding word, as "subclusters(Castanho, 2025)",
    # in every citation at once. Word's own citation insertion writes the same separate run.
    gap = [] if (not before or before.endswith(" ")) else [clone(" ")]
    pieces = ([clone(before)] if before else []) + gap + [_field(tags, shown)]
    pieces += [clone(after)] if after else []
    parent.remove(run)
    for k, node in enumerate(pieces):
        parent.insert(at + k, node)
    docx.paras = list(docx.doc.iter(W + "p"))
    return {"para": para_index, "tags": tags, "shown": shown}


# ------------------------------------------------------------------ RIS export

_RIS_TYPE = {"JournalArticle": "JOUR", "InternetSite": "UNPB", "BookSection": "CHAP",
             "ConferenceProceedings": "CONF", "Book": "BOOK", "Report": "RPRT"}


def to_ris(recs: list[dict]) -> str:
    """RIS text for the whole store, in the field order EndNote and Zotero both import."""
    out = []
    for rec in recs:
        lines = [f"TY  - {_RIS_TYPE.get(rec.get('SourceType', ''), 'JOUR')}"]
        for last, first in rec.get("authors", []):
            lines.append(f"AU  - {last}, {first}" if first else f"AU  - {last}")
        for key, tag in (("Title", "TI"), ("JournalName", "JO"), ("Year", "PY"),
                         ("Volume", "VL"), ("Issue", "IS"), ("Pages", "SP"), ("DOI", "DO")):
            if rec.get(key):
                lines.append(f"{tag}  - {rec[key]}")
        lines.append(f"ID  - {rec['Tag']}")
        lines.append("ER  - ")
        out.append("\n".join(lines))
    return "\n\n".join(out) + ("\n" if out else "")


def export_ris(docx, path) -> int:
    """Write `references.ris` from the store. Returns the record count."""
    recs = sources(docx)
    path.write_text(to_ris(recs), encoding="utf-8")
    return len(recs)
