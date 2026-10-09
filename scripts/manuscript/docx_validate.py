#!/usr/bin/env python
"""Structural invariants a .docx must satisfy before Word will open it without complaint.

WHY THIS EXISTS, precisely. Deleting the template's placeholder paragraphs removed the four
`w:p` elements that lived INSIDE a table's four cells, leaving the table standing with empty
cells. A `w:tc` must contain at least one block-level child, so Word refused the file with
"Word found unreadable content" and named table properties as the cause. Every check the
harness had at that moment passed: the extracted text was correct, the style check was clean,
the number check was clean, and the zip round trip was byte-perfect on every member that
should not have changed.

That is the lesson worth encoding. The text being right says nothing about the document being
valid, so the checks that read text cannot stand in for a check that reads structure. These
run on the XML and they run before every save.

They are deliberately narrow: each one states an invariant that, when violated, has a known
Word-visible consequence. This is not a schema validator and does not pretend to be one.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"
CT = "{http://schemas.openxmlformats.org/package/2006/content-types}"
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


def opc_name_key(name: str) -> str:
    """OPC names compare without ASCII case, even on a case-sensitive filesystem."""
    return name.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                       "abcdefghijklmnopqrstuvwxyz"))


def check_package_names(zf: zipfile.ZipFile) -> list[str]:
    """Reject ambiguous ZIP members and content-type declarations before Word sees them.

    A historical figure_s2.png survived beside the active figure_S2.png. ZIP and
    LibreOffice accepted it; Word reported unreadable content. OPC part names and
    content-type overrides are case-insensitive (ECMA-376 Part 2, 7.2.3.5).
    """
    bad = []
    names = defaultdict(list)
    for name in zf.namelist():
        if not name.endswith("/"):
            names[opc_name_key(name)].append(name)
    for group in names.values():
        if len(group) > 1:
            bad.append(f"OPC package names collide ignoring ASCII case: {group!r}")
    if "[Content_Types].xml" in zf.namelist():
        root = etree.fromstring(zf.read("[Content_Types].xml"))
        for tag, attr in (("Override", "PartName"), ("Default", "Extension")):
            declarations = defaultdict(list)
            for node in root.iter(CT + tag):
                name = node.get(attr)
                if name is not None:
                    declarations[opc_name_key(name)].append(name)
            for group in declarations.values():
                if len(group) > 1:
                    bad.append(f"content-type {tag} declarations collide ignoring ASCII "
                               f"case: {group!r}")
    return bad


def _exclusive_alternatives(first, second) -> bool:
    """Sibling Choice/Fallback branches are not simultaneously visible paragraphs."""
    def branches(node):
        return {parent.getparent(): parent for parent in node.iterancestors()
                if parent.tag in {MC + "Choice", MC + "Fallback"}
                and parent.getparent() is not None
                and parent.getparent().tag == MC + "AlternateContent"}
    a, b = branches(first), branches(second)
    return any(a[parent] is not b[parent] for parent in a.keys() & b.keys())


def check_paragraph_ids(root, part: str) -> list[str]:
    """Word paragraph IDs must be valid and unique within a part (MS-DOCX 2.6.2.3)."""
    bad, used = [], defaultdict(list)
    for node in root.iter(W + "p"):
        raw = node.get(W14 + "paraId")
        if raw is None:
            continue
        if not re.fullmatch(r"[0-9A-Fa-f]{8}", raw) or not 0 < int(raw, 16) < 0x80000000:
            bad.append(f"{part} has invalid w14:paraId {raw!r}")
            continue
        value = int(raw, 16)
        if any(not _exclusive_alternatives(prior, node) for prior in used[value]):
            bad.append(f"{part} repeats paragraph w14:paraId {raw!r}")
        used[value].append(node)
    return bad


def _tag(e) -> str:
    return e.tag.split("}")[-1] if isinstance(e.tag, str) else ""


def check_tree(root) -> list[str]:
    """Container invariants. Each empty container below is a file Word will refuse."""
    bad = []
    for cell in root.iter(W + "tc"):
        if not cell.findall(W + "p") and not cell.findall(W + "tbl"):
            bad.append("a table cell holds no paragraph and no nested table, which is the "
                       "shape that produces Word's table-properties error")
    for row in root.iter(W + "tr"):
        if not row.findall(W + "tc"):
            bad.append("a table row holds no cell")
    for tbl in root.iter(W + "tbl"):
        if not tbl.findall(W + "tr"):
            bad.append("a table holds no row")
    body = root.find(W + "body")
    if body is None:
        bad.append("the document has no w:body")
    elif len(body) and _tag(body[-1]) != "sectPr":
        bad.append(f"the body ends with {_tag(body[-1])!r} rather than w:sectPr, so the "
                   "document has no final section properties")
    for p in root.iter(W + "p"):
        kids = [_tag(k) for k in p]
        if kids and kids[0] != "pPr" and "pPr" in kids:
            bad.append("a paragraph carries w:pPr somewhere other than first, where the "
                       "schema requires it")
    return bad


def check_references(zf: zipfile.ZipFile, part: str) -> list[str]:
    """Every r:id used by a part must be declared in that part's own .rels."""
    bad = []
    rels_name = f"{Path(part).parent}/_rels/{Path(part).name}.rels"
    declared = set()
    if rels_name in zf.namelist():
        for rel in etree.fromstring(zf.read(rels_name)).iter(PR + "Relationship"):
            declared.add(rel.get("Id"))
    root = etree.fromstring(zf.read(part))
    used = {e.get(R + "id") or e.get(R + "embed") for e in root.iter()} - {None}
    for rid in sorted(used - declared):
        bad.append(f"{part} references relationship {rid!r} that its .rels does not declare")
    return bad


def check_notes(zf: zipfile.ZipFile) -> list[str]:
    """A footnote or endnote reference must point at a note that exists."""
    bad = []
    for kind, part in (("footnote", "word/footnotes.xml"), ("endnote", "word/endnotes.xml")):
        names = zf.namelist()
        ids = set()
        if part in names:
            root = etree.fromstring(zf.read(part))
            ids = {n.get(W + "id") for n in root.iter(W + kind)}
        doc = etree.fromstring(zf.read("word/document.xml"))
        used = {n.get(W + "id") for n in doc.iter(W + f"{kind}Reference")}
        for i in sorted(used - ids):
            bad.append(f"document.xml references {kind} {i!r} which {part} does not define")
    return bad


def validate(path: Path) -> list[str]:
    problems = []
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        return [f"not a readable zip: {e}"]
    with zf:
        if "word/document.xml" not in zf.namelist():
            return ["the package has no word/document.xml"]
        if "[Content_Types].xml" not in zf.namelist():
            problems.append("the package has no [Content_Types].xml")
        for part in [n for n in zf.namelist() if n.endswith(".xml") or n.endswith(".rels")]:
            try:
                etree.fromstring(zf.read(part))
            except etree.XMLSyntaxError as e:
                problems.append(f"{part} is not well-formed XML: {e}")
        if problems:
            return problems
        problems += check_package_names(zf)
        for part in [n for n in zf.namelist() if n.startswith("word/") and n.endswith(".xml")]:
            problems += check_paragraph_ids(etree.fromstring(zf.read(part)), part)
        problems += check_tree(etree.fromstring(zf.read("word/document.xml")))
        problems += check_references(zf, "word/document.xml")
        problems += check_notes(zf)
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path, nargs="+")
    a = ap.parse_args()
    rc = 0
    for p in a.docx:
        problems = validate(p)
        if problems:
            rc = 1
            print(f"[INVALID] {p}")
            for x in problems:
                print(f"    {x}")
        else:
            print(f"[ok] {p}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
