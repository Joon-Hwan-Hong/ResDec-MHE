"""Stage/apply the approved six-figure biological revision against the current author master.

Paragraph-local composition preserves author styles and all existing native controls.
An explicit citation allowlist appends verified metadata without rewriting old sources.
Application accepts only the independently reviewed package and protects the baseline
again at backup time. This script performs reporting edits, never scientific fitting.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from apply_author_review_20261004 import native, xml
from apply_biological_story_20261005 import caption_format, composed, refresh
from citations import SOURCES_PART, B, _field, add_source, export_ris, sources
from docx_lib import Docx, EditRefused, W, _text
from docx_validate import validate
from edit_gate import findings, preview
from review import review

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE = "1f41a4c6cd4c7e6ed801a441a6731c7f46ce1cfa54a3b039ac008e03b3b97d70"
RIS_BASELINE = "6f20605e5c6c194e3b4f3d886e45bb99fc6730bc63e3db136176758dd817ca9e"
WORK = ROOT / ".scratchpad/six_figure_revision_20261006/native"
NEW_TOKEN = re.compile(r"\{\{NEWCIT:([A-Za-z0-9_]+)\}\}")
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"


def fresh_para_id(doc, paragraph):
    """A copied paragraph takes the lowest unused valid w14:paraId (Word requires them unique)."""
    if paragraph.get(W14 + "paraId") is None:
        return
    occupied = {int(n.get(W14 + "paraId"), 16) for n in doc.doc.iter() if n.get(W14 + "paraId") is not None}
    value = next(v for v in range(1, 0x80000000) if v not in occupied)
    paragraph.set(W14 + "paraId", f"{value:08X}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_bytes(path, content):
    """Replace a complete file atomically in its own filesystem directory."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".reviewer-revision-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != content:
            raise EditRefused(
                "Paired-file temporary bytes differ from reviewed content"
            )
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ReviewedMaster(Docx):
    def backup(self):
        if sha(self.path) != BASELINE:
            raise EditRefused("Author master changed at the replacement boundary")
        path = super().backup()
        if sha(path) != BASELINE:
            raise EditRefused("Native backup differs from the frozen author master")
        return path


def store_nodes(payload):
    return [
        etree.tostring(n, method="c14n", exclusive=True)
        for n in etree.fromstring(payload).findall(B + "Source")
    ]


def format_gene_symbols(paragraph):
    """Italicize newly introduced human gene symbols outside native fields."""
    pattern = re.compile(
        r"\b(?:SHISA6|HES4|GRM8|PVALB|VIP|LAMP5|LHX6|CHODL|SLC17A7|GAD1|PLP1|HLA-DQA2|HLA-DRB5|HLA-DQB1)\b"
    )
    for run in list(paragraph.findall(W + "r")):
        text = _text(run)
        if not pattern.search(text):
            continue
        cuts = {0, len(text)}
        spans = [(m.start(), m.end()) for m in pattern.finditer(text)]
        for a, b in spans:
            cuts.update((a, b))
        points = sorted(cuts)
        for a, b in itertools.pairwise(points):
            replacement = copy.deepcopy(run)
            for child in list(replacement):
                if child.tag != W + "rPr":
                    replacement.remove(child)
            properties = replacement.find(W + "rPr")
            if properties is None:
                properties = etree.SubElement(replacement, W + "rPr")
            if (a, b) in spans and properties.find(W + "i") is None:
                etree.SubElement(properties, W + "i")
            t = etree.SubElement(replacement, W + "t")
            t.text = text[a:b]
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            run.addprevious(replacement)
        paragraph.remove(run)


def format_scientific_powers(paragraph):
    """Keep powers of ten raised when composing prose around native controls."""
    pattern = re.compile(r"\d+(?:\.\d+)?\s*[×x]\s*10([−-]\d+)\b")
    for run in list(paragraph.findall(W + "r")):
        text = _text(run)
        spans = [(m.start(1), m.end(1)) for m in pattern.finditer(text)]
        if not spans:
            continue
        cuts = {0, len(text), *[value for span in spans for value in span]}
        for a, b in itertools.pairwise(sorted(cuts)):
            replacement = copy.deepcopy(run)
            for child in list(replacement):
                if child.tag != W + "rPr":
                    replacement.remove(child)
            properties = replacement.find(W + "rPr")
            if properties is None:
                properties = etree.SubElement(replacement, W + "rPr")
            if (a, b) in spans:
                vertical = properties.find(W + "vertAlign")
                if vertical is None:
                    vertical = etree.SubElement(properties, W + "vertAlign")
                vertical.set(W + "val", "superscript")
            t = etree.SubElement(replacement, W + "t")
            t.text = text[a:b]
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            run.addprevious(replacement)
        paragraph.remove(run)


def assemble(spec, manifest):
    if sha(MASTER) != BASELINE:
        raise EditRefused("Incoming master changed; reground current anchors")
    doc = ReviewedMaster(MASTER)
    original_payload = dict(doc.payload)
    original = list(doc.paras)
    protected = native(doc)
    front = [xml(p) for p in original[1:13]]
    pool = {
        (i, j): copy.deepcopy(sdt)
        for i, p in enumerate(original)
        for j, sdt in enumerate(p.iter(W + "sdt"))
        if sdt.find(W + "sdtPr/" + W + "citation") is not None
    }
    expected_new = {}
    for i, entry in enumerate(spec.get("new_citations", [])):
        record = json.loads((ROOT / entry["metadata_path"]).read_text())
        if sha(ROOT / entry["metadata_path"]) != entry["metadata_sha256"]:
            raise EditRefused("Registered citation metadata changed")
        tag = add_source(doc, record)
        pool[(9999, i)] = _field([tag], entry["shown"])
        expected_new[entry["key"]] = (i, tag)

    used_new = Counter()

    def text_with_native_tokens(text):
        def replace(match):
            if match[1] not in expected_new:
                raise EditRefused(f"Unregistered new citation {match[1]}")
            i, _ = expected_new[match[1]]
            used_new[match[1]] += 1
            return "{{CIT:9999:" + str(i) + "}}"

        return NEW_TOKEN.sub(replace, text)

    for identity, text in spec.get("revisions", {}).items():
        p = original[int(identity)]
        composed(p, text_with_native_tokens(text), pool)
        format_gene_symbols(p)
        format_scientific_powers(p)
    inserted = []
    for entry in spec.get("insertions", []):
        anchor = original[entry["after"]]
        if anchor.getparent().tag != W + "body":
            raise EditRefused("New prose anchor must be a top-level paragraph")
        p = copy.deepcopy(original[entry.get("template", entry["after"])])
        composed(p, text_with_native_tokens(entry["text"]), pool)
        anchor.addnext(p)
        fresh_para_id(doc, p)
        format_gene_symbols(p)
        format_scientific_powers(p)
        inserted.append(entry["key"])
    for identity in spec.get("deletions", []):
        index = int(identity["paragraph"] if isinstance(identity, dict) else identity)
        node = original[index]
        if list(node.iter(W + "sdt")) or list(node.iter(W + "hyperlink")):
            raise EditRefused("Deletion contains protected native content")
        node.getparent().remove(node)
    for entry in spec.get("moves", []):
        node, anchor = original[entry["paragraph"]], original[entry["after"]]
        if node.getparent().tag != W + "body" or anchor.getparent().tag != W + "body":
            raise EditRefused("Paragraph moves require top-level native anchors")
        anchor.addnext(node)
    refresh(doc)
    for record in manifest["figures"]:
        path = ROOT / record["path"]
        if sha(path) != record["sha256"]:
            raise EditRefused(f"Figure changed after source contract: {record['key']}")
        p = original[record["caption_paragraph"]]
        if len(record["caption"].split()) > 260:
            raise EditRefused("Figure caption exceeds 260-word ceiling")
        composed(p, record["caption"], pool)
        format_gene_symbols(p)
        caption_format(p)
        image = original[record["image_paragraph"]]
        doc.insert_image(doc.paras.index(image), path, width_in=6.5, name=record["key"])
    refresh(doc)
    for p in doc.paras:
        if _text(p).startswith("Supplementary Table "):
            caption_format(p)
    current = native(doc)
    for key in ("bibliography", "noncitation_sdts", "math", "hyperlinks"):
        if protected[key] != current[key]:
            raise EditRefused(f"Protected native content changed: {key}")
    if protected["citations"] - current["citations"]:
        raise EditRefused("An existing native citation was removed or changed")
    additions = current["citations"] - protected["citations"]
    if sum(additions.values()) != len(expected_new):
        raise EditRefused("Native citation additions differ from explicit allowlist")
    if used_new != Counter({key: 1 for key in expected_new}):
        raise EditRefused("Each new citation must be used exactly once")
    for _, tag in expected_new.values():
        if (
            sum(
                1
                for n in doc.doc.iter(W + "instrText")
                if re.search(r"\bCITATION\s+" + re.escape(tag) + r"\b", n.text or "")
            )
            != 1
        ):
            raise EditRefused("New native field binding is not unique")
    old_sources = store_nodes(protected["sources"])
    new_sources = store_nodes(current["sources"])
    if new_sources[: len(old_sources)] != old_sources:
        raise EditRefused("An existing bibliography source object changed")
    if len(new_sources) != len(old_sources) + len(expected_new):
        raise EditRefused("Source additions differ from the allowlist")
    for part, payload in doc.payload.items():
        if (
            part.startswith("customXml/")
            and part != SOURCES_PART
            and payload != original_payload[part]
        ):
            raise EditRefused("Unrelated custom XML changed")
    if front != [xml(p) for p in doc.paras[1:13]]:
        raise EditRefused("Author front matter changed")
    return doc, {
        "baseline": BASELINE,
        "existing_citations_preserved": sum(protected["citations"].values()),
        "native_citations": sum(current["citations"].values()),
        "source_count": len(sources(doc)),
        "old_source_objects_exact": True,
        "new_source_tags": [x[1] for x in expected_new.values()],
        "equations": len(current["math"]),
        "hyperlinks": len(current["hyperlinks"]),
        "revised_paragraphs": sorted(map(int, spec.get("revisions", {}))),
        "insertions": inserted,
        "moves": spec.get("moves", []),
        "figures": len(manifest["figures"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    spec, manifest = (
        json.loads(args.spec.read_text()),
        json.loads(args.manifest.read_text()),
    )
    original_text = {i: _text(p) for i, p in enumerate(Docx(MASTER).paras)}
    doc, audit = assemble(spec, manifest)
    # Composition can move/insert native paragraphs. Compare actual sentence
    # identities without treating changed paragraph indices as style changes.
    before = Counter(
        (rule, sentence) for _, rule, sentence in findings(original_text).elements()
    )
    after = Counter(
        (rule, sentence)
        for _, rule, sentence in findings(
            {i: _text(p) for i, p in enumerate(doc.paras)}
        ).elements()
    )
    audit["actual_style_delta"] = {
        "removed": list((before - after).elements()),
        "introduced": list((after - before).elements()),
    }
    if not preview(doc, [], MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Edit gate refused the composed candidate")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "number_ledger.json").write_bytes(
        (MASTER.parent / "number_ledger.json").read_bytes()
    )
    export_ris(doc, WORK / "references.ris")
    if args.apply_reviewed:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("Reviewed candidate hash changed")
        reviewed = Docx(args.apply_reviewed)
        if etree.tostring(doc.doc) != etree.tostring(reviewed.doc):
            raise EditRefused("Reviewed document differs from source/spec assembly")
        if doc.payload != reviewed.payload:
            # document.xml is serialized by save; compare its parsed tree above.
            for part in doc.payload.keys() | reviewed.payload.keys():
                if part != "word/document.xml" and doc.payload.get(
                    part
                ) != reviewed.payload.get(part):
                    raise EditRefused(
                        f"Reviewed non-document package part differs: {part}"
                    )
        if validate(reviewed.path) or any(
            f.severity == "REFUSE" for f in review(reviewed.path)
        ):
            raise EditRefused("Reviewed candidate failed package/reader checks")
        doc.doc, doc.paras, doc.payload, doc.infos = (
            reviewed.doc,
            reviewed.paras,
            reviewed.payload,
            reviewed.infos,
        )
        ris = MASTER.parent / "references.ris"
        original_ris = ris.read_bytes()
        if sha(MASTER) != BASELINE or sha(ris) != RIS_BASELINE:
            raise EditRefused("Master or author RIS changed before paired application")
        ris_backup = WORK / ("references.incoming." + RIS_BASELINE[:16] + ".ris")
        atomic_bytes(ris_backup, original_ris)
        if sha(ris_backup) != RIS_BASELINE:
            raise EditRefused(
                "Verified RIS backup differs from incoming author content"
            )
        revised_ris = (WORK / "references.ris").read_bytes()
        ris_replaced = False
        try:
            # The second checks protect the write boundary after backup creation.
            if sha(MASTER) != BASELINE or sha(ris) != RIS_BASELINE:
                raise EditRefused(
                    "An author deliverable changed at the paired write boundary"
                )
            atomic_bytes(ris, revised_ris)
            ris_replaced = True
            doc.save()
        except Exception:
            if (
                ris_replaced
                and sha(MASTER) == BASELINE
                and ris.read_bytes() == revised_ris
            ):
                atomic_bytes(ris, original_ris)
            raise
        if Docx(MASTER).payload != reviewed.payload:
            raise EditRefused(
                "Saved master differs from the independently reviewed package"
            )
        audit.update(
            saved_master_sha256=sha(MASTER),
            saved_payload_exact=True,
            saved_ris_sha256=sha(ris),
            incoming_ris_backup=str(ris_backup),
        )
    else:
        path = WORK / "manuscript.docx"
        doc.save(path)
        audit.update(candidate=str(path), candidate_sha256=sha(path))
    audit.update(spec_sha256=sha(args.spec), manifest_sha256=sha(args.manifest))
    (WORK / "revision_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (WORK / "manuscript_reader.txt").write_text(doc.text() + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
