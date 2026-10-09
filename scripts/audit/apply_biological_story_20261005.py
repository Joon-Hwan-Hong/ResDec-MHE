"""Build and apply a reviewed biological-story revision through native Word guards.

The specification names incoming paragraphs and native citation controls explicitly.
Existing native elements are moved; ordinary prose is composed around preserved
citation controls. The original author front matter, bibliography, source store,
equations and data-access hyperlinks remain protected.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from apply_author_review_20261004 import native, rewrite_plain, xml
from docx_lib import Docx, EditRefused, W, _text
from docx_validate import validate
from edit_gate import preview
from review import review

MASTER = ROOT / "docs/manuscript/manuscript.docx"
WORK = ROOT / ".scratchpad/biological_story_20261005"
BASELINE = "723f41013ecfa6b85a96d85632ad3b6c5d6c0135797613e58d2a8da6942389e4"
TOKEN = re.compile(r"\{\{CIT:(\d+):(\d+)\}\}")
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReviewedMaster(Docx):
    def backup(self):
        if sha(self.path) != BASELINE:
            raise EditRefused("Author source changed at the native replacement boundary")
        saved = super().backup()
        if sha(saved) != BASELINE:
            raise EditRefused("Native backup does not match the protected author source")
        return saved


def refresh(doc):
    doc.paras = list(doc.doc.iter(W + "p"))


def composed(node, text, citation_pool):
    """Compose ordinary runs around exact, explicitly selected native controls."""
    if list(node.iter(M + "oMath")) or list(node.iter(W + "hyperlink")):
        raise EditRefused("Equations and access hyperlinks require span-local edits")
    template = copy.deepcopy(node)
    for control in list(template.iter(W + "sdt")):
        control.getparent().remove(control)
    for child in list(node):
        if child.tag != W + "pPr":
            node.remove(child)
    position = 0
    used = []
    for match in TOKEN.finditer(text):
        piece = copy.deepcopy(template)
        rewrite_plain(piece, text[position:match.start()])
        node.extend(child for child in piece if child.tag != W + "pPr")
        key = (int(match[1]), int(match[2]))
        if key not in citation_pool:
            raise EditRefused(f"Unknown native citation token {key}")
        node.append(copy.deepcopy(citation_pool[key]))
        used.append(key)
        position = match.end()
    piece = copy.deepcopy(template)
    rewrite_plain(piece, text[position:])
    node.extend(child for child in piece if child.tag != W + "pPr")
    return used


def callouts(doc, mapping):
    """Apply explicit old-reference replacements in prose, excluding field caches."""
    if not mapping:
        return
    pattern = re.compile("|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    for paragraph in list(doc.paras):
        text = _text(paragraph)
        if not text or list(paragraph.iter(W + "drawing")):
            continue
        if text.startswith(("Figure ", "Supplementary Figure ", "Supplementary Table ")):
            continue
        matches = list(pattern.finditer(text))
        for match in reversed(matches):
            old, new = match[0], mapping[match[0]]
            if old != new:
                doc.edit(doc.paras.index(paragraph), old, new, allow_restyle=True)


def caption_format(node):
    pp = node.find(W + "pPr")
    if pp is None:
        pp = etree.SubElement(node, W + "pPr")
    ind = pp.find(W + "ind")
    if ind is None:
        ind = etree.SubElement(pp, W + "ind")
    ind.set(W + "firstLine", "0")
    ind.attrib.pop(W + "firstLineChars", None)
    keep = pp.find(W + "keepLines")
    if keep is None:
        keep = etree.SubElement(pp, W + "keepLines")
    keep.set(W + "val", "1")


def assemble(spec, manifest):
    if sha(MASTER) != BASELINE:
        raise EditRefused("Incoming author manuscript changed; reground before editing")
    doc = ReviewedMaster(MASTER)
    originals = list(doc.paras)
    body = doc.doc.find(W + "body")
    original_children = list(body)
    protected = native(doc)
    citation_pool = {(i, j): copy.deepcopy(sdt)
                     for i, paragraph in enumerate(originals)
                     for j, sdt in enumerate(paragraph.iter(W + "sdt"))
                     if sdt.find(W + "sdtPr/" + W + "citation") is not None}
    # Canonical XML must be captured in its original namespace context. A detached
    # deepcopy can serialize different inherited namespaces despite identical content.
    citation_xml = {(i, j): xml(sdt)
                    for i, paragraph in enumerate(originals)
                    for j, sdt in enumerate(paragraph.iter(W + "sdt"))
                    if sdt.find(W + "sdtPr/" + W + "citation") is not None}
    nodes = {str(i): node for i, node in enumerate(originals) if node.getparent() is body}
    for identity, record in spec.get("new_paragraphs", {}).items():
        node = copy.deepcopy(originals[record["template"]])
        for child in list(node):
            if child.tag != W + "pPr":
                node.remove(child)
        if record.get("style"):
            pp = node.find(W + "pPr")
            st = pp.find(W + "pStyle")
            if st is None:
                st = etree.SubElement(pp, W + "pStyle")
            st.set(W + "val", record["style"])
        composed(node, record["text"], citation_pool)
        nodes[identity] = node
    for identity, text in spec.get("revisions", {}).items():
        composed(nodes[identity], text, citation_pool)
    for identity, patches in spec.get("span_edits", {}).items():
        for old, new in patches:
            doc.edit(doc.paras.index(nodes[identity]), old, new, allow_restyle=True)
    used = []
    figure_nodes = {}
    for record in manifest["figures"]:
        key = record["key"]
        image = copy.deepcopy(originals[23])
        caption = copy.deepcopy(originals[24])
        for child in list(image):
            if child.tag != W + "pPr":
                image.remove(child)
        composed(caption, record["caption"], citation_pool)
        if len(record["caption"].split()) > 260:
            raise EditRefused(f"Caption exceeds author ceiling: {key}")
        caption_format(caption)
        figure_nodes[key] = (image, caption)
    order = []
    for identity in spec["body_order"]:
        if identity.startswith("@"):
            if identity[1:] not in figure_nodes:
                raise EditRefused(f"Missing figure contract {identity}")
            order.extend(figure_nodes[identity[1:]])
        else:
            if identity in used:
                raise EditRefused(f"Paragraph used twice: {identity}")
            used.append(identity)
            order.append(nodes[identity])
    # Preserve original nonparagraph bibliography and final section settings.
    order.extend(node for node in original_children if node.tag != W + "p")
    for node in original_children:
        body.remove(node)
    body.extend(order)
    refresh(doc)
    callouts(doc, spec.get("reference_map", {}))
    for record in manifest["figures"]:
        image, _ = figure_nodes[record["key"]]
        path = ROOT / record["path"]
        if sha(path) != record["sha256"]:
            raise EditRefused(f"Figure changed after its contract: {record['key']}")
        doc.insert_image(doc.paras.index(image), path, width_in=6.5, name=record["key"])
    refresh(doc)
    for paragraph in doc.paras:
        if _text(paragraph).startswith("Supplementary Table "):
            caption_format(paragraph)
    current = native(doc)
    for key in ("bibliography", "noncitation_sdts", "math", "hyperlinks", "sources"):
        if protected[key] != current[key]:
            raise EditRefused(f"Protected native content changed: {key}")
    added = current["citations"] - protected["citations"]
    removed = protected["citations"] - current["citations"]
    if added:
        raise EditRefused("A native citation was duplicated or altered")
    if [xml(p) for p in originals[1:13]] != [xml(p) for p in doc.paras[1:13]]:
        raise EditRefused("Author front matter changed")
    removed_ids = [list(key) for key, value in citation_xml.items() if value in removed]
    allowed_removed = spec.get("allowed_removed_citations")
    if allowed_removed is not None and {tuple(x) for x in removed_ids} != {
            tuple(x) for x in allowed_removed}:
        raise EditRefused("Native citation removals differ from the explicit selection map")
    return doc, {"retained_native_citations": sum(current["citations"].values()),
                 "removed_native_citations": removed_ids,
                 "equations": len(current["math"]), "hyperlinks": len(current["hyperlinks"]),
                 "figures": len(manifest["figures"]), "used_incoming_paragraphs": used,
                 "incoming_master_unchanged_at_assembly": sha(MASTER) == BASELINE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    destination = WORK / "candidate"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("number_ledger.json", "references.ris"):
        path = destination / name
        if not path.exists():
            path.symlink_to(MASTER.parent / name)
    spec = json.loads(args.spec.read_text())
    manifest = json.loads(args.manifest.read_text())
    doc, report = assemble(spec, manifest)
    report.update(incoming_sha256=BASELINE, spec_sha256=sha(args.spec),
                  manifest_sha256=sha(args.manifest))
    if not preview(doc, [], MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Edit gate refused the composed candidate")
    candidate = destination / "manuscript.docx"
    if args.apply_reviewed:
        if sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("Reviewed candidate hash changed")
        reviewed = Docx(args.apply_reviewed)
        if etree.tostring(doc.doc) != etree.tostring(reviewed.doc):
            raise EditRefused("Reviewed candidate does not match current source/spec")
        if validate(reviewed.path) or any(f.severity == "REFUSE" for f in review(reviewed.path)):
            raise EditRefused("Reviewed candidate failed package/reader checks")
        # Preserve the reviewed member ordering, compression and complete package.
        doc.doc, doc.paras = reviewed.doc, reviewed.paras
        doc.payload, doc.infos = reviewed.payload, reviewed.infos
        if sha(MASTER) != BASELINE:
            raise EditRefused("Author source changed before native save")
        doc.save()
        saved = Docx(MASTER)
        if saved.payload != reviewed.payload:
            raise EditRefused("Saved master differs from reviewed candidate")
        report.update(saved_master_sha256=sha(MASTER), saved_payload_verified=True)
    else:
        doc.save(candidate)
        report.update(candidate=str(candidate), candidate_sha256=sha(candidate))
    (destination / "revision_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (destination / "manuscript_reader.txt").write_text(doc.text() + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key != "used_incoming_paragraphs"}, indent=2))


if __name__ == "__main__":
    main()
