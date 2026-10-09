"""Repair the author's unreadable Word package without changing manuscript content."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, EditRefused, W
from docx_validate import W14, validate
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASE = "9364204ce6d34d212b52f8ba3fb4599f69cf99d819557a2e3521855ef4fbfa88"
WORK = ROOT / ".scratchpad/word_repair_20261007"
OLD = "word/media/figure_s2.png"
NEW = "word/media/figure_s2_legacy.png"
RELS = "word/_rels/document.xml.rels"
TYPES = "[Content_Types].xml"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xml_bytes(root):
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


class ProtectedMaster(Docx):
    def backup(self):
        if sha(self.path) != BASE:
            raise EditRefused("The author manuscript changed at the repair boundary")
        path = super().backup()
        if sha(path) != BASE:
            raise EditRefused("The repair backup does not match the incoming manuscript")
        self.repair_backup = str(path)
        return path


def assemble():
    if sha(MASTER) != BASE:
        raise EditRefused("The incoming manuscript changed; inspect fresh state before repair")
    doc = ProtectedMaster(MASTER)
    before = dict(doc.payload)
    if OLD not in before or NEW in before:
        raise EditRefused("The historical-image repair anchors changed")
    # This is a rename, not an image replacement. Keep its bytes and ZIP metadata.
    doc.payload[NEW] = doc.payload.pop(OLD)
    found = [i for i, info in enumerate(doc.infos) if info.filename == OLD]
    if len(found) != 1:
        raise EditRefused("The historical image member is not unique")
    index = found[0]
    info = copy.copy(doc.infos[index])
    info.filename = info.orig_filename = NEW
    doc.infos[index] = info
    rels = etree.fromstring(before[RELS])
    matches = [node for node in rels if node.get("Target") == "media/figure_s2.png"]
    if len(matches) != 1 or matches[0].get("Id") != "rId73":
        raise EditRefused("The historical image relationship anchor changed")
    if doc.doc.xpath("//*[@r:embed='rId73']", namespaces={
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    }):
        raise EditRefused("The historical image unexpectedly has a live drawing")
    matches[0].set("Target", "media/figure_s2_legacy.png")
    doc.payload[RELS] = xml_bytes(rels)
    types = etree.fromstring(before[TYPES])
    matches = [node for node in types if node.get("PartName") == "/" + OLD]
    if len(matches) != 1:
        raise EditRefused("The historical image content-type anchor changed")
    matches[0].set("PartName", "/" + NEW)
    doc.payload[TYPES] = xml_bytes(types)

    # Retain the first occurrence of every existing paragraph identifier. Only later
    # duplicates receive unused valid values; textId and row identifiers stay exact.
    occupied = {int(node.get(W14 + "paraId"), 16) for node in doc.doc.iter()
                if node.get(W14 + "paraId") is not None}
    seen, edits, next_id = set(), [], 1
    for index, paragraph in enumerate(doc.paras):
        old = paragraph.get(W14 + "paraId")
        if old is None:
            continue
        value = int(old, 16)
        if value not in seen:
            seen.add(value)
            continue
        while next_id in occupied:
            next_id += 1
        new = f"{next_id:08X}"
        paragraph.set(W14 + "paraId", new)
        occupied.add(next_id)
        seen.add(next_id)
        edits.append({"paragraph_index": index, "old": old, "new": new})
    if len(edits) != 43:
        raise EditRefused(f"Expected 43 repeated paragraph IDs, found {len(edits)}")
    if not preview(doc, [], MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("The native edit gate refused the package repair")
    return doc, before, edits


def preservation(result, before, edits):
    expected_keys = (before.keys() - {OLD}) | {NEW}
    if result.payload.keys() != expected_keys:
        raise EditRefused("Unexpected package membership changed")
    if result.payload[NEW] != before[OLD]:
        raise EditRefused("Historical image bytes changed during rename")
    allowed = {"word/document.xml", RELS, TYPES, OLD}
    changed = [part for part in before if part not in allowed
               and result.payload[part] != before[part]]
    if changed:
        raise EditRefused(f"Untouched package parts changed: {changed}")
    restored = copy.deepcopy(result.doc)
    paragraphs = list(restored.iter(W + "p"))
    for edit in edits:
        paragraph = paragraphs[edit["paragraph_index"]]
        if paragraph.get(W14 + "paraId") != edit["new"]:
            raise EditRefused("A repaired paragraph identifier differs from the reviewed edit")
        paragraph.set(W14 + "paraId", edit["old"])
    if xml_bytes(restored) != before["word/document.xml"]:
        raise EditRefused("Document XML changed beyond the 43 approved identifier attributes")
    restored_rels = etree.fromstring(result.payload[RELS])
    next(node for node in restored_rels if node.get("Id") == "rId73").set(
        "Target", "media/figure_s2.png")
    if xml_bytes(restored_rels) != before[RELS]:
        raise EditRefused("Relationships changed beyond the one historical image target")
    restored_types = etree.fromstring(result.payload[TYPES])
    next(node for node in restored_types if node.get("PartName") == "/" + NEW).set(
        "PartName", "/" + OLD)
    if xml_bytes(restored_types) != before[TYPES]:
        raise EditRefused("Content types changed beyond the one historical image name")
    return dict(all_images_byte_exact=True, document_XML_exact_except_43_paraIds=True,
                all_other_package_parts_byte_exact=True,
                prose_formatting_citations_equations_hyperlinks_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if args.dry_run == (args.apply_reviewed is not None):
        parser.error("Choose --dry-run or --apply-reviewed with its exact hash")
    doc, before, edits = assemble()
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("number_ledger.json", "references.ris"):
        (WORK / name).write_bytes((MASTER.parent / name).read_bytes())
    if args.apply_reviewed is not None:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("The reviewed repair candidate changed")
        candidate = Docx(args.apply_reviewed)
        doc.payload["word/document.xml"] = xml_bytes(doc.doc)
        if candidate.payload != doc.payload:
            raise EditRefused("The candidate differs from the exact protected repair")
        preservation(candidate, before, edits)
        doc.save()
        target = MASTER
    else:
        target = WORK / "manuscript.docx"
        doc.save(target)
    result = Docx(target)
    audit = preservation(result, before, edits)
    problems = validate(target)
    if problems:
        raise EditRefused("Saved repair failed package validation: " + repr(problems))
    audit.update(baseline_sha256=BASE, target=str(target), sha256=sha(target),
                 backup=getattr(doc, "repair_backup", None),
                 renamed_part={"old": OLD, "new": NEW},
                 paragraph_identifier_repairs=edits, package_validation="PASS",
                 actual_Microsoft_Word_open_test=False, scientific_runs=0)
    path = WORK / ("applied_audit.json" if args.apply_reviewed else "candidate_audit.json")
    path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items()
                      if key != "paragraph_identifier_repairs"}, indent=2))


if __name__ == "__main__":
    main()
