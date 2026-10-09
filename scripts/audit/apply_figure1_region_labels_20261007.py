"""Apply the reviewed labelled Figure 1 and matching display descriptions only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, EditRefused, _text, replace_span
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASE = "7cddb96bfa1d7ab4a17ee7ab4ef74f11332e389b8925845c8734f924ed7e0368"
WORK = ROOT / ".scratchpad/word_repair_20261007/figure1/native"
CAPTION = WORK.parent / "reviewed_caption.json"
PNG = ROOT / "outputs/canonical/manuscript_figures/figure1.png"
PREFIX = "Figure 1 | Inputs, model and scientific readouts. "


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xml(root):
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


class ProtectedMaster(Docx):
    def backup(self):
        if sha(self.path) != BASE:
            raise EditRefused("The author manuscript changed before Figure 1 replacement")
        path = super().backup()
        if sha(path) != BASE:
            raise EditRefused("Figure 1 backup does not match the repaired master")
        self.figure_backup = str(path)
        return path


def assemble(expected_png):
    if sha(MASTER) != BASE or sha(PNG) != expected_png:
        raise EditRefused("The repaired master or reviewed canonical Figure 1 changed")
    specification = json.loads(CAPTION.read_text())
    doc = ProtectedMaster(MASTER)
    before = dict(doc.payload)
    captions = [i for i, p in enumerate(doc.paras) if _text(p) == specification["original_caption"]]
    methods = [i for i, p in enumerate(doc.paras) if specification["methods_old"] in _text(p)]
    if len(captions) != 1 or len(methods) != 1:
        raise EditRefused("The fresh caption or Methods display anchor is ambiguous")
    if not all(specification[key].startswith(PREFIX) for key in ("original_caption", "caption")):
        raise EditRefused("The protected Figure 1 caption title changed")
    if len(specification["caption"].split()) > 260:
        raise EditRefused("Figure 1 caption exceeds the author's cap")
    edits = [
        (captions[0], "Figure 1 regional colour/label description",
         specification["original_caption"][len(PREFIX):], specification["caption"][len(PREFIX):]),
        (methods[0], "Methods regional display description",
         specification["methods_old"], specification["methods_new"]),
    ]
    if not preview(doc, edits, MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("The native edit gate refused the Figure 1 update")
    for index, _, old, new in edits:
        if not replace_span(doc.paras[index], old, new):
            raise EditRefused("A reviewed display text anchor disappeared")
    blips = doc.paras[captions[0] - 1].xpath('.//a:blip', namespaces={
        'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
    if len(blips) != 1 or blips[0].get(
        '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed') != "rId48":
        raise EditRefused("The Figure 1 native image binding changed")
    doc.replace_part("word/media/figure1.png", PNG.read_bytes())
    return doc, before, edits


def preservation(result, before, edits, expected_png):
    if result.payload.keys() != before.keys():
        raise EditRefused("Figure update changed package membership")
    if result.payload["word/media/figure1.png"] != PNG.read_bytes() or sha(PNG) != expected_png:
        raise EditRefused("Native Figure 1 differs from the reviewed canonical image")
    for part in before:
        if part not in {"word/document.xml", "word/media/figure1.png"} and before[part] != result.payload[part]:
            raise EditRefused(f"Figure update changed another native part: {part}")
    # Undoing the two text substitutions must reproduce the incoming native XML.
    restored = Docx(result.path)
    for index, _, old, new in reversed(edits):
        if not replace_span(restored.paras[index], new, old):
            raise EditRefused("The native descriptions differ from their reviewed substitutions")
    if xml(restored.doc) != before["word/document.xml"]:
        raise EditRefused("Document XML changed beyond the two display descriptions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-png-sha256", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if args.dry_run == (args.apply_reviewed is not None):
        parser.error("Choose --dry-run or --apply-reviewed with the exact candidate hash")
    doc, before, edits = assemble(args.expected_png_sha256)
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("number_ledger.json", "references.ris"):
        (WORK / name).write_bytes((MASTER.parent / name).read_bytes())
    if args.apply_reviewed is not None:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("The reviewed labelled-figure Word candidate changed")
        candidate = Docx(args.apply_reviewed)
        doc.payload["word/document.xml"] = xml(doc.doc)
        if candidate.payload != doc.payload:
            raise EditRefused("Candidate differs from the two descriptions and one image update")
        preservation(candidate, before, edits, args.expected_png_sha256)
        doc.save()
        target = MASTER
    else:
        target = WORK / "manuscript.docx"
        doc.save(target)
    result = Docx(target)
    preservation(result, before, edits, args.expected_png_sha256)
    audit = dict(baseline_sha256=BASE, target=str(target), sha256=sha(target),
                 figure1_sha256=args.expected_png_sha256,
                 caption_words=len(json.loads(CAPTION.read_text())["caption"].split()),
                 edits=[dict(paragraph=i, old=old, new=new) for i, _, old, new in edits],
                 changed_package_parts=["word/document.xml", "word/media/figure1.png"],
                 all_other_native_parts_exact=True, protected_native_objects_exact=True,
                 document_XML_exact_except_two_display_descriptions=True,
                 backup=getattr(doc, "figure_backup", None), scientific_runs=0)
    path = WORK / ("applied_audit.json" if args.apply_reviewed else "candidate_audit.json")
    path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "edits"}, indent=2))


if __name__ == "__main__":
    main()
