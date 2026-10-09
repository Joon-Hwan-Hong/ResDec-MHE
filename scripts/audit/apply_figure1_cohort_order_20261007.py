"""Apply only the author's Figure 1 cohort-order/EC-label update to protected Word."""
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
BASE = "844ac234aac7ba8da0f39bd386e808ffa20a61945b5b78b640abcc74b40fc11f"
WORK = ROOT / ".scratchpad/figure1_cohort_swap_20261007/native"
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
            raise EditRefused("The author Word file changed before the cohort-order update")
        path = super().backup()
        if sha(path) != BASE:
            raise EditRefused("The cohort-order backup differs from the incoming Word file")
        self.verified_backup = str(path)
        return path


def assemble(png_sha):
    if sha(MASTER) != BASE or sha(PNG) != png_sha:
        raise EditRefused("Incoming master or reviewed canonical Figure 1 changed")
    spec = json.loads(CAPTION.read_text())
    if any(not spec[key].startswith(PREFIX) for key in ("original_caption", "caption")):
        raise EditRefused("The Figure 1 caption title changed")
    if len(spec["caption"].split()) > 260:
        raise EditRefused("The figure caption exceeds the author's cap")
    doc = ProtectedMaster(MASTER)
    before = dict(doc.payload)
    indices = [i for i, p in enumerate(doc.paras) if _text(p) == spec["original_caption"]]
    if len(indices) != 1:
        raise EditRefused("The fresh caption anchor is ambiguous")
    index = indices[0]
    old, new = spec["original_caption"][len(PREFIX):], spec["caption"][len(PREFIX):]
    if not preview(doc, [(index, "Figure 1 cohort order and EC decoding", old, new)],
                   MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Native edit gate refused the caption update")
    if not replace_span(doc.paras[index], old, new):
        raise EditRefused("Caption anchor disappeared")
    blips = doc.paras[index - 1].xpath('.//a:blip', namespaces={
        'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
    if len(blips) != 1 or blips[0].get(
        '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed') != "rId48":
        raise EditRefused("Figure 1 native media binding changed")
    doc.replace_part("word/media/figure1.png", PNG.read_bytes())
    return doc, before, index, old, new


def preservation(result, before, index, old, new, png_sha):
    if result.payload.keys() != before.keys():
        raise EditRefused("The cohort-order update changed package membership")
    for part in before:
        if part not in {"word/document.xml", "word/media/figure1.png"} and result.payload[part] != before[part]:
            raise EditRefused(f"Untouched native part changed: {part}")
    if sha(PNG) != png_sha or result.payload["word/media/figure1.png"] != PNG.read_bytes():
        raise EditRefused("Native image differs from the reviewed Figure 1")
    restored = Docx(result.path)
    if not replace_span(restored.paras[index], new, old) or xml(restored.doc) != before["word/document.xml"]:
        raise EditRefused("Word XML changed beyond the single caption substitution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-png-sha256", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if args.dry_run == (args.apply_reviewed is not None):
        parser.error("Choose --dry-run or --apply-reviewed with its exact hash")
    doc, before, index, old, new = assemble(args.expected_png_sha256)
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("number_ledger.json", "references.ris"):
        (WORK / name).write_bytes((MASTER.parent / name).read_bytes())
    if args.apply_reviewed is not None:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("The reviewed cohort-order candidate changed")
        candidate = Docx(args.apply_reviewed)
        doc.payload["word/document.xml"] = xml(doc.doc)
        if candidate.payload != doc.payload:
            raise EditRefused("Candidate differs from the protected caption and image update")
        preservation(candidate, before, index, old, new, args.expected_png_sha256)
        doc.save()
        target = MASTER
    else:
        target = WORK / "manuscript.docx"
        doc.save(target)
    preservation(Docx(target), before, index, old, new, args.expected_png_sha256)
    audit = dict(baseline_sha256=BASE, target=str(target), sha256=sha(target),
                 figure1_sha256=args.expected_png_sha256, caption_words=len((PREFIX + new).split()),
                 caption_paragraph=index, old_caption_body=old, new_caption_body=new,
                 changed_package_parts=["word/document.xml", "word/media/figure1.png"],
                 all_other_native_parts_and_objects_exact=True,
                 document_XML_exact_except_caption=True,
                 backup=getattr(doc, "verified_backup", None), scientific_runs=0)
    (WORK / ("applied_audit.json" if args.apply_reviewed else "candidate_audit.json")).write_text(
        json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items()
                      if key not in {"old_caption_body", "new_caption_body"}}, indent=2))


if __name__ == "__main__":
    main()
