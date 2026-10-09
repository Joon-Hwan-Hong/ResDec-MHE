"""Stage/apply Figure 1 PNG resolution metadata through the native Word gate.

The only permitted package change is the existing Figure 1 media payload. Pixels,
dimensions, drawing geometry, prose, captions and all other package bytes are exact.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import posixpath
import sys
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, EditRefused, A, R, _text
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASE = "08faf0fb230df009e0bf4bbfdfc68fa128ad9da5a86521c77c570b487ee23eea"
PNG = ROOT / ".scratchpad/reader_revision_20261007/production/postpub12/figure1.png"
PNG_SHA = "5b8e9b77ab349da629906ece70de6232c62ad5f7e4eb3b25f4b76cac586da941"
WORK = ROOT / ".scratchpad/reader_revision_20261007/native/png_metadata"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ProtectedMaster(Docx):
    def backup(self):
        if sha(self.path) != BASE:
            raise EditRefused("Author Word changed at metadata replacement boundary")
        path = super().backup()
        if sha(path) != BASE:
            raise EditRefused("Verified Word backup differs")
        return path


def chunks(raw):
    offset,result = 8,[]
    while offset < len(raw):
        length = int.from_bytes(raw[offset:offset+4],"big")
        end = offset+length+12
        if raw[offset+4:offset+8] != b"pHYs":
            result.append(raw[offset:end])
        offset = end
    if offset != len(raw):
        raise ValueError("Malformed PNG chunk bounds")
    return result


def assemble():
    if sha(MASTER) != BASE or sha(PNG) != PNG_SHA:
        raise EditRefused("Incoming Word or reviewed metadata image changed")
    doc = ProtectedMaster(MASTER)
    before = dict(doc.payload)
    captions = [i for i,p in enumerate(doc.paras) if _text(p).startswith("Figure 1 |")]
    if len(captions) != 1:
        raise EditRefused("Figure 1 native caption binding is not unique")
    drawing = doc.paras[captions[0]-1]
    blips = list(drawing.iter(A+"blip"))
    if len(blips) != 1:
        raise EditRefused("Figure 1 drawing image binding is not unique")
    identity = blips[0].get(R+"embed")
    relations = etree.fromstring(doc.payload["word/_rels/document.xml.rels"])
    matches = [n for n in relations if n.get("Id") == identity]
    if len(matches) != 1:
        raise EditRefused("Figure 1 relationship is not unique")
    part = posixpath.normpath("word/"+matches[0].get("Target"))
    old,new = doc.payload[part],PNG.read_bytes()
    if chunks(old) != chunks(new):
        raise EditRefused("A non-resolution PNG chunk changed")
    first = Image.open(io.BytesIO(old)).convert("RGBA")
    second = Image.open(io.BytesIO(new)).convert("RGBA")
    if first.size != second.size or not np.array_equal(np.asarray(first),np.asarray(second)):
        raise EditRefused("Figure 1 pixels or dimensions changed")
    dpi = Image.open(io.BytesIO(new)).info.get("dpi")
    if dpi is None or any(abs(value-600) > .002 for value in dpi):
        raise EditRefused("PNG resolution does not encode the declared 600 DPI")
    doc.payload[part] = new
    changed = [key for key in before if before[key] != doc.payload[key]]
    if changed != [part]:
        raise EditRefused("Metadata correction changed another package part")
    if not preview(doc,[],MASTER.parent / "number_ledger.json",ROOT):
        raise EditRefused("Native edit gate refused PNG metadata correction")
    return doc,before,dict(baseline_sha256=BASE,media_part=part,figure1_sha256=PNG_SHA,
        pixel_dimensions=list(first.size),RGBA_pixels_exact=True,non_pHYs_chunks_exact=True,
        decoded_dpi=dpi,scientific_runs=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--apply-reviewed",type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if not args.dry_run and args.apply_reviewed is None:
        parser.error("Choose --dry-run or --apply-reviewed with its exact hash")
    doc,before,audit = assemble()
    WORK.mkdir(parents=True,exist_ok=True)
    for name in ("number_ledger.json","references.ris"):
        (WORK / name).write_bytes((MASTER.parent / name).read_bytes())
    if args.apply_reviewed is not None:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("Reviewed metadata candidate changed")
        reviewed = Docx(args.apply_reviewed)
        if doc.payload != reviewed.payload:
            raise EditRefused("Reviewed metadata candidate differs from exact media update")
        doc.save()
        result = Docx(MASTER)
        audit["saved_master_sha256"] = sha(MASTER)
    else:
        candidate = WORK / "manuscript.docx"
        doc.save(candidate)
        result = Docx(candidate)
        audit.update(candidate=str(candidate),candidate_sha256=sha(candidate))
    changed = [key for key in before if result.payload[key] != before[key]]
    if changed != [audit["media_part"]] or result.payload.keys() != before.keys():
        raise EditRefused("Saved package changed another native part")
    audit.update(changed_package_parts=changed,all_other_package_parts_byte_exact=True,
                 document_XML_byte_exact=True,prose_captions_citations_equations_links_unchanged=True)
    (WORK / "metadata_apply_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
