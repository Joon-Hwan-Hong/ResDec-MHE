"""Remove a redundant callout added after a checker missed the valid full form."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from docx_lib import Docx, EditRefused, W, _text
from edit_gate import preview

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE = "f4ae22c260d83104e81f83b539dbdaee93ba57ac2b00040634248d45ebfd0b99"
WORK = ROOT / ".scratchpad/six_figure_revision_20261006"
EXTRA = " Reporting software versions and analysis-specific seed scope are listed in Table S9."


def main():
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE:
        raise EditRefused("Master changed before redundant callout removal")
    doc = Docx(MASTER)
    reference = Docx(WORK / "native/manuscript.docx")
    if "Supplementary Table 9" not in _text(reference.paras[178]):
        raise EditRefused("Original full-form callout is missing")
    if not preview(doc, [(179, "Remove the checker-induced duplicate Table9 sentence", EXTRA, "", True)],
                   MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Duplicate-removal gate refused")
    # Restore the exact reviewed paragraph, including its original run properties.
    node = doc.paras[179]
    node.getparent().replace(node, copy.deepcopy(reference.paras[179]))
    doc.paras = list(doc.doc.iter(W + "p"))
    if etree.tostring(doc.doc) != etree.tostring(reference.doc):
        raise EditRefused("Removal differs from the fully reviewed native candidate")
    if any(doc.payload[k] != v for k, v in reference.payload.items() if k != "word/document.xml"):
        raise EditRefused("An unrelated package part changed")
    doc.save()
    if Docx(MASTER).payload != reference.payload:
        raise EditRefused("Saved package differs from the reviewed candidate")
    record = {"status": "PASS_REFERENCE_CHECK_FALSE_POSITIVE_CLOSED", "existing_full_form_callout": 178,
              "redundant_sentence_removed": 179, "reviewed_native_payload_exact": True,
              "saved_master_sha256": hashlib.sha256(MASTER.read_bytes()).hexdigest()}
    (WORK / "table9_false_positive_closure.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
