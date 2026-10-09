"""Export a guarded inspection-only Word copy with one verified OMML hint.

The source is read-only. The expected hash is supplied after the actual saved
manuscript has been reviewed. No PDF is a manuscript deliverable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from docx_lib import DOC_PART, OM, Docx
from export_b_in_typography_20261004 import audit, canonical, target_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.absolute()
    if destination.resolve() == source:
        raise SystemExit("Inspection copy must have a separate destination")
    if destination.parent.resolve().is_relative_to(ROOT / "docs"):
        raise SystemExit("Inspection copies belong outside canonical documents")
    expected = args.expected_sha256
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise SystemExit("Source differs from the reviewed saved manuscript")
    doc = Docx(source)
    before_xml = canonical(doc.doc)
    before_math_text = tuple(t.text for t in doc.doc.iter(OM + "t"))
    other_parts = {k: v for k, v in doc.payload.items() if k != DOC_PART}
    run = target_run(doc.doc)
    if run.find(OM + "rPr") is not None:
        raise ValueError("Inspect the source's existing index properties first")
    properties = etree.Element(OM + "rPr")
    etree.SubElement(properties, OM + "lit").set(OM + "val", "1")
    run.insert(0, properties)
    report = {
        "source": str(source),
        "source_sha256": expected,
        "purpose": "internal visual inspection only",
        **audit(doc, before_xml, before_math_text, other_parts),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    for filename in ("number_ledger.json", "references.ris"):
        link = destination.parent / filename
        original = ROOT / "docs/manuscript" / filename
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != original.resolve():
                raise ValueError(f"Unexpected inspection dependency: {link}")
        else:
            link.symlink_to(original)
    if doc.skip_review:
        raise ValueError("All actual Word save guards are required")
    doc.save(destination)
    report.update(audit(Docx(destination), before_xml, before_math_text, other_parts))
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("The read-only source changed during export")
    report["export_copy"] = str(destination)
    report["export_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report["guarded_save_passed"] = True
    destination.with_suffix(".integrity.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
