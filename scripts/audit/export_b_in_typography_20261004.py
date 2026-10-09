"""Preview/export one OMML index-formatting hint for LibreOffice compatibility.

The canonical master is never written. --export-copy saves a guarded copy; the
default only audits the proposed plain/literal property in memory. Equation text,
all other document content and all other package parts must remain unchanged.
"""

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
from docx_lib import DOC_PART, OM, Docx, W

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE_SHA256 = "5552a26b71cd7954758adcf372eedc52473447029cba88cb616ffc19a615cd16"
OUTPUT_ROOT = ROOT / ".scratchpad/b_in_typography_20261004"


def canonical(node):
    return etree.tostring(node, method="c14n", exclusive=True)


def target_run(tree):
    matches = []
    for node in tree.iter(OM + "sSub"):
        base, sub = node.find(OM + "e"), node.find(OM + "sub")
        if base is None or sub is None:
            continue
        base_text = tuple(t.text for t in base.iter(OM + "t"))
        sub_text = tuple(t.text for t in sub.iter(OM + "t"))
        if base_text == ("b",) and sub_text == ("in",):
            runs = list(sub.iter(OM + "r"))
            if len(runs) != 1:
                raise ValueError("Expected one native run for the descriptive in index")
            matches.append(runs[0])
    if len(matches) != 1:
        raise ValueError(f"Expected one b_in index, found {len(matches)}")
    return matches[0]


def audit(doc, before_xml, before_math_text, other_parts):
    after_math_text = tuple(t.text for t in doc.doc.iter(OM + "t"))
    if after_math_text != before_math_text:
        raise ValueError("The native equation text sequence changed")
    normalized = copy.deepcopy(doc.doc)
    run = target_run(normalized)
    properties = run.find(OM + "rPr")
    if properties is None or len(properties) != 1:
        raise ValueError("Expected exactly one added math-run property")
    run.remove(properties)
    if canonical(normalized) != before_xml:
        raise ValueError("Content outside the one index-formatting property changed")
    if {k: v for k, v in doc.payload.items() if k != DOC_PART} != other_parts:
        raise ValueError("A package part outside document.xml changed")
    citations = sum(
        node.find(W + "sdtPr/" + W + "citation") is not None
        for node in doc.doc.iter(W + "sdt")
    )
    equations = len(list(doc.doc.iter(OM + "oMath")))
    if citations != 64 or equations != 8:
        raise ValueError("The reviewed citation/equation counts changed")
    return {
        "native_citations": citations,
        "native_equations": equations,
        "math_text_sequence_unchanged": True,
        "only_index_property_changed": True,
        "other_package_parts_unchanged": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("plain", "literal"), required=True)
    parser.add_argument("--export-copy", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise SystemExit(
            "The inspected master changed; inspect its current index first"
        )
    doc = Docx(MASTER)
    before_xml = canonical(doc.doc)
    before_math_text = tuple(t.text for t in doc.doc.iter(OM + "t"))
    other_parts = {k: v for k, v in doc.payload.items() if k != DOC_PART}
    run = target_run(doc.doc)
    if run.find(OM + "rPr") is not None:
        raise ValueError("The inspected index already has math-run properties")
    properties = etree.Element(OM + "rPr")
    tag, value = ("sty", "p") if args.variant == "plain" else ("lit", "1")
    etree.SubElement(properties, OM + tag).set(OM + "val", value)
    run.insert(0, properties)
    report = {
        "baseline_sha256": BASELINE_SHA256,
        "variant": args.variant,
        "property": f"m:{tag} m:val={value}",
        **audit(doc, before_xml, before_math_text, other_parts),
    }
    if args.export_copy:
        folder = OUTPUT_ROOT / args.variant
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("number_ledger.json", "references.ris"):
            link = folder / filename
            source = MASTER.parent / filename
            if link.exists() or link.is_symlink():
                if not link.is_symlink() or link.resolve() != source.resolve():
                    raise ValueError(f"Unexpected preview dependency at {link}")
            else:
                link.symlink_to(source)
        destination = folder / "candidate.docx"
        if doc.skip_review:
            raise ValueError("Export requires all actual Docx.save guards")
        doc.save(destination)
        report.update(
            audit(Docx(destination), before_xml, before_math_text, other_parts)
        )
        report["export_copy"] = str(destination)
        report["guarded_save_passed"] = True
        report["export_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
        (folder / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise ValueError("The canonical master changed during export")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
