"""Stable table families and ZIP-preserving display-number changes.

Scientific cells, worksheet styles and package members are retained. Sheet names,
order, scoped print references and the visible A1 title number follow the supplied
complete family map. This module never builds or recalculates a scientific table.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
NUMBERING_MAP = ROOT / "docs/manuscript/supplementary_table_numbering.json"
FAMILY_IDS = {
    1: "cohort_characteristics", 2: "expression_zeroing",
    3: "assay_rosters", 4: "tissue_benchmarks", 5: "annotation_purity",
    6: "software_seeds", 7: "alternative_targets", 8: "tissue_accuracy",
    9: "gene_consensus",
}
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
TITLE_CELL = re.compile(rb'(<c\b[^>]*\br="A1"[^>]*>)(.*?)(</c>)', re.DOTALL)
TITLE_NUMBER = re.compile(rb'(<t(?:\s[^>]*)?>Supplementary Table )(\d+)( \|)')
SHEET_REFERENCE = re.compile(r"(?<![A-Za-z0-9_])(?:'(S[1-9])'|(S[1-9]))!")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_numbering(mapping: dict[int, int]) -> dict[int, int]:
    if (set(mapping) != set(FAMILY_IDS)
            or any(type(k) is not int or type(v) is not int for k, v in mapping.items())
            or set(mapping.values()) != set(FAMILY_IDS)):
        raise ValueError("Supplementary table numbering must be a permutation of all nine families")
    return dict(mapping)


def load_numbering(path: Path | None = None) -> dict[int, int]:
    payload = json.loads(Path(path or NUMBERING_MAP).read_text())
    if "family_to_display" in payload:
        named = payload["family_to_display"]
        if set(named) != set(FAMILY_IDS.values()):
            raise ValueError("Supplementary table numbering must name all nine stable families")
        mapping = {number: named[identity] for number, identity in FAMILY_IDS.items()}
    else:
        raw = payload.get("old_family_to_display", {})
        if set(raw) != {str(n) for n in FAMILY_IDS}:
            raise ValueError("Supplementary table numbering must be a permutation of all nine families")
        mapping = {int(k): v for k, v in raw.items()}
    return validate_numbering(mapping)


def gene_csv_name(display_number: int) -> str:
    return f"supplementary_table_S{display_number}_complete_gene_consensus.csv"


def gene_provenance_name(display_number: int) -> str:
    return f"supplementary_table_S{display_number}_provenance.json"


def workbook_metadata(data: bytes, old_to_new: dict[int, int]) -> bytes:
    """Keep named-range/print scope attached to its source sheet when order changes."""
    root = etree.fromstring(data)
    sheets = root.find(f"{{{MAIN_NS}}}sheets")
    old = list(sheets)
    names = [s.get("name") for s in old]
    if set(names) != {f"S{n}" for n in old_to_new} or len(set(names)) != len(old):
        raise ValueError("Workbook sheet names differ from the supplied display map")
    if len(set(old_to_new.values())) != len(old_to_new):
        raise ValueError("Display numbers must be unique")
    old_indexes = {s.get("name"): i for i, s in enumerate(old)}
    for sheet in old:
        sheet.set("name", f"S{old_to_new[int(sheet.get('name')[1:])]}")
    sheets[:] = sorted(old, key=lambda sheet: int(sheet.get("name")[1:]))
    new_indexes = {s.get("name"): i for i, s in enumerate(sheets)}
    index_map = {i: new_indexes[f"S{old_to_new[int(name[1:])]}"]
                 for name, i in old_indexes.items()}

    def reference(match):
        name = match.group(1) or match.group(2)
        number = int(name[1:])
        if number not in old_to_new:
            raise ValueError(f"Named range refers to an unknown sheet: {name}")
        renamed = f"S{old_to_new[number]}"
        return f"'{renamed}'!" if match.group(1) else f"{renamed}!"

    for item in root.iter(f"{{{MAIN_NS}}}definedName"):
        if item.get("localSheetId") is not None:
            item.set("localSheetId", str(index_map[int(item.get("localSheetId"))]))
        if item.text:
            item.text = SHEET_REFERENCE.sub(reference, item.text)
    for view in root.iter(f"{{{MAIN_NS}}}workbookView"):
        for attribute in ("activeTab", "firstSheet"):
            if view.get(attribute) is not None:
                view.set(attribute, str(index_map[int(view.get(attribute))]))
    return etree.tostring(root, encoding="utf-8", xml_declaration=False)


def title_number(data: bytes, old: int, new: int) -> bytes:
    """Change only the A1 inline title-number substring, retaining its style/XML."""
    cell = TITLE_CELL.search(data)
    if cell is None:
        raise ValueError("Worksheet has no A1 title cell")
    matches = list(TITLE_NUMBER.finditer(cell.group(2)))
    if len(matches) != 1 or int(matches[0].group(2)) != old:
        raise ValueError("Visible worksheet title differs from its source sheet number")
    match = matches[0]
    start, end = cell.start(2) + match.start(2), cell.start(2) + match.end(2)
    return data[:start] + str(new).encode() + data[end:]


def renumber_workbook(source: Path, destination: Path, *,
                      source_numbering: dict[int, int], target_numbering: dict[int, int]) -> dict:
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Metadata-only renumbering must stage a separate workbook")
    before = digest(source)
    source_numbering = validate_numbering(source_numbering)
    target_numbering = validate_numbering(target_numbering)
    old_to_new = {source_numbering[family]: target_numbering[family] for family in FAMILY_IDS}
    destination.parent.mkdir(parents=True, exist_ok=True)
    changed, titles, temp = [], {}, None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".table-numbering-",
                                         suffix=".xlsx", delete=False) as f:
            temp = Path(f.name)
        with ZipFile(source) as original:
            workbook = etree.fromstring(original.read("xl/workbook.xml"))
            rels = etree.fromstring(original.read("xl/_rels/workbook.xml.rels"))
            targets = {r.get("Id"): r.get("Target") for r in rels}
            parts = {}
            for sheet in workbook.find(f"{{{MAIN_NS}}}sheets"):
                number = int(sheet.get("name")[1:])
                target = targets[sheet.get(f"{{{DOC_REL_NS}}}id")]
                part = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/"+target)
                parts[part] = number
            if set(parts.values()) != set(range(1, 10)):
                raise ValueError("Metadata-only renumbering requires all nine source tables")
            with ZipFile(temp, "w") as result:
                result.comment = original.comment
                for info in original.infolist():
                    data = original.read(info.filename)
                    replacement = data
                    if info.filename == "xl/workbook.xml":
                        replacement = workbook_metadata(data, old_to_new)
                    elif info.filename in parts:
                        old = parts[info.filename]
                        # Cross-sheet scientific formulas require a separate explicit procedure.
                        for formula in re.finditer(rb'<f(?:\s[^>]*)?>(.*?)</f>', data, re.DOTALL):
                            for match in SHEET_REFERENCE.finditer(formula.group(1).decode()):
                                referenced = int((match.group(1) or match.group(2))[1:])
                                if old_to_new[referenced] != referenced:
                                    raise ValueError("Cannot silently rename a cross-sheet scientific formula")
                        replacement = title_number(data, old, old_to_new[old])
                        if title_number(replacement, old_to_new[old], old) != data:
                            raise ValueError("Worksheet payload changed beyond its A1 title number")
                        titles[info.filename] = {"old": old, "display": old_to_new[old]}
                    if replacement != data:
                        changed.append(info.filename)
                    result.writestr(info, replacement)
        with ZipFile(source) as original, ZipFile(temp) as result:
            if result.testzip() or original.namelist() != result.namelist():
                raise ValueError("Package membership or CRC changed")
            for name in original.namelist():
                if name not in changed and original.read(name) != result.read(name):
                    raise ValueError(f"An unrelated package part changed: {name}")
            names = [s.get("name") for s in etree.fromstring(result.read("xl/workbook.xml"))
                     .find(f"{{{MAIN_NS}}}sheets")]
            if names != [f"S{n}" for n in range(1, 10)]:
                raise ValueError("Final table order differs from S1–S9")
        if digest(source) != before:
            raise ValueError("Workbook source changed during metadata staging")
        temp.replace(destination)
        return {"status": "PASS_METADATA_ONLY_RENUMBER", "source_sha256": before,
                "candidate_sha256": digest(destination), "candidate": str(destination),
                "source_family_to_display": source_numbering, "family_to_display": target_numbering,
                "old_to_display": old_to_new, "changed_parts": changed, "title_numbers": titles,
                "all_other_worksheet_bytes_and_styles_identical": True,
                "all_other_package_parts_byte_identical": True,
                "named_print_references_and_scope_reassigned": True, "sheet_names": names}
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
