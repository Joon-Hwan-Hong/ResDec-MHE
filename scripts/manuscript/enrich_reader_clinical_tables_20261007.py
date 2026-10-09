"""Append reviewed clinical reporting blocks while retaining original ZIP parts.

This renderer reads a pinned durable reporting bundle and worksheet XML only.
It never imports an estimator or opens scientific matrices/prediction caches.
Existing cells are immutable except the explicit S2 focal-identity note.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import posixpath
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "docs/manuscript/reader_clinical_table_blocks_20261007.json"
BUNDLE_SHA256 = "42c4f22440650d930bd38adceb4e385dae3e98950ee3c3cc96df823e40f403d1"
PROTECTED_WORKBOOK_SHA256 = "94a2367990250da9f5b91a4745702e4278b82a699f52e4b230ec3541e01292fe"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
M = "{" + NS + "}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def part_sha(archive, name):
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def column(n):
    result = ""
    while n:
        n, rem = divmod(n-1, 26)
        result = chr(65+rem)+result
    return result


def cell_value(cell):
    formula = cell.find(M+"f")
    if formula is not None:
        return "=" + (formula.text or "")
    if cell.get("t") == "inlineStr":
        inline = cell.find(M+"is")
        return "" if inline is None else "".join(inline.itertext())
    if cell.get("t") == "b":
        return cell.findtext(M+"v") == "1"
    text = cell.findtext(M+"v")
    if text in (None, ""):
        return None
    if cell.get("t") == "s":
        raise ValueError("Selected reporting cells must use inline strings, not shared-string indexes")
    number = float(text)
    return int(number) if number.is_integer() else number


def load_bundle(path=BUNDLE, expected_sha256=BUNDLE_SHA256):
    path = Path(path).resolve()
    if sha(path) != expected_sha256:
        raise ValueError("Clinical reporting bundle differs from its review pin")
    value = json.loads(path.read_text())
    if value.get("schema") != "reader-clinical-reporting-blocks/v1":
        raise ValueError("Unexpected clinical reporting bundle schema")
    if len(value.get("blocks", [])) != 7:
        raise ValueError("All seven selected reporting blocks must be retained")
    if [b["sheet"] for b in value["blocks"]] != ["S6"]*3+["S5"]*4:
        raise ValueError("Clinical reporting destinations changed")
    if value.get("scientific_scores_models_or_statistics_executed") is not False:
        raise ValueError("Bundle must contain stored reporting only")
    for block in value["blocks"]:
        if block["rows"][0] != [block["identity"]]:
            raise ValueError("Reporting block identity/header mismatch")
        for row in block["rows"]:
            for v in row:
                if not isinstance(v, (str, int, float, bool)) or isinstance(v, float) and not math.isfinite(v):
                    raise ValueError("Reporting rows must contain finite, explicitly typed values")
    return value


def resolve_sheets(archive):
    book = etree.fromstring(archive.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in etree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
    result = [{"name": s.get("name"), "part": posixpath.normpath(posixpath.join("xl", rels[s.get(R+"id")])).lstrip("/")}
              for s in book.find(M+"sheets")]
    if [s["name"] for s in result] != [f"S{i}" for i in range(1, 10)]:
        raise ValueError("All nine displayed tables must remain in order")
    return result


def note_bytes(payload, correction):
    tree = etree.fromstring(payload)
    cell = tree.find(f".//{M}c[@r='A21']")
    if cell is None or cell.get("t") != "inlineStr":
        raise ValueError("S2 A21 must be the existing inline-text identity note")
    old = cell_value(cell)
    if correction["new_phrase"] in old:
        return payload, {"cell": "A21", "before": old, "after": old, "changed": False}
    if old.count(correction["old_phrase"]) != 1:
        raise ValueError("S2 focal-identity note anchor differs from the approved incoming note")
    new = old.replace(correction["old_phrase"], correction["new_phrase"])
    old_bytes, new_bytes = html.escape(old, quote=False).encode(), html.escape(new, quote=False).encode()
    if payload.count(old_bytes) != 1:
        raise ValueError("S2 note text cannot be replaced uniquely without rewriting other cells")
    return payload.replace(old_bytes, new_bytes), {"cell": "A21", "before": old, "after": new, "changed": True}


def row_xml(values, number, style, height):
    row = etree.Element(M+"row", nsmap={None: NS}, r=str(number), ht=str(height), customHeight="1")
    for i, v in enumerate(values, 1):
        c = etree.SubElement(row, M+"c", r=f"{column(i)}{number}", s=style)
        if isinstance(v, bool):
            c.set("t", "b")
            etree.SubElement(c, M+"v").text = "1" if v else "0"
        elif isinstance(v, (int, float)):
            etree.SubElement(c, M+"v").text = repr(v)
        else:
            c.set("t", "inlineStr")
            etree.SubElement(etree.SubElement(c, M+"is"), M+"t").text = v
    return etree.tostring(row, encoding="utf-8")


def append_blocks(payload, blocks):
    tree = etree.fromstring(payload)
    data = tree.find(M+"sheetData")
    old_rows = [etree.tostring(r, method="c14n") for r in data]
    tokens = [[cell_value(c) for c in r] for r in data]
    last = max(int(r.get("r")) for r in data)
    end_column = re.match(r"([A-Z]+)", tree.find(M+"dimension").get("ref").split(":")[-1])[1]
    # Current S5/S6 both have fourteen columns; retain every existing width.
    if end_column != "N":
        raise ValueError("Clinical tables must retain their existing fourteen-column layout")
    width = 14
    title_style = data[0][0].get("s")
    header_style = next(r[0].get("s") for r in data if r.get("r") == "3")
    body_style = next(r[0].get("s") for r in data if r.get("r") == "4")
    xml, rows, merges = [], [], []
    for block in blocks:
        present = [i for i, t in enumerate(tokens) if t == [block["identity"]]]
        if present:
            if len(present) != 1 or tokens[present[0]:present[0]+len(block["rows"])] != block["rows"]:
                raise ValueError("An existing selected clinical block differs from its pinned rows")
            continue
        last += 2
        for i, values in enumerate(block["rows"]):
            last += 1
            merged_full = i in block.get("merged_rows", [])
            tail = block.get("merge_tail_from_column") if not merged_full and i > 0 else None
            if merged_full:
                merges.append(f"A{last}:N{last}")
                height = 18*max(1, math.ceil(len(str(values[0]))/150))+8
            elif tail is not None:
                if len(values) != tail:
                    raise ValueError("Only a final text cell can span the tail columns")
                merges.append(f"{column(tail)}{last}:N{last}")
                height = max(36, 16*max(math.ceil(len(str(v))/24) for v in values[:tail-1])+6,
                             16*math.ceil(len(str(values[-1]))/max(35, (15-tail)*12))+6)
            else:
                height = max(36, 16*max(math.ceil(len(str(v))/12) for v in values)+6)
            xml.append(row_xml(values, last, title_style if i == 0 else header_style if i == 1 else body_style, height))
            rows.append({"row": last, "identity": block["identity"], "values": values})
    if not xml:
        return payload, {"appended_rows": [], "end": tree.find(M+"dimension").get("ref").split(":")[-1], "old_rows_exact": True}
    updated = payload.replace(b"</sheetData>", b"".join(xml)+b"</sheetData>")
    dimension = re.compile(rb'(<dimension\b[^>]*\bref=")([^"]+)(")')
    if len(list(dimension.finditer(updated))) != 1:
        raise ValueError("Cannot update exactly one clinical worksheet dimension")
    updated = dimension.sub(lambda m: m[1]+f"A1:N{last}".encode()+m[3], updated)
    merge_blob = b"".join(f'<mergeCell ref="{ref}"/>'.encode() for ref in merges)
    if b"</mergeCells>" not in updated:
        raise ValueError("Expected existing clinical merged-cell container")
    n_old = len(tree.findall(f"{M}mergeCells/{M}mergeCell"))
    updated = updated.replace(b"</mergeCells>", merge_blob+b"</mergeCells>")
    updated = re.sub(rb'(<mergeCells\b[^>]*\bcount=")([0-9]+)(")', lambda m: m[1]+str(n_old+len(merges)).encode()+m[3], updated)
    new_data = etree.fromstring(updated).find(M+"sheetData")
    if old_rows != [etree.tostring(r, method="c14n") for r in list(new_data)[:len(old_rows)]]:
        raise ValueError("Original clinical worksheet rows changed during append")
    for r, recorded in zip(list(new_data)[len(old_rows):], rows):
        if int(r.get("r")) != recorded["row"] or [cell_value(c) for c in r] != recorded["values"]:
            raise ValueError("Appended clinical row readback differs from stored bundle")
    return updated, {"appended_rows": rows, "new_merged_ranges": merges,
                     "end": f"N{last}", "old_rows_exact": True}


def print_area_bytes(payload, sheet_name, scope, end):
    pattern = re.compile(rb"(<definedName\b[^>]*>)(.*?)(</definedName>)", re.DOTALL)
    matches = [m for m in pattern.finditer(payload)
               if re.search(rb'\bname="_xlnm.Print_Area"', m[1])
               and re.search(rf'\blocalSheetId="{scope}"'.encode(), m[1])]
    if len(matches) != 1:
        raise ValueError("Clinical worksheet requires exactly one existing print scope")
    m = matches[0]
    text = f"'{sheet_name}'!$A$1:$N${end[1:]}".encode()
    return payload[:m.start(2)]+text+payload[m.end(2):], {"sheet": sheet_name, "before": m[2].decode(), "after": text.decode()}


def enrich_bundle(source, destination, *, expected_source_sha256=None,
                  reporting_bundle=BUNDLE, expected_bundle_sha256=BUNDLE_SHA256,
                  sheet_names=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not destination.is_relative_to(ROOT / ".scratchpad"):
        raise ValueError("Clinical extension must stage separately within project scratch")
    if destination.exists():
        raise FileExistsError("Existing staged workbook is preserved")
    incoming = sha(source)
    if expected_source_sha256 is not None and incoming != expected_source_sha256:
        raise ValueError("Incoming workbook differs from the protected source pin")
    bundle = load_bundle(reporting_bundle, expected_bundle_sha256)
    families = {"expression_zeroing": "S2", "gene_consensus": "S3", "annotation_purity": "S4",
                "assay_rosters": "S5", "alternative_targets": "S6"}
    if sheet_names is not None:
        if set(sheet_names) != set(families) or len(set(sheet_names.values())) != len(families):
            raise ValueError("Clinical extension requires five distinct scientific-family destinations")
        families = dict(sheet_names)
    if any(re.fullmatch(r"S[1-9]", name) is None for name in families.values()):
        raise ValueError("Scientific-family destinations must be existing displayed tables")
    source_pins = {str(source): incoming, str(Path(reporting_bundle).resolve()): expected_bundle_sha256, str(Path(__file__).resolve()): sha(__file__)}
    details, changed_payloads = {}, {}
    with ZipFile(source) as before:
        sheets = resolve_sheets(before)
        paths = {s["name"]: s["part"] for s in sheets}
        old_parts = {info.filename: part_sha(before, info.filename) for info in before.infolist()}
        note_name = families["expression_zeroing"]
        note_part = paths[note_name]
        corrected, note = note_bytes(before.read(note_part), bundle["S2_note_correction"])
        if note["changed"]:
            changed_payloads[note_part] = corrected
        book_bytes = before.read("xl/workbook.xml")
        print_changes = []
        for family, block_sheet in (("assay_rosters", "S5"), ("alternative_targets", "S6")):
            name = families[family]
            part = paths[name]
            payload, details[name] = append_blocks(before.read(part), [b for b in bundle["blocks"] if b["sheet"] == block_sheet])
            if details[name]["appended_rows"]:
                changed_payloads[part] = payload
                book_bytes, change = print_area_bytes(book_bytes, name, next(i for i, s in enumerate(sheets) if s["name"] == name), details[name]["end"])
                print_changes.append(change)
        if book_bytes != before.read("xl/workbook.xml"):
            changed_payloads["xl/workbook.xml"] = book_bytes
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "w") as after:
            after.comment = before.comment
            for info in before.infolist():
                if info.filename in changed_payloads:
                    after.writestr(copy.copy(info), changed_payloads[info.filename])
                else:
                    with before.open(info.filename) as reader, after.open(copy.copy(info), "w") as writer:
                        shutil.copyfileobj(reader, writer, 1024*1024)
    with ZipFile(source) as before, ZipFile(destination) as after:
        if before.namelist() != after.namelist() or before.comment != after.comment:
            raise ValueError("Workbook ZIP membership/order/comment changed")
        final_parts = {info.filename: part_sha(after, info.filename) for info in after.infolist()}
        changed = [name for name in old_parts if old_parts[name] != final_parts[name]]
        if set(changed) != set(changed_payloads):
            raise ValueError("Unrelated workbook ZIP parts changed")
        annotation_part, gene_part = paths[families["annotation_purity"]], paths[families["gene_consensus"]]
        if old_parts[annotation_part] != final_parts[annotation_part] or old_parts[gene_part] != final_parts[gene_part]:
            raise ValueError("Protected S4 blocks or complete gene evidence changed")
        clinical_scopes = {str(i) for i, s in enumerate(sheets) if s["name"] in {families["assay_rosters"], families["alternative_targets"]}}
        original_names = [etree.tostring(n, method="c14n") for n in etree.fromstring(before.read("xl/workbook.xml")).iter(M+"definedName")
                          if not (n.get("name") == "_xlnm.Print_Area" and n.get("localSheetId") in clinical_scopes)]
        final_names = [etree.tostring(n, method="c14n") for n in etree.fromstring(after.read("xl/workbook.xml")).iter(M+"definedName")
                       if not (n.get("name") == "_xlnm.Print_Area" and n.get("localSheetId") in clinical_scopes)]
        if original_names != final_names:
            raise ValueError("Other table print/name metadata changed")
    if any(sha(p) != pin for p, pin in source_pins.items()):
        raise ValueError("Workbook, renderer, or reviewed bundle changed during staging")
    return {"status": "PASS", "incoming_sha256": incoming, "candidate_sha256": sha(destination),
            "candidate": str(destination), "source_inputs": source_pins,
            "reviewed_source_bindings": bundle["source_pins_at_build"],
            "changed_parts": changed, "part_sha256_before": old_parts, "part_sha256_after": final_parts,
            "sanctioned_existing_cell_changes": [{"sheet": note_name, **note}] if note["changed"] else [],
            "existing_cell_allowlist": [f"{note_name}!A21"], "old_cells_exact_except_allowlist": True,
            "scientific_family_destinations": families,
            "table_extensions": details, "print_area_changes": print_changes,
            "all_nine_sheets_retained": True, "complete_S3_gene_evidence_byte_exact": True,
            "existing_S4_all_rows_and_blocks_byte_exact": True, "other_print_scopes_exact": True,
            "protected_annotation_part": annotation_part, "protected_gene_part": gene_part,
            "unchanged_zip_parts_byte_exact": True,
            "scientific_models_scores_or_statistics_executed": False,
            "original_scientific_inputs_reopened": False,
            "reporting_bundle": {"path": str(Path(reporting_bundle).resolve()), "sha256": expected_bundle_sha256}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=ROOT / "docs/manuscript/supplementary_tables.xlsx")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-workbook-sha256", default=PROTECTED_WORKBOOK_SHA256)
    args = parser.parse_args()
    result = enrich_bundle(args.workbook, args.output, expected_source_sha256=args.expected_workbook_sha256)
    args.output.with_suffix(".reader_clinical_readback.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({"status": result["status"], "candidate": result["candidate"],
                      "sha256": result["candidate_sha256"], "changed_parts": result["changed_parts"],
                      "appended_rows": {s: len(d["appended_rows"]) for s, d in result["table_extensions"].items()}}))


if __name__ == "__main__":
    main()
