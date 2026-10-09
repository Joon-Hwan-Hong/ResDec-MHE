"""Stage the complete gene-consensus table without rewriting existing worksheets.

Copies the original eight-sheet OPC package, appends one worksheet and one
scientific-number style, then reads every new cell back against the source CSV.
Outputs are restricted to project scratch space. No analysis or master writes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from time import monotonic
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import openpyxl
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supplementary_table_metadata import (
    gene_csv_name,
    gene_provenance_name,
    load_numbering,
    workbook_metadata,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus"
SOURCE_CSV = SOURCE_DIR / "per_gene_consensus.csv"
PRODUCER = ROOT / "scripts/resdec_mhe/resilience_ops/run_moderation_only_consensus.py"
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
NEW_PART = "xl/worksheets/sheet_S9_gene_consensus.xml"
HEADER_ROW = 12
FIRST_DATA_ROW = HEADER_ROW + 1
FIELDS = (
    "cell_type", "gene", "n_methods_used", "p_gcm_independence",
    "p_formal_mediation", "p_interaction_term_de", "p_quantile_regression",
    "n_methods_sig", "rra_p", "rra_q_storey", "cct_p", "cct_q_storey",
)
HEADERS = (
    "Cell type (source label)\ncell_type", "Gene symbol\ngene",
    "Available methods before filling\nn_methods_used",
    "Partial association p\np_gcm_independence",
    "Mediation p\np_formal_mediation",
    "Product-term interaction p\np_interaction_term_de",
    "Inter-quantile regression p\np_quantile_regression",
    "Methods with uncorrected p < 0.10\nn_methods_sig",
    "Robust rank aggregation p\nrra_p", "RRA Storey q\nrra_q_storey",
    "Cauchy combination p\ncct_p", "CCT Storey q\ncct_q_storey",
)
COUNTS = {"n_methods_used", "n_methods_sig"}
CHANGED_PARTS = {
    "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
    "[Content_Types].xml", "xl/styles.xml",
}
PRECISION_SOURCE = "https://support.microsoft.com/en-us/excel/excel-specifications-and-limits"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialize(root) -> bytes:
    return etree.tostring(root, encoding="utf-8", xml_declaration=False)


def append_number_style(data: bytes, base_style: int) -> tuple[bytes, int]:
    """Append a format/style; original style indexes and definitions are retained."""
    root = etree.fromstring(data)
    formats = root.find(f"{{{MAIN_NS}}}numFmts")
    if formats is None:
        formats = etree.Element(f"{{{MAIN_NS}}}numFmts", count="0")
        root.insert(0, formats)
    number_id = max([163] + [int(e.get("numFmtId")) for e in formats]) + 1
    etree.SubElement(formats, f"{{{MAIN_NS}}}numFmt", numFmtId=str(number_id),
                     formatCode="0.000E+00")
    formats.set("count", str(len(formats)))
    styles = root.find(f"{{{MAIN_NS}}}cellXfs")
    style = deepcopy(styles[base_style])
    style.set("numFmtId", str(number_id))
    new_id = len(styles)
    styles.append(style)
    styles.set("count", str(len(styles)))
    return serialize(root), new_id


def source_styles(package: ZipFile) -> dict[str, int]:
    root = etree.fromstring(package.read("xl/worksheets/sheet1.xml"))
    cells = {e.get("r"): e for e in root.iter(f"{{{MAIN_NS}}}c")}
    return {key: int(cells[ref].get("s", "0")) for key, ref in
            (("title", "A1"), ("header", "A3"), ("text", "A4"), ("number", "B4"))}


def cell_xml(ref: str, value: str, style: int, text: bool) -> str:
    if value == "":
        return f'<c r="{ref}" s="{style}"/>'
    if text:
        return (f'<c r="{ref}" s="{style}" t="inlineStr"><is>'
                f'<t xml:space="preserve">{escape(value)}</t></is></c>')
    return f'<c r="{ref}" s="{style}" t="n"><v>{escape(value)}</v></c>'


def write_gene_xml(path: Path, source: Path, styles: dict[str, int],
                   expected_rows: int, expected_types: int, display_number: int) -> dict:
    """Stream stored cells verbatim; no q-value, missingness or label substitution."""
    notes = [
        f"Supplementary Table {display_number} | Complete gene–cell-type mixed-association evidence",
        (f"One row is one cell-type–gene pair. The table contains all {expected_rows:,} pairs "
         f"across {expected_types} cell types and {expected_rows // expected_types:,} genes."),
        ("Method p columns contain the stored partial-association, mediation, product-term "
         "interaction and inter-quantile regression results."),
        "The four procedures have distinct estimands and contribute to a mixed-association consensus.",
        ("A stored method p value of 0.5 can represent a valid result or a replacement for an "
         "unavailable result. n_methods_used counts available method fits before replacement."),
        "n_methods_sig counts methods with stored uncorrected p values below 0.10.",
        ("Robust rank aggregation (RRA) is the primary mixed consensus; Cauchy combination "
         "(CCT) is the secondary aggregation."),
        "Each Storey q column was computed across the full gene–cell-type pair family.",
        ("The source label Splatter is retained and identifies the sparse SST/NPY/NOS1-expressing "
         "population in the manuscript."),
        "p and q values use scientific notation; the companion CSV retains their full precision.",
    ]
    cts, genes, used, blanks = Counter(), set(), Counter(), Counter()
    seen = set()
    row_count = 0
    with path.open("w", encoding="utf-8", newline="") as out:
        out.write(f'<worksheet xmlns="{MAIN_NS}"><sheetPr><pageSetUpPr fitToPage="1"/></sheetPr>')
        out.write(f'<dimension ref="A1:L{HEADER_ROW + expected_rows}"/>')
        out.write('<sheetViews><sheetView workbookViewId="0" zoomScale="85">'
                  f'<pane xSplit="2" ySplit="{HEADER_ROW}" topLeftCell="C{FIRST_DATA_ROW}" '
                  'activePane="bottomRight" state="frozen"/></sheetView></sheetViews>')
        out.write('<sheetFormatPr defaultRowHeight="18"/><cols>')
        for col, width in enumerate((31, 20, 18, 19, 19, 22, 22, 19, 18, 18, 18, 18), 1):
            out.write(f'<col min="{col}" max="{col}" width="{width}" customWidth="1"/>')
        out.write('</cols><sheetData>')
        for row_no, note in enumerate(notes, 1):
            height = 24 if row_no in (1, 2, 4) else 36
            style = styles["title"] if row_no == 1 else styles["text"]
            out.write(f'<row r="{row_no}" ht="{height}" customHeight="1">'
                      + cell_xml(f"A{row_no}", note, style, True) + '</row>')
        out.write(f'<row r="{HEADER_ROW}" ht="66" customHeight="1">')
        for i, header in enumerate(HEADERS):
            out.write(cell_xml(f"{chr(65+i)}{HEADER_ROW}", header, styles["header"], True))
        out.write('</row>')
        with source.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("Source CSV schema differs from the 12-field contract")
            for row_count, row in enumerate(reader, 1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed source row {row_count}")
                pair = (row["cell_type"], row["gene"])
                if not all(pair) or pair in seen:
                    raise ValueError(f"Missing or duplicate pair at source row {row_count}")
                seen.add(pair)
                cts[pair[0]] += 1
                genes.add(pair[1])
                used[row["n_methods_used"]] += 1
                excel_row = HEADER_ROW + row_count
                out.write(f'<row r="{excel_row}" ht="30" customHeight="1">')
                for i, field in enumerate(FIELDS):
                    value = row[field]
                    is_text = i < 2
                    if value == "":
                        blanks[field] += 1
                    elif not is_text:
                        number = Decimal(value)
                        if not number.is_finite():
                            raise ValueError(f"Non-finite stored number at {row_count}/{field}")
                        if field in COUNTS:
                            if number != int(number) or not 0 <= number <= 4:
                                raise ValueError(f"Invalid method count at {row_count}/{field}")
                        elif not 0 <= number <= 1:
                            raise ValueError(f"Invalid stored p/q at {row_count}/{field}")
                    style = (styles["text"] if is_text else styles["number"]
                             if field in COUNTS else styles["scientific"])
                    out.write(cell_xml(f"{chr(65+i)}{excel_row}", value, style, is_text))
                out.write('</row>')
                if row_count % 25000 == 0:
                    print(f"Written {row_count:,} of {expected_rows:,} rows", flush=True)
        if row_count != expected_rows or len(cts) != expected_types:
            raise ValueError(f"Source shape differs: {row_count} rows, {len(cts)} cell types")
        if set(cts.values()) != {len(genes)}:
            raise ValueError("Source cell types do not each cover the complete gene roster")
        out.write('</sheetData>')
        out.write(f'<autoFilter ref="A{HEADER_ROW}:L{HEADER_ROW+row_count}"/>')
        out.write('<mergeCells count="10">')
        for row_no in range(1, 11):
            out.write(f'<mergeCell ref="A{row_no}:L{row_no}"/>')
        out.write('</mergeCells><printOptions horizontalCentered="1"/>'
                  '<pageMargins left="0.3" right="0.3" top="0.4" bottom="0.4" header="0.2" footer="0.2"/>'
                  '<pageSetup paperSize="8" orientation="landscape" fitToWidth="1" fitToHeight="0"/>'
                  '</worksheet>')
    return {"rows": row_count, "cell_types": len(cts), "genes": len(genes),
            "rows_per_cell_type": dict(cts), "n_methods_used": dict(used),
            "blank_source_fields": dict(blanks)}


def package_gene(source: Path, destination: Path, sheet_xml: Path,
                 style_data: bytes, display_number: int) -> list[str]:
    with ZipFile(source) as original:
        workbook = etree.fromstring(original.read("xl/workbook.xml"))
        sheets = workbook.find(f"{{{MAIN_NS}}}sheets")
        names = [s.get("name") for s in sheets]
        expected = [f"S{i}" for i in range(1, 10) if i != display_number]
        if names != expected or NEW_PART in original.namelist():
            raise ValueError("Input must contain the eight reporting tables with the gene-table number reserved")
        relations = etree.fromstring(original.read("xl/_rels/workbook.xml.rels"))
        rel_ids = {r.get("Id") for r in relations}
        number = 1
        while f"rId{number}" in rel_ids:
            number += 1
        rel_id = f"rId{number}"
        etree.SubElement(sheets, f"{{{MAIN_NS}}}sheet", name=f"S{display_number}",
                         sheetId=str(max(int(s.get("sheetId")) for s in sheets)+1),
                         attrib={f"{{{DOC_REL_NS}}}id": rel_id})
        etree.SubElement(relations, f"{{{REL_NS}}}Relationship", Id=rel_id,
                         Type=DOC_REL_NS+"/worksheet", Target="worksheets/sheet_S9_gene_consensus.xml")
        types = etree.fromstring(original.read("[Content_Types].xml"))
        etree.SubElement(types, f"{{{CT_NS}}}Override", PartName="/"+NEW_PART,
                         ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml")
        edits = {"xl/workbook.xml": workbook_metadata(serialize(workbook), {n: n for n in range(1, 10)}),
                 "xl/_rels/workbook.xml.rels": serialize(relations),
                 "[Content_Types].xml": serialize(types), "xl/styles.xml": style_data}
        with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=6) as result:
            for info in original.infolist():
                result.writestr(info, edits.get(info.filename, original.read(info.filename)))
            info = ZipInfo(NEW_PART, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            result.writestr(info, sheet_xml.read_bytes())
    return names


def verify_preservation(source: Path, candidate: Path) -> dict:
    with ZipFile(source) as old, ZipFile(candidate) as new:
        if new.testzip() is not None:
            raise ValueError("Candidate ZIP CRC check failed")
        preserved = {}
        for name in old.namelist():
            if name in CHANGED_PARTS:
                continue
            a, b = old.read(name), new.read(name)
            if a != b:
                raise ValueError(f"Original workbook part changed: {name}")
            preserved[name] = hashlib.sha256(a).hexdigest()
        before = etree.fromstring(old.read("xl/styles.xml"))
        after = etree.fromstring(new.read("xl/styles.xml"))
        for original in before:
            current = after.find(original.tag)
            if current is None:
                raise ValueError("Existing style section removed")
            if etree.QName(original).localname in {"numFmts", "cellXfs"}:
                if len(current) != len(original)+1:
                    raise ValueError("Style extension must append exactly one definition")
                pairs = zip(original, current)
            else:
                pairs = [(original, current)]
            for a, b in pairs:
                if etree.tostring(a, method="c14n") != etree.tostring(b, method="c14n"):
                    raise ValueError("An existing style definition changed")
    return {"original_parts_byte_preserved": preserved,
            "eight_original_worksheet_XML_parts_byte_identical": True,
            "existing_style_definitions_and_indexes_preserved": True}


def verify_readback(candidate: Path, source: Path, expected_rows: int, display_number: int) -> dict:
    book = openpyxl.load_workbook(candidate, read_only=True, data_only=False)
    try:
        if book.sheetnames != [f"S{i}" for i in range(1, 10)]:
            raise ValueError("Worksheet names/order changed")
        sheet = book[f"S{display_number}"]
        if not sheet["A1"].value.startswith(f"Supplementary Table {display_number} |"):
            raise ValueError("Complete gene-table title has the wrong display number")
        if tuple(next(sheet.iter_rows(min_row=HEADER_ROW, max_row=HEADER_ROW,
                                      values_only=True))) != HEADERS:
            raise ValueError("Readable column headers changed")
        rows = sheet.iter_rows(min_row=FIRST_DATA_ROW, values_only=False)
        comparisons, blanks = 0, 0
        with source.open(newline="", encoding="utf-8") as stream:
            for i, record in enumerate(csv.DictReader(stream), 1):
                cells = next(rows, None)
                if cells is None or len(cells) != len(FIELDS):
                    raise ValueError(f"Truncated worksheet at source row {i}")
                for field, cell in zip(FIELDS, cells):
                    raw, got = record[field], cell.value
                    if raw == "":
                        if got is not None:
                            raise ValueError(f"Missing source cell changed at {i}/{field}")
                        blanks += 1
                    elif field in FIELDS[:2]:
                        if got != raw or cell.data_type != "s":
                            raise ValueError(f"Label/type changed at {i}/{field}")
                    else:
                        if cell.data_type != "n" or isinstance(got, bool) or not isinstance(got, (int, float)):
                            raise ValueError(f"Numeric cell/type changed at {i}/{field}")
                        expected, observed = Decimal(raw), Decimal(str(got))
                        tolerance = (Decimal(0) if expected == 0 or field in COUNTS
                                     else Decimal(1).scaleb(expected.adjusted()-14))
                        if abs(expected-observed) > tolerance:
                            raise ValueError(f"Numeric readback outside 15-digit tolerance at {i}/{field}")
                    comparisons += 1
                if i % 25000 == 0:
                    print(f"Read back {i:,} of {expected_rows:,} rows", flush=True)
        if i != expected_rows or next(rows, None) is not None:
            raise ValueError("Worksheet/source row counts differ")
        return {"source_rows_checked": i, "cells_checked": comparisons,
                "blank_cells_checked": blanks, "row_order_and_types_passed": True,
                "numeric_tolerance": "one unit in the 15th significant decimal digit; zero/counts exact",
                "precision_reference": PRECISION_SOURCE}
    finally:
        book.close()


def stage(out: Path, *, workbook: Path, source: Path = SOURCE_CSV,
          display_number: int | None = None,
          expected_rows: int = 148335, expected_types: int = 31) -> dict:
    display_number = load_numbering()[9] if display_number is None else display_number
    if type(display_number) is not int or not 1 <= display_number <= 9:
        raise ValueError("Gene-table display number must be an integer from one to nine")
    out, source, workbook = out.resolve(), source.resolve(), workbook.resolve()
    scratch = (ROOT / ".scratchpad").resolve()
    if not out.is_relative_to(scratch) or "baseline" in out.relative_to(scratch).parts:
        raise ValueError("Stage output must be project scratch outside protected baselines")
    out.mkdir(parents=True, exist_ok=True)
    before = {str(source): sha256(source), str(workbook): sha256(workbook)}
    started = monotonic()
    with tempfile.TemporaryDirectory(prefix=".gene-stage-", dir=out) as temp_name:
        temp = Path(temp_name)
        with ZipFile(workbook) as package:
            styles = source_styles(package)
            style_data, styles["scientific"] = append_number_style(package.read("xl/styles.xml"), styles["number"])
        counts = write_gene_xml(temp / "gene.xml", source, styles, expected_rows, expected_types, display_number)
        staged_book = temp / "candidate.xlsx"
        names = package_gene(workbook, staged_book, temp / "gene.xml", style_data, display_number)
        preservation = verify_preservation(workbook, staged_book)
        readback = verify_readback(staged_book, source, expected_rows, display_number)
        companion = temp / "source.csv"
        shutil.copyfile(source, companion)
        if sha256(companion) != before[str(source)]:
            raise ValueError("CSV companion differs from source bytes")
        if any(sha256(Path(p)) != h for p, h in before.items()):
            raise ValueError("An input changed during staging")
        target = out / "supplementary_tables_gene_candidate.xlsx"
        csv_target = out / gene_csv_name(display_number)
        result = {"status": "PASS", "completed_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": monotonic()-started, "source_hashes": before,
                  "producer": str(PRODUCER), "producer_sha256": sha256(PRODUCER),
                  "script_sha256": sha256(Path(__file__)), "original_sheets": names,
                  "new_sheet": f"S{display_number}", "scientific_family_id": "gene_consensus",
                  "columns": list(FIELDS), "data_start_row": FIRST_DATA_ROW,
                  "counts": counts, "preservation": preservation, "readback": readback,
                  "csv_companion_byte_identical": True, "new_scientific_fits": 0,
                  "outputs": {"workbook": str(target), "csv": str(csv_target)},
                  "output_sha256": {"workbook": sha256(staged_book), "csv": sha256(companion)}}
        staged_book.replace(target)
        companion.replace(csv_target)
        report_temp = temp / "provenance.json"
        report_temp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
        report_temp.replace(out / gene_provenance_name(display_number))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workbook", type=Path, required=True,
                        help="staged eight reporting sheets with the gene-table number reserved")
    parser.add_argument("--numbering-map", type=Path,
                        help="complete scientific-family/display map; defaults to the manuscript map")
    args = parser.parse_args()
    result = stage(args.out_dir, workbook=args.workbook, display_number=load_numbering(args.numbering_map)[9])
    print(json.dumps({"status": result["status"], "counts": result["counts"],
                      "readback": result["readback"], "outputs": result["outputs"],
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
