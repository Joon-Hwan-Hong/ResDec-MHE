"""Real ZIP title/print-scope fixtures; no scientific-table generation."""

import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pytest
from lxml import etree
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "table_metadata_fixture", ROOT / "scripts/manuscript/supplementary_table_metadata.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
SOURCE = {n: n for n in range(1, 10)}
TARGET = dict(zip(range(1, 10), [1, 8, 4, 5, 3, 9, 7, 6, 2]))


def source_book(path):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for n in range(1, 10):
        sheet = book.create_sheet(f"S{n}")
        sheet["A1"] = f"Supplementary Table {n} | Source family {n}"
        sheet["A1"].font = Font(size=11, bold=True)
        sheet["B4"] = .123456789012345
        sheet["D8"] = "=SUM(B4,B4)"
        sheet.column_dimensions["B"].width = 37
        sheet.row_dimensions[8].height = 31
        sheet.print_title_rows = "1:3"
        sheet.print_area = "A1:D8"
    book.active = 8
    book.save(path)


def test_reorder_preserves_scientific_bytes_and_styles_and_moves_print_scope(tmp_path):
    source, target = tmp_path / "source.xlsx", tmp_path / "numbered.xlsx"
    source_book(source)
    report = M.renumber_workbook(source, target, source_numbering=SOURCE, target_numbering=TARGET)
    book = openpyxl.load_workbook(target)
    assert book.sheetnames == [f"S{n}" for n in range(1, 10)]
    assert book.active.title == "S2"
    for old, new in TARGET.items():
        sheet = book[f"S{new}"]
        assert sheet["A1"].value == f"Supplementary Table {new} | Source family {old}"
        assert sheet["A1"].font.size == 11 and sheet["A1"].font.bold
        assert sheet["B4"].value == .123456789012345
        assert sheet["D8"].value == "=SUM(B4,B4)"
        assert sheet.print_title_rows == "$1:$3"
        assert f"'S{new}'!$A$1:$D$8" == str(sheet.print_area)
        assert sheet.column_dimensions["B"].width == 37 and sheet.row_dimensions[8].height == 31
    with ZipFile(source) as before, ZipFile(target) as after:
        assert before.namelist() == after.namelist()
        assert before.read("xl/styles.xml") == after.read("xl/styles.xml")
        for n in range(1, 10):
            part = f"xl/worksheets/sheet{n}.xml"
            assert M.title_number(after.read(part), TARGET[n], n) == before.read(part)
        root = etree.fromstring(after.read("xl/workbook.xml"))
        for item in root.iter(f"{{{M.MAIN_NS}}}definedName"):
            number = int(item.get("localSheetId")) + 1
            assert item.text.startswith(f"'S{number}'!")
    assert report["all_other_worksheet_bytes_and_styles_identical"]
    assert report["named_print_references_and_scope_reassigned"]


def test_wrong_visible_title_refuses_without_destination(tmp_path):
    source, target = tmp_path / "source.xlsx", tmp_path / "numbered.xlsx"
    source_book(source)
    book = openpyxl.load_workbook(source)
    book["S9"]["A1"] = "Supplementary Table 2 | Incorrect source number"
    book.save(source)
    with pytest.raises(ValueError, match="title differs"):
        M.renumber_workbook(source, target, source_numbering=SOURCE, target_numbering=TARGET)
    assert not target.exists() and not list(tmp_path.glob(".table-numbering-*"))


def test_cross_sheet_scientific_formula_requires_separate_procedure(tmp_path):
    source, target = tmp_path / "source.xlsx", tmp_path / "numbered.xlsx"
    source_book(source)
    book = openpyxl.load_workbook(source)
    book["S1"]["D8"] = "='S9'!B4"
    book.save(source)
    with pytest.raises(ValueError, match="cross-sheet scientific formula"):
        M.renumber_workbook(source, target, source_numbering=SOURCE, target_numbering=TARGET)
    assert not target.exists()


def test_named_map_covers_complete_gene_family_and_rejects_boolean_numbers(tmp_path):
    path = tmp_path / "map.json"
    named = {M.FAMILY_IDS[n]: display for n, display in TARGET.items()}
    path.write_text(json.dumps({"family_to_display": named}))
    assert M.load_numbering(path) == TARGET
    named["gene_consensus"] = True
    path.write_text(json.dumps({"family_to_display": named}))
    with pytest.raises(ValueError, match="nine families"):
        M.load_numbering(path)
