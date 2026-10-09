"""Protect scientific workbook cells and scoped metadata during cohort extension."""

import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import etree
from openpyxl import Workbook
from openpyxl.styles import Font

SOURCE = (
    Path(__file__).resolve().parents[3] / "scripts/manuscript/enrich_cohort_table.py"
)
spec = importlib.util.spec_from_file_location("cohort_extension", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
M = module.M
R = module.R


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    book = Workbook()
    book.remove(book.active)
    for name in ["S4", "S1", "S9", "S2", "S3", "S5", "S6", "S7", "S8"]:
        sheet = book.create_sheet(name)
        sheet.append([f"Supplementary Table {name[1:]} | fixture"])
        sheet.cell(3, 1, "group")
        sheet.cell(3, 2, "n")
        sheet.cell(3, 1).font = Font(bold=True)
        sheet.cell(4, 1, "original scientific observation")
        sheet.cell(4, 2, 516)
        sheet.merge_cells("A1:M1")
        sheet.print_area = "A1:M4"
        sheet.print_title_rows = "1:3"
    source = tmp_path / "original.xlsx"
    book.save(source)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"ROSMAP": {"n": 516}}))
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"n_donors": 516}))
    monkeypatch.setattr(
        module,
        "summary_rows",
        lambda d, c: [[module.MARKER], ["Cohort", "n"], ["Actual query roster", 762]],
    )
    return source, summary, coverage


def parts(path):
    with ZipFile(path) as z:
        return {name: z.read(name) for name in z.namelist()}


def test_extension_preserves_cells_other_sheets_and_correct_print_scope(
    inputs, tmp_path
):
    source, summary, coverage = inputs
    before = parts(source)
    target = tmp_path / "candidate.xlsx"
    report = module.enrich(source, target, summary_path=summary, coverage_path=coverage)
    after = parts(target)
    part = report["resolved_sheet_part"]
    assert part == "xl/worksheets/sheet2.xml"  # S1 is deliberately not physical sheet1.
    old = etree.fromstring(before[part])
    new = etree.fromstring(after[part])
    original_rows = old.find(M + "sheetData")
    current_rows = new.find(M + "sheetData")
    assert [etree.tostring(r, method="c14n") for r in original_rows] == [
        etree.tostring(r, method="c14n")
        for r in list(current_rows)[: len(original_rows)]
    ]
    assert {name for name in before if before[name] != after[name]} == {
        part,
        "xl/workbook.xml",
    }
    metadata = etree.fromstring(after["xl/workbook.xml"])
    names = list(metadata.find(M + "definedNames"))
    assert any(
        n.get("localSheetId") == "1"
        and n.get("name") == "_xlnm.Print_Area"
        and n.text == "'S1'!$A$1:$M$9"
        for n in names
    )
    assert not any(
        n.get("localSheetId") == "1" and n.get("name") == "_xlnm.Print_Titles"
        for n in names
    )
    assert module.sha(source) == report["incoming_sha256"]


def test_repeated_extension_refuses_duplicate_scientific_block(inputs, tmp_path):
    source, summary, coverage = inputs
    target = tmp_path / "candidate.xlsx"
    module.enrich(source, target, summary_path=summary, coverage_path=coverage)
    with pytest.raises(ValueError, match="already present"):
        module.enrich(
            target,
            tmp_path / "duplicate.xlsx",
            summary_path=summary,
            coverage_path=coverage,
        )


def test_mismatched_coverage_roster_refuses_before_candidate_write(inputs, tmp_path):
    source, summary, coverage = inputs
    coverage.write_text(json.dumps({"n_donors": 515}))
    target = tmp_path / "bad.xlsx"
    with pytest.raises(ValueError, match="actual modelling roster"):
        module.enrich(source, target, summary_path=summary, coverage_path=coverage)
    assert not target.exists()
