"""Clinical reporting preserves saved cells and rejects source/bundle drift."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pytest
from lxml import etree
from openpyxl.styles import Alignment, Font

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("clinical_reporting", ROOT / "scripts/manuscript/enrich_reader_clinical_tables_20261007.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def fixture_workbook(path):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for i in range(1, 10):
        sheet = book.create_sheet(f"S{i}")
        for address, text in {"A1": f"Supplementary Table {i} | Original",
                              "A3": "Original header", "A4": "Retained scientific label",
                              "B4": -0.125, "N4": "Retained edge cell"}.items():
            sheet[address] = text
            sheet[address].alignment = Alignment(wrap_text=True, vertical="top")
            sheet[address].font = Font(size=10, bold=address in {"A1", "A3"})
        sheet.merge_cells("A1:N1")
        sheet.print_area = "A1:N4"
    book["S2"]["A21"] = (helper.load_bundle()["S2_note_correction"]["old_phrase"]
                          + " median-present means a nonzero median nucleus count per donor.")
    book["S2"].print_area = "A1:N21"
    book.save(path)
    book.close()


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    source = tmp_path / "original.xlsx"
    fixture_workbook(source)
    return source, tmp_path / ".scratchpad/candidate.xlsx"


def test_actual_appended_rows_preserve_original_nine_sheet_cells(fixture, monkeypatch):
    source, candidate = fixture
    original_open = Path.open
    def reporting_reads_only(path, *args, **kwargs):
        if "__datasets" in str(path) or "/outputs/" in str(path):
            pytest.fail("Clinical renderer reopened an original scientific input")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", reporting_reads_only)
    result = helper.enrich_bundle(source, candidate, expected_source_sha256=helper.sha(source))
    assert result["status"] == "PASS"
    assert result["existing_cell_allowlist"] == ["S2!A21"]
    assert result["scientific_models_scores_or_statistics_executed"] is False
    assert result["original_scientific_inputs_reopened"] is False
    with ZipFile(source) as before, ZipFile(candidate) as after:
        paths = {s["name"]:s["part"] for s in helper.resolve_sheets(before)}
        assert set(result["changed_parts"]) == {paths["S2"], paths["S5"], paths["S6"], "xl/workbook.xml"}
        for name in before.namelist():
            if name not in result["changed_parts"]:
                assert before.read(name) == after.read(name)
        for name in ("S5", "S6"):
            old = list(etree.fromstring(before.read(paths[name])).find(helper.M+"sheetData"))
            new = list(etree.fromstring(after.read(paths[name])).find(helper.M+"sheetData"))
            assert [etree.tostring(r,method="c14n") for r in old] == [etree.tostring(r,method="c14n") for r in new[:len(old)]]
            tokens = [[helper.cell_value(c) for c in r] for r in new]
            for block in helper.load_bundle()["blocks"]:
                if block["sheet"] == name:
                    start = tokens.index([block["identity"]])
                    assert tokens[start:start+len(block["rows"])] == block["rows"]
        assert b"Splatter" in after.read(paths["S2"])
        assert b"SST/NPY/NOS1-enriched DLPFC component" in after.read(paths["S2"])


def test_repeat_extension_keeps_existing_rows_and_all_parts_exact(fixture):
    source, candidate = fixture
    helper.enrich_bundle(source, candidate)
    second = candidate.with_name("repeat.xlsx")
    result = helper.enrich_bundle(candidate, second)
    assert result["changed_parts"] == []
    assert result["sanctioned_existing_cell_changes"] == []
    assert all(not r["appended_rows"] for r in result["table_extensions"].values())
    with ZipFile(candidate) as a, ZipFile(second) as b:
        assert all(a.read(name) == b.read(name) for name in a.namelist())


def test_wrong_protected_source_refuses_before_writing(fixture):
    source, candidate = fixture
    with pytest.raises(ValueError,match="protected source pin"):
        helper.enrich_bundle(source, candidate, expected_source_sha256="0"*64)
    assert not candidate.exists()


def test_reporting_bundle_tamper_refuses_before_writing(fixture):
    source, candidate = fixture
    altered = candidate.parent.parent / "altered.json"
    data = copy.deepcopy(helper.load_bundle())
    data["blocks"][0]["rows"][2][4] = 0.9999
    altered.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="review pin"):
        helper.enrich_bundle(source, candidate, reporting_bundle=altered)
    assert not candidate.exists()


def test_existing_appended_scientific_value_drift_is_rejected(fixture):
    source, candidate = fixture
    helper.enrich_bundle(source, candidate)
    corrupt = candidate.with_name("corrupt.xlsx")
    with ZipFile(candidate) as before:
        paths = {s["name"]:s["part"] for s in helper.resolve_sheets(before)}
        original = before.read(paths["S5"])
        assert original.count(b"<v>0.1438</v>") == 1
        changed = original.replace(b"<v>0.1438</v>", b"<v>0.9999</v>")
        with ZipFile(corrupt,"w") as after:
            for info in before.infolist():
                after.writestr(copy.copy(info), changed if info.filename==paths["S5"] else before.read(info.filename))
    refused = candidate.with_name("refused.xlsx")
    with pytest.raises(ValueError,match="differs from its pinned rows"):
        helper.enrich_bundle(corrupt, refused)
    assert not refused.exists()


def test_chain_rejects_broken_predecessor_and_false_protected_readback():
    spec = importlib.util.spec_from_file_location("table_builder_chain", ROOT / "scripts/manuscript/build_supplementary_tables.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    report = {"refinement_readback":{"status":"PASS","candidate_sha256":"predecessor"},
              "reader_clinical_readback":{"status":"PASS","incoming_sha256":"predecessor",
                  "candidate_sha256":"final","existing_S4_all_rows_and_blocks_byte_exact":True,
                  "complete_S3_gene_evidence_byte_exact":True,"old_cells_exact_except_allowlist":True}}
    builder.validate_reader_extension_chain(report,"final")
    broken = copy.deepcopy(report)
    broken["reader_clinical_readback"]["incoming_sha256"] = "unrelated"
    with pytest.raises(ValueError,match="extension chain"):
        builder.validate_reader_extension_chain(broken,"final")
    broken = copy.deepcopy(report)
    broken["reader_clinical_readback"]["existing_S4_all_rows_and_blocks_byte_exact"] = False
    with pytest.raises(ValueError,match="protected S3/S4"):
        builder.validate_reader_extension_chain(broken,"final")
