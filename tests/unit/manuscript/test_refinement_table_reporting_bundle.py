"""Reviewed refinement rows survive ordinary reporting without scientific inputs."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "scripts/manuscript/enrich_refinement_tables_20261007.py"
spec = importlib.util.spec_from_file_location("reader_refinement_tables", SOURCE)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workbook(path, target="S4", *, title=None):
    """Nine sheets with nontrivial relationship targets and untouched package parts."""
    names = [f"S{i}" for i in range(1, 10)]
    parts = {}
    sheets, links, scopes = [], [], []
    for i, name in enumerate(names):
        part = f"worksheets/retained_{97-i}.xml"
        sheets.append(f'<sheet name="{name}" sheetId="{i+1}" r:id="link{i}"/>')
        links.append(f'<Relationship Id="link{i}" Target="{part}"/>')
        scopes += [f'<definedName name="_xlnm.Print_Area" localSheetId="{i}">{name}!$A$1:$C$4</definedName>',
                   f'<definedName name="_xlnm.Print_Titles" localSheetId="{i}">{name}!$1:$3</definedName>']
        heading = title if name == target and title else f"Supplementary Table {name}. {helper.LEGACY_TITLE_SUFFIX}"
        rows = [helper.row_xml([heading], 1, "1"),
                helper.row_xml([f"{name} original", 2.125, "retained"], 2),
                helper.row_xml(["Header", "Original column"], 3, "2"),
                helper.row_xml(["Original scientific row", -0.125, "source"], 4)]
        parts[f"xl/{part}"] = (f'<worksheet xmlns="{helper.NS}"><dimension ref="A1:C4"/><sheetData>'.encode()
                                  + b"".join(rows) + b'</sheetData></worksheet>')
    parts["xl/workbook.xml"] = (f'<workbook xmlns="{helper.NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                                + "".join(sheets) + '</sheets><definedNames>' + "".join(scopes) + '</definedNames></workbook>').encode()
    parts["xl/_rels/workbook.xml.rels"] = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                           + "".join(links) + '</Relationships>').encode()
    parts["docProps/custom.xml"] = b"untouched reporting metadata"
    parts["xl/styles.xml"] = b"untouched styles"
    with ZipFile(path, "w") as package:
        package.comment = b"keep workbook archive comment"
        for name, value in parts.items():
            package.writestr(name, value)
    return parts


def rows_from_package(path, sheet_name):
    with ZipFile(path) as package:
        _, sheets = helper.resolve_sheets(package)
        part = next(s["part"] for s in sheets if s["name"] == sheet_name)
        tree = etree.fromstring(package.read(part))
        rows = list(tree.find(helper.M + "sheetData"))
        return part, rows


def values(row):
    return [helper.cell_value(cell, []) for cell in row]


def serialized(v):
    return repr(v) if isinstance(v, (int, float)) else str(v)


def stage_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    source = tmp_path / "before.xlsx"
    destination = tmp_path / ".scratchpad/after.xlsx"
    return source, destination


def pre_relabel_values(row, relabelled):
    """Cell values with the reviewed 8 October S4 relabels undone, by cell address."""
    return [relabelled.get(cell.get("r"), helper.cell_value(cell, [])) for cell in row]


def test_committed_bundle_matches_every_retained_published_cell():
    bundle = helper.load_reporting_bundle()
    _, rows = rows_from_package(ROOT / "docs/manuscript/supplementary_tables.xlsx", "S4")
    edits = json.loads((ROOT / "docs/manuscript/reader_relabel_table_edits_20261008.json").read_text())
    relabelled = {e["cell"]: e["old"] for e in edits["families"]["annotation_purity"]["cells"]}
    tokens = [pre_relabel_values(row, relabelled) for row in rows]
    for block in bundle["blocks"]:
        first = tokens.index([block["identity"]])
        assert tokens[first:first+len(block["rows"])] == [list(map(serialized, row)) for row in block["rows"]]
    assert bundle["provenance"]["validation"]["retained_cells"] == 2932
    assert bundle["provenance"]["validation"]["new_scientific_estimators"] == 0


def test_bundle_writer_preserves_nine_sheets_and_only_sanctions_a1(tmp_path, monkeypatch):
    source, destination = stage_paths(tmp_path, monkeypatch)
    before_parts = workbook(source)
    monkeypatch.setattr(helper, "source_blocks", lambda *a: pytest.fail("live scientific source requested"))
    monkeypatch.setattr(helper, "completed_psychad_rows", lambda *a: pytest.fail("live PsychAD cache requested"))
    report = helper.enrich_bundle(source, destination, sheet_name="S4")
    assert report["status"] == "PASS"
    assert report["published_title"] == helper.published_title(4)
    assert report["old_rows_and_cells_exact"] is False
    assert report["old_cells_exact_except_sanctioned_A1"] is True
    assert report["sanctioned_original_cell_changes"] == [{"cell":"A1", "before":f"Supplementary Table S4. {helper.LEGACY_TITLE_SUFFIX}",
                                                          "after":helper.published_title(4), "changed":True}]
    assert report["reporting_bundle"]["scientific_inputs_reopened"] is False
    assert report["scientific_models_statistics_or_scores_executed"] is False
    assert report["regional_marker_records"]["marker_rows"] == 100
    assert report["PsychAD_completed_reporting"]["frozen_readings"] == 20
    assert report["PsychAD_completed_reporting"]["ensembles"] == 4
    part, before_rows = rows_from_package(source, "S4")
    _, after_rows = rows_from_package(destination, "S4")
    for old, new in zip(before_rows[1:], after_rows[1:]):
        assert etree.tostring(old, method="c14n") == etree.tostring(new, method="c14n")
    assert values(after_rows[0]) == [helper.published_title(4)]
    with ZipFile(source) as before, ZipFile(destination) as after:
        assert before.namelist() == after.namelist()
        assert before.comment == after.comment
        changed = {name for name in before.namelist() if before.read(name) != after.read(name)}
        assert changed == {part, "xl/workbook.xml"}
        for name, raw in before_parts.items():
            if name not in changed:
                assert after.read(name) == raw
        _, sheets = helper.resolve_sheets(after)
        assert {s["name"] for s in sheets} == {f"S{i}" for i in range(1,10)}
        old_names = etree.fromstring(before.read("xl/workbook.xml")).find(helper.M+"definedNames")
        new_names = etree.fromstring(after.read("xl/workbook.xml")).find(helper.M+"definedNames")
        for old, new in zip(old_names,new_names):
            if not (old.get("name")=="_xlnm.Print_Area" and old.get("localSheetId")=="3"):
                assert etree.tostring(old,method="c14n")==etree.tostring(new,method="c14n")
    frozen = next(row for row in after_rows if len(row)==32 and values(row)[4]=="Frozen model")
    assert [cell.get("r").rstrip("0123456789") for cell in frozen][-6:] == ["AA","AB","AC","AD","AE","AF"]
    expected = next(row for row in helper.load_reporting_bundle()["blocks"][5]["rows"] if len(row)==32 and row[4]=="Frozen model")
    assert values(frozen)[26:] == list(map(serialized,expected[26:]))
    assert all(not path.endswith((".npz",".pt",".ckpt")) for path in report["source_inputs"])


def test_numbering_relocates_scientific_family_without_relabeling_values(tmp_path, monkeypatch):
    source, destination = stage_paths(tmp_path, monkeypatch)
    workbook(source,target="S5")
    report=helper.enrich_bundle(source,destination,sheet_name="S5")
    assert report["sheet_name"]=="S5"
    assert report["published_title"]==helper.published_title(5)
    with ZipFile(source) as a, ZipFile(destination) as b:
        _, sheets=helper.resolve_sheets(a)
        for sheet in sheets:
            if sheet["name"]!="S5":assert a.read(sheet["part"])==b.read(sheet["part"])


def test_original_source_api_keeps_its_title_and_source_consumers(tmp_path,monkeypatch):
    source,destination=stage_paths(tmp_path,monkeypatch);workbook(source)
    bundle=json.loads(helper.DEFAULT_REPORTING_BUNDLE.read_text())
    calls=[]
    def static(*paths):
        calls.append("static")
        return copy.deepcopy([b["rows"] for b in bundle["blocks"][:5]]),copy.deepcopy(bundle["regional_marker_records"])
    def psych(path):
        calls.append("psych")
        return copy.deepcopy(bundle["blocks"][5]["rows"]),copy.deepcopy(bundle["PsychAD_completed_reporting"])
    monkeypatch.setattr(helper,"source_blocks",static)
    monkeypatch.setattr(helper,"completed_psychad_rows",psych)
    monkeypatch.setattr(helper,"load_reporting_bundle",lambda *a,**kw:pytest.fail("source API replaced with bundle"))
    report=helper.enrich(source,destination,psychad_manifest=tmp_path/"explicit_source.json",sheet_name="S4")
    assert calls==["static","psych"]
    assert report["reporting_bundle"] is None
    assert report["published_title"] is None
    assert report["old_rows_and_cells_exact"] is True
    assert report["sanctioned_original_cell_changes"]==[]
    _,a=rows_from_package(source,"S4");_,b=rows_from_package(destination,"S4")
    assert all(etree.tostring(x,method="c14n")==etree.tostring(y,method="c14n") for x,y in zip(a,b))


def test_bundle_sha_tamper_fails_before_writing(tmp_path, monkeypatch):
    source, destination = stage_paths(tmp_path, monkeypatch);workbook(source)
    bundle=tmp_path/"tampered.json"
    raw=json.loads(helper.DEFAULT_REPORTING_BUNDLE.read_text());raw["blocks"][0]["rows"][2][2]+=1
    bundle.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match="SHA256 changed"):
        helper.enrich_bundle(source,destination,sheet_name="S4",reporting_bundle=bundle)
    assert not destination.exists()


@pytest.mark.parametrize("kind",["missing_fold","duplicate_fold","missing_ensemble","wrong_head","missing_AF","focal_control_mix"])
def test_reviewed_checksum_cannot_replace_completeness_checks(tmp_path,kind):
    raw=copy.deepcopy(json.loads(helper.DEFAULT_REPORTING_BUNDLE.read_text()))
    rows=raw["blocks"][5]["rows"]
    if kind=="missing_fold":rows.pop(2)
    elif kind=="duplicate_fold":rows[2]=copy.deepcopy(rows[3])
    elif kind=="missing_ensemble":rows[7]=copy.deepcopy(rows[2])
    elif kind=="wrong_head":rows[2][10]=761
    elif kind=="missing_AF":rows[2].pop()
    else:raw["blocks"][2]["rows"][2][3]="CSF1R"
    path=tmp_path/f"{kind}.json";path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):helper.load_reporting_bundle(path,expected_sha256=digest(path))


def test_unknown_family_title_cannot_be_silently_changed(tmp_path,monkeypatch):
    source,destination=stage_paths(tmp_path,monkeypatch)
    workbook(source,title="Unrelated result table")
    with pytest.raises(ValueError,match="annotation-family title"):
        helper.enrich_bundle(source,destination,sheet_name="S4")
    assert not destination.exists()


@pytest.mark.parametrize("number",[0,10,True,"4"])
def test_display_title_rejects_invalid_numbers(number):
    with pytest.raises(ValueError):helper.published_title(number)
