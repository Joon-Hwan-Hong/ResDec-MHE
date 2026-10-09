"""Nine-sheet reporting publication on small fixtures, without scientific inputs."""

import csv
import errno
import importlib.util
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pytest
from openpyxl.styles import Alignment, Font

ROOT = Path(__file__).resolve().parents[3]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/manuscript" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fixture(monkeypatch):
    # The real append stage restricts output to project-owned scratch space.
    with tempfile.TemporaryDirectory(prefix="s9-pipeline-fixture-", dir=ROOT / ".scratchpad") as tmp:
        root = Path(tmp)
        eight = root / "eight.xlsx"
        book = openpyxl.Workbook()
        book.remove(book.active)
        reporting_numbers = [1, 3, 4, 5, 6, 7, 8, 9]
        for number in reporting_numbers:
            sheet = book.create_sheet(f"S{number}")
            for address, value in {"A1": f"Supplementary Table {number} | Original table",
                                   "A3": "Header", "A4": "Label", "B4": number}.items():
                sheet[address] = value
                sheet[address].font = Font(size=10, bold=address in ("A1", "A3"))
                sheet[address].alignment = Alignment(vertical="top", wrap_text=True)
            sheet["D8"] = "=SUM(B4,B4)"
            sheet.row_dimensions[8].height = 37
            sheet.column_dimensions["D"].width = 29
        book.save(eight)
        staged_csvs, published = root / "eight_csvs", root / "published"
        staged_csvs.mkdir()
        published.mkdir()
        for n in reporting_numbers:
            (staged_csvs / f"supplementary_table_{n}.csv").write_text(f"field\nnew-{n}\n")
            (published / f"supplementary_table_{n}.csv").write_text(f"field\nold-{n}\n")
        for name in ("supplementary_table_2.csv", "supplementary_table_S9_complete_gene_consensus.csv",
                     "supplementary_table_S9_provenance.json"):
            (published / name).write_bytes(b"previous numbering")
        master = root / "master.xlsx"
        master.write_bytes(eight.read_bytes())
        stage = load_script("append_gene_consensus_table")
        source = root / "gene.csv"
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stage.FIELDS)
            writer.writeheader()
            for cell in ("Type A", "Splatter"):
                for gene in ("A2M", "NPY"):
                    writer.writerow(dict(zip(stage.FIELDS, [cell, gene, 4, 0.2, 0.3, 0.4, 0.5, 0, 0.2, 0.3, 0.4, 0.5])))

        def append(out, workbook, display_number):
            return stage.stage(out, source=source, workbook=workbook, display_number=display_number,
                               expected_rows=4, expected_types=2)

        builder = load_script("build_supplementary_tables")
        publication_path = root / "fixture_publication.json"
        publication_path.write_text(json.dumps({"reader_refinement_20261007": False}))
        monkeypatch.setattr(builder, "PUBLICATION_CONTRACT", publication_path)
        numbering_path = root / "fixture_numbering.json"
        numbering_path.write_text(json.dumps({"old_family_to_display": {1:1,2:8,3:4,4:5,5:3,6:9,7:7,8:6,9:2}}))
        monkeypatch.setattr(builder, "NUMBERING_MAP", numbering_path)
        yield {"root": root, "eight": eight, "csvs": staged_csvs, "published": published,
               "master": master, "source": source, "append": append,
               "numbers": reporting_numbers, "builder": builder}


def run(f):
    return f["builder"].append_and_promote(f["eight"], f["csvs"], f["root"] / "stage",
                                         master=f["master"], csv_dir=f["published"], append_stage=f["append"])


def snapshot(f):
    return {p: p.read_bytes() for p in [f["master"], *f["published"].iterdir()]}


def test_success_retains_eight_sheets_and_publishes_complete_companion(fixture):
    f = fixture
    previous = f["master"].read_bytes()
    report = run(f)
    book = openpyxl.load_workbook(f["master"])
    assert book.sheetnames == [f"S{n}" for n in range(1, 10)]
    assert book["S2"].max_row == 16
    assert book["S2"]["A1"].value.startswith("Supplementary Table 2 | Complete gene")
    with ZipFile(f["eight"]) as old, ZipFile(f["master"]) as new:
        for n in range(1, 9):
            part = f"xl/worksheets/sheet{n}.xml"
            assert old.read(part) == new.read(part)
    assert Path(report["master_backup"]).read_bytes() == previous
    for n in f["numbers"]:
        name = f"supplementary_table_{n}.csv"
        assert (f["published"] / name).read_bytes() == (f["csvs"] / name).read_bytes()
    gene_name = f["builder"].gene_csv_name(2)
    provenance_name = f["builder"].gene_provenance_name(2)
    assert (f["published"] / gene_name).read_bytes() == f["source"].read_bytes()
    provenance = json.loads((f["published"] / provenance_name).read_text())
    assert provenance["outputs"]["workbook"] == str(f["master"])
    assert provenance["outputs"]["csv"] == str(f["published"] / gene_name)
    assert provenance["readback"]["cells_checked"] == 48
    assert provenance["family_to_display"]["gene_consensus"] == 2
    assert not (f["published"] / "supplementary_table_2.csv").exists()
    assert not list(f["published"].glob("supplementary_table_S9*"))
    assert len(list(f["published"].glob("*.csv"))) == 9


def test_rebuild_extension_retains_actual_cohort_block_and_gene_cells(fixture, monkeypatch):
    import shutil
    import enrich_regional_table
    from enrich_cohort_table import MARKER

    f = fixture
    def regional(source, target, **kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return {"fixture_regional_stage": True}
    monkeypatch.setattr(enrich_regional_table, "enrich", regional)
    report = f["append"](f["root"] / "gene", f["eight"], 2)
    f["builder"].extend_reporting_workbook(report, f["root"] / "extended", f["builder"].load_numbering())
    book = openpyxl.load_workbook(report["outputs"]["workbook"])
    values = list(book["S1"].values)
    assert any(row[0] == MARKER for row in values)
    actual = next(row for row in values if row[0]=='ROSMAP' and row[1]=='Frozen modelling roster')
    assert actual[2] == 516 and round(actual[3], 1) == 89.2 and actual[5] == 334
    assert book["S1"]["B4"].value == 1
    assert book["S2"].max_row == 16
    assert report["cohort_readback"]["original_cells_styles_and_other_eight_sheets_exact"]


def test_applied_refinement_rebuild_and_promotion_retain_all_blocks(fixture, monkeypatch):
    import shutil
    import enrich_regional_table
    from enrich_refinement_tables_20261007 import BLOCKS, PSYCH_BLOCK, published_title

    f = fixture
    f["builder"].PUBLICATION_CONTRACT.write_text(
        json.dumps({"reader_refinement_20261007": True})
    )
    staged_book = openpyxl.load_workbook(f["eight"])
    staged_book["S3"]["A1"] = f"Supplementary Table 3 | {f['builder'].TITLES[5]}"
    staged_book["S3"].print_area = "A1:D8"
    # Historical fixture numbering: expressionS8, assaysS4, targetsS7.
    # Give the clinical extension the actual table surfaces it owns while
    # retaining a small four-row gene fixture and all original S4-family data.
    staged_book["S8"]["A21"] = f["builder"].NOTES[2]
    for name in ("S4", "S7"):
        staged_book[name]["N4"] = "Original retained clinical cell"
        staged_book[name].merge_cells("A1:N1")
        staged_book[name].print_area = "A1:N8"
    staged_book.save(f["eight"])
    staged_book.close()

    def regional(source, target, **kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return {"fixture_regional_stage": True}

    monkeypatch.setattr(enrich_regional_table, "enrich", regional)
    monkeypatch.setattr(f["builder"], "_append_gene", f["append"])
    report = f["builder"].append_and_promote(
        f["eight"], f["csvs"], f["root"] / "active_stage",
        master=f["master"], csv_dir=f["published"],
    )
    book = openpyxl.load_workbook(f["master"])
    assert book.sheetnames == [f"S{n}" for n in range(1, 10)]
    assert book["S3"]["A1"].value == published_title(3)
    rows = list(book["S3"].values)
    assert all(sum(row[0] == title for row in rows) == 1
               for title in (*BLOCKS, PSYCH_BLOCK))
    assert sum(row[0] == "Frozen communication-enabled full framework" for row in rows) == 24
    assert book["S3"]["B4"].value == 3
    assert book["S2"].max_row == 16
    assert report["refinement_readback"]["status"] == "PASS"
    clinical = report["reader_clinical_readback"]
    assert clinical["status"] == "PASS"
    assert report["refinement_readback"]["candidate_sha256"] == clinical["incoming_sha256"]
    assert clinical["candidate_sha256"] == report["output_sha256"]["workbook"]
    assert clinical["existing_S4_all_rows_and_blocks_byte_exact"]
    assert clinical["complete_S3_gene_evidence_byte_exact"]
    assert clinical["scientific_family_destinations"] == {
        "expression_zeroing": "S8", "assay_rosters": "S4", "alternative_targets": "S7",
        "gene_consensus": "S2", "annotation_purity": "S3",
    }
    from enrich_reader_clinical_tables_20261007 import load_bundle
    from enrich_refinement_tables_20261007 import load_reporting_bundle, cell_value, resolve_sheets, M
    from lxml import etree
    predecessor_path = next(Path(path) for path, pin in clinical["source_inputs"].items()
                            if pin == clinical["incoming_sha256"])
    with ZipFile(predecessor_path) as predecessor, ZipFile(f["master"]) as final:
        _, predecessors = resolve_sheets(predecessor)
        parts = {s["name"]:s["part"] for s in predecessors}
        assert predecessor.read(parts["S3"]) == final.read(parts["S3"])
        assert predecessor.read(parts["S2"]) == final.read(parts["S2"])
        original_rows = [[cell_value(c, []) for c in r]
                         for r in etree.fromstring(final.read(parts["S3"])).find(M+"sheetData")]
        for block in load_reporting_bundle()["blocks"]:
            start = original_rows.index([block["identity"]])
            expected = [[repr(v) if isinstance(v,(int,float)) else str(v) for v in row] for row in block["rows"]]
            assert original_rows[start:start+len(expected)] == expected
    for block in load_bundle()["blocks"]:
        name = "S4" if block["sheet"] == "S5" else "S7"
        assert sum(row[0] == block["identity"] for row in book[name].values) == 1
    assert Path(report["outputs"]["workbook"]).read_bytes() == Path(
        report["staged_outputs"]["workbook"]
    ).read_bytes()
    book.close()


def test_active_publication_refuses_missing_refinement_before_writing(fixture):
    f = fixture
    before = snapshot(f)
    f["builder"].PUBLICATION_CONTRACT.write_text(
        json.dumps({"reader_refinement_20261007": True})
    )
    with pytest.raises(ValueError, match="matching complete workbook readback"):
        run(f)
    assert snapshot(f) == before


def test_refinement_flag_rejects_non_boolean_value(fixture):
    f = fixture
    f["builder"].PUBLICATION_CONTRACT.write_text(
        json.dumps({"reader_refinement_20261007": "false"})
    )
    with pytest.raises(ValueError, match="must be boolean"):
        f["builder"].reader_refinement_enabled()


def test_invalid_gene_schema_leaves_master_and_original_csvs_unchanged(fixture):
    f = fixture
    before = snapshot(f)
    f["source"].write_text("cell_type,gene\nType A,A2M\n")
    with pytest.raises(ValueError, match="12-field contract"):
        run(f)
    assert snapshot(f) == before
    assert not (f["root"] / "stage/backup").exists()


def test_publication_failure_rolls_back_already_replaced_csvs(fixture, monkeypatch):
    f = fixture
    before = snapshot(f)
    original = f["builder"]._replace_bytes
    failed = False

    def refuse_once(target, data):
        nonlocal failed
        if target.name == f["builder"].gene_provenance_name(2) and not failed:
            failed = True
            raise OSError("fixture publication interruption")
        return original(target, data)

    monkeypatch.setattr(f["builder"], "_replace_bytes", refuse_once)
    with pytest.raises(OSError, match="publication interruption"):
        run(f)
    assert failed
    assert snapshot(f) == before


def test_partial_temporary_write_is_cleaned_without_replacing_master(fixture, monkeypatch):
    f = fixture
    before = f["master"].read_bytes()
    create = f["builder"].tempfile.NamedTemporaryFile

    @contextmanager
    def interrupted_file(*args, **kwargs):
        with create(*args, **kwargs) as file:
            class PartialWriter:
                name = file.name

                def write(self, data):
                    file.write(data[:3])
                    file.flush()
                    raise OSError(errno.ENOSPC, "fixture disk full after partial write")

            yield PartialWriter()

    monkeypatch.setattr(f["builder"].tempfile, "NamedTemporaryFile", interrupted_file)
    with pytest.raises(OSError, match="disk full after partial write"):
        f["builder"]._replace_bytes(f["master"], b"replacement workbook")
    assert f["master"].read_bytes() == before
    assert not list(f["root"].glob(".table-promote-*"))


def test_tampered_validated_gene_bytes_refuse_before_publication(fixture):
    f = fixture
    before = snapshot(f)

    def tamper(out, workbook, display_number):
        report = f["append"](out, workbook, display_number)
        with Path(report["outputs"]["csv"]).open("ab") as stream:
            stream.write(b"altered after validation")
        return report

    with pytest.raises(ValueError, match="changed before promotion"):
        f["builder"].append_and_promote(f["eight"], f["csvs"], f["root"] / "stage",
                                       master=f["master"], csv_dir=f["published"], append_stage=tamper)
    assert snapshot(f) == before
    assert not (f["root"] / "stage/backup").exists()


def test_explicit_incomplete_map_is_not_replaced_by_default(fixture):
    f = fixture
    before = snapshot(f)
    with pytest.raises(ValueError, match="nine families"):
        f["builder"].append_and_promote(f["eight"], f["csvs"], f["root"] / "stage",
                                       master=f["master"], csv_dir=f["published"], numbering={})
    assert snapshot(f) == before


def test_same_gene_position_other_family_map_drift_refuses_before_backup(fixture):
    f = fixture
    before = snapshot(f)
    numbering = f["builder"].load_numbering()
    report = f["append"](f["root"] / "gene_stage", f["eight"], numbering[9])
    report["staged_family_to_display"] = {f["builder"].FAMILY_IDS[n]: v for n, v in numbering.items()}
    report["staged_reporting_csv_sha256"] = {
        p.name: f["builder"]._digest(p.read_bytes()) for p in f["csvs"].glob("*.csv")}
    changed = dict(numbering)
    changed[3], changed[5] = changed[5], changed[3]
    assert changed[9] == numbering[9] == 2
    with pytest.raises(ValueError, match="target-family mapping differs"):
        f["builder"].promote_staged_tables(report, f["csvs"], f["root"] / "publication",
                                          master=f["master"], csv_dir=f["published"], numbering=changed)
    assert snapshot(f) == before
    assert not (f["root"] / "publication").exists()


def test_concurrent_master_change_during_append_is_retained(fixture):
    f = fixture
    old_csvs = {p: p.read_bytes() for p in f["published"].iterdir()}

    def change(out, workbook, display_number):
        report = f["append"](out, workbook, display_number)
        f["master"].write_bytes(b"independent author change")
        return report

    with pytest.raises(ValueError, match="destination changed during staging"):
        f["builder"].append_and_promote(f["eight"], f["csvs"], f["root"] / "stage",
                                       master=f["master"], csv_dir=f["published"], append_stage=change)
    assert f["master"].read_bytes() == b"independent author change"
    assert {p: p.read_bytes() for p in f["published"].iterdir()} == old_csvs


def test_staged_reporting_csv_change_during_append_refuses(fixture):
    f = fixture
    before = snapshot(f)

    def change(out, workbook, display_number):
        report = f["append"](out, workbook, display_number)
        (f["csvs"] / "supplementary_table_1.csv").write_bytes(b"unreviewed staged contents")
        return report

    with pytest.raises(ValueError, match="CSV.*input snapshot"):
        f["builder"].append_and_promote(f["eight"], f["csvs"], f["root"] / "stage",
                                       master=f["master"], csv_dir=f["published"], append_stage=change)
    assert snapshot(f) == before


def test_workbook_is_last_and_failure_restores_retired_names(fixture, monkeypatch):
    f = fixture
    before = snapshot(f)
    original = f["builder"]._replace_bytes
    failed = False

    def fail_last(target, data):
        nonlocal failed
        if target == f["master"] and not failed:
            failed = True
            assert not (f["published"] / "supplementary_table_2.csv").exists()
            assert not list(f["published"].glob("supplementary_table_S9*"))
            assert (f["published"] / f["builder"].gene_csv_name(2)).read_bytes() == f["source"].read_bytes()
            raise OSError("fixture refuses last workbook write")
        return original(target, data)

    monkeypatch.setattr(f["builder"], "_replace_bytes", fail_last)
    with pytest.raises(OSError, match="last workbook write"):
        run(f)
    assert failed and snapshot(f) == before


def test_a_retired_name_pinned_by_a_figure_contract_is_kept(fixture, tmp_path):
    f = fixture
    legacy = f["published"] / "supplementary_table_S9_complete_gene_consensus.csv"
    legacy_bytes = legacy.read_bytes()
    contracts = tmp_path / "contracts"
    contracts.mkdir()
    (contracts / "figure_contract.json").write_text(json.dumps({"inputs": {str(legacy.resolve()): "sha"}}))
    original = f["builder"].FIGURE_CONTRACTS
    f["builder"].FIGURE_CONTRACTS = contracts
    try:
        run(f)
    finally:
        f["builder"].FIGURE_CONTRACTS = original
    assert legacy.read_bytes() == legacy_bytes
    assert not (f["published"] / "supplementary_table_2.csv").exists()  # unpinned stale names still retire
