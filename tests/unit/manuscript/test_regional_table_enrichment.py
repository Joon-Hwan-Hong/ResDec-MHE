"""The regional block must follow the displayed table, preserving other sheets."""

import csv
import importlib.util
import zipfile
from pathlib import Path

from lxml import etree

SOURCE = (
    Path(__file__).resolve().parents[3] / "scripts/manuscript/enrich_regional_table.py"
)
spec = importlib.util.spec_from_file_location("regional_enrichment", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_displayed_s3_is_resolved_through_relationships(tmp_path):
    workbook, enriched, metrics = [
        tmp_path / name for name in ("before.xlsx", "after.xlsx", "scores.csv")
    ]
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts = {
        "xl/workbook.xml": f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="S5" sheetId="3" r:id="rId3"/><sheet name="S3" sheetId="6" r:id="rId6"/></sheets><definedNames><definedName name="_xlnm.Print_Area" localSheetId="0">S5!$A$1:$H$41</definedName><definedName name="_xlnm.Print_Area" localSheetId="1">S3!$A$1:$J$1</definedName><definedName name="_xlnm.Print_Titles" localSheetId="1">S3!$1:$3</definedName></definedNames></workbook>'.encode(),
        "xl/_rels/workbook.xml.rels": b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId3" Target="worksheets/sheet3.xml"/><Relationship Id="rId6" Target="worksheets/sheet6.xml"/></Relationships>',
        "xl/worksheets/sheet3.xml": b"untouched sheet S5",
        "xl/worksheets/sheet6.xml": f'<worksheet xmlns="{ns}"><dimension ref="A1:J1"/><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Original S3 title</t></is></c></row></sheetData></worksheet>'.encode(),
    }
    with zipfile.ZipFile(workbook, "w") as package:
        for name, value in parts.items():
            package.writestr(name, value)
    keys = [
        "region",
        "frozen_ROSMAP_model_fold",
        "input_donors",
        "scored_donors",
        "stored_full_composite_spearman",
        "stored_full_composite_r2",
        "anatomical_slot",
        "prediction_path",
        "prediction_sha256",
    ]
    with metrics.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for region in range(10):
            for fold in range(5):
                writer.writerow(
                    dict(
                        zip(
                            keys,
                            [
                                str(region),
                                fold,
                                84,
                                81,
                                0.5,
                                -2.0,
                                "PFC",
                                "source.npz",
                                "source-hash",
                            ],
                        )
                    )
                )
    result = module.enrich(workbook, enriched, metrics_path=metrics)
    assert result["resolved_part"] == "xl/worksheets/sheet6.xml"
    assert set(result["changed_parts"]) == {
        "xl/workbook.xml",
        "xl/worksheets/sheet6.xml",
    }
    assert result["scores_recomputed"] is False
    with zipfile.ZipFile(enriched) as package:
        assert (
            package.read("xl/worksheets/sheet3.xml")
            == parts["xl/worksheets/sheet3.xml"]
        )
        tree = etree.fromstring(package.read("xl/worksheets/sheet6.xml"))
        assert "Original S3 title" in "".join(tree.itertext())
        assert module.MARKER in "".join(tree.itertext())
        assert len(tree.find(module.M + "sheetData")) == 55
        book = etree.fromstring(package.read("xl/workbook.xml"))
        names = {
            (n.get("name"), n.get("localSheetId")): n.text
            for n in book.find(module.M + "definedNames")
        }
        assert names[("_xlnm.Print_Area", "0")] == "S5!$A$1:$H$41"
        assert names[("_xlnm.Print_Area", "1")] == "'S3'!$A$1:$J$58"
        assert ("_xlnm.Print_Titles", "1") not in names
