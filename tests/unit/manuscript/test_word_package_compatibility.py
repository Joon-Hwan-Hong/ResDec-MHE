"""Word compatibility defects that XML well-formedness and LibreOffice missed."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest
from lxml import etree
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, EditRefused
from docx_validate import W, W14, MC, check_paragraph_ids, validate


def package(path, extra=(), declarations="", body=""):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types">' + declarations + '</Types>')
        z.writestr("word/document.xml", f'<w:document xmlns:w="{W[1:-1]}" '
                   f'xmlns:w14="{W14[1:-1]}" xmlns:mc="{MC[1:-1]}"><w:body>'
                   + body + '<w:sectPr/></w:body></w:document>')
        z.writestr("word/_rels/document.xml.rels", '<Relationships xmlns="'
                   'http://schemas.openxmlformats.org/package/2006/relationships"/>')
        for name, data in extra:
            z.writestr(name, data)
    return path


def test_case_equivalent_image_parts_are_invalid_even_in_well_formed_zip(tmp_path):
    path = package(tmp_path / "bad.docx", [("word/media/figure_S2.png", b"one"),
                                         ("word/media/figure_s2.png", b"two")])
    assert any("OPC package names collide" in problem for problem in validate(path))


def test_case_equivalent_content_type_overrides_are_invalid(tmp_path):
    declarations = ('<Override PartName="/word/media/Plate.png" ContentType="image/png"/>'
                    '<Override PartName="/word/media/plate.png" ContentType="image/png"/>')
    path = package(tmp_path / "bad.docx", declarations=declarations)
    assert any("content-type Override" in problem for problem in validate(path))


def test_paragraph_id_range_and_case_insensitive_uniqueness(tmp_path):
    body = ('<w:p w14:paraId="000000AF"/><w:p w14:paraId="000000af"/>'
            '<w:p w14:paraId="00000000"/><w:p w14:paraId="80000000"/>')
    problems = validate(package(tmp_path / "bad.docx", body=body))
    assert sum("repeats paragraph" in p for p in problems) == 1
    assert sum("invalid w14:paraId" in p for p in problems) == 2


def test_paragraph_ids_may_repeat_in_mutually_exclusive_alternate_content():
    root = etree.fromstring(f'<w:document xmlns:w="{W[1:-1]}" xmlns:w14="{W14[1:-1]}" '
        f'xmlns:mc="{MC[1:-1]}"><w:body><mc:AlternateContent>'
        '<mc:Choice Requires="w14"><w:p w14:paraId="00000001"/></mc:Choice>'
        '<mc:Fallback><w:p w14:paraId="00000001"/></mc:Fallback>'
        '</mc:AlternateContent></w:body></w:document>')
    assert check_paragraph_ids(root, "word/document.xml") == []
    etree.SubElement(root.find(W + "body"), W + "p").set(W14 + "paraId", "00000001")
    assert any("repeats paragraph" in p for p in check_paragraph_ids(root, "word/document.xml"))


def test_add_part_refuses_case_collision_before_mutation(tmp_path):
    doc = Docx(package(tmp_path / "doc.docx", [("word/media/Plate.png", b"original")]))
    before, count = dict(doc.payload), len(doc.infos)
    with pytest.raises(EditRefused, match="equivalent to existing OPC part"):
        doc.add_part("word/media/plate.png", b"new", "image/png")
    assert doc.payload == before and len(doc.infos) == count


def test_image_replacement_reuses_existing_case_equivalent_part(tmp_path):
    path = package(tmp_path / "doc.docx", body="<w:p/>")
    doc = Docx(path)
    upper, lower = tmp_path / "Plate.png", tmp_path / "plate.png"
    Image.new("RGB", (100, 40), "red").save(upper)
    Image.new("RGB", (100, 40), "blue").save(lower)
    first = doc.insert_image(0, upper, width_in=2)
    second = doc.insert_image(0, lower, width_in=2)
    assert first["member"] == second["member"] == "word/media/Plate.png"
    assert first["rid"] == second["rid"]
    assert "word/media/plate.png" not in doc.payload
    assert doc.payload[first["member"]] == lower.read_bytes()
    doc.skip_review = True  # deliberately synthetic package, without a scientific ledger
    doc.save(tmp_path / "candidate.docx")
    assert validate(tmp_path / "candidate.docx") == []


def test_save_refuses_word_invalid_package_and_preserves_original(tmp_path):
    path = package(tmp_path / "doc.docx", body='<w:p w14:paraId="00000001"/>')
    before = path.read_bytes()
    doc = Docx(path)
    etree.SubElement(doc.doc.find(W + "body"), W + "p").set(W14 + "paraId", "00000001")
    doc.skip_review = True
    with pytest.raises(EditRefused, match="repeats paragraph"):
        doc.save()
    assert path.read_bytes() == before
    assert not path.with_suffix(".tmp.docx").exists()
