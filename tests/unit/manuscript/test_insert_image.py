"""Guards on placing a figure plate into the master, each paired with its defect.

  stacking          Removing the paragraph's runs is what stops a second call leaving two
                    copies. A guard that REFUSED the second call instead looked equivalent and
                    was not: it left the document showing a render the builder had replaced,
                    with nothing saying so.
  part reuse        A second placement of the same filename must overwrite the media part.
                    Adding it twice raises, and adding it never leaves the document pointing at
                    the first render for ever.
  aspect            The picture is scaled to a width, so its height has to follow the file's own
                    pixel ratio. A wrong ratio is invisible in the XML and obvious on the page.
  column fit        A picture wider than the text column is one Word silently shrinks, so the
                    width is clamped to what the section actually has.
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
docx_lib = importlib.import_module("docx_lib")

W = docx_lib.W
MASTER = ROOT / "docs/manuscript/manuscript.docx"


@pytest.fixture
def doc(tmp_path):
    copy = tmp_path / "manuscript.docx"
    shutil.copy(MASTER, copy)
    return docx_lib.Docx(copy)


@pytest.fixture
def png(tmp_path):
    p = tmp_path / "plate.png"
    Image.new("RGB", (1200, 400), "white").save(p)
    return p


def first_blocktext(d) -> int:
    for i, p in enumerate(d.paras):
        if docx_lib._style(p) == "BlockText":
            return i
    raise AssertionError("the master carries no BlockText paragraph")


def test_places_one_drawing_and_registers_the_part(doc, png):
    i = first_blocktext(doc)
    r = doc.insert_image(i, png, width_in=3.0)
    assert len(list(doc.paras[i].iter(W + "drawing"))) == 1
    assert r["member"] in doc.payload
    assert doc.payload[r["member"]] == png.read_bytes()
    rels = doc.payload["word/_rels/document.xml.rels"].decode()
    assert f'Id="{r["rid"]}"' in rels and "media/plate.png" in rels


def test_second_placement_replaces_rather_than_stacking(doc, png, tmp_path):
    i = first_blocktext(doc)
    doc.insert_image(i, png, width_in=3.0)
    other = tmp_path / "plate.png"
    Image.new("RGB", (1200, 800), "white").save(other)
    r = doc.insert_image(i, other, width_in=3.0)
    assert len(list(doc.paras[i].iter(W + "drawing"))) == 1, "a second call stacked a copy"
    assert doc.payload[r["member"]] == other.read_bytes(), "the media part kept the old render"
    assert r["height_in"] == pytest.approx(2.0, abs=1e-6), "the extent kept the old aspect"


def test_height_follows_the_file_aspect(doc, png):
    r = doc.insert_image(first_blocktext(doc), png, width_in=3.0)
    assert r["height_in"] == pytest.approx(3.0 * 400 / 1200, abs=1e-6)


def test_width_is_clamped_to_the_text_column(doc, png):
    r = doc.insert_image(first_blocktext(doc), png, width_in=99.0)
    assert r["width_in"] == pytest.approx(doc.text_width_in(), abs=1e-9)


def test_absent_file_refuses(doc, tmp_path):
    with pytest.raises(docx_lib.EditRefused):
        doc.insert_image(first_blocktext(doc), tmp_path / "nothing.png")


def test_text_width_falls_back_when_the_section_declares_no_page(doc):
    assert doc.text_width_in() == pytest.approx(6.5, abs=1e-9)
