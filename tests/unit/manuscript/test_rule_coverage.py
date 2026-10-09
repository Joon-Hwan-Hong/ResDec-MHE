"""Normative source extraction must not mistake an anti-pattern reference for a rule."""

import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/manuscript"))
import rule_coverage


def source(tmp_path, paragraphs):
    document = ET.Element(rule_coverage.W + "document")
    body = ET.SubElement(document, rule_coverage.W + "body")
    for text in paragraphs:
        node = ET.SubElement(ET.SubElement(body, rule_coverage.W + "p"),
                             rule_coverage.W + "r")
        ET.SubElement(node, rule_coverage.W + "t").text = text
    path = tmp_path / "standard.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", ET.tostring(document))
    return path


def test_prose_range_cannot_overwrite_normative_title(tmp_path, monkeypatch):
    monkeypatch.setattr(rule_coverage, "STANDARD", source(tmp_path, [
        "VIS-01 - Represent the quantity honestly", "STATUS: MUST | LEVEL: Figures",
        "SEN-03 - Do not impose arbitrary sentence-length limits",
        "STATUS: MUST NOT | LEVEL: Prose",
        "VIS-01-VIS-03, ARC-06", "A prose range in the anti-pattern table.",
        "CAP-01 - A title-like example without normative metadata", "An example.",
    ]))
    assert rule_coverage.standard_rules() == {
        "VIS-01": "Represent the quantity honestly",
        "SEN-03": "Do not impose arbitrary sentence-length limits",
    }


def test_duplicate_normative_id_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(rule_coverage, "STANDARD", source(tmp_path, [
        "VIS-01 - First title", "STATUS: MUST",
        "VIS-01 - Second title", "STATUS: SHOULD",
    ]))
    with pytest.raises(ValueError, match="Duplicate normative rule heading: VIS-01"):
        rule_coverage.standard_rules()
