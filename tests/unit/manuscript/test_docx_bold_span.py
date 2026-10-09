"""Run-level formatting boundaries and refusal atomicity for manuscript callouts."""
import sys
from pathlib import Path

import pytest
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/manuscript"))
from docx_lib import Docx, EditRefused, W, _text


def document(*texts):
    doc = Docx.__new__(Docx)
    paragraph = etree.Element(W + "p")
    for text in texts:
        run = etree.SubElement(paragraph, W + "r")
        etree.SubElement(run, W + "t").text = text
    doc.paras = [paragraph]
    return doc


def labelled_characters(paragraph):
    result = []
    for run in paragraph.iter(W + "r"):
        flag = run.find(W + "rPr/" + W + "b")
        bold = flag is not None and flag.get(W + "val", "1") not in {"0", "false", "off"}
        for node in run.findall(W + "t"):
            result.extend((character, bold) for character in node.text or "")
    return result


def test_callout_crossing_runs_preserves_text_and_plain_parentheses():
    doc = document("Before (Methods, ", "Assays", ") after.")
    before = _text(doc.paras[0])
    target = "Methods, Assays"
    doc.bold_span(0, target)
    assert _text(doc.paras[0]) == before
    start = before.index(target)
    assert labelled_characters(doc.paras[0]) == [
        (character, start <= index < start + len(target))
        for index, character in enumerate(before)
    ]


def test_direct_bold_off_is_overridden_only_inside_the_span():
    doc = document("(Fig. 2)")
    properties = etree.SubElement(doc.paras[0][0], W + "rPr")
    etree.SubElement(properties, W + "b").set(W + "val", "0")
    doc.bold_span(0, "Fig. 2")
    assert labelled_characters(doc.paras[0]) == [
        (character, character not in "()") for character in "(Fig. 2)"
    ]


def test_cached_field_result_is_refused_without_partial_formatting():
    doc = document("Before ", "Fig. ", "2", " after")
    paragraph = doc.paras[0]
    begin = etree.Element(W + "r")
    etree.SubElement(begin, W + "fldChar").set(W + "fldCharType", "begin")
    separate = etree.Element(W + "r")
    etree.SubElement(separate, W + "fldChar").set(W + "fldCharType", "separate")
    ending = etree.Element(W + "r")
    etree.SubElement(ending, W + "fldChar").set(W + "fldCharType", "end")
    paragraph.insert(2, begin)
    paragraph.insert(3, separate)
    paragraph.insert(5, ending)
    before = etree.tostring(paragraph)
    with pytest.raises(EditRefused, match="cached result"):
        doc.bold_span(0, "Fig. 2")
    assert etree.tostring(paragraph) == before


def test_rich_run_refusal_preserves_other_content_and_preceding_runs():
    doc = document("Fig. ", "2")
    etree.SubElement(doc.paras[0][1], W + "footnoteReference").set(W + "id", "1")
    before = etree.tostring(doc.paras[0])
    with pytest.raises(EditRefused, match="other content"):
        doc.bold_span(0, "Fig. 2")
    assert etree.tostring(doc.paras[0]) == before


@pytest.mark.parametrize("target", ["", "missing", "Fig."])
def test_empty_missing_or_ambiguous_span_is_refused(target):
    doc = document("Fig. 1 and Fig. 2")
    before = etree.tostring(doc.paras[0])
    with pytest.raises(EditRefused):
        doc.bold_span(0, target)
    assert etree.tostring(doc.paras[0]) == before
