"""A paragraph split has to move runs, because the tail of a cited paragraph holds fields.

WHY THIS FILE EXISTS. The Discussion's ante-mortem paragraph reached 502 words and 16 sentences
carrying four claims, where every other paragraph in that section runs 65 to 262. Splitting it is a
structural edit and `docx_lib` had no way to make one. The first implementation deleted the tail from
one copy and the head from another with `replace_span`, which refuses to write into a citation
field's cached result. That refusal is correct, so the split has to REPARENT the paragraph's children
instead: every run, hyperlink, field and equation after the cut moves whole.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, EditRefused, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
pytestmark = pytest.mark.skipif(not DOC.exists(), reason="the manuscript is not in this checkout")


@pytest.fixture
def doc(tmp_path):
    p = tmp_path / "m.docx"
    shutil.copy(DOC, p)
    return Docx(p)


def _longest_body(d):
    best, n = None, 0
    for i, node in enumerate(d.paras):
        t = _text(node)
        if len(t.split()) > n and ". " in t:
            best, n = i, len(t.split())
    return best


def test_the_two_halves_concatenate_to_the_original(doc):
    i = _longest_body(doc)
    whole = _text(doc.paras[i])
    at = whole[whole.index(". ", len(whole) // 3) + 2:][:40]
    j = doc.split_paragraph(i, at)
    assert _text(doc.paras[i]) + _text(doc.paras[j]) == whole, (
        "the split lost or duplicated text, which a reparenting split cannot do")


def test_the_paragraph_count_rises_by_exactly_one(doc):
    i = _longest_body(doc)
    before = len(doc.paras)
    at = _text(doc.paras[i])
    at = at[at.index(". ", len(at) // 3) + 2:][:40]
    doc.split_paragraph(i, at)
    assert len(doc.paras) == before + 1


def test_the_new_paragraph_keeps_the_style(doc):
    from docx_lib import _style
    i = _longest_body(doc)
    at = _text(doc.paras[i])
    at = at[at.index(". ", len(at) // 3) + 2:][:40]
    j = doc.split_paragraph(i, at)
    assert _style(doc.paras[j]) == _style(doc.paras[i])


def test_a_split_point_that_is_not_unique_is_refused(doc):
    i = _longest_body(doc)
    with pytest.raises(EditRefused, match="unique"):
        doc.split_paragraph(i, " the ")


def test_a_blank_split_point_is_refused(doc):
    with pytest.raises(EditRefused, match="blank"):
        doc.split_paragraph(0, "   ")


def test_an_out_of_range_index_is_refused(doc):
    with pytest.raises(EditRefused, match="no paragraph"):
        doc.split_paragraph(len(doc.paras) + 5, "anything at all")


def test_every_citation_field_survives_the_split(doc):
    """The defect the first implementation had: a field cut in half, or refused outright."""
    from docx_lib import field_result_nodes
    i = _longest_body(doc)
    before = len(field_result_nodes(doc.paras[i]))
    at = _text(doc.paras[i])
    at = at[at.index(". ", len(at) // 3) + 2:][:40]
    j = doc.split_paragraph(i, at)
    after = len(field_result_nodes(doc.paras[i])) + len(field_result_nodes(doc.paras[j]))
    assert after == before, (
        f"{before} field nodes before the split and {after} after; a split must carry every field "
        "whole to one side or the other")
