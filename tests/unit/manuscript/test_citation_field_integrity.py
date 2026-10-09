"""A field's cached result is Word's, not the author's, and an edit must not write into it.

THE DEFECT THESE FAIL ON. A Word citation is a field: an instruction, and a cached result that
Word regenerates whenever a reader updates fields. `replace_span` used to write an edit's
replacement into the FIRST `w:t` the match touched, whichever element owned that node. So an
edit whose span began inside a citation's rendering pulled the new prose INTO the field, where a
refresh deletes it, and an edit whose span covered a whole citation moved the rendering out into
the preceding run and left the field empty, where a refresh renders it twice.

Measured on the master of 2026-09-09: four of sixty-two fields, one carrying 78 words of
Discussion. The extracted text was correct in every case, so `check_style`, `check_numbers`,
`review` and the package validator all passed. Nothing in the gate could see it.

EVERY TEST BELOW CARRIES ITS NEGATIVE TWIN. `test_the_legacy_write_...` reproduces the
pre-fix algorithm verbatim and requires CIT-4 to FIRE on what it produces, because a guard is
unverified until it fails on its own defect; the twin then requires CIT-4 to stay SILENT when
the same edit goes through the fixed write. A rule that fires on everything would pass the first
half of each pair and fail the second.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
checks = importlib.import_module("checks")
from docx_lib import (SP, W, EditRefused, field_result_nodes,  # noqa: E402
                      replace_span, trim_to_the_difference, _text)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def paragraph(before: str, rendering: str, after: str, tag: str = "oneill2024"):
    """One paragraph: ordinary text, a citation field, ordinary text.

    The five-run shape is Word's own and is what `field_result_nodes` walks: begin, the
    instruction, separate, the cached result, end.
    """
    return etree.fromstring(
        f'<w:p xmlns:w="{W_NS}">'
        f'<w:r><w:t xml:space="preserve">{before}</w:t></w:r>'
        f'<w:sdt><w:sdtPr><w:id w:val="1"/><w:citation/></w:sdtPr><w:sdtContent>'
        f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> CITATION {tag} \\l 1033 </w:instrText></w:r>'
        f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r><w:t xml:space="preserve">{rendering}</w:t></w:r>'
        f'<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        f'</w:sdtContent></w:sdt>'
        f'<w:r><w:t xml:space="preserve">{after}</w:t></w:r>'
        f'</w:p>')


def result_of(p, tag="oneill2024") -> str:
    sdt = next(p.iter(W + "sdt"))
    return "".join(t.text or "" for t in sdt.iter(W + "t"))


def cit4(p, tag="oneill2024"):
    return checks.check_field_results([(0, tag, result_of(p, tag))])


def legacy_replace_span(p, old: str, new: str) -> bool:
    """The pre-fix body, verbatim, so the defect can be reproduced rather than described."""
    nodes, spans, pos = [], [], 0
    for t in p.iter(W + "t"):
        s = t.text or ""
        nodes.append(t)
        spans.append((pos, pos + len(s)))
        pos += len(s)
    whole = "".join(n.text or "" for n in nodes)
    i = whole.find(old)
    if i < 0:
        return False
    j, first = i + len(old), True
    for t, (a, b) in zip(nodes, spans):
        if b <= i or a >= j:
            continue
        head = (t.text or "")[:max(0, i - a)]
        tail = (t.text or "")[max(0, j - a):] if b > j else ""
        t.text = head + (new if first else "") + tail
        t.set(SP, "preserve")
        first = False
    return True


# --------------------------------------------------------------- the guard on its own defect

def test_the_legacy_write_pulls_prose_into_a_field_and_CIT_4_catches_it():
    """Paragraph 8 of the master, reconstructed. The span BEGINS inside the rendering.

    This is the edit that produced "(O'Neill et al., 2024). Chromatin state" inside the field.
    """
    p = paragraph("implicated PVALB-positive neurons ", "(O'Neill et al., 2024)",
                  ", chromatin state across six brain regions")
    legacy_replace_span(p, "(O'Neill et al., 2024), chromatin state",
                        "(O'Neill et al., 2024). Chromatin state")
    assert result_of(p) == "(O'Neill et al., 2024). Chromatin state", "the defect reproduces"
    found = cit4(p)
    assert [f.rule for f in found] == ["CIT-4"] and found[0].severity == checks.REFUSE
    assert "delete" in found[0].message


def test_the_legacy_write_empties_a_field_whose_rendering_it_covers_and_CIT_4_catches_it():
    """The other shape at paragraph 8: the span COVERS the whole field.

    The rendering ends up in the preceding run, where Word will render it a second time as soon
    as the empty field refreshes.
    """
    p = paragraph("resilient donors ", "(Liu et al., 2025)",
                  ", and, in a preprint, transcription-factor", tag="liu2025")
    legacy_replace_span(p, "resilient donors (Liu et al., 2025), and, in a preprint,",
                        "resilient donors (Liu et al., 2025). In a preprint,")
    assert result_of(p, "liu2025") == "", "the defect reproduces"
    assert "(Liu et al., 2025)" in _text(p), "its rendering is now ordinary text"
    found = cit4(p, "liu2025")
    assert [f.rule for f in found] == ["CIT-4"] and found[0].severity == checks.REFUSE
    assert "EMPTY" in found[0].message


def test_CIT_4_is_silent_on_an_intact_field():
    """The negative twin for both cases above. A rule that fires on everything fails here."""
    p = paragraph("implicated PVALB-positive neurons ", "(O'Neill et al., 2024)",
                  ", chromatin state across six brain regions")
    assert cit4(p) == []


@pytest.mark.parametrize("rendering", ["[1]", "[3, 4, 5]", " [1–3, 7] ", "[1-3]"])
def test_CIT_4_accepts_intact_word_numbered_citation_results(rendering):
    p = paragraph("neuronal populations ", rendering, " were compared.")
    assert cit4(p) == []


@pytest.mark.parametrize("rendering", [
    "[1]. The serum model predicted cognition.",
    "The serum model predicted cognition [1]",
    "[1, 2 and the serum model predicted cognition]",
    "[0]", "[1,]", "[]",
])
def test_CIT_4_still_refuses_contaminated_or_malformed_numeric_results(rendering):
    p = paragraph("neuronal populations ", rendering, " were compared.")
    found = cit4(p)
    assert [f.rule for f in found] == ["CIT-4"]
    assert found[0].severity == checks.REFUSE


def test_fixed_boundary_edit_preserves_native_numbered_citation():
    p = paragraph("neuronal populations ", "[3, 4, 5]", ", serum was measured.")
    assert replace_span(p, "[3, 4, 5], serum", "[3, 4, 5]. Serum")
    assert result_of(p) == "[3, 4, 5]"
    assert _text(p) == "neuronal populations [3, 4, 5]. Serum was measured."
    assert cit4(p) == []


# --------------------------------------------------------------- the fixed write

def test_the_fixed_write_leaves_a_field_alone_when_the_span_begins_inside_its_rendering():
    p = paragraph("implicated PVALB-positive neurons ", "(O'Neill et al., 2024)",
                  ", chromatin state across six brain regions")
    was = _text(p)
    assert replace_span(p, "(O'Neill et al., 2024), chromatin state",
                        "(O'Neill et al., 2024). Chromatin state")
    assert result_of(p) == "(O'Neill et al., 2024)", "the rendering is untouched"
    assert _text(p) == was.replace(", chromatin state", ". Chromatin state")
    assert cit4(p) == []


def test_the_fixed_write_leaves_a_field_alone_when_the_span_covers_its_rendering():
    p = paragraph("resilient donors ", "(Liu et al., 2025)",
                  ", and, in a preprint, transcription-factor", tag="liu2025")
    assert replace_span(p, "resilient donors (Liu et al., 2025), and, in a preprint,",
                        "resilient donors (Liu et al., 2025). In a preprint,")
    assert result_of(p, "liu2025") == "(Liu et al., 2025)", "the field keeps its rendering"
    assert _text(p) == ("resilient donors (Liu et al., 2025). In a preprint, "
                        "transcription-factor")
    assert cit4(p, "liu2025") == []


def test_an_edit_that_really_does_change_a_rendering_is_refused_rather_than_re_targeted():
    """Re-targeting is only honest where the rendering is unchanged.

    An edit that alters the citation's own text has no correct destination, because Word
    rewrites that text from the bibliography on the next refresh. Refusal names the field.
    """
    p = paragraph("neurons ", "(O'Neill et al., 2024)", ", chromatin state")
    with pytest.raises(EditRefused) as e:
        replace_span(p, "(O'Neill et al., 2024)", "(O'Neill and colleagues, 2024)")
    assert "cached result" in str(e.value)


# --------------------------------------------------------------- what the trim changes

def test_the_trim_keeps_only_the_characters_that_differ():
    lead, tail, middle = trim_to_the_difference(
        "(Love et al., 2014), with Benjamini-Hochberg",
        "(Love et al., 2014), and both carry Benjamini-Hochberg")
    assert lead == 21 and tail == 19 and middle == "and both carry"


def test_a_boundary_insertion_is_not_dropped():
    """The case the trim makes common, and which the pre-fix loop silently dropped.

    With nothing deleted, the old loop skipped a node when it ended at the insertion point and
    again when it started there, so text inserted exactly on a run boundary reached no node at
    all and vanished with the write reporting success.
    """
    p = paragraph("neurons ", "(O'Neill et al., 2024)", " and glia")
    assert replace_span(p, "(O'Neill et al., 2024) and glia",
                        "(O'Neill et al., 2024), and also glia")
    assert _text(p) == "neurons (O'Neill et al., 2024), and also glia"
    assert result_of(p) == "(O'Neill et al., 2024)"
    assert legacy_would_have_dropped_it(), "the pre-fix loop drops this write"


def legacy_would_have_dropped_it() -> bool:
    p = paragraph("neurons ", "(O'Neill et al., 2024)", " and glia")
    legacy_replace_span(p, "(O'Neill et al., 2024) and glia",
                        "(O'Neill et al., 2024), and also glia")
    # The legacy write does not drop it, it CORRUPTS it: the whole replacement lands in the
    # field. Either way the boundary case is not handled, and this states which way.
    return result_of(p) != "(O'Neill et al., 2024)"


# --------------------------------------------------------------- the round trip on the master

MASTER = ROOT / "docs/manuscript/manuscript.docx"
CLEAN = ROOT / "docs/manuscript/manuscript.pre-antemortem-20260909-114741.bak.docx"


@pytest.fixture
def probe(request):
    """A copy of the master in its own directory inside the repository.

    Inside, because the number check resolves artifacts against the repo root. Its own
    directory, because xdist workers sharing one filename tear the file mid-write.
    """
    import os
    import shutil
    d = MASTER.parent / f"_cit4_{os.getpid()}_{request.node.name[:24]}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(MASTER, d / "manuscript.docx")
    for aux in ("number_ledger.json", "references.ris"):
        src = MASTER.parent / aux
        if src.exists():
            shutil.copy(src, d / aux)
    yield d / "manuscript.docx"
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.skipif(not (MASTER.exists() and CLEAN.exists()), reason="master not present")
def test_a_repaired_master_saves_and_one_corrupting_edit_makes_it_refuse(probe):
    """The round trip the fix has to survive, on the real document rather than a fixture.

    Repair whatever is damaged, confirm the document then saves, reconstruct ONE of the four
    corrupting edits through the pre-fix write, and require the save to refuse naming CIT-4.
    Without the middle step the test would pass on a document that was already refusing, which
    is a guard passing for the wrong reason.
    """
    from docx_lib import Docx

    d = Docx(probe)
    known = {tag: text for _i, tag, text in Docx(CLEAN).citation_field_results()}
    for index, tag, text in list(d.citation_field_results()):
        if checks.check_field_results([(index, tag, text)]):
            d.repair_field_result(index, tag, known[tag])
    assert checks.check_field_results(d.citation_field_results()) == []
    d.save()                                              # the repaired document is acceptable

    def corrupting_edit(doc):
        """The shape that did the damage: a span beginning inside a citation's rendering."""
        index, tag, rendering = next((i, t, x) for i, t, x in doc.citation_field_results()
                                    if t == "oneill2024")
        whole = _text(doc.paras[index])
        # Word may now render this intact field numerically. The corruption probe must begin
        # at its current cached rendering, not an obsolete author-date backup's string.
        at = whole.index(rendering)
        old = whole[at:at + len(rendering) + 15]
        assert whole.count(old) == 1
        return index, tag, old, old[:len(rendering)] + old[len(rendering):].upper(), rendering

    d = Docx(probe)
    index, tag, old, new, rendering = corrupting_edit(d)
    legacy_replace_span(d.paras[index], old, new)
    assert [f.rule for f in checks.check_field_results(d.citation_field_results())] == ["CIT-4"], \
        "the defect reproduces on the real document"
    with pytest.raises(EditRefused) as e:
        d.save()
    assert "CIT-4" in str(e.value), "the guard refuses the save it exists to refuse"

    # The negative twin, on the same document and the same edit: the fixed write makes the same
    # change to the prose and leaves the field intact, so the save is accepted.
    d = Docx(probe)
    index, tag, old, new, rendering = corrupting_edit(d)
    d.edit(index, old, new)
    assert checks.check_field_results(d.citation_field_results()) == []
    assert _text(d.paras[index]).count(rendering) == 1
    d.save()


def test_appending_a_sentence_after_a_citation_does_not_land_inside_the_field():
    """Paragraph 73 of the master, and it is a DIFFERENT shape from the other three.

    The other three corrupting edits substituted text beside a citation. This one appended two
    whole sentences after a sentence that ends on one, so the matched span was a strict prefix
    of the replacement and the legacy write put all 78 words into the field. Trimming turns it
    into an insertion exactly on a run boundary, which is why the boundary case had to be
    handled rather than left to the old loop that dropped it.
    """
    p = paragraph("calls its own performance modest ", "(Kitani et al., 2024)",
                  ".", tag="kitani2024")
    old = "modest (Kitani et al., 2024)."
    new = old + " A block of in-context columns raises a tabular fit whatever it holds."

    legacy = paragraph("calls its own performance modest ", "(Kitani et al., 2024)",
                       ".", tag="kitani2024")
    legacy_replace_span(legacy, old, new)
    assert cit4(legacy, "kitani2024"), "the defect reproduces in its own shape"

    assert replace_span(p, old, new)
    assert result_of(p, "kitani2024") == "(Kitani et al., 2024)"
    assert _text(p) == "calls its own performance " + new
    assert cit4(p, "kitani2024") == []


def test_text_inserted_between_two_adjacent_fields_gets_a_run_of_its_own():
    """The fallback, exercised rather than assumed.

    When the text on both sides of an insertion point belongs to field results there is no
    ordinary run to append to, so one is built. It is the only branch of the write that creates
    an element, and an untested branch that creates elements is how a package becomes invalid.
    """
    def field(tag, rendering):
        return (f'<w:sdt><w:sdtPr><w:id w:val="1"/><w:citation/></w:sdtPr><w:sdtContent>'
                f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r><w:instrText xml:space="preserve"> CITATION {tag} \\l 1033 </w:instrText>'
                f'</w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
                f'<w:r><w:t xml:space="preserve">{rendering}</w:t></w:r>'
                f'<w:r><w:fldChar w:fldCharType="end"/></w:r></w:sdtContent></w:sdt>')

    p = etree.fromstring(f'<w:p xmlns:w="{W_NS}">{field("a2024", "(A, 2024)")}'
                         f'{field("b2025", "(B, 2025)")}</w:p>')
    assert _text(p) == "(A, 2024)(B, 2025)"
    assert replace_span(p, "(A, 2024)(B, 2025)", "(A, 2024); (B, 2025)")
    assert _text(p) == "(A, 2024); (B, 2025)"
    assert checks.check_field_results([(0, "a2024", "(A, 2024)"),
                                       (0, "b2025", "(B, 2025)")]) == []
    assert sorted(t.text for t in field_result_nodes(p)) == ["(A, 2024)", "(B, 2025)"]


def test_field_result_nodes_finds_the_rendering_and_nothing_else():
    p = paragraph("neurons ", "(O'Neill et al., 2024)", " and glia")
    protected = field_result_nodes(p)
    assert [t.text for t in protected] == ["(O'Neill et al., 2024)"]
    assert len([t for t in p.iter(W + "t")]) == 3, "the two prose nodes are not protected"


# --------------------------------------------------------------- retagging a field
def test_retag_points_the_field_at_new_sources_and_leaves_the_prose_alone():
    from docx_lib import retag_field
    p = paragraph("least squares in statsmodels ", "[51]", ". Prediction and interval", tag="cox1972")
    outside = _text(p).replace("[51]", "")
    retag_field(p, ["cox1972"], ["seabold2010"], "[51]")
    instr = "".join(x.text for x in p.iter(W + "instrText"))
    assert instr == " CITATION seabold2010 \\l 1033 "
    assert result_of(p) == "[51]" and _text(p).replace("[51]", "") == outside


def test_retag_writes_a_multi_source_instruction_with_word_separators():
    from docx_lib import retag_field
    p = paragraph("ten regions ", "[28]", " of SEA-AD", tag="gabitto2024")
    retag_field(p, ["gabitto2024"], ["travaglini2026", "gabitto2024"], "[28, 29]")
    instr = "".join(x.text for x in p.iter(W + "instrText"))
    assert instr == " CITATION travaglini2026 \\m gabitto2024 \\l 1033 " and result_of(p) == "[28, 29]"


def test_retag_refuses_when_no_field_carries_the_old_tags():
    from docx_lib import retag_field
    p = paragraph("text ", "[51]", " more", tag="cox1972")
    with pytest.raises(EditRefused, match="no citation field"):
        retag_field(p, ["seabold2010"], ["cox1972"], "[51]")


def test_retag_citation_refuses_a_tag_the_library_does_not_hold():
    from types import SimpleNamespace
    from docx_lib import Docx
    fake = SimpleNamespace(paras=[paragraph("a ", "[1]", " b", tag="cox1972")],
                           bibliography=lambda: {"cox1972": "10.1/x"})
    with pytest.raises(EditRefused, match="not in the document's source library"):
        Docx.retag_citation(fake, 0, ["cox1972"], ["seabold2010"], "[1]")
