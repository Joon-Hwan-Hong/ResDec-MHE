"""Holes the guards had, each proven open before it was closed and each closed here.

The shape they share: content the checks could not SEE. A guard that reads the wrong surface
reports clean and looks identical to a guard that found nothing, which is the failure this
project keeps meeting in other places. Every case below was demonstrated on a copy of the real
master before the fix, and every one comes with its negative twin so a rule that fires on
everything cannot pass for a rule that works.
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
docx_lib = importlib.import_module("docx_lib")
checks = importlib.import_module("checks")
from docx_lib import W, Docx, EditRefused, project_root                  # noqa: E402

MASTER = ROOT / "docs/manuscript/manuscript.docx"
pytestmark = pytest.mark.skipif(not MASTER.exists(), reason="master not present")


@pytest.fixture
def probe(request):
    """A copy of the master in its own directory INSIDE the repository.

    Inside, because the number check resolves artifacts against the repo root and a `tmp_path`
    outside it has no root to find. Its OWN directory, because eight xdist workers sharing one
    probe filename tore the file mid-write, and that surfaced as a zip CRC error rather than as
    anything resembling its cause.
    """
    import os
    d = MASTER.parent / f"_probe_{os.getpid()}_{request.node.name[:28]}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(MASTER, d / "manuscript.docx")
    for aux in ("number_ledger.json", "references.ris"):
        src = MASTER.parent / aux
        if src.exists():
            shutil.copy(src, d / aux)
    yield d / "manuscript.docx"
    shutil.rmtree(d, ignore_errors=True)


def rules_of(err) -> set[str]:
    return {ln.strip().split(":")[0] for ln in str(err).splitlines() if ":" in ln}


def test_a_heading_is_checked_for_style_and_numbers(probe):
    """All 26 headings were unread: a heading carrying an em dash and 0.99999 saved clean."""
    d = Docx(probe)
    d.add_paragraph("Heading2", "Prediction at R2 0.99999 — the ceiling", after=31)
    with pytest.raises(EditRefused) as e:
        d.save()
    assert {"STY-1", "NUM-1"} <= rules_of(e.value)


def test_an_ordinary_heading_still_saves(probe):
    d = Docx(probe)
    d.add_paragraph("Heading2", "A perfectly ordinary topic label", after=31)
    d.save()


def test_a_missing_ledger_refuses_instead_of_skipping(probe):
    """`if not skip_review and ledger.exists()` meant deleting the ledger disabled every
    check and the save still reported success. An unchecked pass and a clean pass were
    indistinguishable from the outside."""
    (probe.parent / "number_ledger.json").unlink()
    d = Docx(probe)
    d.add_paragraph("BodyText", "It reached 0.87654 on 999 donors. Two. Three.", after=31)
    with pytest.raises(EditRefused, match="no number ledger"):
        d.save()


def test_skip_review_says_so_out_loud(probe, capsys):
    """The escape hatch stays, and announces itself. A silent bypass is the same hole."""
    (probe.parent / "number_ledger.json").unlink()
    d = Docx(probe)
    d.skip_review = True
    d.add_paragraph("BodyText", "It reached 0.87654 on 999 donors. Two. Three.", after=31)
    d.save()
    assert "UNCHECKED SAVE" in capsys.readouterr().err


def test_a_citation_field_is_gated_at_save(probe):
    """check_citations ran only in docx_edit, one write path of four, so a field could enter
    the master through the importer and never meet the library.

    The injected DOI must be one the manuscript will never cite. An earlier version used a real
    reference and asserted the WHOLE key list, and both halves broke the moment the manuscript
    acquired a bibliography: the list grew, and the DOI became a record that was legitimately
    present, so the save it was meant to provoke stopped refusing.
    """
    foreign = "10.9999/never.cited.by.this.manuscript"
    d = Docx(probe)
    r = etree.SubElement(d.paras[2], W + "r")
    etree.SubElement(r, W + "instrText").text = f' ADDIN EN.CITE {{"DOI":"{foreign}"}} '
    assert foreign in d.field_keys()
    with pytest.raises(EditRefused) as e:
        d.save()
    assert rules_of(e.value) & {"CIT-0", "CIT-1"}


def test_a_number_in_a_footnote_is_checked(probe):
    """Footnotes are a separate package part and no check read it."""
    d = Docx(probe)
    fx = etree.fromstring(d.payload["word/footnotes.xml"])
    used = [int(fn.get(W + "id")) for fn in fx.iter(W + "footnote")]
    note_id = str(max([0, *used]) + 1)
    fn = etree.SubElement(fx, W + "footnote")
    fn.set(W + "id", note_id)
    t = etree.SubElement(etree.SubElement(etree.SubElement(fn, W + "p"), W + "r"), W + "t")
    t.text = "A note claiming 0.44444 on 777 donors."
    reference = etree.SubElement(etree.SubElement(d.paras[2], W + "r"), W + "footnoteReference")
    reference.set(W + "id", note_id)
    d.payload["word/footnotes.xml"] = etree.tostring(fx, xml_declaration=True,
                                                     encoding="UTF-8", standalone=True)
    assert any("0.44444" in x for x in d.footnote_text())
    with pytest.raises(EditRefused) as e:
        d.save()
    assert "NUM-1" in rules_of(e.value)


def test_project_root_is_found_by_marker_not_by_depth(tmp_path):
    """`path.parents[2]` gave a wrong root for a copy at a different depth, and the gate then
    reported 228 NUM-2 refusals reading "artifact missing" instead of naming the real problem."""
    assert project_root(MASTER) == ROOT
    with pytest.raises(EditRefused, match="not inside a git repository"):
        project_root(tmp_path)


def test_the_dead_scoping_function_is_gone():
    """`claim_bearing` sat in the guard file, called by nothing, reading as an active rule.
    Its job is done by CHECKED_STYLES, which states the same decision in one place."""
    assert not hasattr(checks, "claim_bearing")


def test_checked_styles_covers_every_style_the_master_uses():
    """The coverage rule itself. A style carrying prose that no check reads is the hole this
    file exists for, so a NEW style in the master has to be a decision, not a surprise."""
    d = Docx(MASTER)
    used = {p.style for p in d.listing() if p.text.strip()}
    known_unchecked = {"Caption", "Bibliography", "Title", "Author", "Date", "ImageCaption",
                       "TableCaption", "FootnoteText"}
    leaked = used - docx_lib.CHECKED_STYLES - known_unchecked
    assert not leaked, f"styles carrying prose that no style or number check reads: {leaked}"
