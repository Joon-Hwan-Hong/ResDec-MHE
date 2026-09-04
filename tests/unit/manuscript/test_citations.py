"""Word-native citations: the package chain, the field, and every refusal in both polarities.

Two gaps made this necessary and both were proven open on a copy of the real master first.
`save()` wrote only members present in the original `infolist`, so a new package part was
dropped and the save reported success. And `field_keys` read DOIs out of the field text,
while a Word citation field names a TAG, so a document full of real citations answered with
an empty set and every stored reference read as uncited.

Everything here runs offline. Crossref is reached only through a stubbed opener, because a
test that needs the network reports a broken build when the network is what broke.
"""
from __future__ import annotations

import importlib
import io
import json
import os
import shutil
import sys
import urllib.error
from pathlib import Path

import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
citations = importlib.import_module("citations")
from docx_lib import W, Docx, EditRefused                                # noqa: E402

MASTER = ROOT / "docs/manuscript/manuscript.docx"
pytestmark = pytest.mark.skipif(not MASTER.exists(), reason="master not present")

SILETTI = {
    "Tag": "siletti2023", "SourceType": "JournalArticle",
    "authors": [("Siletti", "Kimberly"), ("Linnarsson", "Sten")],
    "Title": "Transcriptomic diversity of cell types across the adult human brain",
    "JournalName": "Science", "Year": "2023", "Volume": "382", "Issue": "6667",
    "Pages": "eadd7046", "DOI": "10.1126/science.add7046",
}


def _strip_citations(path: Path) -> None:
    """Remove every citation field and the bibliography store, leaving the prose intact.

    THE PROBE MUST NOT INHERIT THE MASTER'S REFERENCE LIST. These tests first ran against a
    master with no citations at all, and every one of them broke the moment the Introduction
    acquired fourteen: adding Siletti hit the duplicate guard, and the no-citations assertion
    met fourteen keys. A unit test that depends on how many references the manuscript happens
    to carry today is measuring the manuscript, not the code.
    """
    import zipfile
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.filename.startswith("customXml/")]
        payload = {i.filename: z.read(i.filename) for i in infos}

    doc = etree.fromstring(payload["word/document.xml"])
    for sdt in list(doc.iter(W + "sdt")):
        pr = sdt.find(W + "sdtPr")
        if pr is None or pr.find(W + "citation") is None:
            continue
        content = sdt.find(W + "sdtContent")
        parent, at = sdt.getparent(), list(sdt.getparent()).index(sdt)
        parent.remove(sdt)
        # Keep the cached display text out too: it is the field's rendering, not prose.
        for k, node in enumerate(x for x in (content if content is not None else [])
                                 if not list(x.iter(W + "fldChar"))
                                 and not list(x.iter(W + "instrText"))
                                 and not list(x.iter(W + "t"))):
            parent.insert(at + k, node)
        # cite_after put a separating space run before the field. Removing the field without it
        # leaves "cohorts  and", so the probe would not match the pre-citation text it claims
        # to reconstruct.
        prev = parent[at - 1] if at else None
        if prev is not None and prev.tag == W + "r":
            t = next(prev.iter(W + "t"), None)
            if t is not None and (t.text or "").endswith(" ") and (t.text or "").strip() == "":
                parent.remove(prev)
    payload["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8",
                                                  standalone=True)
    ct = etree.fromstring(payload["[Content_Types].xml"])
    for node in list(ct):
        if (node.get("PartName") or "").startswith("/customXml/"):
            ct.remove(node)
    payload["[Content_Types].xml"] = etree.tostring(ct, xml_declaration=True, encoding="UTF-8",
                                                    standalone=True)
    rels = etree.fromstring(payload["word/_rels/document.xml.rels"])
    for rel in list(rels):
        if "customXml" in (rel.get("Target") or ""):
            rels.remove(rel)
    payload["word/_rels/document.xml.rels"] = etree.tostring(
        rels, xml_declaration=True, encoding="UTF-8", standalone=True)

    with zipfile.ZipFile(path, "w") as out:
        for i in infos:
            out.writestr(i, payload[i.filename])


@pytest.fixture
def probe(request):
    """A copy of the master, stripped of citations, in its own directory inside the repository.

    Inside, because the number check resolves artifacts against the repo root. Its own
    directory, because eight xdist workers sharing one filename tore the file mid-write.
    """
    d = MASTER.parent / f"_cite_{os.getpid()}_{request.node.name[:26]}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(MASTER, d / "manuscript.docx")
    _strip_citations(d / "manuscript.docx")
    shutil.copy(MASTER.parent / "number_ledger.json", d / "number_ledger.json")
    (d / "references.ris").write_text("")
    yield d / "manuscript.docx"
    shutil.rmtree(d, ignore_errors=True)


def test_the_probe_starts_with_no_citations_and_saves(probe):
    """The fixture's own precondition. Without this the twelve tests below can pass vacuously."""
    d = Docx(probe)
    assert d.field_keys() == [] and d.bibliography() == {}
    d.save()


def first_body(d: Docx) -> int:
    """The first body paragraph whose prose sits in ONE run.

    `cite_after` anchors inside a single run by design, so a test about anchor semantics needs a
    paragraph that offers one. Returning the first BodyText paragraph regardless broke when the
    front matter gained a highlighted placeholder, which splits its paragraph into three runs and
    says nothing about the rule under test. Selecting on the property the tests need, rather than
    on position, is what keeps them measuring the tool instead of the document's layout.
    """
    for p in d.listing():
        if p.style != "BodyText":
            continue
        runs = [r for r in d.paras[p.index].iter(W + "r")
                if "".join(t.text or "" for t in r.iter(W + "t"))]
        if len(runs) == 1 and len("".join(t.text or "" for t in runs[0].iter(W + "t"))) > 60:
            return p.index
    raise AssertionError("no single-run body paragraph to anchor a citation in")


def anchor_of(d: Docx, para: int) -> str:
    """A span inside one run, ending at a word boundary, which is what cite_after requires.

    This used to slice at 40 characters flat, which lands mid-word and made the citation split
    the word it followed. cite_after now refuses that, correctly, so the helper has to produce
    the input the tool actually accepts.
    """
    text = next(t.text for t in d.paras[para].iter(W + "t") if t.text and len(t.text) > 40)
    return text[:40].rsplit(" ", 1)[0]


def rules_of(err) -> set[str]:
    return {ln.strip().split(":")[0] for ln in str(err).splitlines() if ":" in ln}


# --------------------------------------------------------------- the package chain

def test_a_new_part_reaches_the_saved_file(probe):
    """save() iterated the ORIGINAL infolist, so a new part was dropped and nothing said so."""
    import zipfile
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    citations.cite_after(d, para, anchor_of(d, para), ["siletti2023"], "(Siletti et al., 2023)")
    citations.export_ris(d, probe.parent / "references.ris")
    d.save()

    with zipfile.ZipFile(probe) as z:
        names = set(z.namelist())
        assert {citations.SOURCES_PART, citations.PROPS_PART, citations.PROPS_RELS} <= names
        assert "/customXml/itemProps1.xml" in z.read("[Content_Types].xml").decode()
        assert "customXml/item1.xml" in z.read(citations.DOC_RELS).decode()
        assert "itemProps1.xml" in z.read(citations.PROPS_RELS).decode()


def test_an_unregistered_part_refuses_instead_of_being_dropped(probe):
    d = Docx(probe)
    d.payload["customXml/item9.xml"] = b"<x/>"          # the silent-drop shape, done by hand
    with pytest.raises(EditRefused) as e:
        d.save()
    assert "item9" in str(e.value)


def test_a_part_added_through_the_api_saves(probe):
    """The negative twin: a guard that refuses every new part is not a working guard."""
    d = Docx(probe)
    d.add_part("customXml/item9.xml", b"<x/>")
    d.save()
    import zipfile
    with zipfile.ZipFile(probe) as z:
        assert z.read("customXml/item9.xml") == b"<x/>"


def test_replacing_an_absent_part_refuses(probe):
    with pytest.raises(EditRefused):
        Docx(probe).replace_part("customXml/nothing.xml", b"<x/>")


# --------------------------------------------------------------- the field and its keys

def test_a_citation_field_resolves_through_the_store_to_its_doi(probe):
    """Reading the field text alone returned nothing, because the field names a tag."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    citations.cite_after(d, para, anchor_of(d, para), ["siletti2023"], "(Siletti et al., 2023)")
    assert d.field_keys() == ["10.1126/science.add7046"]
    assert d.bibliography() == {"siletti2023": "10.1126/science.add7046"}


def test_a_document_with_no_citations_has_no_keys(probe):
    assert Docx(probe).field_keys() == []


def test_a_field_naming_an_unstored_tag_surfaces_under_that_tag(probe):
    """What Word leaves behind when a source is deleted from its store but not from the text."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    citations.cite_after(d, para, anchor_of(d, para), ["siletti2023"], "(Siletti et al., 2023)")
    # The .ris keeps the record, so the library is not empty and CIT-0 does not pre-empt this.
    citations.export_ris(d, probe.parent / "references.ris")
    root = etree.fromstring(d.payload[citations.SOURCES_PART])
    for src in list(root):
        root.remove(src)
    d.replace_part(citations.SOURCES_PART, citations._ser(root))
    assert d.field_keys() == ["siletti2023"]
    with pytest.raises(EditRefused) as e:
        d.save()
    # CIT-3, not CIT-1: the .ris carries the tag as an identifier of its own, so the .ris
    # comparison reads as in step. Only the store comparison sees what Word would see.
    assert "CIT-3" in rules_of(e.value)


def test_a_citation_whose_store_record_is_present_saves(probe):
    """The negative twin of CIT-3."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    citations.cite_after(d, para, anchor_of(d, para), ["siletti2023"], "(Siletti et al., 2023)")
    citations.export_ris(d, probe.parent / "references.ris")
    d.save()


def test_a_stored_reference_nothing_cites_refuses(probe):
    """CIT-2. This is why storing and citing are one operation in docx_cite."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    citations.export_ris(d, probe.parent / "references.ris")
    with pytest.raises(EditRefused) as e:
        d.save()
    assert "CIT-2" in rules_of(e.value)


def test_a_space_separates_the_anchor_from_the_field(probe):
    """All eleven Introduction citations first rendered as `subclusters(Castanho, 2025)`."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    anchor = anchor_of(d, para)
    citations.cite_after(d, para, anchor, ["siletti2023"], "(Siletti et al., 2023)")
    whole = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    assert anchor.rstrip() + " (Siletti et al., 2023)" in whole
    assert "  " not in whole                       # and no doubled space either side


def test_an_anchor_that_ends_in_a_space_keeps_the_text_after_it_spaced(probe):
    """The trailing space belongs to what FOLLOWS, so consuming it glues the field forward."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    text = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    head = text.split(" ")[0] + " " + text.split(" ")[1] + " "     # two words plus its space
    assert text.count(head) == 1
    citations.cite_after(d, para, head, ["siletti2023"], "(Siletti et al., 2023)")
    whole = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    assert head.rstrip() + " (Siletti et al., 2023) " + text[len(head):len(head) + 6] in whole


def test_the_checked_prose_drops_the_field_and_keeps_the_sentence(probe):
    """The style rules must not read Word's rendering of a citation.

    `(Siletti et al., 2023; Daniel et al., 2026)` reported its separator under STY-3, which
    would fire on every multi-source citation in the manuscript. The first fix keyed the skip
    on `id()` of lxml proxies, which are freed and their ids reused between traversals, and it
    returned the exact complement: the checks read the brackets and nothing else, and passed.
    """
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    before = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    anchor = anchor_of(d, para)
    citations.cite_after(d, para, anchor, ["siletti2023"], "(Siletti et al., 2023; X, 2020)")

    entry = next(x for x in d.listing() if x.index == para)
    assert "Siletti" not in entry.prose
    assert ";" not in entry.prose
    assert entry.prose == before.strip()             # the sentence, exactly as it was
    assert "Siletti" in entry.text                   # and `text` still shows what Word shows


def test_two_tags_go_into_one_field(probe):
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    citations.add_source(d, {**SILETTI, "Tag": "liu2025", "DOI": "10.1016/j.cell.2025.06.031"})
    para = first_body(d)
    citations.cite_after(d, para, anchor_of(d, para), ["siletti2023", "liu2025"], "(a; b)")
    instr = "".join(t.text or "" for t in d.doc.iter(W + "instrText"))
    assert "CITATION siletti2023 \\m liu2025" in instr
    assert set(d.field_keys()) == {"10.1126/science.add7046", "10.1016/j.cell.2025.06.031"}


# --------------------------------------------------------------- cite_after's refusals

def test_citing_after_an_absent_anchor_refuses(probe):
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    with pytest.raises(EditRefused):
        citations.cite_after(d, first_body(d), "no such text here at all", ["siletti2023"], "(x)")


def test_citing_after_an_ambiguous_anchor_refuses(probe):
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    text = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    common = next(w for w in (" the ", " of ", " and ", " a ", " in ") if text.count(w) > 1)
    with pytest.raises(EditRefused) as e:
        citations.cite_after(d, para, common, ["siletti2023"], "(x)")
    assert "occurs" in str(e.value)


def test_citing_an_unstored_tag_refuses(probe):
    d = Docx(probe)
    para = first_body(d)
    with pytest.raises(EditRefused) as e:
        citations.cite_after(d, para, anchor_of(d, para), ["nobody2099"], "(x)")
    assert "nobody2099" in str(e.value)


def test_a_duplicate_tag_refuses(probe):
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    with pytest.raises(EditRefused):
        citations.add_source(d, SILETTI)


def test_a_duplicate_doi_under_a_new_tag_refuses(probe):
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    with pytest.raises(EditRefused):
        citations.add_source(d, {**SILETTI, "Tag": "siletti2023b"})


# --------------------------------------------------------------- Crossref and the .ris

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_a_doi_that_does_not_resolve_refuses(monkeypatch):
    def boom(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)
    monkeypatch.setattr(citations.urllib.request, "urlopen", boom)
    with pytest.raises(EditRefused) as e:
        citations.record_from_doi("10.9999/not.a.real.doi")
    assert "404" in str(e.value)


def test_a_resolving_doi_becomes_a_record(monkeypatch):
    payload = {"message": {
        "type": "journal-article", "DOI": "10.1126/science.add7046",
        "title": ["Transcriptomic diversity of cell types across the adult human brain"],
        "container-title": ["Science"], "volume": "382", "issue": "6667", "page": "eadd7046",
        "issued": {"date-parts": [[2023, 10, 13]]},
        "author": [{"family": "Siletti", "given": "Kimberly"},
                   {"family": "Linnarsson", "given": "Sten"}]}}
    monkeypatch.setattr(citations.urllib.request, "urlopen",
                        lambda req, timeout=0: _Resp(json.dumps(payload).encode()))
    rec = citations.record_from_doi("10.1126/science.add7046")
    assert rec["Tag"] == "siletti2023"
    assert rec["JournalName"] == "Science"
    assert citations.display_text(rec) == "(Siletti & Linnarsson, 2023)"
    assert citations.display_text({**rec, "authors": rec["authors"] + [("Lein", "Ed")]}) \
        == "(Siletti et al., 2023)"


def test_publisher_markup_and_entities_are_stripped(monkeypatch):
    """Both shipped verbatim on the first real fetch: `<i>MapMyCells:</i>` and `&amp;`."""
    payload = {"message": {
        "type": "posted-content", "DOI": "10.64898/2026.03.06.710160",
        "title": ["<i>MapMyCells:</i>\n          High-performance mapping of unlabeled data"],
        "container-title": ["Alzheimer's Research &amp; Therapy"],
        "issued": {"date-parts": [[2026, 3, 6]]},
        "author": [{"family": "Daniel", "given": "S."}]}}
    monkeypatch.setattr(citations.urllib.request, "urlopen",
                        lambda req, timeout=0: _Resp(json.dumps(payload).encode()))
    rec = citations.record_from_doi("10.64898/2026.03.06.710160")
    assert rec["Title"] == "MapMyCells: High-performance mapping of unlabeled data"
    assert rec["JournalName"] == "Alzheimer's Research & Therapy"


def test_an_arxiv_doi_falls_back_to_datacite(monkeypatch):
    """arXiv mints under 10.48550 with DataCite and Crossref 404s on every one."""
    payload = {"data": {"attributes": {
        "doi": "10.48550/arxiv.1703.01365", "publicationYear": 2017, "publisher": "arXiv",
        "titles": [{"title": "Axiomatic Attribution for Deep Networks"}],
        "creators": [{"familyName": "Sundararajan", "givenName": "Mukund"},
                     {"familyName": "Taly", "givenName": "Ankur"},
                     {"familyName": "Yan", "givenName": "Qiqi"}]}}}

    def opener(req, timeout=0):
        if "crossref" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)
        return _Resp(json.dumps(payload).encode())
    monkeypatch.setattr(citations.urllib.request, "urlopen", opener)
    rec = citations.record_from_doi("10.48550/arXiv.1703.01365")
    assert rec["Title"] == "Axiomatic Attribution for Deep Networks"
    assert rec["Year"] == "2017"
    assert rec["authors"][0] == ("Sundararajan", "Mukund")


def test_a_doi_in_neither_registry_still_refuses(monkeypatch):
    """The negative twin: the fallback must not turn every bad DOI into a record."""
    def opener(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)
    monkeypatch.setattr(citations.urllib.request, "urlopen", opener)
    with pytest.raises(EditRefused) as e:
        citations.record_from_doi("10.9999/not.a.real.doi")
    assert "DataCite" in str(e.value)


def test_ris_carries_the_tag_and_the_doi():
    text = citations.to_ris([SILETTI])
    assert "ID  - siletti2023" in text
    assert "DO  - 10.1126/science.add7046" in text
    assert text.startswith("TY  - JOUR")
    from checks import ris_records
    tmp = ROOT / "docs/manuscript/_ris_probe.ris"
    tmp.write_text(text)
    try:
        recs = ris_records(tmp)
        assert len(recs) == 1
        assert {"siletti2023", "10.1126/science.add7046"} <= recs[0]
    finally:
        tmp.unlink(missing_ok=True)


def test_an_anchor_ending_mid_word_refuses(probe):
    """Citing inside a word splits it around the field; nothing refused this before."""
    d = Docx(probe)
    citations.add_source(d, SILETTI)
    para = first_body(d)
    text = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
    # Find a cut that genuinely lands inside a word. A hard-coded offset breaks whenever the
    # first body paragraph changes, which says nothing about the rule under test.
    cut = next((i for i in range(20, len(text) - 1)
                if text[i - 1].isalnum() and text[i].isalnum()), None)
    assert cut is not None, "no mid-word position in the first body paragraph"
    mid = text[:cut]
    with pytest.raises(EditRefused) as e:
        citations.cite_after(d, para, mid, ["siletti2023"], "(x)")
    assert "inside the word" in str(e.value)

