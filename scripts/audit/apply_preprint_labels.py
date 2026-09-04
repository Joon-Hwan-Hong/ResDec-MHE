"""Say which cited works are unrefereed, and point one record at its published version.

WHY IT MATTERS. Sixteen of the sources are preprints. One place in the prose said so. The rest read
as settled literature, and three of them sit inside lists alongside peer-reviewed papers, where a
reader has no way to tell them apart. Nothing here changes a finding; it changes what weight a
reader can put on one.

THE SIX PLACES THAT NEEDED A LABEL, chosen by whether the sentence presents the work as finished:

    para 6     spencer2026        last item in a list of three, the other two peer-reviewed
    para 9     batalha2025 and iturriamedina2025, introduced as "Recent work"
    para 58    marchi2026         one of four instruments, the other three peer-reviewed
    para 66    rosmapcompass2025  "already exists", which reads as published
    para 67    kitani2024         "The nearest attempt at this target now reports"
    para 131   travaglini2026     carries the ten-region claim alone in Methods

Two are already handled and are left alone. Paragraph 64 says "A preprint and a conference abstract
from the same group", which is the model for the rest. And daniel2026 is the annotation tool this
study ran, cited the way the other software preprints are, where the preprint is the citable form.

ONE RECORD POINTS AT A PREPRINT THAT HAS SINCE BEEN PUBLISHED. Crossref carries an is-preprint-of
relation from the anndata bioRxiv DOI to 10.21105/joss.04371, and the bioRxiv API returns the same
DOI in its `published` field. The record is re-fetched from the journal DOI, which also changes the
title, since it was renamed on publication from "anndata: Annotated data" to "anndata: Access and
store annotated data matrices". Its citation field's cached year moves from 2021 to 2024.

THREE RECORDS STAY AS arXiv, and this is a decision rather than an omission. scikit-learn (JMLR
2011), PyTorch (NeurIPS 2019) and integrated gradients (ICML 2017) all have canonical published
venues that mint no resolvable DOI: the ACM identifiers 10.5555/1953048.2078195,
10.5555/3454287.3455008 and 10.5555/3305890.3306024 all return 404 from Crossref, and DataCite
carries no relatedIdentifier on any of the three arXiv DOIs. `citations.py` refuses to write a
record it cannot resolve, which is the right refusal. The arXiv DOIs resolve to the same work, so
the reader loses nothing.

ROLLBACK. export_ris and the ledger run inside save(), so references.ris is restored on a refusal.

RUN: .venv/bin/python scripts/audit/apply_preprint_labels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
B = citations.B
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

JOSS = "10.21105/joss.04371"

EDITS = [
    (6,
     "and transcription-factor programmes across 687 donors implicated microglia",
     "and, in a preprint, transcription-factor programmes across 687 donors implicated microglia"),
    (9,
     "Recent work predicts a post-mortem molecular state from measurements taken while a donor "
     "was alive, but both efforts fit and test that prediction inside one group of donors who "
     "have since died",
     "Two preprints predict a post-mortem molecular state from measurements taken while a donor "
     "was alive, and both fit and test that prediction inside one group of donors who have since "
     "died"),
    (58,
     "Ranking cell types by an attribution-like quantity has precedent by four separate "
     "instruments",
     "Ranking cell types by an attribution-like quantity has precedent by four separate "
     "instruments, one of them a preprint"),
    (66,
     "A harmonised ROSMAP atlas already exists, covering 2,058 donors",
     "A harmonised ROSMAP atlas already exists as a preprint, covering 2,058 donors"),
    (67,
     "The nearest attempt at this target now reports classification",
     "The nearest attempt at this target, a preprint, now reports classification"),
    (131,
     "External validation used the SEA-AD cohort, which samples ten cortical and hippocampal "
     "regions from one set of donors",
     "External validation used the SEA-AD cohort, whose sampling of ten cortical and hippocampal "
     "regions from one set of donors is described in a preprint"),
]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for at, old, new in EDITS:
        if raws[at].count(old) != 1:
            raise SystemExit(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
        doc.edit(at, old, new)
        print(f"  para {at:>4}: {new[:64]}...")

    # --- anndata: point the record at the journal version Crossref links it to ----------
    rec = citations.record_from_doi(JOSS, tag="virshup2021")
    root = citations._sources_root(doc)
    src = next(s for s in root.iter(B + "Source") if s.findtext(B + "Tag") == "virshup2021")
    for field in ("SourceType", "Title", "JournalName", "Year", "Volume", "Issue", "Pages", "DOI"):
        node = src.find(B + field)
        value = rec.get(field, "")
        if node is None and value:
            node = etree.SubElement(src, B + field)
        if node is not None:
            node.text = value
    names = src.find(f".//{B}NameList")
    for p in list(names):
        names.remove(p)
    for last, first in rec["authors"]:
        person = etree.SubElement(names, B + "Person")
        etree.SubElement(person, B + "Last").text = last
        etree.SubElement(person, B + "First").text = first
    doc.replace_part(citations.SOURCES_PART, citations._ser(root))
    print(f"  virshup2021 -> {rec['JournalName']} {rec['Year']};{rec['Volume']}({rec['Issue']})"
          f":{rec['Pages']}")

    # The year moved, so every field naming this tag has its cached text rebuilt.
    recs = {r["Tag"]: r for r in citations.sources(doc)}
    for sdt in doc.doc.iter(W + "sdt"):
        instr = "".join(t.text or "" for t in sdt.iter(W + "instrText"))
        tags = [t for t in instr.replace("\\m", " ").replace("\\l 1033", " ").split()
                if t != "CITATION"]
        if "virshup2021" not in tags:
            continue
        shown = "(" + "; ".join(
            citations.display_text(recs[t]).strip("()") for t in tags) + ")"
        for t in sdt.iter(W + "t"):
            if t.text and t.text.startswith("("):
                print(f"  field {tags} -> {shown!r}")
                t.text = shown
                break

    was_ris = RIS.read_bytes()
    citations.export_ris(doc, RIS)
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
