"""Repair nine bibliographic records against the registries that issued them.

THREE DEFECTS, all found by resolving all 64 DOIs and comparing field by field.

1. FIVE RECORDS LOST A CONSORTIUM AUTHOR. `citations.py` built its author list by filtering
   Crossref authors on `family`, and a corporate author is registered under `name` with no
   `family`, so it never entered the record. The filter is now fixed, and these five are
   re-fetched so the stored records carry what the registry returns:

       elman2022      the Alzheimer's Disease Neuroimaging Initiative, last
       kitani2024     the Alzheimer's Disease Neuroimaging Initiative, last
       spencer2026    PsychAD Consortium, position 3
       psychad2025    PsychAD Consortium, position 18
       virtanen2020   SciPy 1.0 Contributors, position 35

   ADNI's data-use agreement makes that credit a condition of using the data, so this is a
   compliance defect and not a typographic one. None of the five sits first, so no field's
   author-year display changes.

2. THREE RECORDS CARRY THE ONLINE-FIRST YEAR BESIDE A LATER ISSUE'S VOLUME. Each is internally
   inconsistent: the year names one publication event and the volume names another. Europe PMC
   returns the issue year for all three, and the first of them says so in its own title.

       frankish2022   "GENCODE ... in 2023", NAR 51(D1)          2022 -> 2023   PMID 36420896
       liuxie2019     JASA 115(529), a 2020 volume               2019 -> 2020   PMID 33012899
       bennett2013    J Alzheimers Dis 33 Suppl 1                2012 -> 2013   PMID 22647261

   Each change moves the year a field displays, so every field naming one of these tags has its
   cached text rebuilt from the store rather than left to disagree with it.

3. ONE RECORD SHIPS WITHOUT PAGES. `wilson2019` (Neurology 92(10)) registers no page with
   Crossref and has e1041-e1050 in Europe PMC, so it would publish as an incomplete reference.

WHAT THIS DOES NOT FIX. `fish2024` is an AAIC conference abstract and Word's schema has no source
type for one, so the prose carries that label instead. The sentence citing it names it.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/repair_bibliography_records.py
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

# Each record's own stored DOI is what gets re-resolved, so no DOI is written from memory here.
REFETCH = ["elman2022", "kitani2024", "spencer2026", "psychad2025", "virtanen2020"]
YEARS = {"frankish2022": "2023", "liuxie2019": "2020", "bennett2013": "2013"}
PAGES = {"wilson2019": "e1041-e1050"}


def main() -> None:
    doc = Docx(DOC)
    root = citations._sources_root(doc)
    by_tag = {s.findtext(B + "Tag"): s for s in root.iter(B + "Source")}

    # --- 1. the dropped consortium authors ---------------------------------------
    repaired = 0
    for tag in REFETCH:
        src = by_tag.get(tag)
        if src is None:
            raise SystemExit(f"{tag!r} is not in the store")
        doi = src.findtext(B + "DOI")
        rec = citations.record_from_doi(doi, tag=tag)
        before = [(p.findtext(B + "Last") or "") for p in src.iter(B + "Person")]
        now = [last for last, _ in rec["authors"]]
        if now == before:
            print(f"  {tag:<14} already complete at {len(now)} authors")
            continue
        names = src.find(f".//{B}NameList")
        for p in list(names):
            names.remove(p)
        for last, first in rec["authors"]:
            person = etree.SubElement(names, B + "Person")
            etree.SubElement(person, B + "Last").text = last
            etree.SubElement(person, B + "First").text = first
        gained = [n for n in now if n not in before]
        print(f"  {tag:<14} {len(before)} -> {len(now)} authors, gained {gained}")
        repaired += 1

    # --- 2. the years -------------------------------------------------------------
    for tag, year in YEARS.items():
        src = by_tag[tag]
        node = src.find(B + "Year")
        print(f"  {tag:<14} year {node.text} -> {year}")
        node.text = year

    # --- 3. the missing pages -----------------------------------------------------
    for tag, pages in PAGES.items():
        src = by_tag[tag]
        node = src.find(B + "Pages")
        if node is None:
            node = etree.SubElement(src, B + "Pages")
        print(f"  {tag:<14} pages {node.text!r} -> {pages!r}")
        node.text = pages

    doc.replace_part(citations.SOURCES_PART, citations._ser(root))

    # --- every field naming a changed tag gets its cached text rebuilt -------------
    recs = {r["Tag"]: r for r in citations.sources(doc)}
    touched = 0
    for sdt in doc.doc.iter(W + "sdt"):
        instr = "".join(t.text or "" for t in sdt.iter(W + "instrText"))
        if "CITATION" not in instr:
            continue
        tags = [t for t in instr.replace("\\m", " ").replace("\\l 1033", " ").split()
                if t != "CITATION"]
        if not any(t in YEARS for t in tags):
            continue
        shown = "(" + "; ".join(
            citations.display_text(recs[t]).strip("()") for t in tags) + ")"
        for t in sdt.iter(W + "t"):
            if t.text and t.text.startswith("("):
                print(f"  field {tags} shown {t.text!r} -> {shown!r}")
                t.text = shown
                touched += 1
                break
    print(f"  {repaired} author lists repaired, {len(YEARS)} years, {len(PAGES)} page range, "
          f"{touched} field(s) restated")

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
