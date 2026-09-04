"""Insert the Discussion and its nine new references, in one save.

WHY ONE OPERATION. CIT-2 refuses a stored source with no field, so a reference cannot be added
ahead of the prose that cites it. NUM-1 refuses a literature number until its DOI is a record in
references.ris, and that file is EXPORTED from the document's own store. So the order inside this
script is load, write prose, store sources, place fields, export the .ris, declare the two
literature numbers, rebuild the ledger, and only then save. Any other order refuses.

WHERE IT GOES. Between the last Results paragraph and the Methods heading, which is where the lab's
previous manuscript puts it.

THE ONE LABEL THAT MATTERS. 10.1002/alz.095063 is Alzheimer's & Dementia 20(S8):e095063, an AAIC
conference abstract with no methods section. The prose calls it a conference abstract. Do not
promote it to a paper in any later edit.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx, W  # noqa: E402

STAGING = ROOT / "docs/manuscript/discussion-v3-staging.md"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

NEW = {
    "sechidis2018": "10.1093/bioinformatics/bty357",
    "kraemer2001": "10.1176/appi.ajp.158.6.848",
    "pascient2026": "10.1016/j.cels.2026.101570",
    "singledeep2024": "10.1093/bib/bbae673",
    "pinhasi2025": "10.1038/s41698-025-00883-z",
    "marchi2026": "10.64898/2026.04.07.717029",
    "rosmapcompass2025": "10.1101/2025.08.11.668964",
    "kitani2024": "10.1101/2024.08.25.609610",
    "fish2024": "10.1002/alz.095063",
    "psychad2025": "10.1038/s41597-025-04687-5",
}

# (paragraph offset, anchor, tags). Reverse position order within a paragraph so an insertion
# never moves an anchor still to be matched.
PLAN = [
    (2, "precedent by four separate instruments",
        ["pascient2026", "singledeep2024", "pinhasi2025", "marchi2026"]),
    (2, "a decline slope used as a phenotype in its own right", ["liu2025", "yu2015"]),
    (2, "a moderator from a risk factor", ["kraemer2001"]),
    (2, "established in variable-selection theory", ["sechidis2018"]),
    (4, "Somatostatin populations in this tissue are already implicated in resilience",
        ["mathys2023"]),
    (4, "were reported as relatively spared in the AD hippocampal formation", ["hyman1992"]),
    (6, "names a counterexample pair by inspection", ["pinhasi2025"]),
    (6, "a resilience signature in excitatory intratelencephalic neurons", ["fish2024"]),
    (6, "per-cell-type predictive performance tracks cell number", ["singledeep2024"]),
    (8, "covering 1,494 donors with donor-level phenotype tooling", ["psychad2025"]),
    (8, "under the same annotation tool and a reference derived from the same whole-brain taxonomy",
        ["rosmapcompass2025"]),
    (9, "now reports classification and calls its own performance modest", ["kitani2024"]),
    (10, "with a rescue in mice years earlier", ["beckmann2020"]),
]

LITERATURE_NUMBERS = {
    "2,058": {"literature": "10.1101/2025.08.11.668964",
              "note": "donors in the harmonised ROSMAP atlas the Discussion concedes as prior art"},
    "1,494": {"literature": "10.1038/s41597-025-04687-5",
              "note": "donors in the larger prefrontal resource, which is why this work claims no "
                      "advantage of scale"},
}


def prose() -> list[str]:
    body = STAGING.read_text().split("IMPORT MARKER, prose begins below.", 1)[1]
    return [" ".join(b.split()) for b in body.split("\n\n")
            if b.strip() and not b.strip().startswith("#")]


def main() -> None:
    doc = Docx(ROOT / "docs/manuscript/manuscript.docx")
    paras = prose()
    assert len(paras) == 12, f"expected 12 paragraphs, got {len(paras)}"

    methods = next(i for i, p in enumerate(doc.paras)
                   if "".join(t.text or "" for t in p.iter(f"{W}t")).strip() == "Methods")
    at = methods - 1
    print(f"Methods heading at {methods}; inserting after {at}")

    at = doc.add_paragraph("Heading1", "Discussion", after=at)
    first = at + 1
    for text in paras:
        at = doc.add_paragraph("BodyText", text, after=at)
    print(f"placed the heading and {len(paras)} paragraphs at {first}")

    stored = {r["Tag"] for r in citations.sources(doc)}
    for tag, doi in NEW.items():
        if tag in stored:
            print(f"  {tag} already stored")
            continue
        rec = citations.record_from_doi(doi, tag=tag)
        citations.add_source(doc, rec)
        print(f"  stored {tag:<18} {doi}")

    by_tag = {r["Tag"]: r for r in citations.sources(doc)}
    for offset, anchor, tags in PLAN:
        missing = [t for t in tags if t not in by_tag]
        assert not missing, f"tags not in the store: {missing}"
        shown = "; ".join(citations.display_text(by_tag[t]).strip("()") for t in tags)
        citations.cite_after(doc, first + offset - 1, anchor, tags, f"({shown})")
    print(f"placed {len(PLAN)} citation fields")

    # The .ris has to carry the new DOIs before the ledger is rebuilt, because a literature number
    # is checked against it and the file is exported from the store rather than maintained by hand.
    # save() can still refuse after that, and a refusal that leaves those two files ahead of the
    # document is a silent inconsistency the citation checks do not currently catch, so both are
    # restored byte for byte on any failure.
    was_ris = RIS.read_bytes()
    was_src = SOURCES.read_bytes()
    was_ledger = LEDGER.read_bytes()
    try:
        citations.export_ris(doc, RIS)
        src = json.loads(SOURCES.read_text())
        src.update(LITERATURE_NUMBERS)
        SOURCES.write_text(json.dumps(src, indent=1, sort_keys=True) + "\n")
        out = subprocess.run([str(ROOT / ".venv/bin/python"),
                              str(ROOT / "scripts/manuscript/build_number_ledger.py"), "--write"],
                             cwd=ROOT, capture_output=True, text=True)
        tail = [ln for ln in out.stdout.splitlines() if "entries" in ln or "failed" in ln]
        print("  ledger:", " | ".join(tail))
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        SOURCES.write_bytes(was_src)
        LEDGER.write_bytes(was_ledger)
        print("  refused; references.ris, number_sources.json and the ledger were restored")
        raise
    print("[SAVED]")


if __name__ == "__main__":
    main()
