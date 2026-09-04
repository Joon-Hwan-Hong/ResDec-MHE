"""Cite the full preprint behind the conference abstract this claim rested on.

WHAT WAS THERE. One sentence in the Discussion supported the seven neuronal moderators by pointing
at other work, and its only source was `fish2024`, an AAIC 2024 conference abstract: Alzheimer's &
Dementia 20, Supplement 8, e095063, which Europe PMC types as an Abstract. It sat beside two full
papers in the same paragraph, and an abstract carries a fraction of what a paper carries.

WHAT THE SAME GROUP ACTUALLY HAS. The abstract is a presentation of a full preprint that predates
it by two years and is still not in a journal:

    Telpoukhovskaia et al., "Conserved cell-type specific signature of resilience to Alzheimer's
    disease nominates role for excitatory intratelencephalic cortical neurons",
    bioRxiv 10.1101/2022.04.12.487877, posted 2022-04-13, latest version v3

The author lists overlap almost entirely, with Fish added as first author on the abstract. Europe
PMC returns no peer-reviewed version under either title, and Crossref registers no is-preprint-of
relation, so four years on the preprint is still the substantive form of this result.

WHAT CHANGES. The field carries both sources through Word's \\m, the preprint first, and the
sentence names both kinds so a reader knows what each is without opening the bibliography. The
abstract stays because it is the group's most recent statement of the same finding, and the
prose label is what marks its weight, since Word's schema has no source type for an abstract.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_resilience_signature_preprint.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

DOI = "10.1101/2022.04.12.487877"
TAG = "telpoukhovskaia2022"
OLD_INSTR = " CITATION fish2024 \\l 1033 "
NEW_INSTR = f" CITATION {TAG} \\m fish2024 \\l 1033 "

OLD_TEXT = "A conference abstract reports a resilience signature in excitatory intratelencephalic neurons"
NEW_TEXT = ("A preprint and a conference abstract from the same group report a resilience "
            "signature in excitatory intratelencephalic neurons")


def main() -> None:
    doc = Docx(DOC)
    have = {s.get("Tag") for s in citations.sources(doc)}
    if TAG in have:
        raise SystemExit(f"{TAG!r} is already stored; this script has run")

    rec = citations.record_from_doi(DOI, tag=TAG)
    print(f"  resolved {DOI}")
    print(f"    {rec.get('Title')}")
    print(f"    {rec.get('JournalName')} {rec.get('Year')}, {len(rec['authors'])} authors, "
          f"type {rec.get('SourceType')}")
    citations.add_source(doc, rec)

    # The sentence first, so a refusal there leaves the field untouched.
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    hits = [i for i, r in enumerate(raws) if OLD_TEXT in r]
    if len(hits) != 1:
        raise SystemExit(f"the sentence matched paragraphs {hits}, expected one")
    doc.edit(hits[0], OLD_TEXT, NEW_TEXT)
    print(f"  para {hits[0]}: both source kinds named in the sentence")

    # Store order puts fish2024 first because it was added first; the bracket reads in the
    # order the sentence names them, preprint then abstract.
    by_tag = {r["Tag"]: r for r in citations.sources(doc)}
    shown = "(" + "; ".join(
        citations.display_text(by_tag[t]).strip("()") for t in (TAG, "fish2024")) + ")"

    done = 0
    for sdt in doc.doc.iter(W + "sdt"):
        for t in sdt.iter(W + "instrText"):
            if t.text == OLD_INSTR:
                t.text = NEW_INSTR
                for shown_node in sdt.iter(W + "t"):
                    if shown_node.text and shown_node.text.startswith("("):
                        shown_node.text = shown
                        break
                done += 1
    if done != 1:
        raise SystemExit(f"rewrote {done} citation fields, expected one")
    print(f"  field now carries both sources, shown as {shown!r}")

    # save() reads references.ris from disk to check the two are in step, so a new record has
    # to reach the file before the save rather than during it.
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
