"""Six claims about the literature that carried no citation, and two that could not carry one.

Each was searched for a source. Three get one, two get narrowed to what the evidence supports, and
one is rewritten because a paper already in the bibliography refutes it.

1. THE NOS-SPARING CLAIM, Introduction and Discussion. Two problems. Its negative half, that no
   transcriptomically defined population has been matched to the observation, is an unhedged claim
   about the whole literature; the searches found no counterexample, which is not the same thing,
   so it is scoped to what was read, the device the Discussion already uses elsewhere. And the
   premise is contested: Thorns et al. 1998 report "a remarkable loss of nNOS expressing neurons in
   the entorhinal cortex layer II", and Yew et al. 1999 report a decrease in frontal cortex. An
   open histological disagreement that a transcriptomic instrument could settle is a better
   position for this paper than a settled finding nobody has matched.

   A closer primary source also existed and was missing. Kowall and Beal 1988 is cortex rather than
   hippocampal formation, names all three of this population's markers, and establishes their
   co-expression: "These three neurochemical markers show a high degree of co-localization (greater
   than 90%) in nonpyramidal neurons", with "perikaryal density was preserved except for a
   reduction in parietal association cortex".

   The Discussion also carried a non-sequitur, "that observation is histological, so no
   transcriptomically defined population had been matched to it". Being histological does not
   entail the absence of a later transcriptomic match. The "so" goes.

2. "THE ONE PRIOR OBSERVATION" is not one. The preceding sentence in its own paragraph already
   names a second, and there are two histological ones once Kowall and Beal is in. Pluralised, with
   the distinction the paragraph needs made explicit: Mathys matches the subclass, not this
   population.

3. "THE FIELD HAS FITTED ONE AT A TIME" is refuted by a paper cited two sentences later. Sechidis
   et al. fit both rankings over the same variables in the same trials and plot one against the
   other. The claim is narrowed to the corpus actually read, and Sechidis becomes support for the
   pairing rather than a counterexample sitting inside it.

4. THE THERAPEUTIC CLAIM gets a source. Zammit, Bennett and Buchman 2024: "Considering resilience,
   instead of brain pathologies, as a therapeutic target, offers a novel paradigm for maintaining
   cognition and brain health in aging adults". What no source supports is the exclusivity of "the
   part", since anti-amyloid therapy acts on established pathology, so the definite article goes.

5. "BETTER PLACED THAN MOST" has no comparator. Ten searches found no survey measuring how often
   single-cell atlases report annotation quality. The comparative goes and the audit stays, which
   is the stronger half anyway.

6. "WHETHER A QUANTITY DEFINED AT AUTOPSY CAN BE RECOVERED FROM BLOOD IS OPEN" is answered in part
   by a preprint this manuscript already cites in the next sentence, and plasma tau markers track
   autopsy pathology directly. Narrowed to what is genuinely untested, which is the resilience
   residual itself.

ROLLBACK. export_ris and the ledger run inside save(), and cite_after stores two new records from
Crossref, so references.ris is restored on any refusal.

RUN: .venv/bin/python scripts/audit/apply_uncited_claim_fixes.py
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

NEW_RECORDS = {
    "kowall1988": "10.1002/ana.410230202",
    "zammit2024": "10.3389/fnagi.2023.1303912",
    "thorns1998": "10.1006/exnr.1997.6751",
    "yew1999": "10.1016/s0306-4522(98)00383-2",
}

EDITS = [
    (4,
     "and it is the part of the disease that remains available to a treatment once pathology is "
     "established.",
     "and it has been proposed as a therapeutic target in its own right, on the argument that "
     "augmenting resilience could preserve cognition where the accumulated pathology itself is "
     "not treatable"),
    (7,
     ", and no transcriptomically defined population has been matched to that observation.",
     ", a claim later histology disputes, and we found no study matching a transcriptomically "
     "defined population to it."),
    (9,
     "Whether a quantity defined at autopsy can be recovered from a living person's blood is "
     "open, as is what such a measurement would add to the cognitive testing a clinic already "
     "performs.",
     "Plasma markers already track autopsy pathology directly, so what is untested is whether a "
     "quantity defined as a residual on that pathology is reachable the same way, and what such "
     "a measurement would add to the cognitive testing a clinic already performs."),
    (58,
     "Two rankings of the same cell types answer different questions and the field has fitted one "
     "at a time.",
     "Two rankings of the same cell types answer different questions, and a cell type can lead "
     "one while sitting low in the other."),
    (61,
     ", and that observation is histological, so no transcriptomically defined population had "
     "been matched to it.",
     ", and that observation is histological, while no transcriptomically defined population had "
     "been matched to it."),
    (62,
     "The one prior observation matching the leading population is histological sparing, and "
     "matching a transcriptomically defined population to it is a test this design does not run.",
     "The prior observations matching the leading population are histological and concern cell "
     "survival rather than transcriptional state, and matching a transcriptomically defined "
     "population to them is a test this design does not run."),
    (66,
     "On label-transfer reporting this study is better placed than most and still incomplete.",
     "The label-transfer reporting here is incomplete."),
]

# (paragraph, anchor the citation follows, tags)
CITES = [
    (4, "where the accumulated pathology itself is not treatable", ["zammit2024"]),
    (7, ", a claim later histology disputes", ["thorns1998", "yew1999"]),
]


def main() -> None:
    doc = Docx(DOC)
    have = {s.get("Tag") for s in citations.sources(doc)}
    for tag, doi in NEW_RECORDS.items():
        if tag in have:
            print(f"  {tag} already stored")
            continue
        rec = citations.record_from_doi(doi, tag=tag)
        citations.add_source(doc, rec)
        print(f"  stored {tag}: {rec['Title'][:66]} ({rec['Year']})")

    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for at, old, new in EDITS:
        if raws[at].count(old) != 1:
            raise SystemExit(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
        doc.edit(at, old, new)
        raws[at] = raws[at].replace(old, new)
        print(f"  para {at:>3}: {new[:62]}...")

    by_tag = {r["Tag"]: r for r in citations.sources(doc)}
    for at, anchor, tags in CITES:
        shown = "(" + "; ".join(
            citations.display_text(by_tag[t]).strip("()") for t in tags) + ")"
        citations.cite_after(doc, at, anchor, tags, shown)
        print(f"  para {at:>3}: {shown}")

    # Kowall and Beal is the closer primary source for the sparing observation and belongs beside
    # Hyman in both places that make the claim.
    for at in (7, 61):
        hits = [i for i, r in enumerate(raws) if i == at]
        citations.cite_after(doc, at, "Nitric-oxide-synthase neurons", ["kowall1988"],
                             citations.display_text(by_tag["kowall1988"]))
        print(f"  para {at:>3}: {citations.display_text(by_tag['kowall1988'])} beside Hyman")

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
