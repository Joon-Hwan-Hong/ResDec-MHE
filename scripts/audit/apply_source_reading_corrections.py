"""Eight sentences that described a cited paper as saying something it does not say.

Each was checked against the source's own words. All eight failed, which is worth stating plainly:
these are not shades of emphasis, they are readings that a reviewer who knows the paper will catch.

1. THE SPLATTER CLAIM, THREE PLACES, AND THE WORST OF THE EIGHT. The manuscript asserted, with no
   citation, that "the Allen taxonomy ... describes the similarity holding it together as weak and
   not implying a biological category". Siletti et al. say none of that. They say: "In the tradition
   of naming neurons for their shapes, we named them splatter neurons based on their appearance on
   the two-dimensional embedding", and "Splatter neurons represented a strikingly heterogenous group
   of cells that did not share a highly specific, broadly expressed gene module". No sentence calls
   the similarity weak. On the biological-category question they say close to the opposite: "our
   analysis suggested that the immense complexity of splatter neurons reflects highly reproducible
   cell types", and attribute the heterogeneity to undersampling. The naming is also Siletti's
   rather than the Allen atlas's, which merely hosts it.

   The point the Results need survives intact and is now what the sentences say: the label comes
   from a shape on an embedding rather than from a shared expression programme, so identity has to
   be read from the profile. That is true, cited, and does the same work.

2. SINGLEDEEP'S SIMULATION DOES NOT TEST CELL NUMBER. Its Methods hold cells fixed: "Each sample
   comprised 10 cell populations, each consisting of 100 cells expressing 2000 genes", varying
   differential-expression strength instead. Its ablation is also weaker than the manuscript
   implied, since three cell types held performance across cell counts and B cells did best at a
   reduced count. What the paper licenses is the cross-population correlation of 0.7782 and its own
   caution about comparing cell types with different counts, which is what the sentence now says.
   This matters more than the others: it is the manuscript's statement of the central attack on its
   own ranking, so overstating the attack and then answering it reads as knocking down a straw man.

3. WILSON DID NOT REPORT AN ABSENCE OF MODERATION. Four of ten neuropathologic markers showed a
   significant interaction with education, and all four ran against the reserve hypothesis: "The
   association of 3 neurodegenerative markers ... was modified by education but in the opposite
   direction predicted by the cognitive reserve hypothesis", plus one on rate.

4. OH DERIVES A PLASMA SURROGATE, which is the point of the paper. It trains on Knight-ADRC and
   ROSMAP and tests on Stanford, closing on "the potential of plasma proteomics in replacing CSF
   measurement". Citing it for the invasiveness of a lumbar puncture inverts its contribution. Its
   primary outcome is cognitive impairment, with conversion a downstream analysis.

5. CASTANHO HAS NO VULNERABLE DONOR GROUP. The groups are AD, Resilient and Control, and
   "vulnerable" is used of cell populations. The SST and PVALB subclusters came from an enrichment
   test on protective rare-variant expression run independently of the grouping.

6. YU USES LATENT CLASSES, NOT TERTILES. "We identified 4 latent groups", from a random effects
   mixture model. The tertile design belongs to the other citation in that bracket.

7. JAMES IS A REVIEW. Europe PMC types it "Review article", and the finding is its citation of
   Nguyen et al. 2018, where models built on non-resistance genes reached the same 92 percent
   accuracy as the full model. "Benchmark" was also wrong for a single-species study.

8. FULLARD DID NOT BUILD THE PHENOTYPE TOOLING. Its own text names PASSCODE (He et al. 2024) and
   iBrainMap (Chandrashekar et al. 2024) as separate companion papers. The donor count is exact.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_source_reading_corrections.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

NEW_SOURCES = {
    "0.7782": {"literature": "10.1093/bib/bbae673",
               "note": "Spearman between a cell population's cell count and its predictive "
                       "performance, the published form of the depth objection this design answers"},
}

SILETTI_ANCHOR = ("The reference taxonomy names this supercluster for the shape its cells make on "
                  "a two-dimensional embedding rather than for a shared programme, reporting that "
                  "they share no highly specific, broadly expressed gene module")

EDITS = [
    (6,
     "Grouping donors as resilient or vulnerable named inhibitory subclusters expressing ",
     "Testing where the expression of protective rare variants concentrates named inhibitory "
     "subclusters expressing "),
    (8,
     "education is associated with higher baseline cognition and does not moderate the "
     "pathology-to-cognition slope",
     "education is associated with higher baseline cognition and did not buffer the "
     "pathology-to-cognition association, with the interactions that did reach significance "
     "running opposite to the reserve hypothesis"),
    (8,
     "In a genomics benchmark the features a model relied on were not the causal ones",
     "A review of bacterial phenotype prediction reports a model keeping its accuracy after every "
     "known causal variant was removed from its features"),
    (9,
     "The closest published result predicts conversion to dementia from cerebrospinal fluid, "
     "which needs a lumbar puncture and carries no predictor derived from brain tissue",
     "The closest published result predicts cognitive impairment from cerebrospinal fluid and "
     "derives a plasma surrogate of that measure, and it carries no predictor from brain tissue"),
    (29,
     "gives that cell type a label its own atlas declines to treat as a biological category",
     "gives that cell type a label taken from its shape on an embedding rather than from a shared "
     "expression programme"),
    (58,
     "a residual outcome with donors grouped into tertiles",
     "a residual outcome with donors sorted into latent classes or quantile groups"),
    (64,
     "by showing through ablation and simulation that per-cell-type predictive performance tracks "
     "cell number",
     "by reporting a correlation of 0.7782 between a cell population's cell count and its "
     "predictive performance, and cautioning that comparisons between cell types with different "
     "counts can mislead"),
    (66,
     "covering 1,494 donors with donor-level phenotype tooling",
     "covering 1,494 donors, with donor-level phenotype tooling built on it by others"),
    (70,
     "gives the leading population a label its own atlas declines to treat as a biological "
     "category.",
     "gives the leading population a label taken from its shape on an embedding rather than from "
     "a shared expression programme."),
    (82,
     "The Allen taxonomy labels this supercluster Splatter and describes the similarity holding "
     "it together as weak and not implying a biological category, which is why",
     SILETTI_ANCHOR + ", which is why"),
]


def main() -> None:
    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1200:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declaration")

    doc = Docx(DOC)
    try:
        raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
        for at, old, new in EDITS:
            if raws[at].count(old) != 1:
                raise RuntimeError(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
            doc.edit(at, old, new)
            raws[at] = raws[at].replace(old, new)
            print(f"  para {at:>3}: {new[:60]}...")

        # The splatter description was asserted with no source in any of its three places. It gets
        # one here, on the Methods sentence that now states what Siletti actually reports.
        by_tag = {r_["Tag"]: r_ for r_ in citations.sources(doc)}
        shown = citations.display_text(by_tag["siletti2023"])
        citations.cite_after(doc, 82, SILETTI_ANCHOR, ["siletti2023"], shown)
        print(f"  para  82: {shown} now carries the splatter description")
    except Exception:
        SOURCES.write_text(was_src)
        print("  refused before saving; number_sources.json restored")
        raise

    was_ris = RIS.read_bytes()
    citations.export_ris(doc, RIS)
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        SOURCES.write_text(was_src)
        print("  refused; references.ris and number_sources.json restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
