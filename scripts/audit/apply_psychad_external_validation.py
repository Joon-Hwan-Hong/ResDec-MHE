"""Put PsychAD beside SEA-AD as the manuscript's second external cohort.

WHAT THE PAPER CLAIMS NOW AND WHY IT IS THIN. External validation rests on one cohort of 77 donors,
and the Results paragraph that carries it is the paragraph a reviewer attacks first. PsychAD gives a
second, independent cohort ten times larger, sharing no donor with ROSMAP by construction: all 762
usable donors are Mount Sinai and none is ROSMAP-sourced.

THREE EDITS, AND NO MORE.
  1. A Results paragraph after the SEA-AD one, so the two external cohorts sit together.
  2. A Methods subsection beside "Transfer to the SEA-AD cohort", since the two transfers differ in
     the outcome, the vocabulary pass and the feature space and a reader needs all three.
  3. One abstract sentence, so the abstract's external-validation claim names both cohorts.

WHAT IS DELIBERATELY NOT CLAIMED. The clinical dementia rating takes seven levels against ROSMAP's
continuous composite, so every PsychAD figure here is a rank correlation. Absolute scale transports
in neither direction and the paper already says so of SEA-AD. Whether the signal is particular to
Alzheimer pathology is unresolved, and the paragraph says which comparator and which bound.

THE CONTROL MATCHES THE ONE SEA-AD CARRIES. The SEA-AD paragraph reports a shuffled-label arm. The
PsychAD arms report a 200-draw context scramble: the ROSMAP training target is permuted and the
transport refitted, so a draw differs from the arm only in the correspondence between expression and
outcome. Without it a reader would be given a weaker control dressed as an equal one.

NUMBERS. Every value below is declared in docs/results/2026-08-24-results-provenance-index.md and
reproduces from its artifact. THE LEDGER READS A CACHE, so the order is: edit the index, run
verify_provenance_index.py, run build_number_ledger.py --write, then save().

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document; it is restored on failure.

RUN: .venv/bin/python scripts/audit/apply_psychad_external_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

RESULTS_ANCHOR = "A model trained on ROSMAP was applied unchanged to SEA-AD prefrontal cortex"
RESULTS_FOLLOWS = "Figure 1 | Prediction of cognition from post-mortem expression"
METHODS_ANCHOR = "Absolute values do not transport and rank does"
METHODS_FOLLOWS = "Two quantities travel between cohorts and they are measured apart"

ABSTRACT_OLD = ("and it ranks the donors of an independent post-mortem cohort at Spearman 0.460.")
ABSTRACT_NEW = ("and it ranks the donors of two independent post-mortem cohorts at Spearman 0.460 "
                "and 0.5789.")

RESULTS = (
    "A second independent cohort, ten times larger, gave the same ordering. PsychAD contributes 762 "
    "donors, all from one Mount Sinai collection and none of them a ROSMAP donor, whose 6,320,459 "
    "nuclei went through the mapper, reference and configuration that produced the ROSMAP labels, "
    "at a mean assignment confidence of 0.9765. 1,904 of the 2,000 deployed features are measurable "
    "in that cohort and the remainder were dropped from both sides. Against PsychAD's clinical "
    "dementia rating the model ranked those donors at Spearman 0.5789, and against a residual of "
    "that rating on its own neuropathology at 0.3380. Permuting the ROSMAP training scores and "
    "transporting again gave a null centred on zero with a standard deviation of 0.0716 over 200 "
    "draws, putting the residual figure 4.71 of those deviations above it, so neither value came "
    "from the transport itself. Within the 320 donors whose primary diagnosis is "
    "Alzheimer's disease the residual figure stood at 0.3427, so the ordering is not a division of "
    "demented from non-demented donors. Two limits go with these values. The dementia rating takes "
    "seven levels where the ROSMAP composite is continuous, so every PsychAD figure is a rank "
    "correlation and none is a statement about scale, which did not transfer here either. And "
    "whether the signal is particular to Alzheimer pathology is unsettled: against the 226 donors "
    "whose impairment has another primary cause the difference in Fisher z was 0.1731, where this "
    "design resolves 0.2449 (Methods, Transfer to the PsychAD cohort)."
)

METHODS_HEAD = "Transfer to the PsychAD cohort"
METHODS = (
    "The second external cohort is PsychAD, a Mount Sinai brain bank collection profiled in "
    "dorsolateral prefrontal cortex. Donor independence is by construction rather than by "
    "exclusion, since every usable donor is drawn from that collection and none is ROSMAP-sourced. "
    "Its nuclei were assigned to the same supercluster vocabulary by the same mapper, the same "
    "reference and the same configuration used for ROSMAP and SEA-AD, and pseudobulk follows the "
    "recipe above, with the fixed gene panel applied before normalisation. The transported outcome "
    "is the clinical dementia rating, a clinician-rated seven-level stage, oriented so that a "
    "higher value is better cognition to match the ROSMAP composite. A resilience residual was "
    "built inside PsychAD by the same subtraction, regressing that rating on the cohort's own Braak "
    "stage and CERAD score, so the two cohorts' residuals are the same construction on the "
    "measurements each holds. Two arms are reported, cognition against the rating and residual "
    "against residual, and the feature space is the deployed fold-0 top-2000 minus the features "
    "whose genes PsychAD does not measure, dropped from context and query alike because a gene "
    "nobody measured is not a gene measured at zero. The negative control permutes the ROSMAP "
    "training target and refits the transport over 200 draws, so a draw and the arm differ only in "
    "the correspondence between expression and outcome. Specificity was tested as a difference "
    "between two correlations rather than as two separate tests, by permuting the diagnosis label "
    "with predictions and residuals held fixed, and the prediction and the target were rank-centred "
    "within each diagnosis before pooling, since pooling groups whose centres differ can reverse "
    "the sign of the pooled statistic. The comparator quoted in the Results is every donor whose "
    "primary cause is not Alzheimer's disease, which includes Lewy-body donors who carry Alzheimer "
    "co-pathology and is therefore the conservative choice. A narrower comparator restricted to "
    "schizophrenia, vascular disease and tauopathy gives the same verdict, a difference below what "
    "its own smaller comparison resolves."
)


def raws(doc: Docx) -> list[str]:
    return ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]


def next_prose(rows: list[str], i: int) -> str:
    """The next paragraph with text. Empty paragraphs sit between blocks and carry no anchor."""
    for r in rows[i + 1:]:
        if r.strip():
            return r
    return ""


def one(rows: list[str], prefix: str, what: str) -> int:
    hits = [i for i, r in enumerate(rows) if r.startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"the {what} paragraph matched {hits}, expected exactly one")
    return hits[0]


def main() -> None:
    doc = Docx(DOC)
    rows = raws(doc)

    at = one(rows, RESULTS_ANCHOR, "SEA-AD transfer")
    if not next_prose(rows, at).startswith(RESULTS_FOLLOWS):
        raise SystemExit(f"the paragraph after {at} is not the Figure 1 caption; it opens "
                         f"{next_prose(rows, at)[:70]!r}. Placement refused.")
    idx = doc.add_paragraph("BodyText", RESULTS, after=at)
    print(f"  para {idx}: the PsychAD Results paragraph, after para {at}")

    rows = raws(doc)
    mat = one(rows, METHODS_ANCHOR, "SEA-AD Methods closing")
    if not next_prose(rows, mat).startswith(METHODS_FOLLOWS):
        raise SystemExit(f"the paragraph after {mat} is not the two-quantities paragraph; it opens "
                         f"{next_prose(rows, mat)[:70]!r}. Placement refused.")
    h = doc.add_paragraph("Heading2", METHODS_HEAD, after=mat)
    b = doc.add_paragraph("BodyText", METHODS, after=h)
    print(f"  para {h}: Methods heading; para {b}: Methods body, after para {mat}")

    rows = raws(doc)
    abs_hits = [i for i, r in enumerate(rows) if ABSTRACT_OLD in r]
    if len(abs_hits) != 1:
        raise SystemExit(f"the abstract sentence matched {abs_hits}, expected exactly one")
    doc.edit(abs_hits[0], ABSTRACT_OLD, ABSTRACT_NEW)
    print(f"  para {abs_hits[0]}: abstract names both external cohorts")

    rows = raws(doc)
    if not rows[idx].startswith("A second independent cohort"):
        raise SystemExit("the Results paragraph did not land where it was aimed")
    print(f"    Results, before it: {rows[idx - 1][:60]}...")
    print(f"    Results, after  it: {next_prose(rows, idx)[:60]}...")

    was = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
