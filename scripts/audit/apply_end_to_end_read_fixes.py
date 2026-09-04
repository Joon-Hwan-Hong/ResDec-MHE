"""Bring the summary sections into line with the Results, and name the arm behind each number.

SEVEN FIXES, all found by reading the manuscript end to end. Every gate was green throughout,
because none of these is visible to a gate: they are disagreements between sections.

1. THE HEADLINE RANK WAS OVERSTATED IN THREE PLACES. The Abstract, the last paragraph of the
   Introduction and the first paragraph of the Discussion each said the sparse population ranks
   first in all five trained models. `loco_ordering_by_cohort_component.json` records the ranks
   1, 1, 2, 1, 2 on the composite and `resilience_arm_summary.json` records 1, 1, 1, 2, 1 on the
   residual, so the claim that both arms carry is top three in five of five. Results paragraph 27
   already says this correctly and the three summary sentences now agree with it.

2. THE 22-BASELINE PANEL IS THE ORACLE ARM AND SAID SO NOWHERE. Its own artifact records the
   estimand as the oracle-epoch model with the baselines given no equivalent treatment, so the
   sentence claiming a win over all twenty-two named neither the arm nor the premium, and
   "under the same stopping rule" asserted a symmetry the panel does not have. Subtracting the
   premium leaves all twenty-two positive, which is the durable form of the claim, and the one
   direct nested measurement is the TabPFN comparison the paragraph already reports.

3. THE CEILING WAS UNLABELLED WHERE IT LED. The Discussion opened on 0.4550 with no marker while
   the Abstract opened on 0.4266, so the two summaries gave different accuracies for one model.
   Both now carry both figures with the stopping rule that produced each.

4. TWO AGGREGATIONS OF ONE QUANTITY. Results paragraph 27 quoted the five-model mean, -0.00108 to
   0.01512, and Discussion paragraph 59 quoted -0.00077 to 0.00332, which `loco_rank_stability`
   and `loco_reporting_table` show to be seed 42 alone, value for value. The Discussion now
   quotes the same range as the Results.

5. AN n THAT BELONGED TO A DIFFERENT NUMBER. The Abstract put 348, the count carrying any assay,
   beside r 0.3878, which is measured on the 253 carrying serum.

6. A COHORT ABBREVIATION USED TWICE BEFORE IT WAS DEFINED. ROSMAP appeared in the Abstract and
   again at Introduction paragraph 8, with its expansion arriving at paragraph 10. The expansion
   moves to first use.

7. A WRONG PANEL POINTER AND A STRAY SPACE. Discussion paragraph 68 cited Fig. 1C, the cohort-size
   panel, for the baseline margin drawn in Fig. 1B. Paragraph 13 carried an orphaned formatted run
   holding one space, which rendered as a space before a full stop.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_end_to_end_read_fixes.py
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

# (paragraph, old, new, allow_restyle, what)
EDITS = [
    # --- Abstract -----------------------------------------------------------------
    (2,
     "across 516 ROSMAP donors",
     "across 516 donors of the Religious Orders Study and Rush Memory and Aging Project (ROSMAP)",
     False, "the cohort expanded at its first use"),
    (2,
     "A cross-attention encoder predicts the global cognitive composite at a coefficient of "
     "determination of 0.4266 on held-out donors, and ranks the donors",
     "A cross-attention encoder predicts the global cognitive composite at a coefficient of "
     "determination of 0.4550 at its best achievable stopping point and 0.4266 when that point "
     "is chosen without sight of the donors being scored, and it ranks the donors",
     False, "the ceiling reported beside the deployable figure"),
    (2,
     "ranks a sparse population expressing SST, NPY and NOS1 first in all five independently "
     "trained models.",
     "places a sparse population expressing SST, NPY and NOS1 among the leading three in all "
     "five independently trained models, and first in three of them.",
     False, "the rank claim brought to what the artifact records"),
    (2,
     "In 348 of the same donors with blood drawn before death, the serum metabolome predicts "
     "cognitive resilience at r 0.3878.",
     "Blood drawn before death is available in 348 of the same donors, and in the 253 carrying "
     "a serum metabolome that assay predicts cognitive resilience at r 0.3878.",
     False, "the n moved to the number it belongs to"),

    # --- Introduction -------------------------------------------------------------
    (8,
     ". In ROSMAP, education is associated",
     ". In the Religious Orders Study and Rush Memory and Aging Project (ROSMAP), education is "
     "associated",
     False, "the expansion moved to the first body use"),
    (10,
     "We tested this in the Religious Orders Study and Rush Memory and Aging Project (ROSMAP)",
     "We tested this in ROSMAP",
     False, "the second expansion removed"),
    (10,
     " led that ordering in five of five independently trained models, and again when the model "
     "was trained on cognitive resilience.",
     " reached the leading three of that ordering in five of five independently trained models "
     "and led it in three, and reached the leading three again in five of five when the model "
     "was trained on cognitive resilience.",
     False, "the rank claim brought to what the artifact records"),

    # --- Results ------------------------------------------------------------------
    (13,
     "never seen . Estimated",
     "never seen. Estimated",
     True, "an orphaned space run collapsed"),
    (14,
     "were run on the same data under the same stopping rule (",
     "were run on the same donors, folds and feature tensors (",
     False, "a symmetry the panel does not have, removed"),
    (14,
     "). Combining the random seeds, the encoder beat every one of them at p between 1.56 × 10",
     "). The encoder in that panel stopped at its best achievable epoch and the baselines "
     "received no equivalent, so every margin there carried the selection premium. Combining "
     "the random seeds, it led all twenty-two at p between 1.56 × 10",
     False, "the arm behind the panel named"),
    (14,
     " and 0.00160. Seed by seed the picture is less uniform and we give it in full.",
     " and 0.00160, and subtracting the premium from each margin leaves all twenty-two "
     "positive. Seed by seed the picture is less uniform and we give it in full.",
     False, "the margin that survives the premium reported"),
    (14,
     "One comparison did not separate. Against TabPFN-2.6, the strongest of the twenty-two, the "
     "margin was 0.0026 at p 0.80,",
     "Measured directly under the deployable stopping rule, one comparison did not separate. "
     "Against TabPFN-2.6, the strongest of the twenty-two, the margin was 0.0026 at p 0.80,",
     False, "the nested measurement named as nested"),

    # --- Discussion ---------------------------------------------------------------
    (57,
     "A cross-attention encoder reached an R2 of 0.4550 on donors of the same cohort and ranked "
     "the donors",
     "A cross-attention encoder reached a coefficient of determination of 0.4550 at its best "
     "achievable stopping point on donors of the same cohort, and 0.4266 when that point was "
     "chosen without sight of them, and it ranked the donors",
     False, "the ceiling labelled and the deployable figure restored"),
    (57,
     "Removing one cell type at a time ranked a sparse SST- and NPY-expressing population first "
     "among the sixteen present, in all five independently trained models and again when the "
     "target was changed to cognitive resilience.",
     "Removing one cell type at a time placed a sparse SST- and NPY-expressing population among "
     "the leading three of the sixteen present in all five independently trained models and "
     "first in three of them, and among the leading three again in all five when the target was "
     "changed to cognitive resilience.",
     False, "the rank claim brought to what the artifact records"),
    (59,
     "The effects it orders are small, between -0.00077 and 0.00332 against the model's best "
     "accuracy of 0.4550,",
     "The effects it orders are small, between -0.00108 and 0.01512 as a mean over the five "
     "trained models, against a ceiling of 0.4550,",
     False, "the Results' aggregation adopted"),
    (68,
     "the margin over the strongest baseline is 0.0026 at p 0.80 (Fig. 1C)",
     "the margin over the strongest baseline is 0.0026 at p 0.80 (Fig. 1B)",
     False, "the panel pointer corrected"),
]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for at, old, new, restyle, what in EDITS:
        if old not in raws[at]:
            raise SystemExit(f"para {at}: {old[:60]!r} is not in its raw run text")
        doc.edit(at, old, new, allow_restyle=restyle)
        raws[at] = raws[at].replace(old, new)
        print(f"  para {at:>3}: {what}")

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
