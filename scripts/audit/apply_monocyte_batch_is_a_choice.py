"""Stop the Methods giving a design choice the grammar of a limitation.

WHAT IS WRONG WITH THE SENTENCE AS IT STANDS. "Its two sequencing batches differ in read length, and
batch is confounded with cohort membership, so every monocyte analysis uses the longer-read batch
alone" reads as a forced consequence: the assay is broken, so we could only use half of it. That is
not what happened. The restriction is correct FOR A SPLIT ON COHORT MEMBERSHIP, because batch is
almost perfectly confounded with that membership and a mixed-batch split would train on one read
length and test on the other. It is a choice tied to one design, and the alternative design was also
run.

WHY IT MATTERS BEYOND TIDINESS. A reader who takes it as a limitation concludes that half the
monocyte donors are unusable and that the null result rests on the smaller half. Neither is true:
sequencing batch is unassociated with the resilience residual in these donors, and the pooled fit
over both batches, stratified by batch and carrying batch as a covariate, reaches the same null. The
corrected sentence is the stronger one as well as the true one.

NO NEW NUMERALS. The three claims added are qualitative and each rests on a measured artifact:
`outputs/monocyte_quant/resilience_arm.json` records the confounding as the reason for the
restriction, `outputs/monocyte_quant/batch_confound_check.json` measures the residual's independence
of batch, and `outputs/monocyte_quant/resilience_arm_pooled.json` holds the pooled fit. Introducing
a figure here would add a value the provenance verifier cannot certify, since it skips floats below
0.001 and integers below 100.

THE CLAIM'S DIRECTION IS UNCHANGED. The monocyte arm was null and stays null. This edits how the
restriction is described, not what was found.

RUN: .venv/bin/python scripts/audit/apply_monocyte_batch_is_a_choice.py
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

ANCHOR = "Four circulating assays and one cell-type-specific assay were matched"

OLD = ("Its two sequencing batches differ in read length, and batch is confounded with cohort "
       "membership, so every monocyte analysis uses the longer-read batch alone.")
NEW = ("Its two sequencing batches differ in read length and batch is almost perfectly confounded "
       "with cohort membership, so a split on that membership would train on one read length and "
       "test on the other. The analyses reported here therefore restrict to the longer-read batch, "
       "which is a choice made for that split rather than a limitation of the assay. Sequencing "
       "batch is unassociated with cognitive resilience in these donors, and the pooled fit "
       "across both batches, stratified by batch and carrying batch as a covariate, was run and "
       "reaches the same conclusion.")


def raws(doc: Docx) -> list[str]:
    return ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]


def main() -> None:
    doc = Docx(DOC)
    rows = raws(doc)
    hits = [i for i, r in enumerate(rows) if r.startswith(ANCHOR)]
    if len(hits) != 1:
        raise SystemExit(f"the ante-mortem-assay Methods paragraph matched {hits}, expected one")
    at = hits[0]
    if OLD not in rows[at]:
        raise SystemExit("the sentence to replace is not in that paragraph; it may already have "
                         "been edited. Refusing rather than guessing at a near match.")

    doc.edit(at, OLD, NEW)
    rows = raws(doc)
    if OLD in rows[at] or NEW not in rows[at]:
        raise SystemExit("the replacement did not land")
    print(f"  para {at}: the batch restriction now reads as a choice with its alternative stated")

    was = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was)
        print("  refused; references.ris restored")
        raise


if __name__ == "__main__":
    main()
