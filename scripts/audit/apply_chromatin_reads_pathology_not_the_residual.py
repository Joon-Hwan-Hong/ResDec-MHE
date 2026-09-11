"""A second regulatory layer of the same tissue, in the same donors, across six regions.

WHY IT BELONGS. The paper reads expression at death and asks whether what it finds is durable. The
multiome resource assayed chromatin accessibility in 111 of these same donors, every one inside the
modelling cohort, across six regions, and the manuscript does not touch it. Accessibility is the
regulatory layer under expression, so where the residual is NOT reachable from it bounds where the
signal sits.

WHAT WAS MEASURED. Nuclei summed per donor over 1,010,153 cCREs, through the same detection and
variance filter and the same inner-CV ridge every assay arm in this paper uses, out of fold on the
model's own folds. The residual reading runs from -0.2019 to +0.0980 across the six regions with no
permutation p below 0.16. The same block against global pathology burden reaches +0.3441 in
prefrontal cortex at p 0.0010 and +0.3749 in hippocampus at p 0.0450, so the null is read against a
block shown to carry.

AND THE REGION WITH THE FEWEST DONORS CARRIES THE STRONGEST CONTROL. Hippocampus has 31 and reads
+0.3749, the largest of the six, where angular gyrus at 57 reads +0.1163. Donor count is not what
decides whether a region's block carries, and the sentence says the counts so a reader can see that.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_chromatin_reads_pathology_not_the_residual.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        56,
        "chromatin accessibility, the regulatory layer under the expression this paper models",
        "Disagreement between assays bounds every comparison of this kind, at a median r of 0.1653 "
        "between two mass-spectrometry platforms measuring the same protein, where VGF is "
        "second-highest of the 62 at 0.6429.",
        "Disagreement between assays bounds every comparison of this kind, at a median r of 0.1653 "
        "between two mass-spectrometry platforms measuring the same protein, where VGF is "
        "second-highest of the 62 at 0.6429. Chromatin accessibility was assayed in 111 of these "
        "donors across six regions, and it reached cognitive resilience in none of them, from "
        "-0.2019 in middle temporal cortex to 0.0980 in entorhinal cortex. The same accessibility "
        "block read global pathology burden at 0.3441 in prefrontal cortex across 92 donors and at "
        "0.3749 in hippocampus across 31, so the regulatory layer beneath this tissue's expression "
        "tracked how much pathology a donor carried and did not reach what their cognition did "
        "beyond it.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
