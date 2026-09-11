"""The paper's own target, read years before death, and the split that makes it legible.

THE RESULT. The model's prediction was placed against each donor's cognition at earlier visits minus
what their death-time pathology predicts, inside tertiles of that same burden cut once over all scored
donors. The third carrying the most pathology held between 0.4286 and 0.5862 from the last year of
life to fifteen years before it, clearing its detectable correlation in all seven groups that could be
scored, while the third carrying the least fell from 0.2759 to 0.0371. Range restriction runs the
other way: the high-pathology third's spread fell 47 percent against the low third's 27, and it is the
one that held. The pattern replicates on the 346 donors carrying a blood assay (EXP-406).

WHY IT BELONGS IN RESULTS 53. That paragraph introduces cognitive resilience and says what the
construction removes. What it did not say is that the construct is legible years before the tissue was
taken, which is the durability question paragraph 25 asks of the raw composite and which had never been
asked of the residual the paper actually models. It is also the answer to the obvious reading of a
pooled curve that falls with lag, since the fall is entirely in donors with little pathology to be
resilient to.

WHAT IS QUOTED AND WHAT IS NOT. The two ends of each third, and the spread beside them, which is the
competing account of any change across lag. The eighth group, beyond fifteen years, holds fewer than
fifteen donors per third and carries no correlation, so "seven" is the count of groups that scored.

RUN --dry-run first; the shared whole-document gate reports what the edit removes and introduces and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_resilience_reaches_back_in_the_pathology_carriers.py [--dry-run]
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
        53,
        "the residual read years before death, split on the burden it adjusts for",
        " Blood was drawn while the donor was alive,",
        " Cognitive resilience itself was legible years before death, and how far back divided on "
        "how much pathology a donor carried. Each donor's cognition at earlier visits, minus "
        "the cognition their pathology at death predicted, was ranked by the model's prediction within thirds of "
        "that same burden. In the third carrying the most it ran from 0.5508 in the last year of "
        "life to 0.4414 ten to fifteen years before death, clearing what each of those groups could "
        "resolve across all seven that scored, and in the third carrying the least it fell from "
        "0.2759 to 0.0371. That residual's spread narrowed with lag in both thirds and most steeply "
        "in the high-pathology one, from 1.0861 to 0.5761, so the third whose range fell fastest is "
        "the one that held its correlation. Blood was drawn while the donor was alive,",
    ),
    (
        169,
        "the burden stratification, and what its spread column is for",
        " The rate of decline is each donor's own slope of composite on years before death, fitted "
        "where at least three dated visits exist.",
        " The same reading against the residual is taken again inside tertiles of the donor's "
        "death-time pathology burden, cut once over all scored donors so that a third means the same "
        "burden in every group, and the residual's own spread is reported beside each correlation, "
        "since range restriction is the competing account of a change across lag. A third holding "
        "fewer than fifteen donors carries its count and no correlation. The rate of decline is each "
        "donor's own slope of composite on years before death, fitted where at least three dated "
        "visits exist.",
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
