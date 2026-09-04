"""Bring Supplementary Table 7's caption in line with the sheet, now that the sheet is complete.

WHAT THE CAPTION PROMISED AND THE SHEET DID NOT SHIP. Four things: the pathology axes each design
matrix residualises against, a mark on the deployed target, and rows for the last-visit MMSE and
the annual rate of change. All four are now built, so this caption changes only where the sheet
still cannot support it.

TWO CLAIMS THE CAPTION MADE THAT ARE NOT TRUE OF THE NEW ROWS.

"its accuracy under both stopping rules" holds for the four residual targets, which carry two
seeds and a nested epoch choice. The two alternative measures were run once at the oracle epoch,
so their held-out column reads "not run" and the caption now says which arms carry which.

"a difference between them is a difference in the measure alone" holds for MMSE, whose config
residualises the same fifteen columns over the same 516 donors. It does not hold for the rate of
change: a slope needs three visits and 48 donors do not have them, so that arm is 468 donors and
its own config says the count belongs beside every number it produces.

RUN: .venv/bin/python scripts/audit/apply_st7_caption.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

NEW_SOURCES = {
    "468": {
        "artifact": "outputs/splits_slope468.json",
        "key": ["metadata", "n_subjects"],
        "note": "donors with the three visits a rate of change needs, the slope arm's own cohort",
    },
}

# "Supplementary Table 7" is its own bold run, so the match starts after it.
OLD = (" | Prediction accuracy across the four residual targets. Each "
       "target, the pathology axes its design matrix residualises against, its accuracy under "
       "both stopping rules, its own stacked tabular base, the margin between them, and its "
       "permutation null. The two alternative cognitive measures, the last-visit Mini-Mental "
       "State Examination score and the annual rate of change, are reported on the same "
       "fifteen-column design so that a difference between them is a difference in the measure "
       "alone. The target deployed throughout this manuscript residualises against all fifteen "
       "columns; the others remove fewer axes and are reported here so the dependence is "
       "visible.")

NEW = (" | Prediction accuracy across the residual targets and the "
       "alternative cognitive measures. Each target, the pathology axes its design matrix "
       "residualises against, its accuracy, its own stacked tabular base, the margin between "
       "them, and its permutation null. The four residual targets carry two seeds under both "
       "stopping rules, while the two alternative cognitive measures, the last-visit Mini-Mental "
       "State Examination score and the annual rate of change, carry one seed at the epoch "
       "chosen on the scored fold, which the seeds column states. Both sit on the same "
       "fifteen-column design as the deployed target, so a difference is a difference in the "
       "measure, except that the rate of change is defined only in the 468 donors with the "
       "three visits a slope needs. The deployed target is marked and residualises against all "
       "fifteen columns, while the others remove fewer axes.")


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        hits = [i for i, p in enumerate(doc.paras) if "Supplementary Table 7 |" in _text(p)]
        if len(hits) != 1:
            raise RuntimeError(f"the caption matched {len(hits)} paragraphs, not one")
        doc.edit(hits[0], OLD, NEW)
        print(f"  [{hits[0]:3d}] Supplementary Table 7 caption rewritten")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
