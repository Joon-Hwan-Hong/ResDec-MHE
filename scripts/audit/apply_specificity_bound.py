"""Put a number on the specificity control, and put it on the right arm.

WHAT WAS WRONG. The Results said the specificity control did not replicate and stopped there, so a
reader could not tell how far short it fell. The inventory answered with a smallest p of 0.221,
which is the UNCORRECTED outcome, while the moderation replication the sentence sits beside is
fitted on the corrected one. On the corrected outcome the bound is 0.3377.

WHAT IS QUOTED. The null-calibrated excess over the control cell-type set, which is the effect, and
the smallest p across the three regions. Both come from the control-cell-type rows; the
housekeeping rows carry eight to fourteen valid pairs and their producer says so.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_specificity_bound.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
ART = "outputs/replication/seaad_copath/paired_specificity.json"

NEW_SOURCES = {
    "0.0194": {"artifact": ART, "key": ["10", "excess"],
               "note": "smallest null-calibrated excess of the moderation substrate over a "
                       "control cell-type set, medial entorhinal cortex, corrected outcome"},
    "0.0909": {"artifact": ART, "key": ["6", "excess"],
               "note": "largest null-calibrated excess of the same contrast, middle temporal "
                       "gyrus, corrected outcome"},
    "0.3377": {"artifact": ART, "key": ["6", "p_diff"],
               "note": "smallest p of the concordance DIFFERENCE against its own permutation "
                       "null, across the three regions, corrected outcome"},
}

OLD = ("Which cell types carry that signal was not tested externally, and the specificity control "
       "did not replicate.")
NEW = ("Which cell types carry that signal was not tested externally, and the substrate's "
       "concordance stayed inside the null of its difference from a control set of cell types, at "
       "a null-calibrated excess running from 0.0194 to 0.0909 across the three regions and a "
       "smallest p of 0.3377.")

EDITS = [(62, OLD, NEW)]


def main() -> None:
    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: specificity bound quoted on the corrected arm")
    except Exception:
        SOURCES.write_text(was_src)
        print("  refused before saving; number_sources.json restored")
        raise

    was_ris = RIS.read_bytes()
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
