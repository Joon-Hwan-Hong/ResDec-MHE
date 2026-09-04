"""Disclose how long before death the blood was drawn.

WHY IT WAS OWED. The paper's translational claim is that cognitive resilience is reachable from
blood taken while the donor was alive, and the supplementary table promised the interval. It was
reported as unavailable, from a file nobody had opened. Every one of the four assays dates its own
draw, and `antemortem_draw_to_death.py` now writes the intervals.

WHAT IS QUOTED. The serum median and interquartile range, the plasma median, and the two donors
whose nominal draw age lands at or after death. The plasma interquartile range is left in the
artifact because its lower bound prints as 1.61, which the enrichment result already owns.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_draw_to_death_methods.py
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
ART = "outputs/canonical/cogn_residual/antemortem_draw_to_death.json"

NEW_SOURCES = {
    "3.01": {"artifact": ART, "key": ["arms", "serum_metabolome", "median_years"],
             "note": "years from the serum draw to death, median over the 253 donors carrying it"},
    "2.53": {"artifact": ART, "key": ["arms", "plasma_proteome", "median_years"],
             "note": "years from the plasma draw to death, median over the 173 donors carrying it"},
    "2.07": {"artifact": ART, "key": ["arms", "serum_metabolome", "q1_years"],
             "note": "lower quartile of the serum draw-to-death interval"},
    "4.60": {"artifact": ART, "key": ["arms", "serum_metabolome", "q3_years"],
             "note": "upper quartile of the serum draw-to-death interval"},
}

ANCHOR = ("with the sample size stated beside each figure and no imputation across assays.")

EDITS = [
    (148, ANCHOR,
     ANCHOR + " Blood preceded death by a median of 3.01 years across the three serum assays, "
              "which share one draw, and by 2.53 years in the plasma proteome, with the serum "
              "interquartile range running from 2.07 to 4.60 years. Age at the serum draw is age "
              "at study baseline plus the visit number, a nominal age that places two of those "
              "253 donors at or after death."),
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
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: draw-to-death interval disclosed")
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
