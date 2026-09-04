"""Add panel F to Figure 6's caption and define the marker-area encoding in three captions.

Marker area now carries a second dimension in 3B, 4A, 6A and 6F, and an encoding a caption does
not define is one a reader cannot use. Figure 6 also gained a panel, and its five arms are NOT
panel A's five, which the caption has to say or the same-sounding serum number will read as a
contradiction.

ROLLBACK. export_ris runs inside save(); references.ris and number_sources.json are restored on
a refusal.

RUN: .venv/bin/python scripts/audit/apply_panel_f_captions.py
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
PROG = "outputs/canonical/modalities_snapshot/prognostic_one_outcome.json"
DERIVED = "docs/manuscript/derived_numbers.json"

NEW_SOURCES = {
    "0.3662": {"artifact": PROG, "key": ["serum_metabolome", "r_vs_residual"],
               "note": "serum against the residual as the prognostic comparison computes it, on "
                       "its own donor set; the assay's own arm gives 0.3878 on a different one"},
    "0.9746": {"artifact": DERIVED, "key": ["prognostic", "inheritance_pearson", "value"],
               "note": "Pearson over the five arms' residual and decline correlations, fitted on "
                       "five points and describing the series rather than estimating from it"},
    "0.0048": {"artifact": DERIVED, "key": ["prognostic", "inheritance_p", "value"],
               "note": "two-sided t on that Pearson with three degrees of freedom"},
}

EDITS = [
    (33, "A diamond marks the sparse SST- and NPY-expressing population throughout,",
     "Marker area in B is scaled by the donors each marker was scored on. A diamond marks the "
     "sparse SST- and NPY-expressing population throughout,"),

    (39, "In A a diamond marks leadership on SST and a square marks leadership on CSF1R in "
         "microglia, the positive control,",
     "Marker area in A is scaled by the nuclei backing each region's row, which is why "
     "hippocampus is small. In A a diamond marks leadership on SST and a square marks "
     "leadership on CSF1R in microglia, the positive control,"),

    (54, "E) The operating point, and the enrichment that flagging 12.9 percent of donors gives.",
     "E) The operating point, and the enrichment that flagging 12.9 percent of donors gives. "
     "F) Each arm's correlation with the residual against its correlation with subsequent "
     "decline, with the fitted line. The five arms of F differ from the five assays of A. F "
     "included bulk brain and no monocyte transcriptome, and its correlation with the residual "
     "was computed on its own donor set, so serum read 0.3662 there against 0.3878 in A. The "
     "line was fitted on five points at a Pearson of 0.9746 and p 0.0048, and it describes the "
     "series."),
    (54, "In A a diamond marks a circulating assay and a circle the monocyte transcriptome,",
     "Marker area in A and F is scaled by the donors each arm was fitted on. In A a diamond "
     "marks a circulating assay and a circle the monocyte transcriptome,"),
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
            print(f"  para {para}: {old[:52]}...")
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
