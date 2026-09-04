"""Disclose the two steps that stand behind the clean-gene-list claim in Results.

WHAT WAS MISSING. Results 29 says that under a correction to the attribution baseline two cell
types gave a list free of both mitochondrial and sex-chromosome artefacts. The Methods described
the corrected reference and stopped there. Two further choices decide that count: the magnitudes
are divided by mean expression raised to 0.50 before any list is read, and a gene is sex-linked by
its chromosome. Neither appeared, so the count could not be checked from the paper.

The producer now writes both. `gene_lists_by_baseline.py` derives the sex-linked set from the
GENCODE annotation and records n_clean_cell_types and clean_cell_types per arm, which is what
makes the exponent worth naming.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_attribution_scaling_methods.py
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

NEW_SOURCES = {
    "0.50": {"artifact": "outputs/audit_ig_baseline/gene_lists_by_baseline.json",
             "key": ["arms", "donor_mean_sqrt", "alpha"],
             "note": "exponent on mean expression that stabilises the variance of an attribution "
                     "magnitude, the arm under which two cell types give a clean gene list"},
}

TAIL = ("The sign of an attribution comes from the gradient and does not inherit the coupling "
        "that the magnitude does.")

EDITS = [
    (125, TAIL,
     TAIL + " A ranking under the corrected reference still tracked abundance, so each magnitude "
            "was divided by its feature's mean expression raised to 0.50, the variance-stabilising "
            "exponent, before any gene list was read. A gene was counted as sex-linked when the "
            "GENCODE annotation used for the monocyte quantification placed it on the Y "
            "chromosome alone, and the X-inactivation pair was counted with it."),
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
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declaration(s)")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: two method steps disclosed after the sign sentence")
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
