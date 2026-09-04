"""Define the residual base Supplementary Table 7 already names.

WHAT WAS WRONG. Methods describe one architecture: a TabPFN prediction held fixed, with the
encoder fitted to what it leaves. That is the base the cognition model uses. The four residual
targets use a different one, the element-wise mean of that TabPFN prediction and a random-forest
prediction, with the per-donor spread taken as the larger of the two. `gpath_only.yaml` says so in
its first line and Supplementary Table 7's caption calls it a "stacked tabular base", and nothing
in the Methods defines it, so a reader meets the word once with no referent.

Found while checking whether finding C.5, which compares the stacked base against TabPFN alone,
belongs in the paper. Disclosing the base comes before justifying it.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_stacked_base_methods.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

EDITS = [
    (87,
     "Its prediction was then held fixed. Writing b for that prediction and f for the encoder,",
     "Its prediction was then held fixed. For the four residual targets that base is the "
     "element-wise mean of the same TabPFN prediction and a random-forest prediction on the same "
     "features, with the per-donor spread taken as the larger of the two, since the two spreads "
     "measure different things. Writing b for the base prediction and f for the encoder,"),
]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: the residual arm's stacked base defined")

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
