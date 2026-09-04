"""Give the attribution floor claim its count instead of the word "exactly".

WHAT WAS OVERSTATED. Results 31 said structureless input "recovered its top entry exactly". Measured
against every method's own floor, the leading cell type survives in seven of the eight attribution
methods, GAF AGF being the exception under both shuffles, and in seven or eight of ten methods once
removal and Wasserstein are counted in. The sentence two later already exempts removal, which is
what makes the attribution reading the right one; "exactly" is the only word that does not survive.

WHY THE EXTERNAL COUNTS STAY OUT OF THE PROSE. In SEA-AD the same test runs 61 of 80 region-by-method
cells under `gene_axis` and 77 of 80 under `marginal_matched`. Both belong on file and neither can be
written here: the ledger is value-keyed and 77 and 80 already mean the SEA-AD prefrontal donor count
and its scored-donor count. They live at named keys in
`outputs/replication/seaad/whole_model/floor_audit_by_method.json` instead.

THE INDEX IS 32, NOT 31. Inserting the title paragraph at the top moved every index down
by one, so an apply script written before that and run after it edits the wrong paragraph or, as
here, refuses. Re-derive the index rather than carrying it from an earlier script.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_floor_top_recovery.py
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
    (32,
     "Input with its structure destroyed reproduced the same attribution ranking in both cohorts "
     "and recovered its top entry exactly.",
     "Input with its structure destroyed reproduced the same attribution ranking in both cohorts "
     "and recovered its leading cell type in seven of the eight attribution methods here."),
]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: the floor's top recovery given its count")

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
