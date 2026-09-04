"""Describe the columns Supplementary Table 5 now carries.

WHAT CHANGED. The caption promised purity "reported separately for the two components and for
SEA-AD" and the table carried the SEA-AD column alone, because the builder had no artifact for the
other two. `scripts/audit/native_class_crosswalk.py` now reads both components' own annotation, so
the promise is kept and two facts have to travel with it.

FIRST, the two components' vocabularies are different depths and a coarser one raises purity
mechanically, so the caption warns against differencing the two columns. The level counts sit in the
column headers rather than the caption: the ledger is value-keyed and 67 already means the CGE
interneuron consensus-gene count, so a second meaning for that token could not be declared.

SECOND, the table gains a neuronal share, read from each component's own class column. It is the
column that carries finding 7.1, and it is what makes the neuron-and-glia split in Figure 5C
checkable against an annotation this project did not build.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_st5_caption.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

OLD = (" | Per-supercluster label purity against native annotation. For each supercluster, the "
       "share of its nuclei whose independently derived native label is that supercluster's modal "
       "native label, reported separately for the two components and for SEA-AD. The unit is the "
       "nucleus. Superclusters absent from the median donor are marked.")

NEW = (" | Per-supercluster label purity against native annotation. For each supercluster, the "
       "share of its nuclei whose independently derived native label is that supercluster's modal "
       "native label, reported separately for the two components and for SEA-AD. The two "
       "components annotate at different depths, which each column header states, and a "
       "vocabulary with fewer levels raises purity on its own, so those two columns stand side by "
       "side and the difference between them carries no meaning. The final share is of nuclei "
       "whose native class is neuronal, taken from each "
       "component's own class column and pooled over nuclei. The unit is the nucleus. "
       "Superclusters absent from the median donor are marked.")

EDITS = [(166, OLD, NEW)]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: caption now describes the columns the table carries")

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
