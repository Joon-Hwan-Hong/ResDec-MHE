"""Check the neuron-and-glia split against an annotation this project did not build.

WHY IT BELONGS IN THE PAPER. Figure 5C splits the abundance-preserving comparison by cell class, and
the abstract says all seven clearing cell types are neuronal. Both assert the class in the ABC
vocabulary this project mapped into, so the split and the thing it is checked against come from one
source. ROSMAP annotated the same nuclei independently in both components and carries its own class
column, which makes it a third instrument on the claim the moderation arm rests on.

WHAT IT SAYS, AND THE HALF THAT CUTS THE OTHER WAY. Every one of the seven sits at 98.65 percent
neuronal or above. The cell type single-cell-type removal ranks first sits at 70.09, which
corroborates in a second vocabulary the caveat this paragraph already carries at 60.9 percent
against SEA-AD. Both go in, because a check reported only where it agrees is not a check.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_native_class_check.py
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
DER = "docs/manuscript/derived_numbers.json"
KEY = "native_class_of_the_moderating_seven"

NEW_SOURCES = {
    "98.65": {"artifact": DER, "key": [KEY, "min_neuronal_share_percent", "value"],
              "note": "lowest neuronal share, by ROSMAP's own class column, among the seven cell "
                      "types clearing the abundance-preserving comparison"},
    "70.09": {"artifact": DER, "key": [KEY, "lead_population_neuronal_share_percent", "value"],
              "note": "the same share for the cell type single-cell-type removal ranks first"},
}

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
        # The sentence lands after the Supplementary Table 5 citation, which closes in its own
        # run, so the insertion anchors on the run that follows it.
        doc.edit(78, ". Its modal subclass is Sst Chodl,",
                 ". ROSMAP's own annotation agrees at the level of cell class, giving each of the "
                 "seven cell types that clear the abundance-preserving comparison a neuronal share "
                 "of 98.65 percent or above in both components, and giving this one 70.09 percent. "
                 "Its modal subclass is Sst Chodl,")
        print("  para 78: the native-class check on the neuron-and-glia split")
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
