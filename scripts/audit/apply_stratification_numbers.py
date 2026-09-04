"""Put the numbers on the stratification claim the Results already make.

WHAT WAS OWED. The paragraph says one analytic choice reverses the answer and gives no figure, so a
reader cannot tell whether the reversal is large or whether the surviving arm is uniform in any
useful sense. Both artifacts hold every number; neither holds the roster total or the paired
spreads, which `derive_manuscript_numbers.diagnosis_stratification` now derives.

THE ORDER IS DELIBERATE. The uniform result goes first because it is the finding: the panel holds
at r 0.2005 to 0.2457 across all three stages. The at-death stratification follows with the reason
it behaves differently, which is visible in the artifacts rather than asserted: `cogdx` is recorded
at the same visit as the cognitive composite the residual is built from, and conditioning on it
takes a fifth of the outcome's spread out of the unimpaired stratum.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_stratification_numbers.py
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
K = "diagnosis_stratification"

NEW_SOURCES = {
    "0.2005": {"artifact": DER, "key": [K, "pre_death", "r_min", "value"],
               "note": "weakest of the three stratum correlations between the brain-protein panel "
                       "and cognitive resilience, stratified on the diagnosis three years before "
                       "death"},
    "0.2457": {"artifact": DER, "key": [K, "pre_death", "r_max", "value"],
               "note": "strongest of the same three"},
    "335": {"artifact": DER, "key": [K, "pre_death", "n_total", "value"],
            "note": "donors carrying a clinical diagnosis about three years before death"},
    "0.7711": {"artifact": DER, "key": [K, "outcome_sd_unimpaired", "pre_death", "value"],
               "note": "spread of the resilience residual among donors unimpaired three years "
                       "before death"},
    "0.6146": {"artifact": DER, "key": [K, "outcome_sd_unimpaired", "at_death", "value"],
               "note": "the same spread among donors unimpaired at the last visit"},
}

OLD = ("One analytic choice reverses the answer. Stratifying on a diagnosis recorded at death "
       "makes the panel appear to work only in the demented, while stratifying on the diagnosis "
       "recorded before death shows the signal to be uniform across every stage (")

NEW = ("One analytic choice reverses the answer. Stratified on the diagnosis recorded about three "
       "years before death, the panel held at r 0.2005 to 0.2457 across all three stages and 335 "
       "donors. The diagnosis recorded at death was taken at the same visit as the outcome and "
       "compressed its spread among the unimpaired from 0.7711 to 0.6146, and on that "
       "stratification only the demented stratum carried the association (")

EDITS = [(51, OLD, NEW)]


def main() -> None:
    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1800:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: the stratification claim given its figures")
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
