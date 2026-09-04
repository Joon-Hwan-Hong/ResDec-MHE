"""Bring the prose into line with the figures now that the plates exist.

THREE KINDS OF CHANGE.
  1. The ablation range the Results quotes was one model's, beside a figure whose caption
     promises five. It becomes the mean over the five models, which is what panel 3A draws.
  2. Every caption gains its interval type, which CAP-03 and VIS-10 require and none of them
     carried.
  3. Figure 3's caption said panel B was 327 donors throughout; its settled cell types are
     scored on 405.

ROLLBACK. `export_ris` and the ledger run inside `save()`, so a refusal there can leave
references.ris ahead of the document. It is restored before the exception propagates.

RUN: .venv/bin/python scripts/audit/apply_figure_prose.py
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

ANCHOR = "The observational unit is"

INTERVALS = {
    18: "Whiskers in C are the standard deviation across the five folds, the band in E is the "
        "permutation null's mean plus and minus one standard deviation, and the bars in F are "
        "the intervals on those rank correlations. ",
    33: "Bars in A span the five models and the marker is their mean, and bars in B are Wilson "
        "intervals on a proportion. ",
    39: "The grey band in B is chance for a sixteen-item ordering, its mean plus and minus one "
        "standard deviation. ",
    45: "The grey bar in C runs from the comparison's 50th to its 95th percentile and the "
        "marker is the observed value. ",
    54: "The bar in D is the interval on that area under the curve. ",
}

NEW_SOURCES = {
    "-0.00108": {
        "artifact": "outputs/canonical/interpretability/loco_reporting_table.json",
        "key": ["per_cell_type", "6", "loco_mean_5seeds"],
        "note": "smallest per-cell-type ablation cost as the mean over the five trained models, "
                "the end of the range the Results quote",
    },
    "0.01512": {
        "artifact": "outputs/canonical/interpretability/loco_reporting_table.json",
        "key": ["per_cell_type", "0", "loco_mean_5seeds"],
        "note": "largest per-cell-type ablation cost as the mean over the five trained models; "
                "the single-model figure it replaces was seed 42 alone",
    },
}


def main() -> None:
    src = json.loads(SOURCES.read_text())
    was_src = SOURCES.read_text()
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    # `save()` reads the BUILT ledger, so a new hand-declared source is invisible to it until
    # the ledger is rebuilt. Without this the save refuses on the very numbers just declared.
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print("  ledger rebuilt with the two new declarations")

    doc = Docx(DOC)
    try:
        doc.edit(26, " between -0.00077 and 0.00332 against",
                 " between -0.00108 and 0.01512 against")
        print("  para 26: ablation range now the mean over the five models")

        doc.edit(33, "B is the 327 donors scored for marker identity,",
                 "B is 327 donors for this population's own markers and 405 for the settled "
                 "cell types,")
        print("  para 33: panel B's two donor counts separated")

        for para, sentence in INTERVALS.items():
            doc.edit(para, ANCHOR, sentence + ANCHOR)
            print(f"  para {para}: interval type stated")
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
