"""Report the abundance-only baseline the panel already runs.

WHY IT BELONGS. Figure 1B carries an arm given the 31 cell-type proportions and nothing else, and
the Results never mention it. Cell-type abundance on its own is the entire claim of the nearest
prior work on this disease, so a paper that runs that control and stays silent about it leaves its
strongest separation from that work sitting in a figure.

Five learners reach between -0.0129 and 0.0367 on it, against 0.4266 for the encoder and 0.27 to
0.36 for the same learners given expression.

THE TARGET HAS TO TRAVEL WITH THE NUMBER. This panel predicts the global cognitive composite. The
prior work's target is the resilience residual. The sentence therefore bounds what abundance carries
of cognition, and the same panel against the residual is a different run that nobody has made.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_composition_baseline.py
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
K = "composition_only_baselines"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

NEW_SOURCES = {
    "-0.0129": {"artifact": DER, "key": [K, "worst", "value"],
                "note": "lowest held-out R2 among five learners given the 31 cell-type "
                        "proportions alone, against the global cognitive composite"},
    "0.0367": {"artifact": DER, "key": [K, "best", "value"],
               "note": "highest of the same five"},
}

ANCHOR = ("Five folds cannot produce a per-seed p below one in thirty-two, which is why the "
          "combined figure carries the claim.")

NEW = (ANCHOR + " One arm of that panel receives the 31 cell-type proportions and no expression, "
       "and there five learners reached between -0.0129 and 0.0367 against the composite, so "
       "abundance on its own accounts for very little of cognition in these donors.")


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
    hits = [i for i, p in enumerate(doc.paras)
            if ANCHOR in "".join(t.text or "" for t in p.iter(W + "t"))]
    if len(hits) != 1:
        raise SystemExit(f"anchor matched paragraphs {hits}, expected one")
    try:
        doc.edit(hits[0], ANCHOR, NEW)
        print(f"  para {hits[0]}: the abundance-only arm reported")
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
