"""Quote the domain contrasts now that a producer writes them.

The claim was already in Results paragraph 15 as words. Its four numbers had no artifact, so
`scripts/audit/domain_pairwise_contrasts.py` now writes them and the sentence can carry them.

RUN: .venv/bin/python scripts/audit/apply_domain_contrasts.py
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
ART = "outputs/canonical/cogn_residual/domain_pairwise_contrasts.json"

NEW_SOURCES = {
    "0.0650": {"artifact": ART, "key": ["pairs", "0", "delta"],
               "note": "episodic memory over perceptual speed in held-out accuracy, paired by "
                       "fold, the one contrast of ten that survives correction"},
    "0.0116": {"artifact": ART, "key": ["pairs", "0", "q_bh"],
               "note": "its Benjamini-Hochberg q across all ten pairwise contrasts"},
    "0.0480": {"artifact": ART, "key": ["pairs", "1", "delta"],
               "note": "episodic memory over semantic memory, one of the two further episodic "
                       "contrasts that point the same way without surviving correction"},
    "0.0675": {"artifact": ART, "key": ["pairs", "2", "delta"],
               "note": "episodic memory over visuospatial ability, the other"},
}

EDITS = [
    (15, "one survived correction, episodic memory against perceptual speed, and two further "
         "episodic comparisons pointed the same way.",
     "one survived correction, episodic memory against perceptual speed at a difference of "
     "0.0650 and q 0.0116, and two further episodic comparisons pointed the same way at 0.0675 "
     "and 0.0480."),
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
