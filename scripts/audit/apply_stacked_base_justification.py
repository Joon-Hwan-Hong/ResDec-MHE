"""Say why the residual arm's base is a stack, now that the comparison exists again.

WHY THIS FOLLOWS THE DISCLOSURE. The Methods now define the stacked TabPFN and random-forest base
the four residual targets use. A reader who meets that definition can reasonably ask what the stack
buys over the TabPFN prediction alone, and until tonight the paper had no answer on disk: EXP-052
ran that comparison in May and its five TabPFN-only runs and its statistics artifact were both
deleted. All three caches survived, so only the TabPFN-only arm was retrained.

WHAT IS QUOTED, AND WHY NOT THE POOLED TEST. The stacked base wins at every one of five training
seeds, by 0.0343 in coefficient of determination over 25 paired folds, at a Stouffer combination of
the five per-seed one-sided Wilcoxon tests. The 25-pair pooled Wilcoxon gives a smaller p and its
pairs are not independent within a seed, so the Stouffer over seeds is the honest one.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_stacked_base_justification.py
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
ART = "outputs/canonical/cogn_residual/gpath_only/seed_variation_paired_stats.json"

NEW_SOURCES = {
    "0.0343": {"artifact": ART, "key": ["delta_mean"],
               "note": "mean gain in coefficient of determination of the stacked residual base "
                       "over the TabPFN-only base, over 25 (seed, fold) pairs"},
    "25": {"artifact": ART, "key": ["n_paired"],
           "note": "paired (seed, fold) observations behind that comparison, five seeds by five "
                   "folds"},
    "0.001596": {"artifact": ART, "key": ["stouffer", "p"],
                 "note": "Stouffer combination of the five per-seed one-sided Wilcoxon p values "
                         "for that comparison"},
}

ANCHOR = ("with the per-donor spread taken as the larger of the two, since the two spreads "
          "measure different things.")

EDITS = [
    (88, ANCHOR,
     ANCHOR + " That stack was chosen against the same encoder fitted on the TabPFN prediction "
              "alone, which it beat at every one of five training seeds, by 0.0343 in coefficient "
              "of determination across 25 paired folds at a combined p of 0.001596."),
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
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1800:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: the stacked base given its comparison")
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
