"""Four corrections from an end-to-end read, none of which any gate can see.

WHAT EACH GATE MISSES, AND WHY.

1. THE METHODS ASSERTED THE PREMISE THE RESULTS REFUTED. `pathology_discrimination_in_stratum.json`
   measured tangle density at AUC 0.7691 inside the Braak IV-VI stratum, and the Results and the
   Discussion were both rewritten to say so. The Methods sentence that sets up the same stratum
   still said neuropathology no longer distinguishes outcome there. A number check reads numbers,
   so a sentence carrying none can contradict the paper and save clean.

2. A CITATION EDIT LEFT ITS OWN PHRASE BEHIND. "tooling built on it by others (Fullard et al.,
   2025) already built on it" is the visible residue of an edit that inserted a field and did not
   remove the text it replaced. The citation gates match tags against the library, not the prose
   around them.

3. A SENTENCE STATED A COMPARISON AND NO RESULT. "Sixty-seven targeted brain proteins added to the
   full single-nucleus model on the same tissue and the same 487 donors" has a verb and no
   magnitude. `srm_adds_to_brain_model.json` holds it at partial r 0.1438 and z 3.198. The number
   gate refuses an unsourced number and cannot refuse a missing one.

4. TWO CORRECT NUMBERS READ AS A CONTRADICTION. The Results gave the draw-to-death median as 3.02
   and the Methods as 3.01. Both reproduce: 3.02 is over the 344 donors carrying a dated draw and
   3.01 is over the 253 carrying serum. Only the second sentence named its donors.

5. Beside that, plasma's 394 sat four paragraphs after "173 with a plasma proteome" with nothing to
   reconcile them. `plasma_by_diagnosis.json` totals 710 donors, so that analysis reaches beyond
   this cohort. The verdict in that sentence, that the two compartments separated, is left for the
   operator, since changing it changes what the paper claims.

RUN: .venv/bin/python scripts/audit/apply_read_pass_corrections.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

NEW_SOURCES = {
    "0.1438": {
        "artifact": "outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json",
        "key": ["SRM_round1_67prot", "srm_given_model", "partial_r"],
        "note": "the 67 targeted brain proteins beyond the single-nucleus model, 487 donors",
    },
    "3.198": {
        "artifact": "outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json",
        "key": ["SRM_round1_67prot", "srm_given_model", "z"],
        "note": "z on that partial correlation",
    },
    "344": {
        "artifact": "outputs/canonical/cogn_residual/antemortem_draw_to_death.json",
        "key": ["union_earliest_draw", "n"],
        "note": "donors whose earliest blood draw a manifest dates, the base for the 3.02 median",
    },
}

# (fragment identifying the paragraph, old, new)
EDITS = [
    ("The clinical question was asked inside a high-pathology stratum",
     "where neuropathology alone no longer distinguishes outcome",
     "so that every donor carried advanced tangle pathology"),

    ("A larger prefrontal resource exists as well",
     " already built on it, so this work claims",
     ", so this work claims"),

    ("Sixty-seven targeted brain proteins added to the full single-nucleus model",
     "and the same 487 donors, and the same proteins",
     "and the same 487 donors, at a partial r of 0.1438 and z 3.198, and the same proteins"),

    ("Blood was drawn while the donor was alive",
     "at a median of 3.02 years before death, so every result",
     "at a median of 3.02 years before death across the 344 donors carrying a dated draw, "
     "so every result"),

    ("The two blood compartments did separate",
     "while plasma carried nothing across 394 donors and rose only with impairment",
     "while plasma carried nothing across 394 cognitively normal ROSMAP donors, a wider set "
     "than the 173 carrying that assay here, and rose only with impairment"),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was_sources = SOURCES.read_bytes()
    was_ledger = LEDGER.read_bytes()
    was_ris = RIS.read_bytes()

    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared and the ledger is value-keyed; "
                               f"one token carries one meaning")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        # save() checks prose against the LEDGER, which is built from the sources file. Declaring
        # a number and not rebuilding leaves save() refusing a number that is already sourced.
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:58]}")
        doc.save()
    except Exception:
        SOURCES.write_bytes(was_sources)
        LEDGER.write_bytes(was_ledger)
        RIS.write_bytes(was_ris)
        print("  refused; number_sources.json, number_ledger.json and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
