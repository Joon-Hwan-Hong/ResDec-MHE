"""Cite the three panels no sentence pointed at, and name Figure 4B's third comparison.

FOUND BY SWEEPING, after a peer session named two. Every panel each plate draws was listed from its
own S.letters call and matched against the callouts in the document. Three panels had none: the two
schematics added this session, and the residual-against-decline scatter, whose result appeared only
inside its own caption. Figure 1A shows the convention is to cite a schematic.

Figure 4B plots donor resampling, seed retraining and the transported ordering. Its caption named
the last two, so a reader counting rows found one more than the legend describes.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_uncited_panels.py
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

TERMS = ROOT / "docs/manuscript/canonical_terms.json"

# The exemption matches its sentence VERBATIM, so inserting the callout voids it. The allowlist is
# updated first, in this script, or save() refuses on a rule the edit did not break.
ALLOW_REWRITE = (
    "How well each assay predicts a donor's future follows from how well it predicts the residual, "
    "with five analyses falling on a line relating the two across five points, which describes the "
    "series without estimating from it (Methods, Ante-mortem assays and clinical analyses).",
    "How well each assay predicts a donor's future follows from how well it predicts the residual, "
    "with five analyses falling on a line relating the two across five points (Fig. 6G), which "
    "describes the series without estimating from it (Methods, Ante-mortem assays and clinical "
    "analyses).",
)

NEW_SOURCES = {
    "3.02": {"artifact": "outputs/canonical/cogn_residual/antemortem_draw_to_death.json",
             "key": ["union_earliest_draw", "median_years"],
             "note": "years from the earliest dated blood draw to death, median over the 344 "
                     "donors whose draw a manifest dates"},
}

EDITS = [
    (41, "is a separate question from what the model uses.",
     "is a separate question from what the model uses (Fig. 5A)."),
    (47, "Of the 516 donors, 348 carry at least one ante-mortem molecular assay,",
     "Blood was drawn while the donor was alive, at a median of 3.02 years before death, so every "
     "result below relates a living measurement to a construct defined at autopsy (Fig. 6A). Of "
     "the 516 donors, 348 carry at least one ante-mortem molecular assay,"),
    (47, "across five points, which describes",
     "across five points (Fig. 6G), which describes"),
    (39, "B) Transport of the ablation ordering to SEA-AD, against the spread that retraining "
         "gives inside ROSMAP.",
     "B) Transport of the ablation ordering to SEA-AD, against the spread that donor resampling "
     "and seed retraining give inside ROSMAP."),
]


def main() -> None:
    was_terms = TERMS.read_text()
    blob = json.loads(was_terms)
    before, after = ALLOW_REWRITE
    allowed = blob["present_tense_allowed"]
    assert before in allowed, "the exempt sentence is not the one this script was written against"
    allowed[allowed.index(before)] = after
    TERMS.write_text(json.dumps(blob, indent=2, ensure_ascii=False) + "\n")
    print("  allowlist re-pointed at the sentence the callout produces")

    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        TERMS.write_text(was_terms)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declaration(s)")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: {old[:52]}...")
    except Exception:
        SOURCES.write_text(was_src)
        TERMS.write_text(was_terms)
        print("  refused before saving; sources and allowlist restored")
        raise

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        SOURCES.write_text(was_src)
        TERMS.write_text(was_terms)
        print("  refused; references.ris, number_sources.json and the allowlist restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
