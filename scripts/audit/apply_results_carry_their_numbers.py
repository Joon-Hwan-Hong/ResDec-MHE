"""Move ten values out of the Discussion into the Results, and split one colliding token.

WHY A NUMBER MUST NOT DEBUT IN A DISCUSSION. Ten data values appeared for the first time in the
Discussion, which means a reader met a measurement in the section that interprets measurements and
could not go back to see how it was made. Four Results paragraphs already carried the analysis each
one comes from, and stopped short of the number.

    para 29  the identity is a property of the prefrontal component, and the multiregion contrast
             that establishes it (1.4 percent on SST, a difference of 81.1 points) was in the
             Discussion alone
    para 37  the chance null for a sixteen-item ordering, -0.0012 with a spread of 0.2609, which is
             what makes the transported -0.1080 and the within-cohort 0.3415 both unresolved
    para 38  the corrected reference's own per-cell-type contributions, 0.0255 against 0.0220 and
             0.0180, and their Spearman 0.1706 against abundance
    para 44  "Specificity did not replicate" stated a result and gave none of it

The Discussion keeps its versions, which now restate the Results rather than debut in them.

THE COLLIDING TOKEN, and this one is a ledger defect rather than a reading one. The number ledger
is keyed by value, so a token carries one meaning and one artifact. `1.4` was doing two jobs:

    para 24   "the third placed it third at 1.4 standard deviations"
              plant_signal_readout.json:per_arm.Splatter__a0.2.z_against_other_cell_types = 1.4354
    para 61   "the same test gives 1.4 percent on SST"
              splatter_marker_identity_deployed_by_component.json:...multiregion_only.SST = 1.4%

Only the second is declared. The first reproduced through the gate against an artifact about marker
leadership, which has nothing to do with planted-signal recovery. Quoting the z at the two decimals
the artifact supports separates the tokens, so each is checked against its own source.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_results_carry_their_numbers.py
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
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

PLANT = "outputs/canonical/interpretability/plant_signal_readout.json"
NEW_SOURCES = {
    "1.44": {"artifact": PLANT,
             "key": ["per_arm", "Splatter__a0.2", "z_against_other_cell_types"],
             "note": "the middle planted strength's z above the other cell types, quoted to two "
                     "decimals because one decimal collides with the multiregion SST share"},
}

EDITS = [
    (24,
     "the third placed it third at 1.4 standard deviations",
     "the third placed it third at 1.44 standard deviations"),
    # Gene symbols and Fig. callouts are their own runs, so every match below stays inside one
    # plain run rather than spanning a format boundary.
    (29,
     " at 6.7 percent. Where the marker was detected at all,",
     " at 6.7 percent. That leadership belongs to the prefrontal component, since among the "
     "donors contributing only the multiregion resource the same test gave 1.4 percent on SST, "
     "a difference of 81.1 points. Where the marker was detected at all,"),
    (37,
     ". We next asked whether power or the shared vocabulary explained that.",
     ". Chance for a sixteen-item ordering runs -0.0012 with a spread of 0.2609, which contains "
     "both. We next asked whether power or the shared vocabulary explained that."),
    (38,
     "it fell to 0.0109 and held in a minority of regions.",
     "it fell to 0.0109 and held in a minority of regions. Under that corrected reference the "
     "same population still carried the highest contribution of the sixteen present at 0.0255, "
     "ahead of oligodendrocytes at 0.0220 and astrocytes at 0.0180, and across the sixteen that "
     "contribution did not track abundance detectably, at Spearman 0.1706."),
    (44,
     "Specificity did not replicate.",
     "Specificity did not replicate, since the substrate's concordance stayed inside the null of "
     "its difference from a control set of cell types, at a null-calibrated excess running from "
     "0.0194 to 0.0909 across the three regions and a smallest p of 0.3377."),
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
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1200:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declaration")

    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    try:
        for at, old, new in EDITS:
            if raws[at].count(old) != 1:
                # RuntimeError, not SystemExit: SystemExit is a BaseException and slips past the
                # rollback below, which would leave number_sources.json ahead of the document.
                raise RuntimeError(f"para {at}: {old[:52]!r} occurs {raws[at].count(old)} times")
            doc.edit(at, old, new)
            print(f"  para {at:>3}: {'token split' if at == 24 else 'now carries its own numbers'}")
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
