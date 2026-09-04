"""Reletter Figure 6 for the timeline panel that now leads it.

WHY THE PANEL EXISTS. Every other figure measures expression at autopsy. Figure 6 relates blood
drawn while the donor was alive both to a residual that only exists once the brain has been
examined and to the cognitive slope over the visits after the draw. Panel G plots those two
quantities against each other, and nothing in the plate said they share an origin and differ in
what they are computed from.

WHAT MOVES. A through F become B through G, in the caption and in the six callouts that name them.
No number changes and no claim changes. The caption's letters were retyped rather than substituted,
because "A filled marker in C" opens with an article and a substitution eats it.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_figure6_timeline_panel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

OLD_CAPTION = (
    " | From post-mortem tissue to the living donor, and to a clinical decision. A) The four "
    "circulating assays and the monocyte transcriptome against cognitive resilience. B) VGF "
    "against cognitive resilience under covariate adjustment. C) Brain proteins predicted from the "
    "serum metabolome. D) Discrimination within the high-pathology stratum. E) The operating "
    "point, and the enrichment that flagging 12.9 percent of donors gives. F) Each arm's "
    "correlation with the residual against its correlation with subsequent decline, with the "
    "fitted line. The five arms of F differ from the five assays of A. F included bulk brain and "
    "no monocyte transcriptome, and its correlation with the residual was computed on its own "
    "donor set, so serum read 0.3662 there against 0.3878 in A. The line was fitted on five points "
    "at a Pearson of 0.9746 and p 0.0048, and it describes the series. Bars in B and D are "
    "95th-percentile intervals, built in B through Fisher's transform because that artifact stores "
    "a sample size and no interval. The two rows of D rest on different donor sets, which the axis "
    "states. Marker area in A and F is scaled by the donors each arm was fitted on. In A a diamond "
    "marks a circulating assay and a circle the monocyte transcriptome, and a grey tick is the "
    "smallest correlation that design could resolve. A filled marker in C is one of the proteins "
    "surviving Benjamini-Hochberg, the dashed line in D is chance, and the filled diamond in E is "
    "the operating point the text quotes. The observational unit is the donor, and each panel is "
    "the donors carrying its own assay, from 141 to 253. B is 487 donors, C is 195 held out of the "
    "modelling cohort, and D and E are the Braak stage IV to VI stratum."
)

NEW_CAPTION = (
    " | From post-mortem tissue to the living donor, and to a clinical decision. A) When each "
    "measurement was taken, with no interval drawn to scale. B) The four circulating assays and "
    "the monocyte transcriptome against cognitive resilience. C) VGF against cognitive resilience "
    "under covariate adjustment. D) Brain proteins predicted from the serum metabolome. E) "
    "Discrimination within the high-pathology stratum. F) The operating point, and the enrichment "
    "that flagging 12.9 percent of donors gives. G) Each arm's correlation with the residual "
    "against its correlation with subsequent decline, with the fitted line. The five arms of G "
    "differ from the five assays of B. G included bulk brain and no monocyte transcriptome, and "
    "its correlation with the residual was computed on its own donor set, so serum read 0.3662 "
    "there against 0.3878 in B. The line was fitted on five points at a Pearson of 0.9746 and p "
    "0.0048, and it describes the series. Bars in C and E are 95th-percentile intervals, built in "
    "C through Fisher's transform because that artifact stores a sample size and no interval. The "
    "two rows of E rest on different donor sets, which the axis states. Marker area in B and G is "
    "scaled by the donors each arm was fitted on. In B a diamond marks a circulating assay and a "
    "circle the monocyte transcriptome, and a grey tick is the smallest correlation that design "
    "could resolve. A filled marker in D is one of the proteins surviving Benjamini-Hochberg, the "
    "dashed line in E is chance, and the filled diamond in F is the operating point the text "
    "quotes. The observational unit is the donor, and each panel is the donors carrying its own "
    "assay, from 141 to 253. C is 487 donors, D is 195 held out of the modelling cohort, and E and "
    "F are the Braak stage IV to VI stratum."
)

# One callout per paragraph, so a single replace per paragraph cannot cascade A -> B -> C.
EDITS = [
    (54, OLD_CAPTION, NEW_CAPTION),
    (48, "Fig. 6A", "Fig. 6B"),
    (49, "Fig. 6B", "Fig. 6C"),
    (50, "Fig. 6C", "Fig. 6D"),
    (51, "Fig. 6D", "Fig. 6E"),
    (52, "Fig. 6E", "Fig. 6F"),
    (64, "Fig. 6D", "Fig. 6E"),
]


def main() -> None:
    doc = Docx(DOC)
    for para, old, new in EDITS:
        doc.edit(para, old, new)
        print(f"  para {para}: {old[:44]}...")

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
