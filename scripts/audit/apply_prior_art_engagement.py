"""Name the nearest competitor, use the critique that supports the method, and defuse a term clash.

THREE THINGS, all found by checking what the cited sources actually say.

1. THE NEAREST COMPETITOR IS NAMED ONCE AND NEVER ENGAGED. O'Neill et al. 2024 is titled "Cognitive
   resilience to Alzheimer's disease characterized by cell-type abundance". This manuscript's
   central control is an abundance-preserving comparison. They share the target and the cohort, and
   O'Neill appears exactly once, as one clause in an Introduction list, and never in the Discussion.
   The Discussion instead says "The nearest competitors to this design target a binary
   case-versus-control contrast" and names nobody, which is both evasive and wrong: O'Neill runs a
   three-group contrast over 940 ROSMAP donors (434 symptomatic, 318 resilient, 188 control) on 13
   cell types deconvolved from bulk tissue in three regions. Naming it and stating the estimand
   difference is stronger than leaving it unnamed, because the difference is real and favourable.

2. A CRITIQUE THIS PAPER TREATS AS AN OBJECTION RECOMMENDS THIS PAPER'S OWN METHOD. Elman et al.
   2022 is cited for "The approach is criticised" and its recommendation goes unmentioned: the
   abstract advocates "statistical moderation (e.g., interactions)" in place of the residual
   pre-regression. That is what the cell-type inference here estimates, so the paragraph was
   carrying a citation against itself when the same source supports the turn it then makes.

3. SECHIDIS USES BOTH WORDS THE OTHER WAY ROUND. The manuscript names its two rankings "predictive
   reliance" and "effect modification", then cites Sechidis for the distinction. Sechidis defines
   PROGNOSTIC as ranking by main effects, h(X), and PREDICTIVE as ranking by interaction effects,
   z(X)T, so their "predictive" is this manuscript's "effect modification" and their "prognostic"
   is its "predictive reliance". Ballman 2015, already cited two paragraphs earlier, warns about
   exactly this collision. Stating both terms costs one clause and removes the trap.

ROLLBACK. export_ris and the ledger run inside save(), and cite_after adds no record here because
O'Neill is already stored, so only number_sources.json and references.ris need restoring.

RUN: .venv/bin/python scripts/audit/apply_prior_art_engagement.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

NEW_SOURCES = {
    "940": {"literature": "10.1002/alz.14187",
            "note": "donors in the nearest competitor's three-group contrast, 434 symptomatic "
                    "plus 318 resilient plus 188 control"},
    "13": {"literature": "10.1002/alz.14187",
           "note": "cell types that competitor deconvolves from bulk tissue, against the 31 this "
                   "study carries and the 16 present in the median donor"},
}

COMPETITOR = (
    "The nearest competitor targets cognitive resilience in this same cohort, ranking 13 cell "
    "types deconvolved from bulk tissue across 940 ROSMAP donors grouped as symptomatic, "
    "resilient and control"
)
COMPETITOR_TAIL = (
    ". This design keeps donors on a continuous scale and estimates a product term on the slope, "
    "so cell-type abundance enters it as the comparison that a result has to beat rather than as "
    "the measurement itself."
)

EDITS = [
    (5,
     ", and the mechanism is worth stating.",
     ", and one of those critiques recommends statistical moderation in its place, which is what "
     "the cell-type inference below estimates. The mechanism is worth stating."),
    (58,
     "The distinction is established in variable-selection theory",
     "The distinction is established in variable-selection theory, which calls the first "
     "prognostic and the second predictive"),
    (65,
     "The nearest competitors to this design target a binary case-versus-control contrast, where "
     "the residual construction here keeps donors on a continuous scale.",
     COMPETITOR + COMPETITOR_TAIL),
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
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
        for at, old, new in EDITS:
            if raws[at].count(old) != 1:
                raise RuntimeError(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
            doc.edit(at, old, new)
            print(f"  para {at:>3}: {new[:62]}...")

        by_tag = {r["Tag"]: r for r in citations.sources(doc)}
        shown = citations.display_text(by_tag["oneill2024"])
        citations.cite_after(doc, 65, COMPETITOR, ["oneill2024"], shown)
        print(f"  para  65: {shown} cited on the competitor sentence")
    except Exception:
        SOURCES.write_text(was_src)
        print("  refused before saving; number_sources.json restored")
        raise

    was_ris = RIS.read_bytes()
    citations.export_ris(doc, RIS)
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
