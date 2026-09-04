"""Five Results claims whose Methods was thin or absent, and one number reported in the wrong unit.

THE UNIT ERROR IS THE SERIOUS ONE. The Results and the Discussion both say a single cognitive test
"reached r 0.342 against the molecular composite's 0.132". Both figures come from
`matched_clinical_vs_composite.json`, whose per-fold keys are `r2_cognitive_score` and
`r2_composite_donor_matched` and whose estimand reads "Mean-of-per-fold R2". They are coefficients
of determination, not correlations, and the manuscript quotes serum's genuine r of 0.3878 four
sentences earlier, so a reader compares 0.342 against 0.3878 as though the two were the same
quantity. Naming them correctly strengthens the sentence rather than weakening it: 0.342 as a
proportion of variance is far above a correlation of 0.3878, and the point being made is that the
molecular arm reaches less than one cognitive test.

FOUR PROCEDURES THAT PRODUCED A REPORTED NUMBER AND HAD NO METHODS.

The clinical benchmark. `matched_clinical_vs_composite.json` records `gap_years` 3.0 and states in
its own bounds that the donor-matched column is the one to quote, "since comparing different donor
sets is what the matching exists to avoid". None of that reached the Methods.

The operating point and the enrichment. `clinical_discrimination_resilient.json` holds a sweep of
`operating_points`, each with a sensitivity, a specificity, a flagged fraction and a positive
predictive value. The 1.61 the Results quotes is `ppv_lift_over_prevalence` at the cut with the
highest enrichment of the sweep, against a stratum prevalence of 0.2536.

The power-matched random-subset null. `loco_ordering_by_cohort_component.json` holds
`power_matched_random_subset_null` with `n_draws` 5000 per seed. The Results quotes its
`p_Splatter_top3` and the Methods described no procedure that draws subsets.

The chance bound behind 0.00370. `loco_top3_survival.json` gives `chance_any_exact`, the
probability that ANY of the sixteen present cell types reaches the top three in all five of five
independent uniform orderings, computed exactly rather than by the union bound the same file also
stores. The Results already refuses to call it a p value; the Methods never said what it is.

RUN: .venv/bin/python scripts/audit/apply_methods_coverage.py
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
    # The ledger keys on the bare digits; the prose keeps its thousands separator, as 2000 and
    # 148335 already do.
    "5000": {
        "artifact": "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json",
        "key": ["strata", "dlpfc_only", "power_matched_random_subset_null", "seed42", "n_draws"],
        "note": "random donor subsets drawn per seed for the power-matched null",
    },
    "0.2536": {
        "artifact": "outputs/canonical/cogn_residual/clinical_discrimination_resilient.json",
        "key": ["operating_points", "3", "baseline_prevalence"],
        "note": "prevalence of the outcome in the high-pathology stratum, the enrichment divisor",
    },
}

EDITS = [
    # ---- The unit error, in both places it appears ------------------------------------------
    # "No threshold paired a useful sensitivity" appears in the Results and the Discussion both.
    ("Serum added information the model did not have",
     "A single pencil-and-paper cognitive test, matched on the same donors, reached r 0.342 "
     "against the molecular composite's 0.132.",
     "A single pencil-and-paper cognitive test, matched on the same donors, reached a coefficient "
     "of determination of 0.342 against the molecular composite's 0.132."),
    ("Everything above is measured after death",
     "A single pencil-and-paper cognitive test on matched donors reached r 0.342 against the "
     "molecular composite's 0.132.",
     "A single pencil-and-paper cognitive test on matched donors reached a coefficient of "
     "determination of 0.342 against the molecular composite's 0.132."),

    # ---- The clinical benchmark, the operating point and the enrichment ----------------------
    ("The clinical question was asked inside a high-pathology stratum",
     "Whether a molecular score adds to the brain model was tested by a likelihood-ratio test "
     "comparing a logistic fit on the model score alone against one carrying both scores, on the "
     "donors carrying both.",
     "Whether a molecular score adds to the brain model was tested by a likelihood-ratio test "
     "comparing a logistic fit on the model score alone against one carrying both scores, on the "
     "donors carrying both. A threshold sweep then recorded, at each cut, the sensitivity, the "
     "specificity, the fraction of donors flagged and the positive predictive value. Enrichment "
     "is that predictive value divided by the stratum's own prevalence of the outcome, 0.2536, so "
     "one is what flagging at random would give, and the operating point the Results quotes is "
     "the cut with the highest enrichment of the sweep. The molecular arm was benchmarked "
     "against a single cognitive test taken at least three years before death, fitted against "
     "the same per-fold residual target over the same five folds and compared on the donors "
     "carrying both, since a score at that lead time is missing for some and comparing arms on "
     "different donor sets is what the matching exists to avoid. Both benchmark figures are "
     "means of the per-fold coefficient of determination, not correlations."),

    # ---- The power-matched random-subset null ------------------------------------------------
    ("A ranking claims that an order is reproducible",
     "Both report a distribution over orderings.",
     "Both report a distribution over orderings. A separate power-matched null asks what a "
     "cohort of a given size gives on its own: it draws 5,000 random donor subsets of that size "
     "per trained model, recomputes the ordering on each, and records how often the leading cell "
     "type finishes in the leading three, so a standing that a subset of that size reaches "
     "routinely cannot be read as confirmation."),

    # ---- The chance bound behind 0.00370 -----------------------------------------------------
    ("Two rankings can be read from the same trained model",
     "Because a per-cell-type composite equals the canonical composite plus that arm's own "
     "change, both come from the same forward passes, and the two run opposite to each other "
     "across the roster.",
     "Because a per-cell-type composite equals the canonical composite plus that arm's own "
     "change, both come from the same forward passes, and the two run opposite to each other "
     "across the roster. The chance figure quoted beside a cell type's standing across the five "
     "trained models is the probability that any of the cell types present reaches the leading "
     "three in all five of five independent uniform orderings, computed exactly rather than by a "
     "union bound. The five orderings share donors and abundance structure and are therefore not "
     "independent, so that figure bounds how surprising the standing is and is not a p value."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:62]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
