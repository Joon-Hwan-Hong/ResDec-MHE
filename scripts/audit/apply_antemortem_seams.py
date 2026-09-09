"""Put the ante-mortem model seams into the manuscript: Methods, Results and Discussion.

WHAT IS NEW SINCE THE LAST EDIT. Blood was offered to the deployed estimator at three structural
points and two signature widths, with three controls. The paper reports the assays as correlations
placed beside the model and says nothing about what happens when they enter it. These paragraphs are
that.

WHERE EACH GOES. The Methods subsection sits after the blood-to-brain analyses, which is where the
reader has just met the assays and has not yet been told how they reach the model. The Results
paragraph sits after the association analyses and before the clinical question, so the reader learns
whether blood helps the model before being asked what a clinician would do with it. The Discussion
sentence joins the ante-mortem paragraph already there.

THE REGISTER. Methods describes procedure and carries no result. Results is past tense and every
figure states the donors behind it. Nothing defends a choice against an objection nobody raised, and
no sentence defines a thing by what it is not.

RUN --dry-run first; it declares the numbers, rebuilds the ledger, gates every paragraph, restores
and touches no document.
RUN: .venv/bin/python scripts/audit/apply_antemortem_seams.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_numbers, check_style  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

_FILM8 = "outputs/canonical/serum_film_vs_deployed.json"
_FILM45_42 = "outputs/canonical/multiassay_film_vs_deployed.json"
_FILM45_21 = "outputs/canonical/multiassay_film_seed21_vs_deployed.json"
_ARMS = "outputs/canonical/multiassay_fused_arms_with_scramble.json"
_COV = "outputs/canonical/coverage_selection_by_platform.json"
_C = ["aggregate", "all_donors", "contrasts"]

NEW_SOURCES = {
    "-0.0024": {"artifact": _FILM8, "key": ["aggregate", "mean_delta_r2"],
                "note": "serum conditioning the encoder, change in R2 against the deployed arm"},
    "-0.0307": {"artifact": _FILM8, "key": ["aggregate", "delta_r2_ci95", 0],
                "note": "lower bound of that change"},
    "0.0244": {"artifact": _FILM8, "key": ["aggregate", "delta_r2_ci95", 1],
               "note": "upper bound of that change"},
    "-0.0018": {"artifact": _FILM45_21, "key": ["aggregate", "mean_delta_r2"],
                "note": "five-platform conditioning at model seed 21"},
    "-0.0160": {"artifact": _FILM45_42, "key": ["aggregate", "mean_delta_r2"],
                "note": "the same arm at model seed 42"},
    "346": {"artifact": _COV, "key": ["n_donors_carrying_any_platform"],
            "note": "donors the five-platform signature can use"},
    "0.0203": {"artifact": _ARMS, "key": _C + ["fused_minus_deployed", "mean_d_r2"],
               "note": "five-platform signature in the tabular base, against the deployed base"},
    "0.0222": {"artifact": _ARMS, "key": _C + ["shuffled_minus_deployed", "mean_d_r2"],
               "note": "the same with each platform's values permuted among its covered donors"},
    "0.0144": {"artifact": _ARMS, "key": _C + ["scrambled_minus_deployed", "mean_d_r2"],
               "note": "the same with whole donor rows permuted, so coverage moves to other donors"},
    "-0.0019": {"artifact": _ARMS, "key": _C + ["fused_minus_shuffled", "mean_d_r2"],
                "note": "the part of the gain attributable to the ante-mortem values"},
    "-0.0068": {"artifact": _ARMS, "key": _C + ["fused_minus_shuffled", "mean_d_r2_ci95", 0],
                "note": "lower bound of that part"},
    "0.0028": {"artifact": _ARMS, "key": _C + ["fused_minus_shuffled", "mean_d_r2_ci95", 1],
               "note": "upper bound of that part"},
}

METHODS_HEAD = "Ante-mortem measurement inside the model"

METHODS_1 = (
    "Blood was offered to the deployed estimator at three points, each read against the same folds, "
    "the same donors and the same checkpoint selection the deployed arm uses. The first is the "
    "tabular base. TabPFN carries missing values natively, so the fold's ante-mortem signature was "
    "appended to its top-2000 tissue columns, with a not-a-number entry for every donor without a "
    "draw. The second is the conditioning vector that modulates the encoder while the donor "
    "representation forms, which already carried APOE, sex, age and one missingness bit per group. "
    "The signature and one bit per platform were appended there, and the modulation initialises at "
    "unit scale and zero shift, so a donor without a draw leaves the representation as it was. The "
    "third is an auxiliary decoder trained to recover the signature from the 64-dimensional "
    "attended vector the prediction head consumes."
)

METHODS_2 = (
    "The signature is standardised within each fold's training donors alone, so a held-out donor's "
    "blood never informs its own scaling. Two widths were run, the serum metabolome at eight "
    "components over 253 donors and all five platforms at eight components each plus one "
    "missingness bit per platform over 346. Three controls separate what a widened design does from "
    "what its contents carry. The first permutes each platform's values among the donors that "
    "platform covers, holding the column count, the missingness pattern and every column's "
    "marginal, so only the pairing between a donor and that platform's values is destroyed. The "
    "second permutes whole donor records across every donor, so each donor's missingness pattern "
    "travels with its values and the coverage lands on different people while the content and the "
    "number covered are held. The third retrains the conditioned arm at a second random seed, which "
    "bounds an accuracy difference against the arm's own training variation. Arms are compared "
    "paired by fold and by donor, and the difference itself is bootstrapped."
)


RESULTS = (
    "Whether these assays improve the model was asked inside the deployed estimator, at three "
    "points and two signature widths. Conditioning the encoder on the serum metabolome moved the "
    "coefficient of determination by -0.0024 across 516 donors, with an interval from -0.0307 to "
    "0.0244 that leaves room for a gain of five percent relative to the deployed value. Widening "
    "the conditioning to all five platforms and the 346 donors they cover gave -0.0018, where the "
    "same arm retrained at a second random seed gave -0.0160, a difference between seeds larger "
    "than either estimate. Appending the five-platform signature to the tabular base instead raised "
    "the coefficient of determination by 0.0203, and two controls place that gain. Permuting each "
    "platform's values among the donors it covers, which held the missingness pattern and every "
    "column's marginal, gave 0.0222. Permuting whole donor rows, so that coverage fell on different "
    "people while the values and the number covered were held, gave 0.0144. The width of the design "
    "therefore carried the gain, and the ante-mortem values carried -0.0019 of it, with an interval "
    "from -0.0068 to 0.0028."
)

DISCUSSION = (
    "Offering the same assays to the model itself, at the tabular base and at the conditioning "
    "vector that shapes the donor representation, left its accuracy where it stood, with an "
    "interval leaving room for a gain of five percent relative. The widened design did gain, and "
    "moving the coverage to other donors kept most of that gain, so the width of the design is what "
    "produced it. Whether a richer ante-mortem panel would reach the tissue model is open at this "
    "cohort size."
)

TEXTS = {"Methods 1": METHODS_1, "Methods 2": METHODS_2,
         "Results": RESULTS, "Discussion": DISCUSSION}


def _anchor(doc: Docx, needle: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if needle in _text(p)]
    if len(hits) != 1:
        raise SystemExit(f"anchor {needle!r} matched {len(hits)} paragraphs, not one")
    return hits[0]


def main(args) -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src and src[tok] != entry:
            raise SystemExit(f"{tok} is already declared against a different artifact")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"ledger rebuild failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")

        bad = False
        for label, text in TEXTS.items():
            findings = check_style(text) + check_numbers(text, LEDGER, ROOT)
            print(f"  {label:12s} {len(findings)} finding(s)")
            for f in findings:
                print(f"      {str(f)[:120]}")
                bad = True
        if bad:
            raise RuntimeError("a new paragraph does not pass the gates")

        if args.dry_run:
            raise SystemExit(0)

        doc = Docx(DOC)
        # Methods: after the last paragraph of the blood-to-brain subsection.
        m_anchor = _anchor(doc, "Pathways here are the assay vendor's own sub-pathway assignment")
        h = doc.add_paragraph("Heading2", METHODS_HEAD, after=m_anchor)
        p1 = doc.add_paragraph("BodyText", METHODS_1, after=h)
        doc.add_paragraph("BodyText", METHODS_2, after=p1)
        print(f"  Methods subsection inserted after [{m_anchor}]")

        # Results: after the blood-to-brain result and before the clinical question.
        r_anchor = _anchor(doc, "Of 67 brain proteins measured across 195 donors outside the cohort")
        doc.add_paragraph("BodyText", RESULTS, after=r_anchor)
        print(f"  Results paragraph inserted after [{r_anchor}]")

        # Discussion: after the ante-mortem paragraph already there.
        d_anchor = _anchor(doc, "Adding the serum score improved the fit on those 113 donors")
        doc.add_paragraph("BodyText", DISCUSSION, after=d_anchor)
        print(f"  Discussion paragraph inserted after [{d_anchor}]")

        doc.save()
        print(f"[SAVED] {DOC.relative_to(ROOT)}")
    except SystemExit:
        for p, b in was.items():
            p.write_bytes(b)
        print("  dry run only; sources and ledger restored, no document touched")
        raise
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources and ledger restored")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
