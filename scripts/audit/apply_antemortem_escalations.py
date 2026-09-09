"""Two ante-mortem sentences the operator has to approve, applied together or not at all.

WHAT THESE ARE. Both were escalated rather than applied because both change what the paper SAYS
about a result it already reports, which is the operator's call. The analysis behind each is done
and its numbers reproduce from a named artifact.

ONE. Results paragraph 72 currently reads "What serum adds is information the model does not have,
at a likelihood-ratio p of 0.0224 across 113 donors with the two scores agreeing at a Spearman of
only 0.2800." The clause "agreeing at a Spearman of only 0.2800" is offered as support for
"information the model does not have", and that step does not follow. Two noisy readings of ONE
quantity agree with each other at the product of their separate agreements with the outcome, which
is low by construction, and each then carries error the other lacks, so adding the second improves
the fit. Both halves are what one shared route predicts. EXP-377 measured it: the observed 0.2800
against a one-route prediction of 0.1860, a gap of 0.0940 whose bootstrap interval covers zero.

TWO. Results paragraph 54 compares the circulating assays and says they rest on different rosters.
EXP-373 put a number on one of those rosters, and it is large: the 173 donors carrying the plasma
proteome sit 0.53 standard deviations lower in cognition than the 343 without it. This does not
invalidate a correlation computed within those donors and it is not a defect in the cohort. It
belongs beside a comparison ACROSS arms, which is exactly what that paragraph is.

RUN --dry-run FIRST: it declares the numbers, rebuilds the ledger, checks both replacement texts
against the style and number gates, restores everything and touches no document.

RUN: .venv/bin/python scripts/audit/apply_antemortem_escalations.py [--dry-run]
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

_CLIN = "outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json"
_COV = "outputs/canonical/coverage_selection_by_platform.json"

NEW_SOURCES = {
    "0.1860": {"artifact": _CLIN, "key": ["one_route_or_two", "one_route_prediction"],
               "note": "what one shared route predicts for the two scores' agreement"},
    "0.0940": {"artifact": _CLIN, "key": ["one_route_or_two", "gap"],
               "note": "observed agreement minus the one-route prediction"},
    "-0.0516": {"artifact": _CLIN, "key": ["one_route_or_two", "gap_ci95", 0],
                "note": "lower bound of the gap's bootstrap interval"},
    "0.2397": {"artifact": _CLIN, "key": ["one_route_or_two", "gap_ci95", 1],
               "note": "upper bound of the gap's bootstrap interval"},
    "0.53": {"artifact": _COV, "key": ["per_platform", 3, "gap_in_sd_of_cohort"],
             "note": "how far the plasma proteome's donors sit from those without it, in cohort sd"},
    "3.0e-09": {"artifact": _COV, "key": ["per_platform", 3, "mannwhitney_p"],
                "note": "that difference's two-sided Mann-Whitney p"},
}

EDITS = (
    (
        "What serum adds is information",
        "What serum adds is information the model does not have, at a likelihood-ratio p of 0.0224 "
        "across 113 donors with the two scores agreeing at a Spearman of only 0.2800.",
        "Adding the serum score improves the fit on those 113 donors, at a likelihood-ratio p of "
        "0.0224. The two scores agree at a Spearman of 0.2800, where two readings of one shared "
        "quantity would agree at 0.1860, and the gap of 0.0940 carries a bootstrap interval from "
        "-0.0516 to 0.2397. These donors do not separate one route from two.",
    ),
    (
        "the most favourable test of that difference",
        "gives p 0.1082, so each measurement stands on its own.",
        "gives p 0.1082, so each measurement stands on its own. Those rosters differ in more than "
        "size. The 173 donors carrying the plasma proteome sit 0.53 standard deviations lower in "
        "cognition than the 343 without it, at p 3.0e-09, where the other four assays are flat.",
    ),
)


def _gate(text: str) -> list:
    return check_style(text) + check_numbers(text, LEDGER, ROOT)


def main(args) -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src and src[tok] != entry:
            raise RuntimeError(f"{tok} is already declared against a different artifact; the "
                               f"ledger is value-keyed and this would silently repoint it")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")

        bad = False
        for _, _, new in EDITS:
            findings = _gate(new)
            print(f"  {len(findings)} finding(s) against: {new[:64]}...")
            for f in findings:
                print(f"      {f}")
                bad = True
        if bad:
            raise RuntimeError("a replacement sentence does not pass the gates; nothing applied")

        if args.dry_run:
            raise SystemExit(0)

        doc = Docx(DOC)
        for anchor, old, new in EDITS:
            hits = [i for i, p in enumerate(doc.paras) if anchor in _text(p)]
            if len(hits) != 1:
                raise RuntimeError(f"{anchor!r} matched {len(hits)} paragraphs, not one")
            doc.edit(hits[0], old, new)
            print(f"  [{hits[0]:3d}] rewritten")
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
    ap.add_argument("--dry-run", action="store_true",
                    help="Declare, rebuild, gate the new sentences, restore, and touch no document.")
    main(ap.parse_args())
