"""Discussion 80 argues with competitors nobody raised; what it owes is the estimand.

THE OPERATOR'S RULE, restated 2026-09-12: "no need to defend against imaginary reviewers". One of
three independent readers flagged this paragraph unprompted as reading like a pre-emptive reply.

WHAT EARNS ITS PLACE. That a harmonised atlas of 2,058 donors exists, and that a 1,494-donor
prefrontal resource exists with donor-level tooling built on it. Naming prior art at a larger scale
is required positioning. And sentence 4, that the difference is the estimand, which is the actual
contribution claim.

WHAT DOES NOT. "so it was not built to be read by a donor-level predictor, and it reports no measure
of how well its labels transferred" argues that a competitor's resource is unsuited, which nobody
asked. "so this work claims no advantage of scale" is a disclaimer answering an objection that has
not been made, and it concedes ground the estimand sentence does not need conceded.

The paragraph's own limitation, that the mapper's per-cell confidence is missing for the multiregion
component, stays. A limitation about this paper's own reporting is not a defence against a reviewer.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_no_defence_against_reviewers_nobody_met.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402
from edit_gate import preview  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

EDITS = (
    (
        80,
        "the competitor's resource is described, not argued against",
        " Its multiregion component is a different resource from the one joined here, its "
        "downstream is differential expression, so it was not built to be read by a donor-level "
        "predictor, and it reports no measure of how well its labels transferred.",
        " Its multiregion component is a different resource from the one joined here and its "
        "downstream is differential expression.",
    ),
    (
        80,
        "the disclaimer answering an objection nobody made",
        " built on it by others (Fullard et al., 2025), so this work claims no advantage of scale.",
        " built on it by others (Fullard et al., 2025).",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for edit in EDITS:
        index, label, old, new = edit[:4]
        doc.edit(index, old, new, allow_restyle=bool(len(edit) > 4 and edit[4]))
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
