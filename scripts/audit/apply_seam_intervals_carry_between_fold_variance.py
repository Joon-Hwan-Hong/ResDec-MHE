"""The seam intervals, on the instrument a five-fold design calls for, and the FiLM arm the text names.

WHAT MOVED AND WHY. Both seam scorers resampled donors inside a fold and averaged the per-fold draw
arrays elementwise, so every aggregate interval carried within-fold donor variance and no between-fold
component. Resampling folds with replacement and a donor resample within each leaves every point
estimate untouched, reproduces each published interval exactly under the old rule, and widens each one.
None of the three conclusions moves: all three intervals covered zero before and cover it after.

    quantity                        point     published          on folds and donors
    ante-mortem content effect     -0.0019   [-0.0068, 0.0028]   [-0.0116, 0.0065]
    the conditioning seam          -0.0160   [-0.0376, 0.0044]   [-0.0411, 0.0063]
    the alignment seam             -0.0036   [-0.0359, 0.0281]   [-0.0446, 0.0379]

TWO CORRECTIONS OF MINE IN THE SAME PARAGRAPH.

The conditioning sentence named the five-platform signature and quoted the SERUM arm, -0.0024 with an
interval from -0.0307 to 0.0244, whose signature is the metabolome at eight components over 253 donors.
The paragraph's own closing sentence says every seam above was fed eight components per platform, which
the serum arm was not, and EXP-386 established that the metabolome compression does not reach the
target where the five panels do. The arm the sentence describes is `multiassay_film_vs_deployed.json`
at -0.0160.

And the second-seed control compared the seed-21 arm against the seed-42 deployed baseline: its
deployed per-fold row is byte-identical to the seed-42 reference's. Methods 178 says that control
"bounds an accuracy difference against the arm's own training variation", which a comparison across a
seed boundary cannot do. Seed-matched it reads -0.0270, so the seam sits slightly negative at both
seeds rather than at zero on one of them.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_seam_intervals_carry_between_fold_variance.py [--dry-run]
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
        59,
        "the content effect's interval, over folds and donors",
        "with an interval from -0.0068 to 0.0028.",
        "with an interval from -0.0116 to 0.0065.",
    ),
    (
        59,
        "the conditioning seam, read on the arm this sentence describes and at both its seeds",
        "moved the R2 by -0.0024, with an interval from -0.0307 to 0.0244.",
        "moved the R2 by -0.0160, with an interval from -0.0411 to 0.0063, and a second training "
        "seed gave -0.0270.",
    ),
    (
        59,
        "the alignment seam's interval, over folds and donors",
        "with an interval from -0.0359 to 0.0281 against a permuted-pairing control.",
        "with an interval from -0.0446 to 0.0379 against a permuted-pairing control.",
    ),
    (
        178,
        "name the instrument the seam intervals are built on",
        "Arms are compared paired by fold and by donor, and the difference itself is bootstrapped.",
        "Arms are compared paired by fold and by donor, and the difference itself is bootstrapped by "
        "drawing folds with replacement and a donor resample within each, so an interval over five "
        "folds carries the variation between them. The second seed is read against the deployed arm "
        "trained at that same seed.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    ok = preview(doc, EDITS, LEDGER, ROOT)
    if not ok:
        raise SystemExit("\nnothing applied")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for index, label, old, new in EDITS:
        doc.edit(index, old, new)
        print(f"  [{index:4d}] applied  {label}")
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
