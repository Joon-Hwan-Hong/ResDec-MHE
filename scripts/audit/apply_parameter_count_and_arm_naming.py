"""A self-contradiction about the parameter count, and a dichotomy asserted over a set of three.

METHODS 107 IS THE FALSE SENTENCE OF THE THREE THAT CARRY THE COUNT. It reads "The encoder carries
2,625,469 parameters, which is small beside the cohort it is fitted on", and that cohort is 516
donors. Results 21 and Methods 142 both say the same count cannot be estimated from SEA-AD's 77,
which is why the reverse transport ran on the tabular base alone, and those two are consistent with
each other. Two point six million parameters is not small beside 516 donors under any reading. The
gloss is also a defence against an objection nobody raised and it asserts its own rigour, which is
class 11 twice over, so the count stays and the clause goes.

THE ARM NAMING, AND THE PRODUCER SETTLES IT. `loco_arm_feature_selection_control.json` carries
THREE arms: `whole_model_true_composite_dR2`, `base_only_dR2` and `residual_encoder_dR2`. Results 28
opens "Two rankings can be read from the same model" and names the whole model and the residual arm.
Methods 128 opens "Two rankings can be read from the same trained model" and names the residual arm
and the base arm. **Both assert a dichotomy over a set of three, and each names a different two.** A
reader meeting the second sentence takes it for the first.

The fix names all three where the instrument is defined and says which one every ordering claim
rests on, and stops the Results asserting a bare two.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_parameter_count_and_arm_naming.py [--dry-run]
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
        107,
        "drop the false gloss on the parameter count",
        "The encoder carries 2,625,469 parameters, which is small beside the cohort it is fitted "
        "on.",
        "The encoder carries 2,625,469 parameters.",
    ),
    (
        28,
        "stop asserting two rankings where the instrument produces three",
        "Two rankings can be read from the same model.",
        "Zeroing a cell type can be read three ways, and the whole model disagrees with its "
        "residual component.",
    ),
    (
        128,
        "name all three ablation arms where the instrument is defined",
        "Two rankings can be read from the same trained model. The residual-arm ranking zeroes the "
        "cell type, recomputes the encoder output and adds the unchanged tabular base, which is "
        "the deployed behaviour and the arm behind every ordering claim in the Results. The "
        "base-arm ranking holds the encoder output fixed and recomputes the tabular base on the "
        "zeroed input.",
        "Zeroing a cell type moves three quantities and all three are named here. The whole-model "
        "change recomputes both halves. Its two components are the residual-arm change, which "
        "zeroes the cell type, recomputes the encoder output and adds the unchanged tabular base, "
        "and the base-arm change, which holds the encoder output fixed and recomputes the tabular "
        "base on the zeroed input. The residual arm is the deployed behaviour and the arm behind "
        "every ordering claim in the Results.",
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
