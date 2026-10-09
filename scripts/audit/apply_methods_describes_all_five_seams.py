"""Two seams the Results reports with numbers and the Methods never describes.

THE GAP. Results 60 reports a platform-token seam and a contrastive seam, each with a change in R2
and an interval, and points the reader at "Methods, Ante-mortem assays as model inputs". That
section opens "Blood was offered to the deployed estimator at three points" and names the tabular
base, the conditioning vector and an auxiliary decoder. The words token, contrastive and key-value
appear nowhere in the Methods. Two reported numbers had no procedure behind them.

The auxiliary decoder and the contrastive objective are different seams and not two descriptions of
one. `src/training/blood_auxiliary.py` holds both: `BloodAuxiliaryHead` asks the representation to
regenerate the signature, and `BloodAlignmentProjections` with `masked_alignment_loss` asks only
that tissue and blood agree on donor identity through a symmetric InfoNCE.

The token seam is `src/models/fusion/blood_tokens.py`. Its description here follows that module:
one `nn.Linear` per platform over that platform's slice, a learned per-platform embedding at small
initialisation, and the missingness bit admitted as an attention mask rather than written into the
slot as a value.

THE CONTROL GAINED THE PROPERTY THAT MAKES IT ONE. `content_shuffle_block` permutes within each
exact coverage pattern and rotates the shuffled group so the result is a derangement. A plain
shuffle leaves about one donor per group holding their own blood, which is a treatment that partly
did not happen. The Methods described the permutation and not that property.

RUN --dry-run first; the shared whole-document gate reports what the edits remove and introduce and
whether any number lost its source, and touches nothing.
RUN: .venv/bin/python scripts/audit/apply_methods_describes_all_five_seams.py [--dry-run]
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
        185,
        "the count of seams the section goes on to describe",
        "Blood was offered to the deployed estimator at three points,",
        "Blood was offered to the deployed estimator at five points,",
    ),
    (
        185,
        "the platform-token seam and the contrastive seam, which Results reports and this section did not describe",
        " The third is an auxiliary decoder trained to recover the signature from the "
        "64-dimensional attended vector the prediction head consumes.",
        " The third is an auxiliary decoder trained to recover the signature from the "
        "64-dimensional attended vector the prediction head consumes. The fourth puts one token per "
        "platform in the key-value set of both cross-attentions, so a cell type's own "
        "representation is built partly out of the blood where the conditioning vector modulates "
        "that representation once it has formed. Each token is a learned linear map of that "
        "platform's components plus a learned per-platform embedding at small initialisation, and "
        "the platform's missingness bit enters as an attention mask that drops an absent platform's "
        "token from the softmax, so a donor missing a platform attends over the platforms they "
        "carry and renormalises. The "
        "branch tokens are never masked, so no query row is empty and the softmax cannot return a "
        "not-a-number, and a donor carrying no assay falls back to the computation the deployed "
        "model runs, which is what leaves the SEA-AD and PsychAD transports unchanged. The fifth "
        "trains two projections toward a common space under a symmetric InfoNCE, one of the "
        "attended vector and one of the blood block, which asks only that tissue and blood agree "
        "about which donor is which where the decoder above asks the representation to reproduce "
        "values. A donor without a signature contributes no gradient to the shared representation "
        "at any of these seams, and a batch carrying fewer than two covered donors has no "
        "negatives, so the contrastive term is an explicit zero there.",
    ),
    (
        186,
        "the property that makes the shuffled control a control, and which arms are read against it",
        " so only the pairing between a donor and that platform's values is destroyed.",
        " so only the pairing between a donor and that platform's values is destroyed. That "
        "permutation runs within each exact coverage pattern and rotates the shuffled group, so the "
        "result is a derangement and no donor keeps their own blood, where a plain shuffle would "
        "leave about one donor per group holding a treatment that did not happen, and each run "
        "records the digest of the permutation it trained under. The token arm and the contrastive "
        "arm are read against that control at the matched seed, the contrastive arm against a null "
        "that permutes the pairing between a donor's tissue and their blood.",
    ),
)


def main(args) -> None:
    doc = Docx(DOC)
    if not preview(doc, EDITS, LEDGER, ROOT):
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
