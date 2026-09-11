"""Results 59 and 61 carried 460 and 520 words. They become three and four paragraphs.

THE MEASUREMENT. The Results body paragraphs run 72, 109, 148, 186 words and then 460 and 520. The
two long ones are where every ante-mortem result of this week landed, for the same reason Discussion
78 grew to 502: each new finding went to the paragraph nearest its topic, and nearest is not the same
as belonging.

WHAT 59 HOLDS: the tabular seam with its two permutation controls; the encoder seams and the
attention result; then the compression question, the brain panel and the plumbing check.

WHAT 61 HOLDS: the clinical increment and the cognitive-test comparison; the draw interval and the
within-person reading; the prospective arm; then what the score indexes, level against rate.

NOTHING IS REWRITTEN. No word changes. The splits reparent runs at sentence boundaries so every
citation field arrives whole, which `test_docx_split_paragraph.py` pins. **61 is split BEFORE 59**,
because splitting 59 first would shift 61's index.

RUN: .venv/bin/python scripts/audit/apply_split_the_two_overloaded_results_paragraphs.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"

# outer list descending by paragraph; inner list last split point first
PLAN = (
    (61, (
        ("what the score indexes, level against rate",
         "What the five-platform ante-mortem score carried about a donor"),
        ("the prospective arm", "Following cognitively normal donors forward from their blood draw"),
        ("the draw interval, between donors and within one",
         "The association also weakened as the interval from blood draw to death"),
    )),
    (59, (
        ("the compression question, the brain panel and the plumbing check",
         "Every seam above was fed the same compression"),
        ("the encoder seams and the attention result",
         "Conditioning the encoder on the same signature while the donor representation forms"),
    )),
)


def main(args) -> None:
    doc = Docx(DOC)
    for target, splits in PLAN:
        whole = _text(doc.paras[target])
        print(f"paragraph {target}: {len(whole.split())} words, {whole.count('. ') + 1} sentences")
        for label, at in splits:
            if whole.count(at) != 1:
                raise SystemExit(f"REFUSED: {at[:44]!r} appears {whole.count(at)} times in {target}")
            print(f"  split before {at[:52]!r}  -> {label}")
    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    for target, splits in PLAN:
        for _, at in splits:
            doc.split_paragraph(target, at)
    doc.save()
    print()
    for i in range(56, 70):
        t = _text(doc.paras[i])
        if t.strip():
            print(f"  [{i:4d}] {len(t.split()):>4} words  {t[:60]}...")
    print(f"\n[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
