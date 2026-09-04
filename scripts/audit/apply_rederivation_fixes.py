"""Correct the four claims the re-derivation showed the live artifacts do not support.

WHAT CHANGED AND WHY, one per edit.

  Results 14   The cohort-size claim said all five folds at every subsample size, at the smallest
               paired p five folds can give. The live curves give five of five at 100 and 200
               donors and four of five at 300 and 400. Both curve files were rewritten after a
               bug fix, and nothing had written the paired test, so no gate could see the drift.
  Results 29   "SCN3B first every time" read a zero-indexed rank field as a rank. The canonical
               rank-1 pair is VAMP2; what is true of SCN3B is that its pair stayed in the
               leaderboard in every resample.
  Results 29   The gene list dropped two of its leading eight entries, one of them mitochondrial,
               and called the remainder neuronal and synaptic in a sentence about mitochondrial
               artefacts.
  Results 31   The patching numbers reproduced a retired vintage to the digit. On the live
               artifact the effect is the largest of the thirty-one rather than indistinguishable
               from the random-feature comparison. The bound that no cell type exceeds twice that
               spread still holds and is kept.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave
references.ris ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_rederivation_fixes.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LC = "outputs/canonical/learning_curve_k5/k5_paired_stats.json"

NEW_SOURCES = {
    "200": {"artifact": LC, "key": ["sizes", "1"],
            "note": "a training-cohort size on the learning curve"},
    "300": {"artifact": LC, "key": ["sizes", "2"],
            "note": "a training-cohort size on the learning curve"},
    "400": {"artifact": LC, "key": ["sizes", "3"],
            "note": "a training-cohort size on the learning curve"},
    "0.03125": {"artifact": LC,
                "key": ["by_size", "100", "cross_seed_mean_per_fold", "p_one_sided"],
                "note": "one-sided paired p of the full cohort against 100 donors, at the floor "
                        "five folds impose"},
    "0.09375": {"artifact": LC,
                "key": ["by_size", "400", "cross_seed_mean_per_fold", "p_one_sided"],
                "note": "one-sided paired p of the full cohort against 400 donors, the largest "
                        "of the four sizes"},
    "-0.00089": {"artifact": "outputs/canonical/interpretability/sae_causal_patching.json",
                 "key": ["summary_statistics", "splatter_saturate_delta_r2_mean"],
                 "note": "change in accuracy when this population's own learned sparse feature "
                         "is saturated, the largest absolute change of the 31 cell types"},
}

# Each target sits inside ONE run. A gene symbol is its own italic run, so a span reaching
# across one would restyle it, which is what the harness refused on the first attempt.
EDITS = [
    (14, "in all five folds at every size tested, at the smallest paired p five folds can give.",
     "in all five folds at 100 and 200 donors and in four of five at 300 and 400, at paired p "
     "from 0.03125 to 0.09375."),
    (29, "placed this population's pairing in every resample with ",
     "kept this population's pairing with "),
    (29, " first every time, as it did", " in its leaderboard in every resample, as it did"),
    (29, ", which are neuronal and synaptic, and under a correction",
     ", with MT-ND2 and GALNT18 at the fifth and sixth places, so the leading entries are "
     "neuronal and synaptic beside one mitochondrial gene, and under a correction"),
    (31, "moved the prediction no further than a random-feature comparison did, and no cell "
         "type exceeded twice that comparison's spread.",
     "moved the prediction by -0.00089, the largest change of the 31 cell types, and no cell "
     "type exceeded twice the spread of a random-feature comparison."),
]

# The two disclosed genes arrive in a plain run; every other symbol in this document is italic.
ITALICISE = [(29, "MT-ND2"), (29, "GALNT18")]


def main() -> None:
    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: {old[:52]}...")
        for para, symbol in ITALICISE:
            doc.format_span(para, symbol, italic=True)
            print(f"  para {para}: {symbol} set italic, matching every other gene symbol")
    except Exception:
        SOURCES.write_text(was_src)
        print("  refused before saving; number_sources.json restored")
        raise

    was_ris = RIS.read_bytes()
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
