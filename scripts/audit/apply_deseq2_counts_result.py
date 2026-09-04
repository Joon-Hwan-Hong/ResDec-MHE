"""Carry the corrected DESeq2 arm into the manuscript.

THE CHOICE MADE HERE, AND HOW TO REVERSE IT. Three cuts of the re-run were computed and recorded in
`deseq2_counts_vs_log1p.json`. This applies the middle one, the ten cell types at or above the
pipeline's own fifty-nucleus sampling floor: 8 genes over 47,710 fitted tests. The operator asked
for the propagation without naming a cut, and this was the recommended one, so it is applied and
logged here rather than left waiting.

WHY THAT CUT. The threshold is not invented for this purpose. `cell_sampling.min_cells_threshold`
is already what the pipeline applies when deciding whether to store a donor's nuclei at all, and it
is already stated in the Methods. The unrestricted number is 2,483 genes over 123,488 tests, and
2,472 of those sit in Splatter and Hippocampal CA1-3, at medians of 2 and 0 nuclei per donor with 47
and 131 of the 258 donors carrying an all-zero row. Fifty-five percent of Splatter's fitted genes
clear the threshold, which is what a negative-binomial fit does when half the samples are
structurally zero, not a finding. Reporting the unrestricted count would hand a reader a
"2,483 genes" headline that the artifact itself explains away.

TO REVERSE: the other two cuts are the full 31 cell types (2,483 of 123,488) and the four cell types
where no donor carries an all-zero row (2 of 19,065). Both are in the artifact.

WHAT CHANGES IN SUBSTANCE. "No gene separated the donors" was true of an input that could not have
shown one, since the old run was fitted on log1p values rounded to integers. On real counts it
becomes a handful rather than none. The Wilcoxon arm is untouched and still finds nothing at a
smallest adjusted p of 0.3760 across 148,335 tests, and the point the Results draws, that what the
model misses is not concentrated in single genes, still stands on both arms.

THE METHODS SENTENCE MOVES TOO. It said "on counts" of a matrix that was mean(log1p(CP10k)), and it
did not say the fit is read on a restricted roster. Both are fixed, in two edits that stop short of
the Love citation, which is its own run.

RUN: .venv/bin/python scripts/audit/apply_deseq2_counts_result.py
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
ART = "outputs/canonical/interpretability/deseq2_counts_vs_log1p.json"

NEW_SOURCES = {
    "47,710": {"artifact": ART, "key": ["cuts", "1", "fitted"],
               "note": "cell-type by gene tests DESeq2 fitted in the cell types at or above the "
                       "fifty-nucleus sampling floor"},
}

EDITS = [
    ("What the model misses is not concentrated in single genes either",
     "No gene separated the donors whose cognition ran ahead of the prediction from those whose "
     "cognition fell behind it, in any cell type, at a smallest adjusted p of 0.3760 across "
     "148,335 tests by Wilcoxon and 0.2150 across the 71,733 DESeq2 could fit.",
     "No gene separated the donors whose cognition ran ahead of the prediction from those whose "
     "cognition fell behind it by Wilcoxon, in any cell type, at a smallest adjusted p of 0.3760 "
     "across 148,335 tests. A negative-binomial fit on the summed raw counts reached eight genes "
     "across 47,710 tests in the ten cell types sampled deeply enough to carry it, and it is read "
     "only there, since below that depth a majority of donors contribute an all-zero row and the "
     "dispersion estimate returns most of the panel."),

    ("Localisation was bounded from two directions",
     "by DESeq2 through pydeseq2 on counts under a two-group design contrasting those quartiles, "
     "with Cook's refitting and independent filtering",
     "by DESeq2 through pydeseq2 on the summed raw counts of each donor and cell type under a "
     "two-group design contrasting those quartiles, with Cook's refitting and independent "
     "filtering"),
    ("Localisation was bounded from two directions",
     "with Benjamini-Hochberg correction across every cell-type by gene pair.",
     "with Benjamini-Hochberg correction across every cell-type by gene pair. That fit is read "
     "only in the cell types at or above the fifty-nucleus floor the sampler already applies, "
     "since below it a majority of donors contribute an all-zero row and the dispersion estimate "
     "collapses."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    cuts = json.loads((ROOT / ART).read_text())["cuts"]
    floor = next(c for c in cuts if "fifty-nucleus" in c["label"] or "50-nucleus" in c["label"])
    if (floor["n_sig_padj005"], floor["fitted"], floor["n_cell_types"]) != (8, 47710, 10):
        raise RuntimeError(f"the cut moved: {floor}")
    print(f"  applying the floor cut: {floor['n_sig_padj005']} genes of {floor['fitted']:,} "
          f"over {floor['n_cell_types']} cell types")

    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        key = tok.replace(",", "")
        if key in src:
            raise RuntimeError(f"{key} is already declared; the ledger is value-keyed")
        src[key] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        v = subprocess.run([sys.executable, str(ROOT / "scripts/audit/verify_provenance_index.py")],
                           capture_output=True, text=True, cwd=ROOT)
        if v.returncode:
            raise RuntimeError("provenance verify failed:\n" + v.stdout[-900:])
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            bad = [l for l in r.stdout.splitlines() if "FAIL" in l]
            raise RuntimeError("ledger write failed:\n" + "\n".join(bad[-5:]))

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:60]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
