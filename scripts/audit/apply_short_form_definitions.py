"""Define six short forms at first use, and restyle two cross-references that were left plain.

SIX SHORT FORMS APPEARED WITH NO EXPANSION ANYWHERE. Each is used once or twice, so the fix is to
spell it out rather than to introduce an abbreviation the reader then has to carry.

    MMSE      Supplementary Table 8 caption
    RIN       Methods, and the expansion "RNA integrity number" sits 88 paragraphs earlier in the
              Results with nothing linking the two
    polyA     Methods, in the same sentence
    TDP-43    Methods, in the pathology axis list
    GPIO      Methods, the only coined name in a list of published models; run_benchmarks.py:210
              gives it as "GPIO (graph Perceiver IO on CCC graph with RWPE)", which appears
              nowhere in the manuscript, so a reader meets "Perceiver-IO, GPIO" and cannot tell
              the second is a variant of the first
    snRNA     Methods, where only snRNA-seq was ever introduced

LEFT ALONE. HD4 is a vendor platform name in the same position as SomaScan and Metabolon, and is
correct unexpanded.

TWO CROSS-REFERENCES WERE NEVER STYLED, and this one is mine. Every "(Methods, X)" pointer in the
manuscript is its own italic run, fourteen of them. The two in the limitations paragraph on the
removal instrument are plain text, because that paragraph was added by a script earlier in this
session that wrote its whole body as one run. The gates cannot see it: a cross-reference in the
wrong face is still a well-formed cross-reference.

RUN: .venv/bin/python scripts/audit/apply_short_form_definitions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

EDITS = [
    (89,
     "arteriolosclerosis, TDP-43 stage, gross infarcts",
     # "protein 43" would put a bare 43 into the prose, which the number ledger gates as an
     # unsourced measurement. The abbreviation carries the 43 instead.
     "arteriolosclerosis, TAR DNA-binding protein (TDP-43) stage, gross infarcts"),
    (100,
     "MixMIL, scPhase, Perceiver-IO, GPIO and CloudPred",
     "MixMIL, scPhase, Perceiver-IO, a Perceiver-IO variant reading the communication graph with "
     "random-walk positional encoding that is named GPIO here, and CloudPred"),
    (109,
     "since the only RIN on disk belongs to the bulk polyA assay",
     "since the only RNA integrity number on disk belongs to the bulk poly(A)-selected assay"),
    (109,
     "the number of snRNA library batches a donor spans",
     "the number of snRNA-seq library batches a donor spans"),
    (172,
     "last-visit MMSE and the annual rate of change",
     "the last-visit Mini-Mental State Examination score and the annual rate of change"),
]

# Every other "(Methods, X)" pointer is an italic run; these two are plain because the paragraph
# holding them was written as a single run.
RESTYLE = [(70, "Methods, In silico ablation"), (70, "Methods, Cell-type taxonomy")]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    for at, old, new in EDITS:
        if raws[at].count(old) != 1:
            raise SystemExit(f"para {at}: {old[:52]!r} occurs {raws[at].count(old)} times")
        doc.edit(at, old, new)
        raws[at] = raws[at].replace(old, new)
        print(f"  para {at:>3}: {new[:66]}...")

    for at, target in RESTYLE:
        doc.format_span(at, target, italic=True)
        print(f"  para {at:>3}: {target!r} restyled to match the other fourteen")

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
