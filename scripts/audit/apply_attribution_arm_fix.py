"""Put the attributed gene list and the panel that draws it on the same arm.

WHAT WAS WRONG. One sentence in the Results reported this population's attributed gene list, then
reported the corrected-reference list, and cited Fig. 3C for both. The two halves came from
different runs:

    prose list  cogn_residual/multi_axis/.../captum_ig/composite_attribution_summary.json
                top_genes_per_cell_type.Splatter
                = TUBA1B, SNAP25, MEG3, SNTG1, MT-ND2, GALNT18, CNTNAP5, NRXN1
    Fig. 3C     audit_ig_baseline/gene_lists_by_baseline.json
                arms.zero_baseline.per_cell_type.Splatter.top_genes
                = VAMP2, SCN3B, NEGR1, SNAP25, CNTNAP5, MT-ND2, KSR2, AMPH, SLC8A1, CEP112

Both lists are real and both belong to this population. Neither is wrong. What the sentence did was
call the second "a correction to" the first when they are separate runs against separate reference
points, which is the comparison this project refuses to make, and then send a reader to a panel
where six of the eight named genes do not appear.

The list now comes from the artifact the panel draws, which is also the artifact the preceding
sentence already used: captum_stability_bootstrap's leaderboard for this population is
VAMP2, SCN3B, NEGR1, SNAP25, CNTNAP5, MT-ND2 in that order, identical to the zero column. So the
whole passage reads one arm, the callout is honest, and the corrected reference is a correction of
something the reader can see.

TWO SMALLER THINGS IN THE SAME SENTENCE. All ten of the leaderboard's pairings sit at an inclusion
frequency of 1.0000, not the nine the sentence counted. And "the attribution baseline" collided
with the twenty-two comparison baselines and the tabular base, so it becomes the reference point,
which is what the rest of the manuscript calls it.

RUN STRUCTURE. Each gene symbol is its own run carrying `<w:i/>` and nothing else, so the rewrite
collapses the span to one plain run and `format_span` restores italics symbol by symbol.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_attribution_arm_fix.py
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

AT = 30

OLD = ("kept this population's pairing with SCN3B in its leaderboard in every resample, at an "
       "inclusion frequency of 1.0000, as it did the next eight pairings, against a roster mean "
       "of 0.8715. Its own gene list read TUBA1B, SNAP25, MEG3, SNTG1, CNTNAP5 and NRXN1, with "
       "MT-ND2 and GALNT18 at the fifth and sixth places, so the leading entries are neuronal "
       "and synaptic beside one mitochondrial gene, and under a correction to the attribution "
       "baseline only two cell types")

NEW = ("held this population's leaderboard intact across resamples, keeping each of its top ten "
       "gene pairings at an inclusion frequency of 1.0000 against a roster mean of 0.8715. Under "
       "the deployed zero reference that leaderboard read VAMP2, SCN3B, NEGR1, SNAP25 and "
       "CNTNAP5, with MT-ND2 sixth, so its leading entries were neuronal and synaptic beside one "
       "mitochondrial gene, and under a corrected reference point only two cell types")

GENES = ["VAMP2", "SCN3B", "NEGR1", "SNAP25", "CNTNAP5", "MT-ND2"]


def main() -> None:
    doc = Docx(DOC)
    raw = "".join(t.text or "" for t in doc.paras[AT].iter(W + "t"))
    if raw.count(OLD) != 1:
        raise SystemExit(f"para {AT}: the span occurs {raw.count(OLD)} times, expected one")

    doc.edit(AT, OLD, NEW, allow_restyle=True)
    print(f"  para {AT}: the gene list moved onto the arm the panel draws")

    raw = "".join(t.text or "" for t in doc.paras[AT].iter(W + "t"))
    for g in GENES:
        if raw.count(g) != 1:
            raise SystemExit(f"para {AT}: {g!r} occurs {raw.count(g)} times; format_span needs one")
        doc.format_span(AT, g, italic=True)
    print(f"  para {AT}: italics restored on {len(GENES)} gene symbols")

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
