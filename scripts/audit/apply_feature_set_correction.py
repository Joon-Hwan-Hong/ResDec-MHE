"""Describe the three baseline feature sets as the code builds them.

WHAT WAS WRONG, AND IT CHANGES WHAT FIGURE 1B SHOWS. The Methods described a nested sequence, A,
then A plus C, then A plus C plus E. `run_baselines.py:63` runs `FEATURE_SETS = ["C", "A", "A+C+E"]`
and `build_feature_matrix` returns `data["C"]` alone for the middle set, which is the 31 cell-type
proportions with no expression at all. `tables/baseline_table.csv` agrees, carrying [A], [C] and
[A+C+E] five times each. So the panel is a three-way comparison holding a COMPOSITION-ONLY arm,
and a reader given the nested description takes it for an incremental-value test.

That arm is worth naming, because composition alone is the whole claim of the nearest prior work on
this target.

TWO SMALLER CORRECTIONS. Feature set E is eighteen summaries of the communication graph, measured on
a real donor tensor as an edge count and the mean and standard deviation of edge attributes for each
of five interaction families, plus the mean, standard deviation and maximum of the node degrees. The
dense communication tensor reaches the encoder; the baselines receive its summaries. And 148,335 is
correct: `run_baselines.py` carries a stale comment reading `31 * 4797 = 148_607`, while the stored
pseudobulk is (31, 4785).

No new number enters the document, since eighteen and five are spelled as words.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document.

RUN: .venv/bin/python scripts/audit/apply_feature_set_correction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"

OLD = ("Feature set A is the flattened pseudobulk array of 148,335 entries, A plus C adds the 31 "
       "cell-type proportions, and A plus C plus E adds the dense cell-type by cell-type by "
       "interaction-family communication tensor with its aggregate summaries.")

NEW = ("The three feature sets stand apart, and only the third contains the other two. Expression "
       "is the flattened pseudobulk array of 148,335 entries. Composition is the 31 cell-type "
       "proportions on their own, which makes it a baseline on abundance alone. The third "
       "concatenates both with eighteen summaries of the communication graph, being an edge count "
       "and the mean and standard deviation of the edge attributes for each of five interaction "
       "families, together with the mean, standard deviation and maximum of the node degrees.")

CAPTION_OLD = ("whose bracketed feature sets are defined in Methods")
CAPTION_NEW = ("whose bracketed feature sets are expression, composition and all three together, "
               "defined in Methods")


def main() -> None:
    doc = Docx(DOC)
    for old, new, what in ((OLD, NEW, "the three feature sets described as built"),
                           (CAPTION_OLD, CAPTION_NEW, "the caption naming them")):
        hits = [i for i, p in enumerate(doc.paras)
                if old in "".join(t.text or "" for t in p.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))]
        if len(hits) != 1:
            raise SystemExit(f"{old[:40]!r} matched paragraphs {hits}, expected one")
        doc.edit(hits[0], old, new)
        print(f"  para {hits[0]}: {what}")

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
