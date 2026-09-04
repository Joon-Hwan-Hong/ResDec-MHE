"""Write the first author and the affiliations that are sourced, and mark only what is a decision.

WHAT WAS THERE. A single placeholder line saying an author list was needed. That is thinner than the
evidence supports, because some of it is on disk.

WHAT IS SOURCED, and where from. `.scratchpad/docx_probe/final.docx` is this lab's other manuscript,
"Alzheimer's Disease neuropathologies independently moderate distinct functional circuits' impact on
cognition". It is a different study with a different roster, so its author list is NOT this paper's
and is not copied. What it does record, verbatim, is where this first author sits:

    Joon Hwan Hong, affiliations 1, 2 and 3
    1 Department of Neurology and Neurosurgery, McGill University, Montreal, Canada.
    2 McConnell Brain Imaging Centre, Montreal Neurological Institute, Montreal, Canada.
    3 Ludmer Centre for Neuroinformatics & Mental Health, Montreal, Canada.

The first author of this work is not in doubt: the repository, its git history and its analysis are
theirs. So the author line opens with that name carrying those three affiliation keys, and the three
institution lines are written out. The operator then adds co-authors and any further institution
rather than starting from nothing.

WHAT STAYS A DECISION. Who else is on the paper and in what order, which institution each of them
brings, what contribution role each takes, and each author's competing-interests declaration. The
memory file records that David A. Bennett is "frequently a co-author on the project's papers", which
is a pattern and not a statement about this one, so he is not written in. Naming co-authors from a
different paper's roster would be fabricating an authorship claim, which is worse than a gap.

RUN: .venv/bin/python scripts/audit/apply_author_block.py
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
MARK = "TO BE SUPPLIED"

OLD_AUTHOR = ("Author list TO BE SUPPLIED: every author's full name in submission order, with a "
              "superscript key to the affiliations below and the corresponding author marked.")
NEW_AUTHOR = ("Joon Hwan Hong1,2,3, and co-authors TO BE SUPPLIED in submission order, each with a "
              "superscript key to the affiliations below and the corresponding author marked.")

OLD_AFFIL = ("Affiliations TO BE SUPPLIED: one numbered line per institution, and the "
             "corresponding author's postal address, electronic mail address and ORCID.")
NEW_AFFIL = ("1 Department of Neurology and Neurosurgery, McGill University, Montreal, Canada. "
             "2 McConnell Brain Imaging Centre, Montreal Neurological Institute, Montreal, "
             "Canada. 3 Ludmer Centre for Neuroinformatics and Mental Health, Montreal, Canada. "
             "Further affiliations TO BE SUPPLIED, one numbered line per institution, with the "
             "corresponding author's postal address, electronic mail address and ORCID.")


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]

    for old, new, what in ((OLD_AUTHOR, NEW_AUTHOR, "the first author written"),
                           (OLD_AFFIL, NEW_AFFIL, "three affiliations written")):
        hits = [i for i, r in enumerate(raws) if r.strip() == old]
        if len(hits) != 1:
            raise RuntimeError(f"{old[:40]!r} matched paragraphs {hits}, expected one")
        at = hits[0]
        # The placeholder is already its own highlighted run, so the edit is done in two narrow
        # pieces that each sit inside one run rather than spanning the highlight boundary.
        head_old, head_new = old.split(MARK)[0], new.split(MARK)[0]
        tail_old, tail_new = old.split(MARK)[1], new.split(MARK)[1]
        doc.edit(at, head_old, head_new)
        doc.edit(at, tail_old, tail_new)
        raws[at] = new
        print(f"  para {at:>3}: {what}")

    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    at = next(i for i, r in enumerate(raws) if r.startswith("Joon Hwan Hong"))
    doc.format_span(at, "1,2,3", superscript=True)
    print(f"  para {at:>3}: the affiliation keys set as a superscript")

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
