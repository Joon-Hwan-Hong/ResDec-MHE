"""Repair the five citation defects the reference audit found, in one save.

WHY ONE OPERATION. Three of the five need a reference the store does not hold, and CIT-2 refuses a
stored source with no field, so the sources and the sentences that cite them enter together.

WHAT EACH DEFECT IS.
  gabitto2024   cited for a cohort sampling TEN regions. That paper is the middle temporal gyrus
                atlas plus a Brodmann area 9 validation set, so two regions. The ten-region
                resource is Travaglini et al. 2026, which is the release this study actually reads.
  patro2017     cited for the k-mer mapping and the decoy-aware index. Neither mechanism is in the
                2017 salmon paper, which delegates mapping by citation. Both are in Srivastava
                et al. 2020, which is also where selective alignment and decoys are introduced.
  kolde2012     cited for the Cauchy combination test, which that paper does not contain. It is Liu
                and Xie 2019. The manuscript also described the test as saturating at very small p,
                where the source states the opposite, so that clause goes rather than being
                attributed to either side.
  hollmann2025  cited for TabPFN-2.6, a release that postdates the paper. The paper carries no
                version label, so the version tag moves out of the citation's scope.
  daniel2026    two mapper parameters contradicted the tool. The marker set is thirty genes per side
                of a node comparison, not ten per node, and the correlation runs on log2(CPM+1)
                rather than raw counts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import citations  # noqa: E402
from docx_lib import Docx, W  # noqa: E402

RIS = ROOT / "docs/manuscript/references.ris"

NEW = {
    "travaglini2026": "10.64898/2026.07.01.734821",
    "srivastava2020": "10.1186/s13059-020-02151-8",
    "liuxie2019": "10.1080/01621459.2018.1554485",
}

# (locate-by, old, new). Text edits run before the new fields are placed.
TEXT = [
    ("the ten most informative genes per node",
     "over a marker set of the ten most informative genes per node, on raw counts,",
     "over a marker set of thirty genes per side of each node comparison, on log-transformed "
     "counts per million,"),
    ("TabPFN-2.6 (",
     "a tabular foundation model, TabPFN-2.6 ",
     "a tabular foundation model, TabPFN "),
    ("was fitted on the 2,000 features",
     ", was fitted on the 2,000 features",
     ", in the TabPFN-2.6 release, was fitted on the 2,000 features"),
    ("which is robust to arbitrary dependence between methods but saturates for very small p",
     "which is robust to arbitrary dependence between methods but saturates for very small p",
     "which is robust to arbitrary dependence between methods"),
]

# (locate-by, anchor, tags)
CITE = [
    ("an independent post-mortem cohort sampling ten brain regions",
     "an independent post-mortem cohort sampling ten brain regions", ["travaglini2026"]),
    ("which samples ten cortical and hippocampal regions from one set of donors",
     "which samples ten cortical and hippocampal regions from one set of donors",
     ["travaglini2026"]),
    ("against an index that also carries the rest of the genome",
     "against an index that also carries the rest of the genome so that reads from outside the "
     "transcriptome are not forced into it", ["srivastava2020"]),
    ("averages the transformed p-values as Cauchy variates",
     "averages the transformed p-values as Cauchy variates and refers the sum to a standard Cauchy",
     ["liuxie2019"]),
]


def main() -> None:
    doc = Docx(ROOT / "docs/manuscript/manuscript.docx")

    def find(probe: str) -> int:
        return next(i for i, p in enumerate(doc.paras)
                    if probe in "".join(t.text or "" for t in p.iter(f"{W}t")))

    for probe, old, new in TEXT:
        doc.edit(find(probe), old, new)
    print(f"applied {len(TEXT)} text corrections")

    stored = {r["Tag"] for r in citations.sources(doc)}
    for tag, doi in NEW.items():
        if tag in stored:
            print(f"  {tag} already stored")
            continue
        citations.add_source(doc, citations.record_from_doi(doi, tag=tag))
        print(f"  stored {tag:<16} {doi}")

    by_tag = {r["Tag"]: r for r in citations.sources(doc)}
    placed = 0
    for probe, anchor, tags in CITE:
        try:
            idx = find(probe)
        except StopIteration:
            print(f"  SKIP, probe absent: {probe[:60]}")
            continue
        shown = "; ".join(citations.display_text(by_tag[t]).strip("()") for t in tags)
        citations.cite_after(doc, idx, anchor, tags, f"({shown})")
        placed += 1
    print(f"placed {placed} citation fields")

    # A refusal after the export would leave references.ris ahead of the document, which the
    # citation checks do not run often enough to catch. Restore it byte for byte on any failure.
    was_ris = RIS.read_bytes()
    try:
        citations.export_ris(doc, RIS)
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print("[SAVED]")


if __name__ == "__main__":
    main()
