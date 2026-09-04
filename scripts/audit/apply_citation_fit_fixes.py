"""Six places where a cited source does not say what the sentence says it says.

Each was checked against the source itself this session, not against a reviewer's summary. Two
further findings from the same review were checked and REFUTED, and are recorded at the bottom so
nobody re-opens them.

1. YAO 2020 IS NOT A RESIDUAL METHOD (Introduction). The sentence made the residual of cognition on
   pathology the field's construction and cited three papers for it. Yao's own text: "unlike the
   residual-cognition methods, the AD-CR Score is fully non-parametric, stand-alone", with expected
   cognition set by quantile matching rather than regression. Mathys and Yu are residual methods,
   so the clause now covers both constructions.

2. THE HARMONISED ATLAS IS NOT 2,058 ROSMAP DONORS (Discussion). ROSMAP-Compass reports "Brain
   tissue samples from two cohorts (ROSMAP Cohort, N=1,135 and NPS-AD Cohort, N=876)". Calling all
   2,058 a ROSMAP atlas overstates the prior art this paragraph concedes to, which is the wrong
   direction to be wrong in when the concession is the point.

3. GABITTO IS CREDITED WITH THIS STUDY'S OWN NUMBER (Methods). "Its modal subclass is Sst Chodl,
   which reaches 72.1 percent in prefrontal cortex alone (Gabitto et al., 2024)". 72.1 is declared
   in the ledger against outputs/canonical/interpretability/seaad_abc_native_crosstab.json, so it
   is a computation on SEA-AD data rather than a result Gabitto reports; Gabitto's abstract covers
   middle temporal gyrus in 84 donors and no prefrontal figure. The five other purity percentages
   in that same paragraph correctly carry no citation, so the citation goes and the sentence joins
   them. Gabitto stays cited in the Introduction, so the record is still used.

4. SALMON'S DESCRIPTION IS SELECTIVE ALIGNMENT (Methods). Scoring candidate alignments is
   Srivastava 2020; Patro 2017 is quasi-mapping, which "performs quantification directly without
   generating any intermediate alignment files". Both papers are already cited in the sentence, so
   only the attribution moves. `scripts/connection/monocyte/quantify_all.sh` confirms the run:
   "shorter k yields more spurious multi-mapping which selective alignment then discards".

5. THE FIFTH INTERACTION FAMILY IS OURS (Methods). CellChatDB annotates four classes. The fifth,
   Novel/Uncharacterized, is defined in src/data/constants.py:67 by this project. The sentence read
   as though the database supplied all five.

6. THE MOUSE RESCUE IS PARTIAL (Results and Discussion, both). Beckmann: "impaired spatial learning
   and memory of 5xFAD mice in the Barnes maze was partially restored by germline VGF
   overexpression". An unqualified "a rescue" is the strongest reading of a partial result, and it
   carries a human single-protein claim in both sections.

CHECKED AND REFUTED, left alone. (a) The review called "a reference derived from the same
whole-brain taxonomy" wrong; ROSMAP-Compass says "We adopted the SEA-AD reference annotation
derived from the Siletti et al. study", so the manuscript is accurate. (b) It called the Kitani
record's year and title inconsistent across preprint versions; Crossref returns that exact title
with a 2024 posting date and describes classification, so the record is internally consistent.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_citation_fit_fixes.py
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
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

COMPASS = "10.1101/2025.08.11.668964"
NEW_SOURCES = {
    "1,135": {"literature": COMPASS,
              "note": "ROSMAP donors in the harmonised atlas, which reports two cohorts as "
                      "\"ROSMAP Cohort, N=1,135 and NPS-AD Cohort, N=876\""},
    "876": {"literature": COMPASS,
            "note": "the second cohort's donors in that same atlas, which is why 2,058 is not a "
                    "ROSMAP figure"},
}

EDITS = [
    (5,
     "Ageing cohorts estimate cognitive resilience as the residual of cognition on pathology, a "
     "measure also applied to the rate of decline",
     "Ageing cohorts quantify cognitive resilience as the part of cognition that pathology does "
     "not account for, most often as a regression residual and in one case by quantile matching, "
     "and both constructions are also applied to the rate of decline"),
    (50,
     "with a rescue in mice, years before this panel was measured",
     "with a partial rescue in mice, years before this panel was measured"),
    (66,
     "covering 2,058 donors under the same annotation tool",
     "covering 2,058 donors, of which 1,135 are ROSMAP and 876 come from a second cohort, under "
     "the same annotation tool"),
    (68,
     "with a rescue in mice years earlier",
     "with a partial rescue in mice years earlier"),
    (78,
     "its edges carrying five interaction families",
     "its edges carrying the database's four annotation classes and a fifth bin for the pairs it "
     "leaves uncharacterised"),
    (152,
     "which assigns each read to transcripts by matching exact subsequences of length 31 and then "
     "scoring the candidate alignments, against an index",
     "which places each read by matching exact subsequences of length 31, in the "
     "selective-alignment mode that scores the candidate alignments against an index"),
]

# The citation field to remove, named by the tag its instruction text carries. The record stays in
# the store because the Introduction still cites it.
DROP_FIELD = ("gabitto2024", "Its modal subclass is Sst Chodl, which reaches 72.1 percent in "
                             "prefrontal cortex alone")


def main() -> None:
    was_src = SOURCES.read_text()
    src = json.loads(was_src)
    src.update(NEW_SOURCES)
    SOURCES.write_text(json.dumps(src, indent=2, sort_keys=True) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True)
    if r.returncode:
        SOURCES.write_text(was_src)
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1200:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
        for at, old, new in EDITS:
            if raws[at].count(old) != 1:
                raise RuntimeError(f"para {at}: {old[:52]!r} occurs {raws[at].count(old)} times")
            doc.edit(at, old, new)
            print(f"  para {at:>3}: {new[:64]}...")

        tag, anchor = DROP_FIELD
        hits = [i for i, r_ in enumerate(raws) if anchor in r_]
        if len(hits) != 1:
            raise RuntimeError(f"the Sst Chodl sentence matched {hits}, expected one")
        at = hits[0]
        dropped = 0
        for sdt in list(doc.paras[at].iter(W + "sdt")):
            instr = "".join(t.text or "" for t in sdt.iter(W + "instrText"))
            if f"CITATION {tag} " in instr and "\\m" not in instr:
                prev = sdt.getprevious()
                if prev is not None and "".join(
                        t.text or "" for t in prev.iter(W + "t")) == " ":
                    prev.getparent().remove(prev)      # the space the field was inserted after
                sdt.getparent().remove(sdt)
                dropped += 1
        if dropped != 1:
            raise RuntimeError(f"removed {dropped} {tag} fields from para {at}, expected one")
        print(f"  para {at:>3}: the {tag} citation removed from a number this study computed")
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
