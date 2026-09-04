"""Correct the premise the clinical result was built on, because it is false in this cohort.

WHAT THE MANUSCRIPT SAID, twice. The Results: "we restricted to donors at Braak stage IV to VI,
where pathology alone no longer distinguishes outcome". The Discussion: "The clinical question was
asked at Braak stage IV to VI, where pathology alone stops separating outcome." Neither carried a
citation or a measurement. The clinical arm did test what age, sex and education carry in that
stratum, and correctly reported that they carry nothing, but it never asked the same question of
the neuropathology that defines the stratum.

WHAT THE DATA SAY. Measured on the same 209 donors the serum analysis uses, by
scripts/audit/pathology_discrimination_in_stratum.py:

    tangles   AUC 0.7691   95% CI 0.6980 to 0.8360   p 4.97e-09
    braaksc   AUC 0.7150   95% CI 0.6502 to 0.7736   p 1.15e-07
    gpath     AUC 0.7124   95% CI 0.6358 to 0.7878   p 3.93e-06
    serum metabolome, the manuscript's own headline on these donors        0.6415

Neuropathology separates outcome inside that stratum better than the serum metabolome does. The
premise is false, and it was doing rhetorical work: it made 0.6415 read as filling a vacuum.

The published literature agrees with the data rather than with the sentence. Nelson et al. 2012:
"the severity of cognitive impairment correlates best with the burden of neocortical neurofibrillary
tangles." Abner et al. 2011: "There is no documented example of truly end-stage neurofibrillary
pathology coexisting with intact cognition."

WHAT REPLACES IT, and this is a better claim rather than a weaker one. The restriction is stated as
what it is, a stratum in which every donor carries advanced tangle pathology. The tangle result is
reported beside the serum result. The serum measurement is then positioned on the ground it
actually holds: it is taken from a living donor, years before the tangle count exists. That is the
claim the ante-mortem arm was built to make, and it does not need a vacuum to stand in.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_stratum_premise_correction.py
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

ART = "outputs/canonical/cogn_residual/pathology_discrimination_in_stratum.json"
NEW_SOURCES = {
    "0.7691": {"artifact": ART, "key": ["per_measure", "tangles", "auc"],
               "note": "tangle density separating death with dementia from death cognitively "
                       "normal inside the Braak IV-VI serum stratum, against the serum "
                       "metabolome's 0.6415 on the same donors"},
    "209": {"artifact": ART, "key": ["n"],
            "note": "donors in that stratum, 156 who died with dementia and 53 cognitively "
                    "normal, matching the clinical arm's own record"},
}

EDITS = [
    (52,
     "we restricted to donors at Braak stage IV to VI, where pathology alone no longer "
     "distinguishes outcome.",
     "we restricted to donors at Braak stage IV to VI, so that every donor carried advanced "
     "tangle pathology. Neuropathology still separated outcome there, tangle density reaching an "
     "area under the curve of 0.7691 across those 209 donors, so what a blood measurement offers "
     "in this stratum is availability before death."),
    (67,
     "The clinical question was asked at Braak stage IV to VI, where pathology alone stops "
     "separating outcome.",
     "The clinical question was asked at Braak stage IV to VI. Tangle density still separated "
     "outcome there, at an area under the curve of 0.7691, so what the serum measurement offered "
     "is a reading taken years before that count exists."),
]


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
                raise RuntimeError(f"para {at}: {old[:56]!r} occurs {raws[at].count(old)} times")
            doc.edit(at, old, new)
            print(f"  para {at:>3}: the premise replaced by what the stratum actually shows")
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
