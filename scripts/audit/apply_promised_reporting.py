"""Two numbers the Methods promised to report and the Results never gave.

THE FITTED DEMOGRAPHIC BASELINE IS A BELOW-CHANCE NOISE FIT AND THE PAPER DID NOT SAY SO.
Methods: "against a fitted baseline of age, sex and education whose own performance is reported,
so that no increment is quoted over a baseline carrying nothing." The Results reported the three
variables SINGLY, at 0.4647, 0.4946 and 0.5383. The joint fit is the thing the sentence promises
and it sits in `clinical_discrimination_resilient.json` under "age + sex + education" at AUC
0.4502, interval 0.3601 to 0.5432, with the file's own `baseline_is_a_noise_fit` set true.

This is the project's own rule about a baseline that carries no signal, and the paper is on the
right side of it: every clinical figure is quoted against chance and none against this baseline.
Reporting the joint fit is what lets a reader see that, rather than take it on trust.

THE MULTIPLICITY CORRECTION WAS PROMISED AND NOT REPORTED. Methods: "with Bonferroni reported
beside it, with both corrected and uncorrected values given." The Results gave one range,
1.56 x 10-5 to 0.00160, which `baseline_fdr_correction.json` shows is the UNCORRECTED Stouffer
range. That file also carries `bh_q_value` and `bonferroni_significant` per baseline: all 22 clear
both, at a Bonferroni threshold of 0.00227 and a BH q range topping out at the same 0.00160.
Reporting the outcome costs one clause and answers the first question a reader asks of a
twenty-two-way comparison.

THE MATCH AVOIDS "1.56 x 10-5", whose exponent is a superscript run of its own, so `doc.edit`
would refuse the span.

RUN: .venv/bin/python scripts/audit/apply_promised_reporting.py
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

CLIN = "outputs/canonical/cogn_residual/clinical_discrimination_resilient.json"

NEW_SOURCES = {
    "0.4502": {"artifact": CLIN, "key": ["age + sex + education", "auc"],
               "note": "the fitted demographic baseline in the high-pathology stratum"},
    "0.3601": {"artifact": CLIN, "key": ["age + sex + education", "ci95", "0"],
               "note": "lower bound on that baseline"},
    "0.5432": {"artifact": CLIN, "key": ["age + sex + education", "ci95", "1"],
               "note": "upper bound on that baseline"},
    "0.00227": {
        "artifact": "outputs/canonical/interpretability/baseline_fdr_correction.json",
        "key": ["bonferroni_threshold"],
        "note": "Bonferroni threshold across the twenty-two baselines at a 0.05 family rate",
    },
}

EDITS = [
    ("To ask whether any of these associations supports a decision",
     "Demographic variables carried nothing in the same group, at areas under the curve of "
     "0.4647, 0.4946 and 0.5383, none reaching significance.",
     "Demographic variables carried nothing in the same group, at areas under the curve of "
     "0.4647, 0.4946 and 0.5383 taken singly and none reaching significance, and a model fitted "
     "on all three reached 0.4502 with an interval of 0.3601 to 0.5432, which sits below chance. "
     "Every figure below is therefore quoted against chance and none against that baseline."),

    ("Twenty-two established regression methods were run",
     "and subtracting the premium from each margin leaves all twenty-two positive.",
     "uncorrected, and all twenty-two cleared both Benjamini-Hochberg and Bonferroni at a "
     "threshold of 0.00227, while subtracting the premium from each margin leaves all "
     "twenty-two positive."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:64]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
