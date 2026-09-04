"""Put the figures on two attribution claims the Results already make without them.

FINDING 3.11, paragraph 38. The cross-cohort attribution result was stated as "positive in every
region and method at more than double the next population's margin" with nothing to check. It is 30
of 30 region-method cells at a mean margin of 0.0588 against 0.0285 for the next population, and its
abundance control clears at Spearman 0.0882. This is the paper's most concrete external attribution
number and it was sitting in an artifact.

FINDING A.3, paragraph 30. The sentence says the pairing stayed in the leaderboard in every
resample, which is an inclusion frequency of 1.0000, and contrasts it with "a lower average
elsewhere", which is the 0.8715 roster mean. Both make an existing sentence checkable at the cost of
six words.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_transport_and_stability_numbers.py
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
TR = "outputs/canonical/interpretability/whole_model/transport_per_celltype_contribution.json"
ST = "outputs/canonical/interpretability/captum_stability_bootstrap.json"
DER = "docs/manuscript/derived_numbers.json"

NEW_SOURCES = {
    "30": {"artifact": TR, "key": ["per_cell_type", "0", "n_positive"],
           "note": "region-method cells in which the leading population's cross-cohort "
                   "attribution contribution is positive, of thirty"},
    "0.0588": {"artifact": TR, "key": ["per_cell_type", "0", "mean_contribution"],
               "note": "its mean contribution across those cells"},
    "0.0285": {"artifact": TR, "key": ["per_cell_type", "1", "mean_contribution"],
               "note": "the same for the next population, which is what 'more than double' is "
                       "measured against"},
    "0.0882": {"artifact": TR, "key": ["spearman_contribution_vs_abundance", "rho"],
               "note": "contribution against abundance across cell types, the control on that "
                       "ordering"},
    "0.7452": {"artifact": TR, "key": ["spearman_contribution_vs_abundance", "p"],
               "note": "two-sided p of that control"},
    "1.0000": {"artifact": ST,
               "key": ["per_cell_type", "30", "top_genes", "1", "inclusion_frequency"],
               "note": "share of bootstrap resamples keeping this population's pairing with SCN3B "
                       "in its leaderboard"},
    "0.8715": {"artifact": DER, "key": ["attribution_stability", "roster_mean", "value"],
               "note": "mean inclusion frequency of each cell type's leaderboard, over 31 types"},
}

EDITS = [
    (38,
     "positive in every region and method at more than double the next population's margin, and "
     "independent of abundance under the deployed zero reference (",
     "positive in all 30 region-method cells at a mean margin of 0.0588 against 0.0285 for the "
     "next population, and independent of abundance at Spearman 0.0882 and p 0.7452 under the "
     "deployed zero reference ("),
    # SCN3B is its own italic run, so the match starts AFTER it and stays inside one format.
    (30,
     " in its leaderboard in every resample, as it did the next eight pairings, against a lower "
     "average elsewhere.",
     " in its leaderboard in every resample, at an inclusion frequency of 1.0000, as it did the "
     "next eight pairings, against a roster mean of 0.8715."),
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
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1800:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: {old[:52]}...")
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
