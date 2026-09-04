"""Put three claims on the roster and the class they are actually about.

FINDING 5.10, paragraph 49. The Results claim VGF correlates with the removal ordering no better
than chance and give no number. The number that existed was Spearman 0.2674 at p 0.1775 over the
27 cell types both artifacts score, and 15 of the 31 in the removal ordering hold no nucleus in the
median donor. On the 16 present, the roster every other per-cell-type claim in this paper uses, it
is 0.0471 at p 0.8626. That is both the honest roster and the one that supports the claim.

FINDING 7.3, paragraph 78. "Describes glia far better than neurons" carried no number. The
aggregate on record, 0.932, puts Vascular at 0.5446 and Fibroblast at 1.0000 on the glial side and
neither is glia; glia alone is 0.9955 against 0.6593 for the nine neuronal superclusters. Deep-layer
near-projecting travels with it at 0.9772, because a class split stated without its exception is a
partition the table does not support.

FINDING 3.11, paragraph 37. The first sentence reports the deployed zero reference and carries the
Fig. 4C callout; the panel draws the donor-mean reference, whose number is in the second sentence.
The callout is a field and cannot be moved by a text edit, so both sentences now name their own
reference and the second says which one the panel draws.

ROLLBACK. export_ris and the ledger run inside save(), so a refusal there can leave references.ris
ahead of the document. Both it and number_sources.json are restored.

RUN: .venv/bin/python scripts/audit/apply_roster_and_purity_numbers.py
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
DER = "docs/manuscript/derived_numbers.json"

NEW_SOURCES = {
    "0.0471": {"artifact": DER,
               "key": ["vgf_against_removal", "present_roster", "spearman", "value"],
               "note": "VGF's per-cell-type signal against the ablation cost, over the 16 cell "
                       "types present in the median donor"},
    "0.8626": {"artifact": DER, "key": ["vgf_against_removal", "present_roster", "p", "value"],
               "note": "two-sided p of that Spearman"},
    "99.56": {"artifact": DER, "key": ["label_purity_by_class", "glia", "mean_purity_percent", "value"],
              "note": "mean SEA-AD subclass purity over the five glial superclusters"},
    "65.93": {"artifact": DER, "key": ["label_purity_by_class", "neuron", "mean_purity_percent", "value"],
              "note": "mean SEA-AD subclass purity over the nine neuronal superclusters"},
    "97.72": {"artifact": DER,
              "key": ["label_purity_by_class", "neuron_exception", "purity_percent", "value"],
              "note": "the one neuronal supercluster whose purity sits in the glial range"},
}

EDITS = [
    (49,
     "It is independent of the model's own substrate, correlating with the removal ordering no "
     "better than chance, and the CGE interneuron population that sits near the bottom of that "
     "ordering sits second on VGF.",
     "It is independent of the model's own substrate, correlating with the removal ordering at "
     "Spearman 0.0471 across the sixteen cell types present in the median donor, at p 0.8626. The "
     "CGE interneuron population sits fourteenth of those sixteen on removal and second on VGF."),
    (78,
     "By that measure the vocabulary describes glia far better than neurons, and the sparse ",
     "By that measure the vocabulary describes glia at a mean of 99.56 percent across its five "
     "superclusters, against 65.93 percent across the nine neuronal ones, and deep-layer "
     "near-projecting neurons are the exception at 97.72 percent. The sparse "),
    (37,
     "and independent of abundance (",
     "and independent of abundance under the deployed zero reference ("),
    (37,
     "since under a donor-mean reference it fell to 0.0109 and held in a minority of regions.",
     "since under the donor-mean reference, which is what the panel draws, it fell to 0.0109 and "
     "held in a minority of regions."),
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
        raise RuntimeError(f"ledger rebuild failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    print(f"  ledger rebuilt with {len(NEW_SOURCES)} new declarations")

    doc = Docx(DOC)
    try:
        for para, old, new in EDITS:
            doc.edit(para, old, new)
            print(f"  para {para}: {old[:56]}...")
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
