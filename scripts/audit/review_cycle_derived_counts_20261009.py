"""Write counts the 9 October review-cycle text quotes that no producer stores as a single value.

hes4_seaad_matched_positive: HES4 partial-association scores above zero over the three SEA-AD regions
(DFC, MTG, MEC) and the seven neuronal populations, for the ROSMAP-matched harmonized-composite estimand
in outputs/canonical/review_cycle_20261009/hes4/hes4_external.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/canonical/review_cycle_20261009/hes4/hes4_external.json"
OUT = ROOT / "outputs/canonical/review_cycle_20261009/derived_counts.json"
NEURONAL = ["CGE interneuron", "MGE interneuron", "LAMP5-LHX6 and Chandelier",
            "Deep-layer corticothalamic and 6b", "Deep-layer intratelencephalic",
            "Deep-layer near-projecting", "Upper-layer intratelencephalic"]


def main() -> None:
    seaad = json.loads(SRC.read_text())["seaad"]
    scores = [seaad[region]["b_rosmap_matched__harmonized_composite"][pop]["score"]
              for region in ("DFC", "MTG", "MEC") for pop in NEURONAL]
    OUT.write_text(json.dumps({
        "source": str(SRC.relative_to(ROOT)),
        "hes4_seaad_matched_positive": sum(s > 0 for s in scores),
        "hes4_seaad_matched_total": len(scores),
    }, indent=1) + "\n")
    print(OUT.relative_to(ROOT), sum(s > 0 for s in scores), len(scores))


if __name__ == "__main__":
    main()
