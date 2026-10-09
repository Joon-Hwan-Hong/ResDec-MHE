"""Write the Word figure manifest for the 8 October meta-review revision from the promoted figures.

Each record names the promoted plate, its hash, the master's image and caption paragraphs (indices
before the composer's moves) and the published caption of the live publication contract. Figure 1
keeps its current image and caption. This script edits nothing else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W  # noqa: E402

MASTER = ROOT / "docs/manuscript/manuscript.docx"
CANON = "outputs/canonical/manuscript_figures"
CONTRACT = ROOT / "scripts/manuscript/figures/publication_contract.json"
# display stem: (route key, image paragraph, caption paragraph, current caption prefix in the master)
SLOTS = {
    "figure2": ("figure3", 45, 46, "Figure 3 |"),
    "figure3": ("figure2", 37, 38, "Figure 2 |"),
    "figure4": ("figure4", 51, 52, "Figure 4 |"),
    "figure5": ("figure5", 58, 59, "Figure 5 |"),
    "figure6": ("figure6", 67, 68, "Figure 6 |"),
    "supplementary/figure_S1": ("supplementary4", 182, 183, "Supplementary Figure 1 |"),
    "supplementary/figure_S2": ("supplementary2", 184, 185, "Supplementary Figure 2 |"),
    "supplementary/figure_S3": ("supplementary3", 186, 187, "Supplementary Figure 3 |"),
    "supplementary/figure_S4": ("supplementary8", 188, 189, "Supplementary Figure 4 |"),
    "supplementary/figure_S5": ("supplementary10", 190, 191, "Supplementary Figure 5 |"),
    "supplementary/figure_S6": ("supplementary7", 192, 193, "Supplementary Figure 6 |"),
}
BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads(CONTRACT.read_text())
    # The 9 October review-cycle promotion keeps the 8 October (b) display numbering and routes.
    if contract.get("version") not in ("2026-10-08b-meta-review", "2026-10-09-review-cycle"):
        raise SystemExit("The live publication contract is not the 8 October b (or 9 October review-cycle) contract")
    captions = {r["family_key"] if r["key"].startswith("figure") else r["key"]: r["caption"] for r in contract["figures"]}
    doc = Docx(MASTER)
    records = []
    for stem, (route, image, caption_index, prefix) in SLOTS.items():
        text = "".join(t.text or "" for t in doc.paras[caption_index].iter(W + "t")).strip()
        if not text.startswith(prefix):
            raise SystemExit(f"[{caption_index}] expected {prefix!r}, found {text[:40]!r}")
        if next(doc.paras[image].iter(BLIP), None) is None:
            raise SystemExit(f"[{image}] holds no image")
        caption = captions[route]
        number = stem.rsplit("figure", 1)[1].lstrip("_")
        expected = f"Supplementary Figure {number[1:]} |" if number.startswith("S") else f"Figure {number} |"
        if not caption.startswith(expected):
            raise SystemExit(f"{route}: caption does not open with {expected!r}")
        path = ROOT / CANON / f"{stem}.png"
        records.append({"key": Path(stem).name, "route": route, "path": str(path.relative_to(ROOT)),
                        "sha256": sha(path), "image_paragraph": image, "caption_paragraph": caption_index,
                        "caption": caption})
    args.out.write_text(json.dumps({"master_sha256": sha(MASTER), "contract_sha256": sha(CONTRACT),
                                    "figures": records}, indent=1, ensure_ascii=False) + "\n")
    for r in records:
        print(r["key"], r["image_paragraph"], r["caption_paragraph"], len(r["caption"].split()))


if __name__ == "__main__":
    main()
