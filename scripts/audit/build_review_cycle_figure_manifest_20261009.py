"""Write the Word figure manifest for the 9 October review-cycle promotion.

One record per promoted plate (Figures 2 to 6, Supplementary Figures 1 to 6): the contract record
key, the promoted PNG and its hash, the master's caption paragraph (found by its "Figure N |" or
"Supplementary Figure N |" prefix, which must occur exactly once), the image paragraph (the one
before it, which must hold an image) and the published caption of the live contract. Figure 1 is
author-owned and has no record. Reads the master; writes only ``--out``.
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
CANON = ROOT / "outputs/canonical/manuscript_figures"
CONTRACT = ROOT / "scripts/manuscript/figures/publication_contract.json"
VERSION = "2026-10-09-review-cycle"
BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    contract = json.loads(CONTRACT.read_text())
    if contract.get("version") != VERSION:
        raise SystemExit(f"The live publication contract is not the {VERSION} contract")
    doc = Docx(MASTER)
    texts = ["".join(t.text or "" for t in p.iter(W + "t")).strip() for p in doc.paras]
    records = []
    for record in contract["figures"]:
        if record.get("renderer") != "reader_revision_20261009.py":
            continue  # Figure 1
        number = record["display_number"]
        supplementary = record["key"].startswith("supplementary")
        prefix = f"Supplementary Figure {number} |" if supplementary else f"Figure {number} |"
        if not record["caption"].startswith(prefix):
            raise SystemExit(f"{record['key']}: caption does not open with {prefix!r}")
        hits = [i for i, text in enumerate(texts) if text.startswith(prefix)]
        if len(hits) != 1:
            raise SystemExit(f"{prefix!r} opens {len(hits)} master paragraphs")
        caption_index = hits[0]
        image = caption_index - 1
        if next(doc.paras[image].iter(BLIP), None) is None:
            raise SystemExit(f"[{image}] before {prefix!r} holds no image")
        path = CANON / (f"supplementary/figure_S{number}.png" if supplementary else f"figure{number}.png")
        records.append({"key": record["key"], "path": str(path.relative_to(ROOT)), "sha256": sha(path),
                        "image_paragraph": image, "caption_paragraph": caption_index, "caption": record["caption"]})
    if len(records) != 11:
        raise SystemExit(f"Expected 11 promoted figures, found {len(records)}")
    return {"master_sha256": sha(MASTER), "contract_sha256": sha(CONTRACT), "figures": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    for r in manifest["figures"]:
        print(r["key"], r["image_paragraph"], r["caption_paragraph"], len(r["caption"].split()), r["sha256"][:12])


if __name__ == "__main__":
    main()
