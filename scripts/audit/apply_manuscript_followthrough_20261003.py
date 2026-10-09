"""Align temporal correlation labels and refresh Figure 5 in the Word master."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import WP, Docx, W, _text
from edit_gate import preview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    master = ROOT / "docs/manuscript/manuscript.docx"
    doc = Docx(master)
    texts = [_text(p) for p in doc.paras]
    index = next(i for i, text in enumerate(texts) if text.startswith("A second concern is"))
    caption = next(i for i, text in enumerate(texts) if text.startswith("Supplementary Table 4 |"))
    edits = [
        (index, "temporal Pearson correlation", "It ranked donors on the composite measured", "Its prediction correlated with the composite measured"),
        (index, "pathology-stratum Pearson correlation", "was ranked by the model's prediction within thirds", "was correlated with the model's prediction within thirds"),
        (caption, "tissue benchmark scope", "Every model run on the same folds, feature tensors and donors.", "Tissue-model baseline and architecture comparisons."),
    ]
    if not preview(doc, edits, master.parent / "number_ledger.json", ROOT):
        raise SystemExit("preview refused; master unchanged")
    figure_caption = next(i for i, text in enumerate(texts) if text.startswith("Figure 5 |"))
    image_index = figure_caption - 1
    if not doc.paras[image_index].findall(".//" + W + "drawing"):
        raise SystemExit("Figure 5 has no adjacent image paragraph; master unchanged")
    extent = doc.paras[image_index].find(".//" + WP + "extent")
    width_in = int(extent.get("cx")) / 914400
    source = ROOT / "outputs/canonical/manuscript_figures/figure5.png"
    if not source.is_file():
        raise SystemExit("rendered Figure 5 missing; master unchanged")
    print("Figure 5 media replacement", image_index, source, "width", width_in)
    if args.dry_run:
        print("Dry run complete; master unchanged.")
        return
    for paragraph, _, old, new in edits:
        doc.edit(paragraph, old, new)
    doc.insert_image(image_index, source, width_in=width_in, name="Figure 5")
    doc.save()
    print("Saved", master)


if __name__ == "__main__":
    main()
