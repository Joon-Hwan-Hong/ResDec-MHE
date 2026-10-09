"""Publish reviewed caption corrections in the live 8 October b contract as editorial overrides.

The rendered caption stays the source text; each corrected caption is published through
``caption_editorial_override`` with both hashes and a reason, which framework_portfolio checks on
every build. Plates, sources and every other record field are unchanged. --dry-run prints the
corrected captions; --apply backs up the contract beside the 8 October b archive and writes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "scripts/manuscript/figures/publication_contract.json"
BACKUP_DIR = ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/caption_corrections"
REASON = "Fidelity review of 8 October 2026: wording corrected against the source artifacts; plate unchanged."
CORRECTIONS = {
    "figure2": [
        ("D) Every model reading of each rating, grouped by the rating scored.",
         "D) Every model reading, grouped by the rating scored."),
        ("Cognition models were trained on cognition and adjusted models on pathology-adjusted cognition;",
         "Adjusted models were trained on pathology-adjusted cognition;"),
        ("Open circles are staging references, the Spearman ρ of each rating with −Braak stage and −CERAD score "
         "(0.5478 and 0.5418 for −CDR).",
         "Open circles are staging references, each rating's Spearman ρ with −Braak stage and −CERAD score "
         "(0.5478 and 0.5418 for −CDR), near zero against the staging-adjusted rating by construction."),
    ],
    "figure4": [("The pathology-adjusted target uses a separately trained neural-only model.",
                 "Each target uses its own neural-only blood encoder, with no tabular base.")],
    "figure3": [("input source and log nucleus count (515 donors; no interval)",
                 "input source and log(1 + nucleus count) (515 donors; no interval)")],
    "supplementary3": [
        ("in the 445 donors below that count, while 71 multiregion donors keep unplanted nucleus inputs",
         "in the 366 carrying donors below that count, while the 71 multiregion donors at or above it keep "
         "unplanted nucleus inputs"),
        ("and the ordinate standardizes each readout within its planted population.",
         "and the ordinate standardizes recovery against the other fifteen populations' shifts."),
        ("on each gene's nonzero donor support.", "over each gene's nonzero donors."),
        ("in the SST-enriched group or in astrocytes in 516 donors.", "in the SST-enriched group or astrocytes in 516 donors."),
        ("The right column is the regional mean, with markers for cell class.",
         "The right column gives regional means and cell-class markers."),
    ],
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def corrected(contract: dict) -> dict:
    records = {r["key"]: r for r in contract["figures"]}
    for key, pairs in CORRECTIONS.items():
        record = records[key]
        override = record.get("caption_editorial_override")
        source = override["source_text"] if override else record["caption"]
        published = source
        for old, new in pairs:
            if published.count(old) != 1:
                raise ValueError(f"{key}: correction span matches {published.count(old)} times: {old[:60]!r}")
            published = published.replace(old, new)
        if override and override["published_text"] == published:
            continue  # applied earlier
        if override:
            raise ValueError(f"{key} carries a different editorial override")
        if len(published.split()) > 260:
            raise ValueError(f"{key}: corrected caption exceeds 260 words")
        record["caption_editorial_override"] = {"source_text": source, "source_text_sha256": sha(source),
                                                "published_text": published, "published_text_sha256": sha(published),
                                                "reason": REASON}
        record["caption"] = published
    return contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    before = CONTRACT.read_bytes()
    contract = corrected(json.loads(before))
    for key in CORRECTIONS:
        record = next(r for r in contract["figures"] if r["key"] == key)
        print(f"{key} ({len(record['caption'].split())} words)\n{record['caption']}\n")
    if args.apply:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        backup = BACKUP_DIR / f"publication_contract.{hashlib.sha256(before).hexdigest()[:16]}.json"
        backup.write_bytes(before)
        CONTRACT.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n")
        print(f"backup {backup.relative_to(ROOT)}; wrote {CONTRACT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
