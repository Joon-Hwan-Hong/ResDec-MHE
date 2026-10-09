"""Publish the 9 October review-cycle caption corrections in the live contract as editorial overrides.

Corrections are [old, new] spans per contract record, read from a reviewed JSON file. Each applies to
the record's current published caption; an existing `caption_editorial_override` keeps its original
`source_text` and gains the new published text, so the rendered caption stays the source. Plates and
every other field are unchanged. --dry-run prints the corrected captions; --apply backs up the contract
and writes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "scripts/manuscript/figures/publication_contract.json"
BACKUP_DIR = ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/caption_corrections"
REASON = ("Review cycle of 9 October 2026 (docs/reviews/review_20261008_round3/checked_captions.json and checked_captions6.json): "
          "wording verified against the figures and their source data; plate unchanged.")
CAP = 260


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def corrected(contract: dict, corrections: dict) -> dict:
    records = {r["key"]: r for r in contract["figures"]}
    for key, pairs in corrections.items():
        record = records[key]
        override = record.get("caption_editorial_override")
        published = record["caption"]
        if override and override["published_text"] != published:
            raise ValueError(f"{key}: published caption differs from its override record")
        for old, new in pairs:
            if published.count(old) != 1:
                raise ValueError(f"{key}: correction span matches {published.count(old)} times: {old[:60]!r}")
            published = published.replace(old, new)
        if len(published.split()) > CAP:
            raise ValueError(f"{key}: corrected caption exceeds {CAP} words")
        source = override["source_text"] if override else record["caption"]
        reasons = [override["reason"], REASON] if override else [REASON]
        record["caption_editorial_override"] = {"source_text": source, "source_text_sha256": sha(source),
                                                "published_text": published, "published_text_sha256": sha(published),
                                                "reason": " ".join(reasons)}
        record["caption"] = published
    return contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrections", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    corrections = json.loads(args.corrections.read_text())
    before = CONTRACT.read_bytes()
    contract = corrected(json.loads(before), corrections)
    for key in corrections:
        record = next(r for r in contract["figures"] if r["key"] == key)
        print(f"{key} ({len(record['caption'].split())} words)")
    if args.apply:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        backup = BACKUP_DIR / f"publication_contract.{hashlib.sha256(before).hexdigest()[:16]}.json"
        backup.write_bytes(before)
        CONTRACT.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n")
        print(f"backup {backup.relative_to(ROOT)}; wrote {CONTRACT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
