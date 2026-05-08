"""One-shot helper to deduplicate the resilience-ops manifest in place.

Reads ``manifest.json``, deduplicates records by ``path`` keeping the entry
with the latest ``produced_at`` (ISO 8601 string sort, which is monotonic for
correctly formatted timestamps), and writes the manifest back atomically.

This complements ``populate_manifest.py`` for repos whose manifest grew via
historical append-only runs and now contains duplicates. Idempotent: running
twice yields the same result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


ROOT_OUT = _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
MANIFEST = ROOT_OUT / "manifest.json"


def _is_iso8601(timestamp: str) -> bool:
    """Return True iff ``timestamp`` parses as an ISO 8601 datetime."""
    if not timestamp:
        return False
    try:
        datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return False
    return True


def dedup_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one record per ``path``, keeping the latest ``produced_at``.

    Iteration order tracks the *earliest* occurrence of each path so the
    resulting list has stable ordering when the input is itself stable. Records
    whose ``produced_at`` does not parse as ISO 8601 are SKIPPED with a
    warning to stderr — keeping them risks corrupting the latest-wins
    comparison since string sort is only monotonic on correctly-formatted
    ISO strings.
    """
    first_index: dict[str, int] = {}
    chosen: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        path = rec.get("path")
        if path is None:
            continue
        produced_at = rec.get("produced_at") or ""
        if not _is_iso8601(produced_at):
            print(
                f"dedup: skipping record idx={idx} path={path!r} due to "
                f"non-ISO 8601 produced_at={produced_at!r}",
                file=sys.stderr,
            )
            continue
        if path not in chosen:
            chosen[path] = rec
            first_index[path] = idx
            continue
        existing_at = chosen[path].get("produced_at") or ""
        if produced_at >= existing_at:
            chosen[path] = rec
    # Preserve first-seen order for determinism.
    return [chosen[p] for p in sorted(chosen, key=lambda k: first_index[k])]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, default=str))
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def dedup_manifest(manifest: Path = MANIFEST) -> tuple[int, int]:
    """Dedup ``manifest`` in place; return ``(n_before, n_after)``."""
    data = json.loads(manifest.read_text())
    before = list(data.get("records", []))
    after = dedup_records(before)
    data["records"] = after
    _atomic_write_json(manifest, data)
    return len(before), len(after)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help=f"Path to manifest.json (default: {MANIFEST}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    before, after = dedup_manifest(args.manifest)
    removed = before - after
    print(
        f"dedup: {before} -> {after} records (removed {removed}) in {args.manifest}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
