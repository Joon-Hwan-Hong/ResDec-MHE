"""One-time script: normalise every ``produced_at`` field in manifest.json
to ISO 8601 UTC.

Earlier ``populate_manifest.py`` wrote ``produced_at = str(path.stat().st_mtime)``
(a Unix-timestamp float as string) for Tier-A/B records, while the Tier-C
extract scripts wrote ISO-8601 UTC strings. This script reads the manifest,
detects Unix-timestamp records (purely-numeric strings), converts them in
place, and writes the manifest back via the manifest module's atomic-write
path.

Idempotent: ISO-8601 records are left alone.

Usage::

    PYTHONPATH=<worktree-root> \\
    uv run python scripts/resdec_mhe/resilience_ops/normalize_manifest_timestamps.py \\
        --manifest-path outputs/canonical/cogn_residual/resilience_operationalization/manifest.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.manifest import _atomic_write_json  # noqa: E402


def _looks_unix_timestamp(s: str) -> bool:
    """True if ``s`` parses as a float and is within plausible Unix-time range.

    Unix timestamps for the project epoch are in [1.7e9, 1.9e9] (years
    2023-2030). A naive try/except float catches both ``"1746731579.123"``
    style strings AND the rare integer-string forms.
    """
    try:
        v = float(s)
    except (TypeError, ValueError):
        return False
    return 1_500_000_000.0 <= v <= 2_500_000_000.0


def _to_iso(unix_str: str) -> str:
    return datetime.datetime.fromtimestamp(
        float(unix_str), tz=datetime.timezone.utc,
    ).isoformat()


def normalize(manifest_path: Path) -> tuple[int, int]:
    """In-place normalise; returns (n_converted, n_kept)."""
    data = json.loads(manifest_path.read_text())
    records = data.get("records", [])
    n_converted = 0
    n_kept = 0
    for rec in records:
        ts = rec.get("produced_at", "")
        if isinstance(ts, str) and _looks_unix_timestamp(ts):
            rec["produced_at"] = _to_iso(ts)
            n_converted += 1
        else:
            n_kept += 1
    _atomic_write_json(manifest_path, data)
    return n_converted, n_kept


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--manifest-path",
        type=Path,
        default=_ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/manifest.json",
    )
    args = p.parse_args()
    if not args.manifest_path.is_file():
        print(f"manifest not found: {args.manifest_path}", file=sys.stderr)
        return 1
    n_converted, n_kept = normalize(args.manifest_path)
    print(
        f"Normalised {n_converted} Unix-timestamp produced_at fields to ISO 8601; "
        f"kept {n_kept} already-ISO records unchanged.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
