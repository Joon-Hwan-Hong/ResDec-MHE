"""Append-only JSON manifest for the resilience operationalization output tree.

Each method or orchestrator that produces an output (CSV or PNG) appends a
record describing the file. Tier-D consumers query the manifest to enumerate
inputs without walking the output tree. The is_stale staleness check enables
resume-after-crash logic by comparing config_hash (sha256 of the method's
config dict) against a re-computed hash at re-run time.

Concurrency: append_record and extend_records use filelock.FileLock for
NFS-safe locking on a sibling .lock file. tmp-write + os.replace gives
atomic publication: a crash between write and rename leaves the manifest
unchanged.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filelock import FileLock


@dataclass(frozen=True)
class ManifestRecord:
    """One entry in the manifest, produced after an output file is written."""

    # Required
    tier: str
    method: str
    file_type: str
    path: str
    config_hash: str
    produced_at: str
    git_sha: str
    # Optional
    splitter: str | None = None
    model_target: str | None = None
    size_bytes: int | None = None
    row_count: int | None = None
    runtime_sec: float | None = None
    deps: dict[str, str] = field(default_factory=dict)
    lit_citations: list[dict[str, str]] = field(default_factory=list)


def config_hash_of(config: dict[str, Any]) -> str:
    """Stable 16-hex-char sha256 of the config dict; insensitive to key order.

    Non-JSON-serializable values are coerced via ``default=str``. Two configs
    that differ only in object type but stringify to the same value will
    therefore collide (e.g. ``Path("a")`` and ``"a"`` produce identical hashes,
    as do ``np.int64(1)`` and ``int(1)``). Pass primitive types when the config
    will be hashed, or the comparison may be falsely "stale-equal".
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _read_manifest(path: Path) -> dict[str, Any]:
    """Read the manifest JSON; return empty-shell dict when the file is missing."""
    if not path.is_file():
        return {"records": []}
    return json.loads(path.read_text())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write payload to path via tmp-rename atomic publication.

    On any failure between tmp-write and os.replace, the tmp file is removed so
    stale ``.tmp`` artifacts don't accumulate next to the manifest.
    """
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


def append_record(manifest_path: Path, record: ManifestRecord) -> None:
    """Append one record under filelock-protected critical section.

    Raises ``json.JSONDecodeError`` if the manifest exists but is corrupted —
    callers should NOT catch this. The corrupt content is preserved on disk
    so it can be diagnosed manually.
    """
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    with FileLock(str(lock_path), timeout=30):
        data = _read_manifest(manifest_path)
        data["records"].append(dataclasses.asdict(record))
        _atomic_write_json(manifest_path, data)


def extend_records(manifest_path: Path, records: list[ManifestRecord]) -> None:
    """Append many records under a single lock acquisition (batch op).

    Raises ``json.JSONDecodeError`` on corrupt manifest (see ``append_record``).
    """
    if not records:
        return
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    with FileLock(str(lock_path), timeout=30):
        data = _read_manifest(manifest_path)
        data["records"].extend(dataclasses.asdict(r) for r in records)
        _atomic_write_json(manifest_path, data)


def query(manifest_path: Path, **filters: Any) -> list[dict[str, Any]]:
    """Return records matching every (key, value) in filters; insertion order preserved.

    Treats missing manifest as empty; raises ``json.JSONDecodeError`` on corrupt
    manifest.
    """
    data = _read_manifest(manifest_path)
    return [
        rec for rec in data["records"]
        if all(rec.get(k) == v for k, v in filters.items())
    ]


def is_stale(manifest_path: Path, output_path: Path, config_hash: str) -> bool:
    """True if no manifest record matches output_path or its config_hash differs.

    Treats missing manifest as stale (caller produces output cleanly); treats
    corrupt manifest as a programmer error (re-raises ``json.JSONDecodeError``
    from ``query``). The asymmetry is deliberate: missing means "fresh start",
    corrupt means "something went wrong and needs human eyes".
    """
    matches = query(manifest_path, path=str(output_path))
    if not matches:
        return True
    return matches[-1].get("config_hash") != config_hash
