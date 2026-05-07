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
    """Stable 16-hex-char sha256 of the config dict; insensitive to key order."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _read_manifest(path: Path) -> dict[str, Any]:
    """Read the manifest JSON; return empty-shell dict when the file is missing."""
    if not path.is_file():
        return {"records": []}
    return json.loads(path.read_text())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write payload to path via tmp-rename atomic publication."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(path))


def append_record(manifest_path: Path, record: ManifestRecord) -> None:
    """Append one record under filelock-protected critical section."""
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    with FileLock(str(lock_path), timeout=30):
        data = _read_manifest(manifest_path)
        data["records"].append(dataclasses.asdict(record))
        _atomic_write_json(manifest_path, data)


def extend_records(manifest_path: Path, records: list[ManifestRecord]) -> None:
    """Append many records under a single lock acquisition (batch op)."""
    if not records:
        return
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    with FileLock(str(lock_path), timeout=30):
        data = _read_manifest(manifest_path)
        data["records"].extend(dataclasses.asdict(r) for r in records)
        _atomic_write_json(manifest_path, data)


def query(manifest_path: Path, **filters: Any) -> list[dict[str, Any]]:
    """Return records matching every (key, value) in filters; insertion order preserved."""
    data = _read_manifest(manifest_path)
    return [
        rec for rec in data["records"]
        if all(rec.get(k) == v for k, v in filters.items())
    ]


def is_stale(manifest_path: Path, output_path: Path, config_hash: str) -> bool:
    """True if no manifest record matches output_path or its config_hash differs."""
    matches = query(manifest_path, path=str(output_path))
    if not matches:
        return True
    return matches[-1].get("config_hash") != config_hash
