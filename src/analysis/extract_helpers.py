"""Shared helpers for the per-subject attention/readout extraction scripts.

The five Tier-C model-attention readout scripts (gene_attention_gate,
isab_attention, granular_cross_attention, region_attention, pma_attention)
share the same provenance-write + manifest-record-append + git-sha boilerplate.
Centralising it here:
  * removes per-script duplication (5x ~50 LOC each, ~250 LOC total).
  * pins a single canonical provenance.json + ManifestRecord schema (in
    particular: ``lit_citations`` is a list of dicts with keys
    ``{author, venue, title, id}`` — the same shape used by the rest of the
    resilience-operationalization tree).
  * pins ISO 8601 UTC for ``produced_at`` (matching the manifest contract).

These helpers are intentionally pure — no torch / numpy / OmegaConf imports —
so they can be imported by tests without dragging in the model + datamodule
stack.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any

from src.analysis.manifest import (
    ManifestRecord,
    append_record,
    config_hash_of,
)


def git_sha(root: Path) -> str:
    """Return ``git rev-parse HEAD`` for the given worktree root.

    Raises ``subprocess.CalledProcessError`` (caller can decide whether to
    swallow this — typically only useful for CI / read-only artefact runs).
    """
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(root),
    ).decode().strip()


def write_provenance(
    out_dir: Path,
    *,
    method: str,
    config: dict[str, Any],
    deps: dict[str, str],
    lit_citations: list[dict[str, str]],
    runtime_sec: float | None,
    produced_at: str,
    splitter: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write provenance.json into ``out_dir`` with the canonical schema.

    Args:
        out_dir: Output directory; provenance.json is written under it.
        method: Method name (matches ManifestRecord.method).
        config: Method-specific config dict (becomes the ``config`` key).
        deps: Dict of dependency name -> version (e.g. ``{"torch": "2.4.0"}``).
        lit_citations: List of citation dicts. Each entry must have keys
            ``{"author", "venue", "title", "id"}``; pass ``[]`` if none.
        runtime_sec: Wall-clock seconds for the run; ``None`` if not measured.
        produced_at: ISO 8601 UTC timestamp string. Pass the SAME value used
            for the manifest record so provenance + manifest agree.
        splitter: Optional splitter name. Tier-C readouts default to ``None``.
        extra: Optional dict merged into the provenance payload at the top
            level (used e.g. for region_attention's ``"note"`` field).
    """
    payload: dict[str, Any] = {
        "method": method,
        "splitter": splitter,
        "config": config,
        "deps": deps,
        "lit_citations": lit_citations,
        "produced_at": produced_at,
        "runtime_sec": runtime_sec,
    }
    if extra:
        payload.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "provenance.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def append_extraction_manifest_record(
    manifest_path: Path,
    *,
    tier: str,
    method: str,
    out_npz: Path,
    config: dict[str, Any],
    git_sha: str,
    produced_at: str,
    runtime_sec: float | None,
    deps: dict[str, str],
    lit_citations: list[dict[str, str]],
) -> None:
    """Append a ManifestRecord for an extraction NPZ output.

    Wraps :func:`src.analysis.manifest.append_record` with the canonical
    ManifestRecord schema for the Tier-C readouts. ``size_bytes`` is read
    from ``out_npz.stat()`` after the file is written; ``config_hash`` is
    derived from ``config`` via :func:`config_hash_of`.

    Args:
        manifest_path: Resilience-operationalization manifest.json path.
        tier: Tier slug — typically ``"model_attention_readouts"`` for these.
        method: Method name (e.g. ``"gene_attention_gate"``).
        out_npz: Path to the output NPZ that was just written.
        config: Method-specific config dict (hash basis).
        git_sha: Worktree git rev (full SHA) at the time of the run.
        produced_at: ISO 8601 UTC timestamp string.
        runtime_sec: Wall-clock seconds; ``None`` if not measured.
        deps: Dict of dependency name -> version.
        lit_citations: List of canonical-schema citation dicts.
    """
    record = ManifestRecord(
        tier=tier,
        method=method,
        file_type=out_npz.stem,
        path=str(out_npz),
        config_hash=config_hash_of(config),
        produced_at=produced_at,
        git_sha=git_sha,
        size_bytes=out_npz.stat().st_size if out_npz.is_file() else None,
        runtime_sec=runtime_sec,
        deps=dict(deps),
        lit_citations=list(lit_citations),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    append_record(manifest_path, record)


__all__ = [
    "git_sha",
    "write_provenance",
    "append_extraction_manifest_record",
    "ManifestRecord",
    "append_record",
    "config_hash_of",
    # Re-exported here as a single canonical-schema import surface for
    # downstream extract scripts.
    "dataclasses",
]
