"""Walk resilience_operationalization output tree (CSV + PNG) and populate
manifest.json via batched extend_records under a single filelock.

config_hash is read from each output's co-located provenance.json (per the
manifest contract — file-byte hashing would be tautological since the byte
content is what defines staleness against the config dict). Provenance is
cached per-directory to avoid repeated reads when many outputs share a parent.

row_count is computed via a subprocess wc -l call rather than reading the
file into memory, so large CSVs (e.g., the per-(CT, gene) tables that can
reach ~150K rows) don't OOM the populate step.
"""
from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.manifest import (  # noqa: E402
    ManifestRecord,
    config_hash_of,
    extend_records,
)


ROOT_OUT = _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
MANIFEST = ROOT_OUT / "manifest.json"


def _git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=_ROOT,
    ).decode().strip()


def _row_count(path: Path) -> int | None:
    """Memory-efficient line count via wc -l. Returns None for non-CSV outputs."""
    if path.suffix != ".csv":
        return None
    try:
        out = subprocess.check_output(["wc", "-l", str(path)]).decode()
        return max(int(out.split()[0]) - 1, 0)  # exclude header
    except Exception:
        return None


def _record_for(path: Path, git_sha: str, prov_cache: dict[Path, dict]) -> ManifestRecord:
    rel = path.relative_to(ROOT_OUT)
    parts = rel.parts
    tier = parts[0]

    prov_path = path.parent / "provenance.json"
    if prov_path in prov_cache:
        prov = prov_cache[prov_path]
    elif prov_path.is_file():
        prov = json.loads(prov_path.read_text())
        prov_cache[prov_path] = prov
    else:
        prov = {}

    config_hash = (
        config_hash_of(prov.get("config", {})) if prov else "no_provenance"
    )

    splitter = None
    model_target = None
    method = None
    if tier == "subject_definition_recontrast":
        # subject_definition_recontrast/{splitter}/{model}/{method}/[sub_output]/file.csv
        if len(parts) >= 4:
            splitter = parts[1]
            model_target = parts[2]
            method = parts[3]
    elif len(parts) > 2:
        method = parts[1]

    return ManifestRecord(
        tier=tier,
        splitter=splitter,
        model_target=model_target,
        method=method,
        file_type=path.stem,
        path=str(path),
        size_bytes=path.stat().st_size,
        row_count=_row_count(path),
        produced_at=datetime.datetime.fromtimestamp(
            path.stat().st_mtime, tz=datetime.timezone.utc,
        ).isoformat(),
        runtime_sec=prov.get("runtime_sec"),
        git_sha=git_sha,
        config_hash=config_hash,
        deps=prov.get("deps", {}),
        lit_citations=prov.get("lit_citations", []),
    )


def populate() -> int:
    git_sha = _git_sha()
    prov_cache: dict[Path, dict] = {}
    records: list[ManifestRecord] = []

    for path in sorted(ROOT_OUT.rglob("*")):
        if not path.is_file():
            continue
        if path == MANIFEST or path.name.endswith(".lock"):
            continue
        if path.suffix not in (".csv", ".png"):
            continue
        records.append(_record_for(path, git_sha, prov_cache))

    extend_records(MANIFEST, records)
    return len(records)


if __name__ == "__main__":
    n = populate()
    print(f"populated {n} records (CSV + PNG) into {MANIFEST}")
