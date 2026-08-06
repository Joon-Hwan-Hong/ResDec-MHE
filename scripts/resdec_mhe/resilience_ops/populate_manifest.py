"""Walk resilience_operationalization output tree (CSV + PNG) and populate
manifest.json via batched extend_records under a single filelock.

config_hash is read from each output's co-located provenance.json (per the
manifest contract — file-byte hashing would be tautological since the byte
content is what defines staleness against the config dict). Provenance is
cached per-directory to avoid repeated reads when many outputs share a parent.

row_count is computed via a subprocess wc -l call rather than reading the
file into memory, so large CSVs (e.g., the per-(CT, gene) tables that can
reach ~150K rows) don't OOM the populate step.

Default behavior is REPLACE-MODE: the manifest is truncated to ``{"records": []}``
before the disk scan, so the resulting manifest reflects exactly the on-disk
state. Use ``--no-truncate`` to preserve the legacy append-only behavior.
"""
from __future__ import annotations

import argparse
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
    """Repo-root ``git rev-parse HEAD``, or ``"unknown"`` when git is unavailable.

    Delegates to the shared helper instead of shelling out here, so this script
    inherits the per-run memo: the sha is pinned to the LAUNCH commit rather than
    re-sampled when each artifact is written. A commit landing mid-run otherwise
    restamps work it did not produce (D327/D343). Imported inside the function because
    these scripts extend ``sys.path`` at module level, so a top-level import would
    depend on that having run first. Kept as a module-level NAME because tests
    monkeypatch it.
    """
    from src.utils.provenance import git_sha

    return git_sha(_ROOT)


def _row_count(path: Path) -> int | None:
    """Memory-efficient line count via wc -l. Returns None for non-CSV outputs."""
    if path.suffix != ".csv":
        return None
    try:
        out = subprocess.check_output(["wc", "-l", str(path)]).decode()
        return max(int(out.split()[0]) - 1, 0)  # exclude header
    except Exception:
        return None


def _record_for(
    path: Path, root_out: Path, git_sha: str, prov_cache: dict[Path, dict],
) -> ManifestRecord:
    rel = path.relative_to(root_out)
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


def populate(
    *,
    root_out: Path = ROOT_OUT,
    manifest: Path = MANIFEST,
    truncate: bool = True,
) -> int:
    """Scan ``root_out`` and write/append records to ``manifest``.

    Parameters
    ----------
    root_out
        Directory tree to scan for ``.csv`` / ``.png`` outputs.
    manifest
        Manifest JSON path. If ``truncate`` is True the file is reset to
        ``{"records": []}`` before the scan, so the final state mirrors the
        on-disk tree exactly.
    truncate
        ``True`` (default) → REPLACE-MODE: clear records before scan.
        ``False`` → legacy APPEND-MODE: existing records are preserved.

    Returns
    -------
    int
        Number of records written by this call (i.e., on-disk file count).
    """
    git_sha = _git_sha()
    prov_cache: dict[Path, dict] = {}
    records: list[ManifestRecord] = []

    if truncate:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"records": []}))

    for path in sorted(root_out.rglob("*")):
        if not path.is_file():
            continue
        if path == manifest or path.name.endswith(".lock"):
            continue
        if path.suffix not in (".csv", ".png"):
            continue
        records.append(_record_for(path, root_out, git_sha, prov_cache))

    extend_records(manifest, records)
    return len(records)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-truncate",
        action="store_true",
        help=(
            "Preserve existing manifest records and append-only (legacy "
            "behavior). Default is replace-mode: clear records before scan."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    n = populate(truncate=not args.no_truncate)
    mode = "appended" if args.no_truncate else "wrote"
    print(f"{mode} {n} records (CSV + PNG) into {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
