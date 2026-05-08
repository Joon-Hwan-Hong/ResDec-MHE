"""Unit tests for ``scripts/resdec_mhe/resilience_ops/dedup_manifest.py``."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "dedup_manifest.py"
)


@pytest.fixture
def mod():
    """Function-scope fixture; reload per test to avoid state leakage."""
    spec = importlib.util.spec_from_file_location("dedup_manifest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dedup_manifest"] = module
    spec.loader.exec_module(module)
    return module


def _write_manifest(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps({"records": records}))


def test_dedup_keeps_latest_produced_at(mod, tmp_path):
    manifest = tmp_path / "manifest.json"
    records = [
        {"path": "/a.csv", "produced_at": "2025-01-01T00:00:00+00:00", "marker": "old_a"},
        {"path": "/b.csv", "produced_at": "2025-02-01T00:00:00+00:00", "marker": "only_b"},
        {"path": "/a.csv", "produced_at": "2026-05-08T00:00:00+00:00", "marker": "new_a"},
        {"path": "/a.csv", "produced_at": "2025-06-01T00:00:00+00:00", "marker": "mid_a"},
    ]
    _write_manifest(manifest, records)
    before, after = mod.dedup_manifest(manifest)
    assert before == 4
    assert after == 2

    data = json.loads(manifest.read_text())
    paths = {r["path"]: r for r in data["records"]}
    assert set(paths.keys()) == {"/a.csv", "/b.csv"}
    assert paths["/a.csv"]["marker"] == "new_a"
    assert paths["/b.csv"]["marker"] == "only_b"


def test_dedup_idempotent(mod, tmp_path):
    manifest = tmp_path / "manifest.json"
    records = [
        {"path": "/a.csv", "produced_at": "2026-01-01T00:00:00+00:00"},
        {"path": "/a.csv", "produced_at": "2026-02-01T00:00:00+00:00"},
        {"path": "/b.csv", "produced_at": "2026-01-15T00:00:00+00:00"},
    ]
    _write_manifest(manifest, records)
    mod.dedup_manifest(manifest)
    first_pass = json.loads(manifest.read_text())
    mod.dedup_manifest(manifest)
    second_pass = json.loads(manifest.read_text())
    assert first_pass == second_pass
    # Second pass should be a no-op count-wise.
    before2, after2 = mod.dedup_manifest(manifest)
    assert before2 == after2 == 2


def test_dedup_skips_non_iso_timestamps(mod, tmp_path, capsys):
    """Records with non-ISO 8601 ``produced_at`` are dropped with a warning."""
    manifest = tmp_path / "manifest.json"
    records = [
        {"path": "/a.csv", "produced_at": "2026-01-01T00:00:00+00:00",
         "marker": "iso_a"},
        {"path": "/b.csv", "produced_at": "not-a-date",
         "marker": "bad_b"},
        {"path": "/c.csv", "produced_at": "",
         "marker": "empty_c"},
    ]
    _write_manifest(manifest, records)
    before, after = mod.dedup_manifest(manifest)
    # Bad and empty timestamps are skipped; only the ISO record survives.
    assert before == 3
    assert after == 1
    data = json.loads(manifest.read_text())
    assert {r["path"] for r in data["records"]} == {"/a.csv"}
    err = capsys.readouterr().err
    assert "non-ISO 8601" in err
