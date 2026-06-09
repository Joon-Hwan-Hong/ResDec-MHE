"""Unit tests for ``scripts/resdec_mhe/resilience_ops/populate_manifest.py``.

Two cases:

* ``test_replace_mode_truncates_before_scan`` — synthetic manifest with stale
  records pointing to nonexistent paths; populate in default replace-mode keeps
  only on-disk files.
* ``test_no_truncate_flag_appends`` — populate with ``--no-truncate`` keeps the
  pre-existing stale records and adds the on-disk records on top.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "populate_manifest.py"
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("populate_manifest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["populate_manifest"] = module
    spec.loader.exec_module(module)
    return module


def _make_root_with_outputs(root_out: Path) -> list[Path]:
    """Lay down a small tier directory with one CSV + one PNG."""
    tier = root_out / "subject_definition_recontrast" / "splitter1" / "model1" / "methodA"
    tier.mkdir(parents=True, exist_ok=True)
    csv = tier / "result.csv"
    csv.write_text("cell_type,gene,p\nCT1,GENE1,0.01\n")
    png = tier / "plot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    return [csv, png]


def test_replace_mode_truncates_before_scan(mod, tmp_path, monkeypatch):
    root_out = tmp_path / "out"
    root_out.mkdir()
    manifest = root_out / "manifest.json"
    # Pre-populate with stale records pointing at nonexistent paths.
    stale = {
        "records": [
            {"path": str(root_out / "ghost1.csv"), "produced_at": "2000-01-01T00:00:00+00:00"},
            {"path": str(root_out / "ghost2.csv"), "produced_at": "2000-01-02T00:00:00+00:00"},
        ],
    }
    manifest.write_text(json.dumps(stale))

    on_disk = _make_root_with_outputs(root_out)

    monkeypatch.setattr(mod, "_git_sha", lambda: "deadbeef")
    n_written = mod.populate(root_out=root_out, manifest=manifest, truncate=True)
    assert n_written == len(on_disk)

    data = json.loads(manifest.read_text())
    paths = {r["path"] for r in data["records"]}
    assert paths == {str(p) for p in on_disk}
    # Stale ghosts must be gone.
    for ghost in (root_out / "ghost1.csv", root_out / "ghost2.csv"):
        assert str(ghost) not in paths


def test_no_truncate_flag_appends(mod, tmp_path, monkeypatch):
    root_out = tmp_path / "out"
    root_out.mkdir()
    manifest = root_out / "manifest.json"
    seed_records = [
        {"path": str(root_out / "ghost.csv"), "produced_at": "2000-01-01T00:00:00+00:00"},
    ]
    manifest.write_text(json.dumps({"records": list(seed_records)}))

    on_disk = _make_root_with_outputs(root_out)

    monkeypatch.setattr(mod, "_git_sha", lambda: "deadbeef")
    mod.populate(root_out=root_out, manifest=manifest, truncate=False)

    data = json.loads(manifest.read_text())
    paths = [r["path"] for r in data["records"]]
    # Existing seed record preserved + on-disk records appended.
    assert seed_records[0]["path"] in paths
    for p in on_disk:
        assert str(p) in paths
    # Total = seed + on-disk.
    assert len(data["records"]) == len(seed_records) + len(on_disk)
