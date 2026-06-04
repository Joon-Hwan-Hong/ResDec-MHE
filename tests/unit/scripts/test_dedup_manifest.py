"""Unit tests for ``scripts/resdec_mhe/resilience_ops/dedup_manifest.py``."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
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


@pytest.fixture
def py310_fromisoformat(monkeypatch, mod):
    """Force ``datetime.fromisoformat`` (as seen by ``mod``) to reject a
    trailing ``Z``, reproducing Python <= 3.10 behavior under any interpreter.

    The module under test must normalize ``Z`` -> ``+00:00`` *before* calling
    ``fromisoformat`` for the parse to succeed, so this fixture makes the
    Z-hardening genuinely load-bearing regardless of the running interpreter.

    ``datetime`` is an immutable C type, so we cannot patch its method; instead
    we swap the module-level ``datetime`` name for a subclass whose
    ``fromisoformat`` raises on the 'Z' designator (as CPython <= 3.10 did).
    """
    real_fromisoformat = datetime.fromisoformat

    class _Py310Datetime(datetime):
        @classmethod
        def fromisoformat(cls, value):  # type: ignore[override]
            if isinstance(value, str) and value.endswith("Z"):
                # Mimic CPython <= 3.10, which raised on the 'Z' designator.
                raise ValueError(f"Invalid isoformat string: {value!r}")
            return real_fromisoformat(value)

    monkeypatch.setattr(mod, "datetime", _Py310Datetime)
    return mod


def test_is_iso8601_accepts_z_and_offset_interpreter_independent(py310_fromisoformat):
    """``_is_iso8601`` is True for both a 'Z'-suffixed and a '+00:00' UTC
    timestamp even when the interpreter's ``fromisoformat`` rejects 'Z'."""
    mod = py310_fromisoformat
    assert mod._is_iso8601("2026-05-08T18:19:28Z") is True
    assert mod._is_iso8601("2026-05-08T18:19:28+00:00") is True
    # A genuinely malformed timestamp is still rejected.
    assert mod._is_iso8601("not-a-date") is False


def test_dedup_keeps_latest_z_suffixed_no_skip(py310_fromisoformat, tmp_path, capsys):
    """Two records share a path with 'Z'-suffixed produced_at; the newer one
    survives and neither is skipped (the partial-drop scenario)."""
    mod = py310_fromisoformat
    manifest = tmp_path / "manifest.json"
    records = [
        {"path": "/a.csv", "produced_at": "2026-05-08T18:19:28Z", "marker": "old_a"},
        {"path": "/a.csv", "produced_at": "2026-05-09T09:00:00Z", "marker": "new_a"},
    ]
    _write_manifest(manifest, records)
    before, after = mod.dedup_manifest(manifest)
    assert before == 2
    assert after == 1
    data = json.loads(manifest.read_text())
    surviving = data["records"]
    assert len(surviving) == 1
    assert surviving[0]["path"] == "/a.csv"
    assert surviving[0]["marker"] == "new_a"
    # No record was skipped as non-ISO.
    err = capsys.readouterr().err
    assert "non-ISO 8601" not in err


def test_dedup_z_suffixed_ordering_key_sorts_correctly(py310_fromisoformat, tmp_path):
    """Newer 'Z' record wins regardless of input order (ordering key must
    parse 'Z' too, not just fall back to lexical string compare)."""
    mod = py310_fromisoformat
    manifest = tmp_path / "manifest.json"
    # Newer first, older second: latest-wins must still pick the newer marker.
    records = [
        {"path": "/a.csv", "produced_at": "2026-05-09T09:00:00Z", "marker": "new_a"},
        {"path": "/a.csv", "produced_at": "2026-05-08T18:19:28Z", "marker": "old_a"},
    ]
    _write_manifest(manifest, records)
    mod.dedup_manifest(manifest)
    data = json.loads(manifest.read_text())
    assert len(data["records"]) == 1
    assert data["records"][0]["marker"] == "new_a"


def test_dedup_exact_tie_one_survivor_deterministic(mod, tmp_path):
    """Two records, same path and identical produced_at: exactly one survives,
    deterministically (last-seen content, first-seen position)."""
    manifest = tmp_path / "manifest.json"
    records = [
        {"path": "/a.csv", "produced_at": "2026-05-08T18:19:28Z", "marker": "first"},
        {"path": "/a.csv", "produced_at": "2026-05-08T18:19:28Z", "marker": "second"},
    ]
    _write_manifest(manifest, records)
    before, after = mod.dedup_manifest(manifest)
    assert before == 2
    assert after == 1
    data = json.loads(manifest.read_text())
    assert len(data["records"]) == 1
    # Documented tie-break: last-seen record wins the content slot.
    assert data["records"][0]["marker"] == "second"
