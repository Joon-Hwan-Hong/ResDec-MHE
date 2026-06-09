"""Unit test for ``scripts.resdec_mhe.resilience_ops.normalize_manifest_timestamps``.

Asserts that Unix-timestamp-string ``produced_at`` values are converted to ISO 8601
in place, while existing ISO records are kept exactly. Idempotent re-runs are a no-op.
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from scripts.resdec_mhe.resilience_ops.normalize_manifest_timestamps import normalize


_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+\d{2}:\d{2}|Z)$")


def _seed_manifest(tmp_path: Path) -> Path:
    """Write a minimal manifest with one Unix-ts record + one ISO record."""
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({
        "records": [
            {  # Unix-timestamp record (legacy populate_manifest.py format)
                "tier": "subject_definition_recontrast",
                "method": "captum_ig",
                "file_type": "ct_importance",
                "path": "x.csv",
                "config_hash": "0011223344556677",
                "produced_at": "1746731579.123",
                "git_sha": "deadbeef",
            },
            {  # Already-ISO record (Tier-C extract scripts)
                "tier": "model_attention_readouts",
                "method": "isab_attention",
                "file_type": "isab_attention_per_subject",
                "path": "y.npz",
                "config_hash": "8899aabbccddeeff",
                "produced_at": "2026-05-08T15:34:11.595258+00:00",
                "git_sha": "feedface",
            },
        ],
    }))
    return p


def test_normalize_converts_unix_ts_records(tmp_path: Path):
    p = _seed_manifest(tmp_path)
    n_conv, n_kept = normalize(p)
    assert n_conv == 1
    assert n_kept == 1
    data = json.loads(p.read_text())
    assert _ISO_RE.match(data["records"][0]["produced_at"]), (
        f"expected ISO 8601, got {data['records'][0]['produced_at']!r}"
    )
    # Equivalence: the Unix-timestamp converts to UTC ISO that round-trips.
    converted = data["records"][0]["produced_at"]
    expected_dt = datetime.datetime.fromtimestamp(
        1746731579.123, tz=datetime.timezone.utc,
    )
    assert datetime.datetime.fromisoformat(converted) == expected_dt


def test_normalize_keeps_iso_records_unchanged(tmp_path: Path):
    p = _seed_manifest(tmp_path)
    iso_before = json.loads(p.read_text())["records"][1]["produced_at"]
    normalize(p)
    iso_after = json.loads(p.read_text())["records"][1]["produced_at"]
    assert iso_before == iso_after


def test_normalize_is_idempotent(tmp_path: Path):
    p = _seed_manifest(tmp_path)
    normalize(p)
    n_conv2, n_kept2 = normalize(p)
    assert n_conv2 == 0
    assert n_kept2 == 2
