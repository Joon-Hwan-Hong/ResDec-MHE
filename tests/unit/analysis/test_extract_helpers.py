"""Unit tests for ``src.analysis.extract_helpers``.

The shared helpers are pure (no torch / numpy / OmegaConf imports), so we test
them directly against tmp-path manifests/provenance files without mocking.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from src.analysis.extract_helpers import (
    append_extraction_manifest_record,
    git_sha,
    write_provenance,
)
from src.analysis.manifest import config_hash_of


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# write_provenance                                                              #
# --------------------------------------------------------------------------- #
class TestWriteProvenance:

    def test_writes_canonical_keys(self, tmp_path: Path):
        out = tmp_path / "method_X"
        produced_at = _now_iso()
        write_provenance(
            out,
            method="x",
            config={"k": 1},
            deps={"torch": "2.4.0"},
            lit_citations=[
                {"author": "Vig & Belinkov", "venue": "ACL", "title": "T", "id": "W19-4808"},
            ],
            runtime_sec=12.5,
            produced_at=produced_at,
        )
        prov = json.loads((out / "provenance.json").read_text())
        for k in ("method", "splitter", "config", "deps", "lit_citations",
                  "produced_at", "runtime_sec"):
            assert k in prov
        assert prov["method"] == "x"
        assert prov["splitter"] is None
        assert prov["produced_at"] == produced_at
        assert prov["runtime_sec"] == 12.5
        assert prov["config"] == {"k": 1}
        assert prov["deps"] == {"torch": "2.4.0"}
        assert isinstance(prov["lit_citations"], list)
        assert prov["lit_citations"][0]["id"] == "W19-4808"

    def test_creates_parent_dirs(self, tmp_path: Path):
        out = tmp_path / "nested" / "deeper" / "method_y"
        write_provenance(
            out,
            method="y",
            config={},
            deps={},
            lit_citations=[],
            runtime_sec=None,
            produced_at=_now_iso(),
        )
        assert (out / "provenance.json").is_file()

    def test_extra_payload_merged(self, tmp_path: Path):
        """``extra=`` keys are merged at the top level."""
        out = tmp_path / "method_z"
        write_provenance(
            out,
            method="z",
            config={},
            deps={},
            lit_citations=[],
            runtime_sec=None,
            produced_at=_now_iso(),
            extra={"note": "stand-alone region readout"},
        )
        prov = json.loads((out / "provenance.json").read_text())
        assert prov["note"] == "stand-alone region readout"

    def test_lit_citations_preserved_as_list_of_dicts(self, tmp_path: Path):
        out = tmp_path / "lit"
        cites = [
            {"author": "A1", "venue": "V1", "title": "T1", "id": "ID1"},
            {"author": "A2", "venue": "V2", "title": "T2", "id": "ID2"},
        ]
        write_provenance(
            out, method="m", config={}, deps={}, lit_citations=cites,
            runtime_sec=None, produced_at=_now_iso(),
        )
        prov = json.loads((out / "provenance.json").read_text())
        assert prov["lit_citations"] == cites


# --------------------------------------------------------------------------- #
# append_extraction_manifest_record                                             #
# --------------------------------------------------------------------------- #
class TestAppendManifestRecord:

    def test_appends_record_with_canonical_fields(self, tmp_path: Path):
        manifest = tmp_path / "manifest.json"
        npz = tmp_path / "out.npz"
        npz.write_bytes(b"\x00" * 16)
        produced_at = _now_iso()
        cfg = {"method": "test_m"}
        append_extraction_manifest_record(
            manifest,
            tier="model_attention_readouts",
            method="test_m",
            out_npz=npz,
            config=cfg,
            git_sha="deadbeef",
            produced_at=produced_at,
            runtime_sec=1.2,
            deps={"torch": "2.4"},
            lit_citations=[{"author": "X", "venue": "Y", "title": "Z", "id": "ID"}],
        )
        data = json.loads(manifest.read_text())
        assert len(data["records"]) == 1
        rec = data["records"][0]
        assert rec["method"] == "test_m"
        assert rec["tier"] == "model_attention_readouts"
        assert rec["produced_at"] == produced_at
        assert rec["git_sha"] == "deadbeef"
        assert rec["size_bytes"] == 16
        assert rec["config_hash"] == config_hash_of(cfg)
        assert rec["deps"] == {"torch": "2.4"}
        assert rec["lit_citations"][0]["id"] == "ID"

    def test_two_records_accumulate(self, tmp_path: Path):
        manifest = tmp_path / "manifest.json"
        npz = tmp_path / "out.npz"
        npz.write_bytes(b"x")
        for method in ("a", "b"):
            append_extraction_manifest_record(
                manifest,
                tier="model_attention_readouts",
                method=method,
                out_npz=npz,
                config={"k": method},
                git_sha="sha",
                produced_at=_now_iso(),
                runtime_sec=None,
                deps={},
                lit_citations=[],
            )
        data = json.loads(manifest.read_text())
        assert [r["method"] for r in data["records"]] == ["a", "b"]


# --------------------------------------------------------------------------- #
# git_sha (smoke)                                                               #
# --------------------------------------------------------------------------- #
class TestGitSha:

    def test_returns_string_in_a_real_git_repo(self, tmp_path: Path):
        """Smoke test against the worktree root — only that we get a hex string."""
        # Resolve the current worktree root by walking up from this test file.
        cur = Path(__file__).resolve()
        for parent in cur.parents:
            if (parent / ".git").exists():
                root = parent
                break
        else:
            pytest.skip("not inside a git repo")
        sha = git_sha(root)
        assert isinstance(sha, str)
        assert len(sha) >= 7  # short SHA at least
        # All hex chars
        int(sha, 16)
