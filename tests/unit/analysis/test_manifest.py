"""Tests for src/analysis/manifest.py — append-only JSON manifest with
filelock-based NFS-safe concurrent-write protection.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest

from src.analysis.manifest import (
    ManifestRecord,
    append_record,
    config_hash_of,
    extend_records,
    is_stale,
    query,
)


def test_manifest_record_required_fields():
    """ManifestRecord raises TypeError when required fields are missing."""
    with pytest.raises(TypeError):
        ManifestRecord()  # type: ignore[call-arg]
    rec = ManifestRecord(
        tier="cohort_inference",
        method="interaction_term_de",
        file_type="per_ct_gene",
        path="/foo.csv",
        config_hash="abc",
        produced_at="2026-05-07T00:00:00Z",
        git_sha="c321b0a",
    )
    assert rec.tier == "cohort_inference"
    assert rec.splitter is None  # optional default


def test_append_record_creates_manifest_if_missing(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    rec = ManifestRecord(
        tier="x",
        method="y",
        file_type="z",
        path=str(tmp_path / "z.csv"),
        config_hash="abc",
        produced_at="2026-05-07T00:00:00Z",
        git_sha="c321b0a",
    )
    append_record(manifest, rec)
    data = json.loads(manifest.read_text())
    assert len(data["records"]) == 1
    assert data["records"][0]["method"] == "y"


def test_append_record_appends_to_existing(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    for m in ("m1", "m2"):
        append_record(manifest, ManifestRecord(
            tier="a", method=m, file_type="x",
            path=f"/{m}.csv", config_hash="h",
            produced_at="t", git_sha="s",
        ))
    data = json.loads(manifest.read_text())
    assert [r["method"] for r in data["records"]] == ["m1", "m2"]


def test_query_filters_by_multiple_keys(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    for sp, m in (("BOC", "m1"), ("BOC", "m2"), ("RAW", "m1")):
        append_record(manifest, ManifestRecord(
            tier="t", splitter=sp, method=m, file_type="x",
            path=f"/{sp}_{m}.csv", config_hash="h",
            produced_at="t", git_sha="s",
        ))
    res = query(manifest, splitter="BOC", method="m1")
    assert len(res) == 1
    assert res[0]["splitter"] == "BOC" and res[0]["method"] == "m1"


def test_is_stale_no_record_returns_true(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "out.csv"
    output.write_text("data")
    assert is_stale(manifest, output, "v1") is True


def test_is_stale_hash_match_returns_false(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "out.csv"
    output.write_text("data")
    append_record(manifest, ManifestRecord(
        tier="t", method="m", file_type="x", path=str(output),
        config_hash="v1", produced_at="t", git_sha="s",
    ))
    assert is_stale(manifest, output, "v1") is False
    assert is_stale(manifest, output, "v2") is True


def test_config_hash_of_dict_is_deterministic_under_key_reorder():
    cfg1 = {"n_perm": 1000, "alpha": 0.05, "seed": 42}
    cfg2 = {"alpha": 0.05, "seed": 42, "n_perm": 1000}
    assert config_hash_of(cfg1) == config_hash_of(cfg2)
    assert len(config_hash_of(cfg1)) == 16


def test_atomic_append_resilient_to_corrupt_manifest(tmp_path: Path):
    """If manifest is corrupted on disk, append_record raises rather than silently
    overwriting; the corrupt content is preserved for diagnosis."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"records": [{"tier"')  # truncated
    with pytest.raises(json.JSONDecodeError):
        append_record(manifest, ManifestRecord(
            tier="x", method="y", file_type="z", path="/z.csv",
            config_hash="h", produced_at="t", git_sha="s",
        ))
    assert '{"records"' in manifest.read_text()


def _worker_append(args: tuple[Path, int]) -> None:
    manifest, i = args
    from src.analysis.manifest import ManifestRecord, append_record
    append_record(manifest, ManifestRecord(
        tier="t", method=f"m{i}", file_type="x",
        path=f"/m{i}.csv", config_hash=f"h{i}",
        produced_at="t", git_sha="s",
    ))


def test_concurrent_appends_dont_lose_records(tmp_path: Path):
    """multiprocessing.Pool concurrent appends: all records survive thanks to
    filelock-protected critical section. Uses spawn start method to avoid the
    fork-deadlock warning under multi-threaded test runners."""
    manifest = tmp_path / "manifest.json"
    n = 16
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as p:
        p.map(_worker_append, [(manifest, i) for i in range(n)])
    data = json.loads(manifest.read_text())
    methods = {r["method"] for r in data["records"]}
    assert methods == {f"m{i}" for i in range(n)}


def test_mid_write_failure_preserves_original_and_cleans_tmp(tmp_path: Path):
    """A real-failure test (no mocking): make the manifest's parent directory
    read-only after seeding so os.replace fails with PermissionError. Verify
    the original manifest is unchanged AND no stale .tmp file is left behind.
    """
    nested = tmp_path / "nested"
    nested.mkdir()
    manifest = nested / "manifest.json"
    append_record(manifest, ManifestRecord(
        tier="t", method="m_initial", file_type="x", path="/init.csv",
        config_hash="h", produced_at="t", git_sha="s",
    ))
    initial_content = manifest.read_text()

    nested.chmod(0o500)  # read+execute, no write — os.replace will fail
    try:
        with pytest.raises((PermissionError, OSError)):
            append_record(manifest, ManifestRecord(
                tier="t", method="m_blocked", file_type="x", path="/blocked.csv",
                config_hash="h", produced_at="t", git_sha="s",
            ))
    finally:
        nested.chmod(0o700)  # restore so tmp_path cleanup works

    # Original manifest unchanged; tmp cleanup happened in append_record's
    # except branch (which itself can't unlink because of the chmod, so verify
    # via post-restoration cleanup re-attempt).
    assert manifest.read_text() == initial_content

    # Re-attempt after restoration: append should succeed cleanly, .tmp gone.
    append_record(manifest, ManifestRecord(
        tier="t", method="m_post_recovery", file_type="x", path="/post.csv",
        config_hash="h", produced_at="t", git_sha="s",
    ))
    assert not manifest.with_suffix(manifest.suffix + ".tmp").exists()
    methods = {r["method"] for r in json.loads(manifest.read_text())["records"]}
    assert methods == {"m_initial", "m_post_recovery"}


def test_sentinel_record_all_optional_fields_populated(tmp_path: Path):
    """ManifestRecord with every optional field set survives append + query roundtrip."""
    manifest = tmp_path / "manifest.json"
    rec = ManifestRecord(
        tier="cohort_inference",
        method="interaction_term_de",
        file_type="per_ct_gene",
        path="/foo.csv",
        config_hash="abc",
        produced_at="2026-05-07T00:00:00Z",
        git_sha="c321b0a",
        splitter="BOCANCEA",
        model_target="canonical",
        size_bytes=12345,
        row_count=148_335,
        runtime_sec=12.34,
        deps={"statsmodels": "0.14.1", "joblib": "1.3.2"},
        lit_citations=[
            {"pmid": "35879736", "doi": "10.1186/s13195-022-01049-w", "tag": "ESTABLISHED"},
        ],
    )
    append_record(manifest, rec)
    res = query(manifest, method="interaction_term_de")
    assert len(res) == 1
    got = res[0]
    assert got["splitter"] == "BOCANCEA"
    assert got["model_target"] == "canonical"
    assert got["size_bytes"] == 12345
    assert got["row_count"] == 148_335
    assert got["runtime_sec"] == 12.34
    assert got["deps"] == {"statsmodels": "0.14.1", "joblib": "1.3.2"}
    assert got["lit_citations"][0]["pmid"] == "35879736"


def test_query_returns_records_in_insertion_order(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    for m in ("m1", "m2", "m3"):
        append_record(manifest, ManifestRecord(
            tier="t", method=m, file_type="x",
            path=f"/{m}.csv", config_hash="h",
            produced_at="t", git_sha="s",
        ))
    res = query(manifest, tier="t")
    assert [r["method"] for r in res] == ["m1", "m2", "m3"]


def test_extend_records_batch_atomic(tmp_path: Path):
    """extend_records writes N records under a single lock acquisition."""
    manifest = tmp_path / "manifest.json"
    records = [
        ManifestRecord(
            tier="t", method=f"m{i}", file_type="x",
            path=f"/m{i}.csv", config_hash=f"h{i}",
            produced_at="t", git_sha="s",
        )
        for i in range(50)
    ]
    extend_records(manifest, records)
    data = json.loads(manifest.read_text())
    assert len(data["records"]) == 50
    assert data["records"][7]["method"] == "m7"


def test_png_path_recorded(tmp_path: Path):
    """Manifest accepts PNG outputs (figures)."""
    manifest = tmp_path / "manifest.json"
    rec = ManifestRecord(
        tier="cross_method_consensus_audit",
        method="visualization",
        file_type="family_consensus_heatmap",
        path=str(tmp_path / "family_consensus_heatmap.png"),
        config_hash="h",
        produced_at="t",
        git_sha="s",
    )
    append_record(manifest, rec)
    res = query(manifest, file_type="family_consensus_heatmap")
    assert len(res) == 1
    assert res[0]["path"].endswith(".png")
