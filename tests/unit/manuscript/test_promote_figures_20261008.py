"""The 8 October promotion: a dry run writes nothing, and any hash drift refuses before writing."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/audit"))
import promote_figures_20261008 as promote

WATCHED = [promote.CANON, promote.STAGE, promote.FIGURES]


def snapshot():
    files = {}
    for directory in WATCHED:
        for path in directory.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                stat = path.stat()
                files[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return files


def require_staged_promotion():
    if promote.ARCHIVE.exists():
        pytest.skip("Promotion already applied; the staged-state checks no longer describe the tree")
    if not promote.MANIFEST.is_file():
        pytest.skip("No promotion manifest staged")


def test_dry_run_checks_everything_and_writes_nothing(capsys):
    require_staged_promotion()
    before = snapshot()
    targets = {f["target"]: promote.sha(promote.absolute(f["target"]))
               for route in json.loads(promote.MANIFEST.read_text())["routes"].values() for f in route["files"]}
    assert promote.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert snapshot() == before and not promote.ARCHIVE.exists()
    assert targets == {t: promote.sha(promote.absolute(t)) for t in targets}
    assert "apply=False" in output and "WOULD WRITE outputs/canonical/manuscript_figures/supplementary/figure_S1.png" in output
    assert "\nWRITE " not in output


@pytest.mark.parametrize("field,message", [
    ("source_sha256", "Staged asset changed"),
    ("target_sha256_at_staging", "Canonical target changed since staging"),
])
def test_hash_mismatch_refuses_before_any_write(tmp_path, monkeypatch, field, message):
    require_staged_promotion()
    manifest = json.loads(promote.MANIFEST.read_text())
    item = manifest["routes"]["figure3"]["files"][0]
    item[field] = hashlib.sha256(b"not the staged bytes").hexdigest()
    tampered = tmp_path / "promotion_manifest.json"
    tampered.write_text(json.dumps(manifest))
    monkeypatch.setattr(promote, "MANIFEST", tampered)
    before = snapshot()
    with pytest.raises(ValueError, match=message):
        promote.main(["--apply"])
    assert snapshot() == before and not promote.ARCHIVE.exists()


def test_changed_prose_png_hash_refuses(tmp_path, monkeypatch):
    require_staged_promotion()
    manifest = json.loads(promote.MANIFEST.read_text())
    prose = json.loads(promote.PROSE_MANIFEST.read_text())
    prose["figures"][0]["sha256"] = "0" * 64
    copy = tmp_path / "figure_manifest.json"
    copy.write_text(json.dumps(prose))
    manifest["pins"]["prose_figure_manifest"] = {"path": str(copy), "sha256": promote.sha(copy)}
    tampered = tmp_path / "promotion_manifest.json"
    tampered.write_text(json.dumps(manifest))
    monkeypatch.setattr(promote, "MANIFEST", tampered)
    with pytest.raises(ValueError, match="Prose-manifest PNG hash"):
        promote.main(["--dry-run"])
