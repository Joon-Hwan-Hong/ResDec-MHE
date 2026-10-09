"""Ordinary entrypoints under the post-promotion contract, and the frozen 7 October route.

The post-promotion contract is built in memory by the promotion plan and written to a
temporary folder inside the project (the source map records paths relative to the
project root); the promotion itself is never applied here.
"""

import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(FIGURES))
sys.path.insert(0, str(ROOT / "scripts/audit"))
import build_portfolio as builder
import framework_portfolio as portfolio
import portfolio_captions as captions
import portfolio_numbering as numbering
import portfolio_sources as sources
import promote_figures_20261008 as promote
import run_frozen_20261007 as frozen

NEW = {"source_quality": 1, "gene_methods": 2, "attribution_reference": 3,
       "input_controls": 4, "myeloid_sensitivity": 5, "clinical_reference": 6}
DEFAULT = FIGURES / "publication_contract.json"
# The 8 October b promotion archives the 8 October contract it replaces.
ARCHIVED_20261008 = ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/publication_contract.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def workdir():
    path = ROOT / ".scratchpad" / f"pytest_dispatch_20261008_{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def restore_publication():
    yield
    captions.configure_publication(DEFAULT)
    portfolio.PUBLICATION_PATH = DEFAULT.resolve()


def post_promotion_contract(directory: Path) -> Path:
    if ARCHIVED_20261008.exists():  # superseded by the 8 October b contract
        return ARCHIVED_20261008
    if promote.ARCHIVE.exists():  # promotion applied: the live contract is the 8 October one
        return DEFAULT
    manifest = json.loads(promote.MANIFEST.read_text())
    text = json.dumps(promote.plan(manifest, prose=False)["publication"], indent=2, ensure_ascii=False) + "\n"
    # Before promotion the promoted source contracts do not exist; same-byte copies in the
    # temporary folder stand in for them so the source map can hash every source.
    for route in manifest["routes"].values():
        for item in route["files"]:
            if item["role"] in ("stage_contract", "display_data"):
                twin = directory / "promoted" / Path(item["target"]).name
                twin.parent.mkdir(exist_ok=True)
                shutil.copy2(ROOT / item["source"], twin)
                text = text.replace(f'"{item["target"]}"', f'"{twin.relative_to(ROOT)}"')
    path = directory / "publication_contract.json"
    path.write_text(text)
    return path


def staged_sha(display_key: str) -> str:
    manifest = json.loads(promote.MANIFEST.read_text())
    route = next(r for r in manifest["routes"].values() if r["display_key"] == display_key)
    return next(f["source_sha256"] for f in route["files"] if f["role"] == "png")


def test_numbering_follows_the_active_contract_and_falls_back_only_without_a_mapping(
        workdir, restore_publication, monkeypatch):
    captions.configure_publication(post_promotion_contract(workdir))
    assert numbering.supplementary_number(2) == 1 and numbering.supplementary_number(4) == 2
    assert [numbering.supplementary_family(n) for n in range(1, 7)] == [2, 4, 3, 8, 10, 7]
    assert numbering.supplementary_stem(2) == "supplementary/figure_S1"
    assert numbering.remap_panel_destination("S4B and S2C") == "S2B and S1C"
    assert numbering.SUPPLEMENTARY_NUMBERS == NEW
    for family, caption in captions.SUPP_CAPTIONS.items():
        assert caption.startswith(f"Supplementary Figure {numbering.supplementary_number(family)} |")
    captions.configure_publication(frozen.FROZEN / "publication_contract.json")
    assert [numbering.supplementary_family(n) for n in range(1, 7)] == [4, 2, 3, 8, 10, 7]
    assert numbering.SUPPLEMENTARY_NUMBERS == numbering.LEGACY_20261007_NUMBERS
    monkeypatch.delitem(sources.PUBLICATION, "supplementary_family_to_display")
    assert numbering.supplementary_number(4) == 1
    monkeypatch.setitem(sources.PUBLICATION, "supplementary_family_to_display", dict(NEW, gene_methods=1))
    with pytest.raises(ValueError, match="displays 1-6"):
        numbering.supplementary_number(4)


def test_entrypoint_routes_new_contract_through_new_numbering(workdir, restore_publication, monkeypatch):
    calls = []
    monkeypatch.setattr(builder, "start", lambda: None)
    monkeypatch.setattr(builder, "registered_inputs", lambda: None)
    monkeypatch.setattr(builder, "framework", lambda: calls.append("framework"))
    import biological_story_views as views
    monkeypatch.setattr(views, "render", lambda *a, **k: calls.append(k))
    monkeypatch.setattr(captions, "write_map", lambda *a, **k: calls.append("map"))
    contract = post_promotion_contract(workdir)
    builder.main(["--supplementary", "1", "2", "--publication-contract", str(contract), "--output-dir", str(workdir)])
    render = next(c for c in calls if isinstance(c, dict))
    assert render["supplements"] == [2, 4] and render["mains"] == [] and calls[-1] == "map"
    assert portfolio.PUBLICATION_PATH == contract.resolve()


def test_frozen_contract_keeps_the_7_october_render_body(workdir, restore_publication, monkeypatch):
    import render_selection_20261007 as v1

    calls = []

    def run(script, arguments):
        calls.append(script)
        stage = Path(arguments[arguments.index("--out") + 1])
        stage.mkdir(parents=True)
        (stage / "figure2_contract.json").write_text("{}")

    monkeypatch.setattr(portfolio, "run", run)
    monkeypatch.setattr(portfolio, "install", lambda b, row, path, destination, key, stem: calls.append((key, stem)))
    monkeypatch.setattr(v1, "normalize_record", lambda row, stage, route, pins: row)
    portfolio.configure_publication(frozen.FROZEN / "publication_contract.json")
    builder_state = type("B", (), {"INPUTS": {}, "RENDERS": {}})
    portfolio.render(builder_state, workdir, mains=[2], supplements=[])
    assert calls == ["gene_interval_view_20261007.py", ("figure2", "figure2")]
    # Removing the delimited dispatch blocks recovers the 7 October pinned bytes exactly.
    live = (FIGURES / "framework_portfolio.py").read_bytes()
    assert frozen.strip_dispatch(live) == (frozen.FROZEN / "framework_portfolio.py").read_bytes() != live
    assert frozen.strip_dispatch(live + b"x = 1\n") != (frozen.FROZEN / "framework_portfolio.py").read_bytes()
    with pytest.raises(ValueError, match="Unterminated"):
        frozen.strip_dispatch(frozen.DISPATCH_BEGIN + b"pass\n")


def test_frozen_contract_may_not_overwrite_canonical_once_the_new_contract_is_live(workdir, monkeypatch):
    live = workdir / "live"
    live.mkdir()
    (live / "publication_contract.json").write_text(post_promotion_contract(workdir).read_text())
    monkeypatch.setattr(frozen, "HERE", live)
    old = frozen.FROZEN / "publication_contract.json"
    with pytest.raises(ValueError, match="outside the canonical"):
        frozen.guard_canonical(old, frozen.CANON)
    frozen.guard_canonical(old, workdir)  # elsewhere is allowed
    frozen.guard_canonical(live / "publication_contract.json", frozen.CANON)  # the live contract itself


def test_frozen_route_refuses_canonical_output_and_carries_every_pinned_byte():
    manifest = frozen.frozen_manifest()
    assert manifest["publication_contract_sha256"] == sha(frozen.FROZEN / "publication_contract.json")
    pins = frozen.validate_selection(json.loads((frozen.FROZEN / "publication_contract.json").read_text()))
    assert pins and all(Path(p).is_file() for p in pins)
    with pytest.raises(ValueError, match="outside the canonical"):
        frozen.run(["--main", "2"], frozen.CANON)


def test_build_portfolio_reproduces_promoted_plates_byte_for_byte_and_maps_new_numbers(
        workdir, restore_publication):
    contract = post_promotion_contract(workdir)
    out = workdir / "plates"
    builder.main(["--main", "2", "3", "5", "6", "--supplementary", "1", "2", "3", "4", "6",
                  "--publication-contract", str(contract), "--output-dir", str(out)])
    for stem in ("figure2", "figure3", "figure5", "figure6", *[f"supplementary/figure_S{n}" for n in (1, 2, 3, 4, 6)]):
        assert sha(out / f"{stem}.png") == staged_sha(stem), stem
    builder.main(["--map-only", "--publication-contract", str(contract), "--output-dir", str(out)])
    source_map = json.loads((out / "panel_caption_source_map.json").read_text())
    assert [(e["key"], e["label"]) for e in source_map["supplementary"]][:2] == [
        ("supplementary2", "S1"), ("supplementary4", "S2")]
    assert source_map["supplementary_family_to_number"] == NEW
    first = next(e for e in source_map["supplementary"] if e["label"] == "S1")
    assert first["sha256"] == staged_sha("supplementary/figure_S1")
