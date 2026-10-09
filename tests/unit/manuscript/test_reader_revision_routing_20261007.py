"""Refusal, explicit-route and physical-size checks for versioned display selection."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

HERE = Path(__file__).resolve().parents[3] / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))
import render_selection_20261007 as selection
import framework_portfolio as portfolio
import portfolio_captions as captions


def fixture_selection(tmp_path):
    module = tmp_path / "scripts/manuscript/figures/selected.py"
    module.parent.mkdir(parents=True)
    module.write_text("reviewed display fixture\n")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "observations.json").write_text('{"original":[-0.2,0.1]}')
    (bundle / "bundle_manifest.json").write_text(json.dumps({"files": {
        "observations.json": selection.sha(bundle / "observations.json")}}))
    routes = {key: {"mode": "base", "family_key": key, "display_key": display}
              for key, display in selection.FAMILIES.items()}
    routes["figure2"].update(mode="external", renderer="selected.py", output_arg="--out",
                             arguments=["--data-root", {"bundle": "original"}],
                             contract_file="figure2_contract.json", caption_file="figure2.caption.txt",
                             asset_stem="figure2")
    data = {"schema": selection.SCHEMA, "routes": routes,
            "code_sha256": {str(module.relative_to(tmp_path)): selection.sha(module)},
            "source_files": {}, "source_bundles": {"original": {
                "path": "bundle", "manifest_sha256": selection.sha(bundle / "bundle_manifest.json")}}}
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(data))
    publication = {"reader_refinement_20261007": True, "figures": [],
                   "render_selection_contract": {"path": "selection.json", "sha256": selection.sha(path)}}
    return path, data, publication


def test_changed_selection_or_scientific_file_refuses_before_renderer(tmp_path):
    path, data, publication = fixture_selection(tmp_path)
    selected, pins = selection.load_selection(publication, tmp_path)
    assert selected == data and len(pins) == 4
    original = path.read_bytes()
    path.write_text("{}")
    with pytest.raises(ValueError, match="selection contract changed"):
        selection.load_selection(publication, tmp_path)
    path.write_bytes(original)
    (tmp_path / "bundle/observations.json").write_text('{"changed":[0.9]}')
    with pytest.raises(ValueError, match="bundle source changed"):
        selection.load_selection(publication, tmp_path)


def test_family_display_mismatch_is_rejected(tmp_path):
    path, data, publication = fixture_selection(tmp_path)
    data["routes"]["supplementary7"]["display_key"] = "supplementary/figure_S7"
    path.write_text(json.dumps(data))
    publication["render_selection_contract"]["sha256"] = selection.sha(path)
    with pytest.raises(ValueError, match="family/display key mismatch"):
        selection.load_selection(publication, tmp_path)


def test_selected_variant_runs_once_and_base_reader_does_not_redraw_it(tmp_path, monkeypatch):
    _path, _data, publication = fixture_selection(tmp_path)
    pub = tmp_path / "publication.json"
    pub.write_text(json.dumps(publication))
    monkeypatch.setattr(portfolio, "PUBLICATION_PATH", pub)
    monkeypatch.setattr(portfolio, "ROOT", tmp_path)
    calls = []

    def run(script, args):
        calls.append(script)
        stage = Path(args[args.index("--out") + 1])
        stage.mkdir(parents=True)
        (stage / "figure2.png").write_bytes(b"reviewedPNG")
        (stage / "figure2.svg").write_bytes(b"reviewedSVG")
        (stage / "figure2.caption.txt").write_text("Source caption.\n")
        (stage / "figure2_contract.json").write_text(json.dumps({
            "caption": "Source caption.", "png_sha256": selection.sha(stage / "figure2.png"),
            "svg_sha256": selection.sha(stage / "figure2.svg")}))

    installed = []
    monkeypatch.setattr(portfolio, "run", run)
    monkeypatch.setattr(portfolio, "install", lambda b, row, contract, out, key, stem:
                        installed.append((key, stem, row)))
    portfolio.render(SimpleNamespace(INPUTS={}, RENDERS={}), tmp_path / "out", [2], [])
    assert calls == ["selected.py"]
    assert installed[0][:2] == ("figure2", "figure2")
    assert installed[0][2]["caption"] == "Source caption."
    assert installed[0][2]["source_inputs"][str(tmp_path / "bundle/observations.json")]


def test_record_adapter_rejects_asset_path_or_caption_disagreement(tmp_path):
    _path, data, _publication = fixture_selection(tmp_path)
    route = data["routes"]["figure2"]
    (tmp_path / "figure2.caption.txt").write_text("Exact source caption.\n")
    (tmp_path / "figure2.png").write_bytes(b"PNG")
    (tmp_path / "figure2.svg").write_bytes(b"SVG")
    row = {"caption": "Exact source caption.", "png_sha256": selection.sha(tmp_path / "figure2.png"),
           "svg_sha256": selection.sha(tmp_path / "figure2.svg")}
    assert selection.normalize_record(row, tmp_path, route, {})["caption"] == row["caption"]
    with pytest.raises(ValueError, match="source-caption file differs"):
        selection.normalize_record(dict(row, caption="Altered."), tmp_path, route, {})
    with pytest.raises(ValueError, match="asset path differs"):
        selection.normalize_record(dict(row, path=str(tmp_path / "other.png")), tmp_path, route, {})
    source = tmp_path / "original.json"
    source.write_text('{"original":true}')
    pins = {str(source): selection.sha(source)}
    with pytest.raises(ValueError, match="conflicts with reviewed selection pin"):
        selection.normalize_record(dict(row, source_inputs={str(source): "0" * 64}), tmp_path, route, pins)
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="input changed before asset installation"):
        selection.normalize_record(row, tmp_path, route, pins)


def test_supported_catalog_loader_updates_existing_caption_references(tmp_path):
    old_path = portfolio.PUBLICATION_PATH
    original = json.loads(old_path.read_text())
    revised = copy.deepcopy(original)
    revised["figures"][1]["caption"] = "Figure 2 | Explicit reviewed catalogue."
    path = tmp_path / "reviewed.json"
    path.write_text(json.dumps(revised))
    reference = portfolio.V.MAIN_CAPTIONS
    try:
        portfolio.configure_publication(path)
        assert portfolio.V.MAIN_CAPTIONS is reference
        assert reference[2] == revised["figures"][1]["caption"]
        assert captions.CONTRACT_PATH == path
    finally:
        portfolio.configure_publication(old_path)


def test_source_map_records_actual_six_point_five_inch_png_geometry(tmp_path, monkeypatch):
    contract = tmp_path / "publication.json"
    contract.write_text("{}")
    records = {key: {"key": key, "caption": "Reviewed.", "panels": {}, "sources": []}
               for key in selection.FAMILIES}
    monkeypatch.setattr(captions, "ROOT", tmp_path)
    monkeypatch.setattr(captions, "CONTRACT_PATH", contract)
    monkeypatch.setattr(captions, "RECORDS", records)
    out = tmp_path / "plates"
    out.mkdir()
    Image.new("RGB", (2925, 4041), "white").save(out / "figure3.png", dpi=(450, 450))
    report = captions.write_map(out_dir=out)
    row = next(r for r in report["main"] if r["key"] == "figure3")
    with Image.open(out / "figure3.png") as image:
        assert row["width_inches"] == image.width / image.info["dpi"][0]
        assert row["height_inches"] == image.height / image.info["dpi"][1]
    # PNG stores an integer pixels/metre field, which quantizes requested DPI.
    assert row["width_inches"] == pytest.approx(6.5, abs=0.0003)
    assert row["height_inches"] == pytest.approx(8.98, abs=0.0003)
    assert row["embedding_width_inches"] == 6.5


def test_actual_temporal_s6_record_names_existing_exact_portable_sources():
    """Exercise the real renderer and adapter, including the former synthetic input key."""
    import temporal_blood_support_20261007 as temporal
    from tempfile import TemporaryDirectory
    root = HERE.parents[2]
    bundle = root / ".scratchpad/reader_revision_20261007/production/display_bundle/temporal_s6"
    base = bundle.parent / "base_sources.json"
    with TemporaryDirectory(dir=root / ".scratchpad", prefix="test_s6_actual_sources_") as name:
        stage = Path(name)
        record = temporal.render(bundle, stage, base)
        source = str((bundle / "scoped_support.json").resolve())
        assert record["source_inputs"][source] == selection.sha(Path(source))
        assert "portable_scoped_support" not in record["source_inputs"]
        for path, digest in record["source_inputs"].items():
            assert Path(path).is_file() and selection.sha(Path(path)) == digest
        route = {"family_key": "supplementary7", "display_key": "supplementary/figure_S6",
                 "asset_stem": "figure_S6", "caption_file": "figure_S6.caption.txt"}
        normalized = selection.normalize_record(record, stage, route, {})
        assert normalized["source_inputs"][source] == record["source_inputs"][source]
        assert record["retained_B_C_pixels_exact"] and record["retained_B_C_artist_signatures_unchanged"]
