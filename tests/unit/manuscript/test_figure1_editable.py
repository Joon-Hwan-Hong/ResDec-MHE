"""Exercise the author-editable output contract without research inputs or fits."""

import hashlib
import importlib.util
import json
import runpy
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import pytest

FIGURES = Path(__file__).resolve().parents[3] / "scripts/manuscript/figures"


def load(name):
    spec = importlib.util.spec_from_file_location(name, FIGURES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DESIGN = load("figure1_design")
PPTX = load("export_figure1_pptx")


def tiny_png():
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0\0\0\0\xff\xff\xff\xff\xff"))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def bundle(tmp_path):
    path = tmp_path / "assets"
    path.mkdir()
    data = tiny_png()
    rows = []
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    for name in sorted(DESIGN.required_assets(geometry)):
        (path / name).write_bytes(data)
        rows.append({"filename": name, "sha256": hashlib.sha256(data).hexdigest()})
    (path / "asset_sources.json").write_text(json.dumps({"assets": rows}))
    return path


def test_existing_author_pptx_refusal_preserves_bytes_and_directory(tmp_path, bundle):
    destination = tmp_path / "author.pptx"
    original = b"author-edited slide content"
    destination.write_bytes(original)
    before = set(tmp_path.iterdir())
    with pytest.raises(FileExistsError, match="already exists"):
        PPTX.export_geometry(DESIGN.build_geometry(bundle), destination)
    assert destination.read_bytes() == original
    assert set(tmp_path.iterdir()) == before


def test_asset_tamper_refuses_geometry_before_export(bundle):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    name = min(DESIGN.required_assets(geometry))
    (bundle / name).write_bytes(tiny_png() + b"changed")
    with pytest.raises(ValueError, match="Changed framework source"):
        DESIGN.build_geometry(bundle)


def test_late_author_file_creation_cannot_be_clobbered(tmp_path, bundle, monkeypatch):
    destination = tmp_path / "author.pptx"
    original = b"author created this while export was running"
    real_link = PPTX.os.link

    def late_create(source, target):
        Path(target).write_bytes(original)
        real_link(source, target)

    monkeypatch.setattr(PPTX.os, "link", late_create)
    with pytest.raises(FileExistsError):
        PPTX.export_geometry(DESIGN.build_geometry(bundle), destination)
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob(".figure1-pptx-*"))
    assert not destination.with_suffix(".pptx.package.json").exists()


def test_picture_tamper_refuses_package_before_output_write(tmp_path, bundle):
    geometry = DESIGN.build_geometry(bundle)
    picture = next(n for n in geometry["nodes"] if n["kind"] == "image")
    picture["sha256"] = "0" * 64
    destination = tmp_path / "figure.pptx"
    with pytest.raises(ValueError, match="picture changed"):
        PPTX.export_geometry(geometry, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".figure1-pptx-*"))


def test_pptx_contains_fifteen_source_pictures_and_native_text_vectors(
    tmp_path, bundle
):
    geometry = DESIGN.build_geometry(bundle)
    destination = tmp_path / "figure.pptx"
    PPTX.export_geometry(geometry, destination)
    with zipfile.ZipFile(destination) as package:
        slide = ET.fromstring(package.read("ppt/slides/slide1.xml"))
        ns = PPTX.NS
        pictures = slide.findall(".//p:pic", ns)
        native = slide.findall(".//p:sp", ns)
        assert len(pictures) == 15
        assert len(native) == sum(node["kind"] != "image" for node in geometry["nodes"])
        # An empty native text object serializes as <a:t/>. ElementTree returns
        # None for that valid empty string; compare the visible text semantics.
        values = [n.text or "" for n in slide.findall(".//a:t", ns)]
        expected = [
            line
            for node in geometry["nodes"]
            if node["kind"] == "text"
            for line in node["text"].split("\n")
        ]
        assert values == expected
        if geometry["panels"] == ["A", "B", "C", "D"]:
            assert "Foundation model + molecular encoders" in values
            assert "Brain, blood or combined inputs" in values
        media = [name for name in package.namelist() if name.startswith("ppt/media/")]
        assert len(media) == 15
        assert all(package.read(name) == tiny_png() for name in media)
        types = ET.fromstring(package.read("[Content_Types].xml"))
        presentation = next(
            n for n in types if n.get("PartName") == "/ppt/presentation.xml"
        )
        assert presentation.get("ContentType").endswith("presentation.main+xml")


def test_geometry_rebuild_has_no_accumulated_objects(bundle):
    first = DESIGN.build_geometry(bundle)
    second = DESIGN.build_geometry(bundle)
    assert first["nodes"] == second["nodes"]
    names = [node["id"] for node in second["nodes"]]
    assert len(names) == len(set(names))


def test_compact_page_and_matrix_side_labels_survive_native_export(tmp_path, bundle):
    geometry = DESIGN.build_geometry(bundle)
    geometry.update(
        width=1120, height=1320, width_inches=7.25, height_inches=7.25 * 1320 / 1120
    )
    label = next(node for node in geometry["nodes"] if node["kind"] == "text")
    label.update(text="Populations", rotation=-90)
    markup = ET.fromstring(DESIGN.svg(geometry))
    assert markup.get("viewBox") == "0 0 1120 1320"
    rotation = next(node for node in markup.iter() if node.get("id") == label["id"])
    assert "rotate(-90" in rotation.get("transform", "")

    destination = tmp_path / "compact.pptx"
    PPTX.export_geometry(geometry, destination)
    with zipfile.ZipFile(destination) as package:
        presentation = ET.fromstring(package.read("ppt/presentation.xml"))
        size = presentation.find("p:sldSz", PPTX.NS)
        assert int(size.get("cx")) == round(7.25 * 914400)
        assert int(size.get("cy")) == round(7.25 * 1320 / 1120 * 914400)
        slide = ET.fromstring(package.read("ppt/slides/slide1.xml"))
        shape = next(
            node
            for node in slide.findall(".//p:sp", PPTX.NS)
            if node.find("p:nvSpPr/p:cNvPr", PPTX.NS).get("name") == label["id"]
        )
        assert shape.find("p:spPr/a:xfrm", PPTX.NS).get("rot") == "-5400000"
        assert "Populations" in [node.text for node in shape.findall(".//a:t", PPTX.NS)]


def test_ordinary_browser_render_preserves_author_pptx(tmp_path, bundle, monkeypatch):
    monkeypatch.syspath_prepend(str(FIGURES))
    monkeypatch.setitem(sys.modules, "figure1_design", DESIGN)
    renderer = load("figure1_html")
    destination = tmp_path / "render"
    destination.mkdir()
    author_file = destination / "figure1_editable.pptx"
    author_file.write_bytes(b"author-owned PPTX")

    def browser_stub(command, check):
        stage = Path(command[3])
        for name in ["figure1.svg", "figure1.png", "figure1.word-width.png"]:
            (stage / name).write_bytes(b"fixture browser export")
        (stage / "figure1.browser.json").write_text(
            json.dumps({"out_of_bounds": [], "text_overlaps": [],
                        "png_sha256": hashlib.sha256(b"fixture browser export").hexdigest(),
                        "png_resolution_metadata": {"chunk": "pHYs", "unit": "metre",
                                                    "pixels_per_metre": [23622, 23622],
                                                    "requested_dpi": 600}})
        )

    monkeypatch.setattr(renderer.subprocess, "run", browser_stub)
    renderer.render_framework(destination, bundle)
    assert author_file.read_bytes() == b"author-owned PPTX"
    assert not (destination / "figure1_editable.pptx.package.json").exists()


def test_three_panel_geometry_uses_its_selected_asset_names_and_directory(
    tmp_path, bundle, monkeypatch
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry["panels"] = ["A", "B", "C"]
    geometry["asset_directory"] = str(bundle)
    image = next(n for n in geometry["nodes"] if n["kind"] == "image")
    old = Path(image["path"]).name
    replacement = "updated_population_input.png"
    (bundle / replacement).write_bytes((bundle / old).read_bytes())
    provenance = json.loads((bundle / "asset_sources.json").read_text())
    next(n for n in provenance["assets"] if n["filename"] == old)["filename"] = (
        replacement
    )
    (bundle / "asset_sources.json").write_text(json.dumps(provenance))
    image["path"] = replacement
    source = tmp_path / "three.json"
    source.write_text(json.dumps(geometry))
    monkeypatch.setattr(DESIGN, "GEOMETRY", source)
    built = DESIGN.build_geometry()
    assert built["panels"] == ["A", "B", "C"]
    assert replacement in DESIGN.required_assets(built)
    assert all(
        Path(n["path"]).parent == bundle for n in built["nodes"] if n["kind"] == "image"
    )
    assert DESIGN.resolve_asset_directory() == bundle
    assert (
        DESIGN.resolve_asset_directory(tmp_path / "explicit") == tmp_path / "explicit"
    )
    destination = tmp_path / "three.pptx"
    PPTX.export_geometry(built, destination)
    with zipfile.ZipFile(destination) as package:
        slide = ET.fromstring(package.read("ppt/slides/slide1.xml"))
        assert len(slide.findall(".//p:pic", PPTX.NS)) == 15


@pytest.mark.parametrize(
    "panels,arrows",
    [(["A", "C"], 1), (["A", "B", "C", "D", "E"], 1), (["A", "B", "C"], 2)],
)
def test_invalid_panel_or_arrow_contract_refuses(
    tmp_path, bundle, monkeypatch, panels, arrows
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry["panels"] = panels
    geometry["local_arrows"] = geometry["local_arrows"] * arrows
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(geometry))
    monkeypatch.setattr(DESIGN, "GEOMETRY", source)
    with pytest.raises(ValueError, match="sequential panels"):
        DESIGN.build_geometry(bundle)


def test_relative_geometry_asset_directory_is_project_root_relative(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(DESIGN, "ROOT", tmp_path)
    assert (
        DESIGN.resolve_asset_directory(spec={"asset_directory": "curated/assets"})
        == tmp_path / "curated/assets"
    )


def test_browser_default_honours_geometry_asset_directory(
    tmp_path, bundle, monkeypatch
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry.update(panels=["A", "B", "C"], asset_directory=str(bundle))
    source = tmp_path / "configured.json"
    source.write_text(json.dumps(geometry))
    monkeypatch.setattr(DESIGN, "GEOMETRY", source)
    monkeypatch.setitem(sys.modules, "figure1_design", DESIGN)
    monkeypatch.syspath_prepend(str(FIGURES))
    renderer = load("figure1_html")

    def browser_stub(command, check):
        stage = Path(command[3])
        for name in ["figure1.svg", "figure1.png", "figure1.word-width.png"]:
            (stage / name).write_bytes(b"fixture browser export")
        (stage / "figure1.browser.json").write_text(
            json.dumps({"out_of_bounds": [], "text_overlaps": [],
                        "png_sha256": hashlib.sha256(b"fixture browser export").hexdigest(),
                        "png_resolution_metadata": {"chunk": "pHYs", "unit": "metre",
                                                    "pixels_per_metre": [23622, 23622],
                                                    "requested_dpi": 600}})
        )

    monkeypatch.setattr(renderer.subprocess, "run", browser_stub)
    destination = tmp_path / "default_browser"
    renderer.render_framework(destination)
    rendered = json.loads((destination / "figure1.geometry.json").read_text())
    assert rendered["panels"] == ["A", "B", "C"]
    assert all(
        Path(node["path"]).parent == bundle
        for node in rendered["nodes"]
        if node["kind"] == "image"
    )
    assert not list(destination.glob("*.pptx"))


def test_pptx_cli_default_passes_geometry_configured_assets(
    tmp_path, bundle, monkeypatch
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry.update(panels=["A", "B", "C"], asset_directory=str(bundle))
    source = tmp_path / "configured.json"
    source.write_text(json.dumps(geometry))
    monkeypatch.setattr(DESIGN, "GEOMETRY", source)
    monkeypatch.setitem(sys.modules, "figure1_design", DESIGN)
    called = []
    original = DESIGN.build_geometry

    def build(asset_dir=None):
        called.append(asset_dir)
        return original(asset_dir)

    monkeypatch.setattr(DESIGN, "build_geometry", build)
    destination = tmp_path / "default_cli.pptx"
    monkeypatch.setattr(
        sys, "argv", ["export_figure1_pptx.py", "--out", str(destination)]
    )
    runpy.run_path(str(FIGURES / "export_figure1_pptx.py"), run_name="__main__")
    assert called == [None]
    assert destination.exists()


def test_absolute_image_paths_select_exact_source_directory_without_optional_field(
    tmp_path, bundle, monkeypatch
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry.pop("asset_directory", None)
    for node in geometry["nodes"]:
        if node["kind"] == "image":
            node["path"] = str(bundle / Path(node["path"]).name)
    path = tmp_path / "absolute.json"
    path.write_text(json.dumps(geometry))
    monkeypatch.setattr(DESIGN, "GEOMETRY", path)
    built = DESIGN.build_geometry()
    assert DESIGN.resolve_asset_directory() == bundle
    assert all(
        Path(n["path"]).parent == bundle for n in built["nodes"] if n["kind"] == "image"
    )
    assert len(DESIGN.required_assets(built)) == 15


def test_mixed_absolute_image_directories_refuse_default_resolution(
    tmp_path, bundle, monkeypatch
):
    geometry = json.loads(DESIGN.GEOMETRY.read_text())
    geometry.pop("asset_directory", None)
    images = [node for node in geometry["nodes"] if node["kind"] == "image"]
    for node in images:
        node["path"] = str(bundle / Path(node["path"]).name)
    images[0]["path"] = str(tmp_path / "other" / Path(images[0]["path"]).name)
    with pytest.raises(ValueError, match="one exact directory"):
        DESIGN.resolve_asset_directory(spec=geometry)
    assert DESIGN.resolve_asset_directory(bundle, spec=geometry) == bundle
