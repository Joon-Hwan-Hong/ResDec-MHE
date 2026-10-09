"""Refusal fixtures for reviewed caption overrides and selected-asset copying."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[3] / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))
import framework_portfolio as portfolio


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def contract(
    tmp_path,
    monkeypatch,
    source="A precise source caption.",
    published="A precise reader caption.",
):
    path = tmp_path / "publication.json"
    row = {
        "key": "figure5",
        "caption": published,
        "caption_editorial_override": {
            "source_text": source,
            "source_text_sha256": digest(source),
            "published_text": published,
            "published_text_sha256": digest(published),
            "reason": "Reviewed reader wording; measurements unchanged.",
        },
    }
    path.write_text(json.dumps({"figures": [row]}))
    monkeypatch.setattr(portfolio, "PUBLICATION_PATH", path)
    return path, row


def test_editorial_override_requires_exact_source_and_exact_published_text(
    tmp_path, monkeypatch
):
    path, row = contract(tmp_path, monkeypatch)
    assert (
        portfolio.published_caption("A precise source caption.", "figure5")
        == row["caption"]
    )
    with pytest.raises(ValueError, match="differs from reviewed"):
        portfolio.published_caption("A changed source caption.", "figure5")
    row["caption"] = "Unreviewed inserted claim."
    path.write_text(json.dumps({"figures": [row]}))
    with pytest.raises(ValueError, match="differs from reviewed"):
        portfolio.published_caption("A precise source caption.", "figure5")


def test_changed_input_refuses_before_replacing_selected_assets(tmp_path, monkeypatch):
    contract(tmp_path, monkeypatch)
    source = tmp_path / "input.json"
    source.write_text('{"original": true}')
    record = {"source_inputs": {str(source): portfolio.sha(source)}}
    source.write_text('{"changed": true}')
    destination = tmp_path / "outputs"
    destination.mkdir()
    prior = destination / "figure5.png"
    prior.write_bytes(b"author reviewed prior figure")
    builder = SimpleNamespace(INPUTS={}, RENDERS={})
    with pytest.raises(ValueError, match="input changed after read"):
        portfolio.install(
            builder, record, tmp_path / "record.json", destination, "figure5", "figure5"
        )
    assert prior.read_bytes() == b"author reviewed prior figure"
    assert builder.INPUTS == builder.RENDERS == {}


def test_selected_render_dispatches_only_rna_family_and_explicit_empty_main_list(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        portfolio, "run", lambda script, arguments: calls.append((script, arguments))
    )

    def fake_install(builder, row, path, destination, key, stem):
        assert path.parent.name == "supplementary"
        calls.append((key, stem))

    monkeypatch.setattr(portfolio, "install", fake_install)
    original = json.loads
    monkeypatch.setattr(
        portfolio.json, "loads", lambda text: original(text) if text else {}
    )
    original_read = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *a, **k: (
            "{}"
            if path.name == "figure_S4_contract.json"
            else original_read(path, *a, **k)
        ),
    )
    builder = SimpleNamespace(INPUTS={}, RENDERS={})
    # The 8 October dispatch is under test; the 8 October b promotion archived its contract.
    archived = HERE.parents[2] / "outputs/canonical/manuscript_figures/archive_20261008b/publication_contract.json"
    if archived.exists():
        portfolio.configure_publication(archived)
    try:
        portfolio.render(builder, tmp_path, mains=[], supplements=[10])
    finally:
        portfolio.configure_publication(HERE / "publication_contract.json")
    script, args = calls[0]
    assert script == "framework_blood_bridge_time_20261006.py"
    assert args[args.index("--figures") + 1 :] == ["--supplementary4"]
    assert calls[1] == ("supplementary10", "supplementary/figure_S5")
    assert len(calls) == 2


def test_display_numbered_caption_skips_source_family_translation(
    tmp_path, monkeypatch
):
    path, row = contract(
        tmp_path,
        monkeypatch,
        source="See Table S4 and Fig. S2.",
        published="See Table S4 and Fig. S2.",
    )
    row["caption_numbering"] = "display"
    row.pop("caption_editorial_override")
    path.write_text(json.dumps({"figures": [row]}))
    assert portfolio.published_caption(row["caption"], "figure5") == row["caption"]
    with pytest.raises(ValueError, match="differs from reviewed"):
        portfolio.published_caption("See Table S3 and Fig. S2.", "figure5")


def test_new_contract_source_pins_and_implicit_asset_paths_are_checked(
    tmp_path, monkeypatch
):
    path, published = contract(
        tmp_path, monkeypatch, source="Reviewed.", published="Reviewed."
    )
    published["caption_numbering"] = "display"
    path.write_text(json.dumps({"figures": [published]}))
    source = tmp_path / "observations.json"
    source.write_text('{"original":true}')
    png = tmp_path / "figure_s2.png"
    png.write_bytes(b"PNG fixture")
    svg = tmp_path / "figure_s2.svg"
    svg.write_bytes(b"SVG fixture")
    record_path = tmp_path / "contract.json"
    record_path.write_text("{}")
    row = {
        "source_pins": {str(source): portfolio.sha(source)},
        "caption": "Reviewed.",
        "png_sha256": portfolio.sha(png),
        "svg_sha256": portfolio.sha(svg),
    }
    builder = SimpleNamespace(INPUTS={}, RENDERS={})
    destination = tmp_path / "out"
    portfolio.install(
        builder,
        row,
        record_path,
        destination,
        "figure5",
        "figure5",
        source_stem="figure_s2",
    )
    assert (destination / "figure5.png").read_bytes() == png.read_bytes()
    assert builder.RENDERS["figure5"]["caption_table_reference_map"] == {}
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="input changed after read"):
        portfolio.install(
            builder,
            row,
            record_path,
            destination,
            "figure5",
            "figure5",
            source_stem="figure_s2",
        )


@pytest.mark.parametrize("flag", [True, False, "true"])
def test_reader_flag_routes_selected_mains_and_s2_once(tmp_path, monkeypatch, flag):
    path = tmp_path / "publication.json"
    path.write_text(json.dumps({"reader_refinement_20261007": flag, "figures": []}))
    monkeypatch.setattr(portfolio, "PUBLICATION_PATH", path)
    monkeypatch.setattr(portfolio, "ROOT", tmp_path)
    monkeypatch.setattr(portfolio, "READER_DATA", tmp_path / "durable")
    runs = []
    installed = []

    def fake_run(script, args):
        runs.append((script, args))
        stage = Path(
            args[args.index("--out") + 1]
            if "--out" in args
            else args[args.index("--output-dir") + 1]
        )
        stage.mkdir(parents=True)
        if script == "reader_supplement_20261007.py":
            (stage / "contract.json").write_text("{}")
        else:
            selection = args[args.index("--figures") + 1 :]
            for number in selection:
                if isinstance(number, int):
                    (stage / f"figure{number}_contract.json").write_text("{}")
            if "--include-s2" in args:
                (stage / "figure_s2_contract.json").write_text("{}")

    monkeypatch.setattr(portfolio, "run", fake_run)
    monkeypatch.setattr(
        portfolio,
        "install",
        lambda b, r, c, d, k, s, **kwargs: installed.append((k, s, kwargs)),
    )
    portfolio.render(
        SimpleNamespace(INPUTS={}, RENDERS={}), tmp_path / "out", [2, 3, 4, 5, 6], [2]
    )
    scripts = [s for s, _a in runs]
    if flag is True:
        assert scripts == [
            "reader_refinement_20261007.py",
            "reader_supplement_20261007.py",
            "framework_blood_bridge_time_20261006.py",
        ]
        assert runs[0][1][runs[0][1].index("--figures") + 1 :] == [2, 3, 5]
        assert runs[-1][1][runs[-1][1].index("--figures") + 1 :] == [4, 6]
        assert (
            runs[1][1][runs[1][1].index("--data-file") + 1]
            == tmp_path / "durable/supplementary2.data.json"
        )
    else:
        assert scripts == [
            "framework_neuronal_regional_20261006.py",
            "framework_blood_bridge_time_20261006.py",
        ]
        assert runs[0][1][runs[0][1].index("--figures") + 1 :] == [2, 3, "--include-s2"]
        assert runs[-1][1][runs[-1][1].index("--figures") + 1 :] == [4, 5, 6]
    assert [k for k, _s, _kw in installed].count("supplementary2") == 1
