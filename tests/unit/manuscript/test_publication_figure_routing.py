"""A rebuild must select current scientific families and preserve displayed labels."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[3] / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))
import biological_story_views as views
import build_portfolio as builder
import framework_portfolio as portfolio
import portfolio_captions as captions
import portfolio_numbering as numbering


def test_six_family_mapping_excludes_benchmarks_and_handles_retained_family_ten():
    # Display order follows the active contract's family-to-display mapping.
    mapping = numbering.active_numbers()
    order = sorted(numbering.SUPPLEMENTARY_FAMILIES, key=lambda f: mapping[numbering.SUPPLEMENTARY_FAMILIES[f]])
    assert [numbering.supplementary_family(n) for n in range(1, 7)] == order
    assert set(order) == {2, 3, 4, 7, 8, 10}
    assert numbering.remap_panel_destination("S10A and S7B") == "S5A and S6B"
    assert numbering.remap_supplementary_references("Supplementary Figures 10A and 7B") == "Supplementary Figures 5A and 6B"
    assert 1 not in numbering.SUPPLEMENTARY_FAMILIES
    for family in numbering.SUPPLEMENTARY_FAMILIES:
        assert numbering.supplementary_family(numbering.supplementary_number(family)) == family
    with pytest.raises(ValueError, match="excluded"):
        numbering.supplementary_number(1)


@pytest.fixture
def contract(tmp_path):
    """The live contract when it is the 8 October one, else the post-promotion contract."""
    import shutil, uuid
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/audit"))
    import promote_figures_20261008 as promote
    archived = promote.ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/publication_contract.json"
    if archived.exists():  # the 8 October contract, superseded by the 8 October b promotion
        yield archived
        captions.configure_publication(HERE / "publication_contract.json")
        portfolio.PUBLICATION_PATH = (HERE / "publication_contract.json").resolve()
        return
    if promote.ARCHIVE.exists():
        yield promote.PUBLICATION
        return
    directory = promote.ROOT / ".scratchpad" / f"pytest_routing_{uuid.uuid4().hex}"
    directory.mkdir(parents=True)
    path = directory / "publication_contract.json"
    path.write_text(json.dumps(promote.plan(json.loads(promote.MANIFEST.read_text()), prose=False)["publication"]))  # map mocked
    try:
        yield path
    finally:
        captions.configure_publication(HERE / "publication_contract.json")
        portfolio.PUBLICATION_PATH = (HERE / "publication_contract.json").resolve()
        shutil.rmtree(directory, ignore_errors=True)


@pytest.mark.parametrize("arguments,expected_main,expected_supp,framework", [
    ([], [2, 3, 4, 5, 6], [2, 4, 3, 8, 10, 7], True),
    (["--main", "1"], [], [], True),
    (["--main", "2", "6", "--supplementary", "1", "6"], [2, 6], [2, 7], False),
    (["--supplementary", "4"], [], [8], False),
])
def test_default_and_selected_commands_route_the_current_portfolio(tmp_path, monkeypatch, contract,
                                                                   arguments, expected_main,
                                                                   expected_supp, framework):
    calls = []
    monkeypatch.setattr(builder.S, "OUT", tmp_path)
    monkeypatch.setattr(builder, "start", lambda: None)
    monkeypatch.setattr(builder, "registered_inputs", lambda: None)
    monkeypatch.setattr(builder, "framework", lambda: calls.append("framework"))
    monkeypatch.setattr(views, "render", lambda *a, **k: calls.append(k))
    monkeypatch.setattr(captions, "write_map", lambda *a, **k: calls.append("map"))
    builder.main(arguments + ["--publication-contract", str(contract), "--output-dir", str(tmp_path)])
    assert ("framework" in calls) == framework
    render = next(item for item in calls if isinstance(item, dict))
    assert render["mains"] == expected_main
    assert render["supplements"] == expected_supp
    assert calls[-1] == "map"


def test_map_only_never_calls_a_renderer(tmp_path, monkeypatch, contract):
    monkeypatch.setattr(builder.S, "OUT", tmp_path)
    monkeypatch.setattr(builder, "start", lambda: None)
    monkeypatch.setattr(builder, "registered_inputs", lambda: None)
    monkeypatch.setattr(views, "render", lambda *a, **k: pytest.fail("Map-only rendered a plate"))
    monkeypatch.setattr(builder, "framework", lambda: pytest.fail("Map-only exported Figure1"))
    monkeypatch.setattr(captions, "write_map", lambda *a, **k: None)
    builder.main(["--map-only", "--publication-contract", str(contract), "--output-dir", str(tmp_path)])


def test_publication_captions_use_display_numbers_and_the_complete_gene_table():
    captions.validate_caption_caps()
    assert len(captions.MAIN_CAPTIONS) == 6
    assert len(captions.SUPP_CAPTIONS) == 6
    for family, text in captions.SUPP_CAPTIONS.items():
        assert text.startswith(f"Supplementary Figure {numbering.supplementary_number(family)} |")
    assert "Table S3" in captions.SUPP_CAPTIONS[4]
    assert "Table S9" not in captions.SUPP_CAPTIONS[4]
    assert set(captions.MAIN_PANELS[1]) == set("ABC")


def test_extra_supplement_cannot_silently_reenter_publication():
    with pytest.raises(ValueError, match="six-figure cap"):
        captions.validate_caption_caps(supplementary={n: "Caption" for n in range(1, 8)})
