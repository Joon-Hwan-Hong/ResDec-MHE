"""The 8 October selection: first-mention numbering, exact pins, captions and PsychAD readings."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/audit"))
import framework_portfolio_20261008 as dispatcher
import portfolio_numbering as numbering
import reader_revision_20261008 as revision
import render_selection_20261008 as selection


def publication(mapping=dispatcher.MAPPING, path=dispatcher.SELECTION):
    return {"supplementary_family_to_display": dict(mapping),
            "render_selection_contract": {"path": str(path), "sha256": selection.sha(path)}}


def current_selection(tmp_path):
    """The selection with its caption pin refreshed, as promotion does after caption finalization."""
    data = json.loads(dispatcher.SELECTION.read_text())
    captions = "scripts/manuscript/figures/reader_revision_captions_20261008.json"
    data["code_sha256"][captions] = selection.sha(ROOT / captions)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(data))
    return path


def test_identity_family_displays_first_and_gene_evidence_second():
    keys = selection.families(dispatcher.MAPPING)
    assert keys["supplementary2"] == "supplementary/figure_S1"   # source_quality family
    assert keys["supplementary4"] == "supplementary/figure_S2"   # gene_methods family
    assert keys["supplementary10"] == "supplementary/figure_S5"
    assert numbering.SUPPLEMENTARY_FAMILIES[2] == "source_quality"
    assert numbering.SUPPLEMENTARY_FAMILIES[4] == "gene_methods"
    # The 8 October contract's mapping governs its display numbers; the 8 October b promotion archived it.
    import portfolio_sources
    archived = ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/publication_contract.json"
    live = HERE / "publication_contract.json"
    portfolio_sources.configure_publication(archived if archived.exists() else live)
    try:
        assert numbering.supplementary_number(2) == 1 and numbering.supplementary_number(4) == 2
    finally:
        portfolio_sources.configure_publication(live)


def test_selection_loads_with_exact_pins_and_refuses_a_mismatched_mapping(tmp_path):
    # framework_portfolio.py now carries the nested 20261008b dispatch blocks; the 8 October
    # loader accepts it through dispatch_20261008b only when stripping them gives the pin.
    import dispatch_20261008b as dispatch

    path = current_selection(tmp_path)
    data, pins = dispatch.load_selection_v2_live(publication(path=path), ROOT)
    assert data["schema"] == selection.SCHEMA and len(data["routes"]) == 12
    assert {k for k, r in data["routes"].items() if r["mode"] == "base"} == {"figure1", "figure4", "supplementary10"}
    assert all(Path(p).is_file() for p in pins)
    swapped = dict(dispatcher.MAPPING, source_quality=2, gene_methods=1)
    with pytest.raises(ValueError, match="mapping differs"):
        dispatch.load_selection_v2_live(publication(swapped, path), ROOT)
    with pytest.raises(ValueError, match="displays 1-6"):
        selection.families(dict(dispatcher.MAPPING, gene_methods=1))


def test_draft_captions_respect_the_caption_contract():
    mapping = dispatcher.MAPPING
    family_ids = numbering.SUPPLEMENTARY_FAMILIES
    assert set(revision.CAPTIONS) == set(revision.ROUTES) == set(revision.PANELS)
    for key, caption in revision.CAPTIONS.items():
        assert len(caption.split()) <= 260
        assert "—" not in caption and "Focal mapped group" not in caption and "Splatter" not in caption
        if key.startswith("figure"):
            assert caption.startswith(f"Figure {key.removeprefix('figure')} |")
        else:
            number = mapping[family_ids[int(key.removeprefix("supplementary"))]]
            assert caption.startswith(f"Supplementary Figure {number} |")
        for letter in revision.PANELS[key]:
            assert f"{letter})" in caption or f"{letter}–" in caption or f"–{letter})" in caption


def test_dispatcher_refuses_canonical_and_manuscript_destinations():
    for path in (ROOT / "outputs/canonical/manuscript_figures", ROOT / "docs/manuscript/figures"):
        with pytest.raises(ValueError, match="protected"):
            dispatcher.refuse_protected(path)


def test_figure3c_recorded_readings_reproduce_from_saved_vectors():
    import verify_psychad_readings_20261008 as verify

    if not all(Path(r["path"]).is_file() for r in json.loads(verify.REVIEW.read_text())["ensembles"]):
        pytest.skip("Saved PsychAD prediction archives are not present on this machine")
    result = verify.verify()
    assert result["status"] == "PASS" and result["n_frozen_model_readings"] == 20 and result["n_ensembles"] == 4
    ensembles = {(r["route"], r["pathology_mode"]): r["recorded_rounded_4dp"]
                 for r in result["rows"] if r["kind"] == "five_model_ensemble"}
    assert ensembles == {("raw", "composite"): "0.5773", ("raw", "zeros"): "0.5656",
                         ("copath", "composite"): "0.3157", ("copath", "zeros"): "0.3053"}
    assert [row[:2] for row in revision.PSYCHAD_ROWS] == list(ensembles)
