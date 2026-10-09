"""Editorial selection preserves source libraries and still rejects broken bindings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/manuscript"))
import json

import review
from checks import check_citations
from docx_lib import Para
from review import check_tense, prose_units


def test_retired_claim_can_keep_its_native_library_record(tmp_path):
    ris = tmp_path / "references.ris"
    ris.write_text("TY  - JOUR\nDO  - 10.0000/used\nER  - \n\n"
                   "TY  - JOUR\nDO  - 10.0000/retained-library\nER  - \n")
    assert check_citations(["10.0000/used"], ris,
                           {"10.0000/used", "10.0000/retained-library"}) == []
    assert {f.rule for f in check_citations(["10.0000/used"], ris,
                                          {"10.0000/used"})} == {"CIT-2"}


def test_native_store_does_not_replace_a_missing_ris_binding(tmp_path):
    ris = tmp_path / "references.ris"
    ris.write_text("TY  - JOUR\nDO  - 10.0000/used\nER  - \n")
    findings = check_citations(["10.0000/missing"], ris,
                               {"10.0000/used", "10.0000/missing"})
    assert {f.rule for f in findings} == {"CIT-1"}


def test_caption_decoder_is_separate_from_results_reporting_tense():
    listing = [Para(0, "Heading1", "Results", 1),
               Para(1, "BodyText", "The model shows a donor association.", 1),
               Para(2, "BodyText", "Figure 1 | Shade shows mean recorded correlation.", 1)]
    paragraphs = [text for top, _, text in prose_units(listing) if top == "Results"]
    assert paragraphs == ["The model shows a donor association."]
    assert len(check_tense(paragraphs)) == 1


def test_current_selection_does_not_require_an_unrelated_historical_screen(tmp_path, monkeypatch):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "selected_claims": {"cellular": {"text_anchors": ["supported neuronal comparison"]}},
        "omitted_analysis_families": {"screen": {"reason": "Serves no retained claim."}},
    }))
    monkeypatch.setattr(review, "SELECTION", selection)
    assert review.check_coverage("supported neuronal comparison") == []
    assert review.check_coverage("unrelated historical value")


def test_missing_omission_reason_remains_visible(tmp_path, monkeypatch):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "selected_claims": {"cellular": {"text_anchors": ["retained"]}},
        "omitted_analysis_families": {"screen": {}},
    }))
    monkeypatch.setattr(review, "SELECTION", selection)
    assert any("no selection reason" in f.message for f in review.check_coverage("retained"))
