"""Guards added while drafting Methods, each paired with the defect it exists for.

Three of them shipped a wrong document before the test existed, which is why each case below
comes in both polarities: a rule that only ever passes is indistinguishable from no rule.

  YAS-3 label exemption   a taxonomy label has to be nameable ONCE so a result can be looked up
                          in the atlas it came from, and nameable nowhere else.
  import emphasis         Markdown asterisks are staging syntax. Two Supplementary Table
                          callouts shipped into the master reading "(**Supplementary Table 1**)"
                          and the bold pass then failed to match them.
  COV-1 boundary          coverage matched by SUBSTRING, so a finding's 99.9 was satisfied by an
                          unrelated 99.99 and the finding dropped off the owed list while
                          appearing nowhere in the manuscript.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
review = importlib.import_module("review")
docx_import = importlib.import_module("docx_import")

SENTENCE = ("The Allen taxonomy labels this supercluster Splatter and describes the similarity "
            "holding it together as weak.")


@pytest.fixture
def terms(tmp_path, monkeypatch):
    """A canonical-terms file carrying one banned label and one exempt sentence."""
    p = tmp_path / "canonical_terms.json"
    p.write_text(json.dumps({
        "terms": [{"canonical": "the sparse SST- and NPY-expressing population",
                   "never": ["Splatter", "the population"]}],
        "label_mentions_allowed": [SENTENCE],
    }))
    monkeypatch.setattr(review, "TERMS", p)
    monkeypatch.setattr(review, "SELECTION", tmp_path / "absent-selection.json")
    return p


def test_exempt_sentence_may_name_the_taxonomy_label(terms):
    assert review.check_terms(SENTENCE) == []


def test_an_unlisted_mention_of_the_same_label_still_refuses(terms):
    text = SENTENCE + "\n\nSplatter leads the roster in every seed."
    assert [f.rule for f in review.check_terms(text)] == ["YAS-3"]


def test_editing_the_exempt_sentence_withdraws_its_exemption(terms):
    """The allowlist keys on the whole sentence, so a reworded claim is a new decision."""
    edited = SENTENCE.replace("describes", "calls")
    assert [f.rule for f in review.check_terms(edited)] == ["YAS-3"]


def test_yas4_names_an_allowlist_entry_the_document_no_longer_contains(terms):
    """The guard for the coupling that cost two debugging rounds on 2026-08-30.

    An allowlist entry keys on the whole sentence. Editing that sentence voids its exemption
    silently, and the next save refuses under YAS-2 or YAS-3 naming a sentence that was fine
    before. This names the cause. It found a real orphan on its first run: a Results sentence had
    been reworded months earlier and its entry still claimed an exemption for the old text.
    """
    edited = SENTENCE.replace("describes", "calls")
    found = review.check_allowlist_orphans(edited)
    assert [f.rule for f in found] == ["YAS-4"]
    assert "label_mentions_allowed" in found[0].message


def test_yas4_stays_quiet_while_the_entry_still_matches(terms):
    assert review.check_allowlist_orphans(SENTENCE) == []


def test_yas4_survives_whitespace_reflow(terms):
    """A .docx round-trip reflows whitespace, so matching has to be on the flattened text."""
    reflowed = SENTENCE.replace(" ", "\n  ", 1)
    assert review.check_allowlist_orphans(reflowed) == []


def test_sentence_lookup_stops_at_a_paragraph_break(terms):
    """Without the newline on the right the span ran into the next paragraph, so no allowlist
    entry could ever match a sentence that ends one."""
    text = SENTENCE + "\n\nRebuilding on either vocabulary costs no data."
    assert review.check_terms(text) == []


def test_import_refuses_markdown_bold(tmp_path):
    md = "\n---\n\n# X\n\nA marked callout (**Supplementary Table 1**) must never reach the master.\n"
    with pytest.raises(ValueError, match="Markdown"):
        docx_import.blocks(md, "\n---\n")


def test_import_refuses_markdown_italic(tmp_path):
    md = "\n---\n\n# X\n\nAn *italicised* word is a run property and must not import as text.\n"
    with pytest.raises(ValueError, match="Markdown"):
        docx_import.blocks(md, "\n---\n")


def test_import_accepts_a_plain_callout(tmp_path):
    md = "\n---\n\n# X\n\nA plain callout (Supplementary Table 1) keeps its brackets unformatted.\n"
    styles = [s for s, _ in docx_import.blocks(md, "\n---\n")]
    assert styles == ["Heading1", "BodyText"]


def test_import_still_refuses_a_bracketed_staging_note():
    md = "\n---\n\n# X\n\n[GAP: the figure for this claim has no artifact yet]\n"
    with pytest.raises(ValueError, match="note rather than manuscript prose"):
        docx_import.blocks(md, "\n---\n")


@pytest.mark.parametrize("value,text,found", [
    ("99.9", "against 99.99 percent for microglia", False),
    ("99.9", "against 99.9 percent for microglia", True),
    ("99.9", "Purity was 99.9.", True),
    ("99.9", "The longer token was 99.9.3", False),
    ("0.932", "purity reached 10.932 in that pass", False),
    ("0.932", "purity reached 0.932 in that pass", True),
    ("0.8118", "The correlation was 0.8118.", True),
    ("0.8118", "The correlation was 0.8118", True),
    ("0.8118", "The correlation was 0.81189.", False),
    ("-0.2929", "The correlation was -0.2929.", True),
    ("-0.2929", "The correlation was -0.29290.", False),
    ("0.0001", "The pathway had q 0.0001.", True),
    ("0.342", "The corrected estimate was 0.3424.", False),
])
def test_coverage_matches_a_whole_number_not_a_substring(
        value, text, found, tmp_path, monkeypatch):
    """Exercise COV-1 itself: sentence punctuation permits an exact match, while
    longer numeric tokens and differently printed precision remain distinct."""
    inventory = tmp_path / "findings-inventory.md"
    inventory.write_text(f"| 1.1 | Control estimate | {value} | REPORTABLE |\n")
    config = tmp_path / "canonical_terms.json"
    config.write_text(json.dumps({"deferred_findings": {}, "figures_owed": {}}))
    monkeypatch.setattr(review, "INVENTORY", inventory)
    monkeypatch.setattr(review, "TERMS", config)
    # Exercise the inventory fallback without the real project's selection record.
    monkeypatch.setattr(review, "SELECTION", tmp_path / "absent-selection.json")
    findings = review.check_coverage(text)
    assert [f.rule for f in findings] == ([] if found else ["COV-1"])


# --- display equations, added when the Methods gained them -------------------------------

def _listing(*rows):
    from docx_lib import Para
    return [Para(i, s, t, 1) for i, (s, t) in enumerate(rows)]


def test_an_equation_does_not_split_the_paragraph_around_it():
    """A display equation preserves the prose unit used for the Results tense check."""
    listing = _listing(("Heading1", "Methods"), ("Heading2", "Resilience target"),
                       ("BodyText", "The target is the least-squares residual"),
                       ("BlockText", "r = y minus P b"),
                       ("BodyText", "so it is fixed once. Nothing refits it. Donors stay continuous."))
    units = review.prose_units(listing)
    assert len(units) == 1
    assert review.check_paragraph_size([t for _, _, t in units]) == []


def test_a_short_transition_is_allowed_without_certifying_its_intellectual_job():
    listing = _listing(("Heading1", "Methods"), ("Heading2", "X"),
                       ("BodyText", "We next tested the same association in SEA-AD."))
    units = review.prose_units(listing)
    assert review.check_paragraph_size([t for _, _, t in units]) == []


@pytest.mark.parametrize("paragraph", ["", "One sentence.", "First fact. Second fact.",
                                       "A. B. C. D. E. F. G. H."])
def test_paragraph_length_neither_refuses_nor_certifies_coherence(paragraph):
    """PAR-01 is a semantic reading requirement, including for long paragraphs."""
    assert review.check_paragraph_size([paragraph]) == []


def test_allowing_short_paragraphs_keeps_the_actual_heading_guard():
    assert review.check_paragraph_size(["We next assessed blood."]) == []
    assert [f.rule for f in review.check_headings(["Blood predicts resilience"])] == ["YAS-1"]


def test_two_plain_paragraphs_stay_two_units():
    listing = _listing(("Heading1", "Methods"), ("Heading2", "X"),
                       ("BodyText", "A. B. C."), ("BodyText", "D. E. F."))
    assert len(review.prose_units(listing)) == 2


SENT = "The serum metabolome predicts the residual in these donors."


def _tense_under(section):
    listing = _listing(("Heading1", section), ("Heading2", "A"), ("BodyText", SENT))
    units = review.prose_units(listing)
    return review.check_tense([t for top, _, t in units
                               if top.strip().lower().startswith("results")])


def test_present_tense_finding_in_results_refuses():
    assert [f.rule for f in _tense_under("Results")] == ["YAS-2"]


def test_procedural_present_in_methods_passes():
    """YAS-2 comes from the PI editing his RESULTS into the past. Methods uses the procedural
    present by convention, and running the rule there fired on eleven definitions."""
    assert _tense_under("Methods") == []


def test_an_equation_block_becomes_a_math_spec():
    """A blockquote in the staging file is an equation SPEC, rendered as OMML at insert time."""
    md = "\n---\n\n# X\n\n> r = y - P\\hat{\\beta}\n"
    items = docx_import.blocks(md, "\n---\n")
    assert items[-1] == ("equation", r"r = y - P\hat{\beta}")


def test_num3_refuses_a_reported_constant_hidden_in_an_equation(tmp_path):
    """The prose checks read w:t and math lives in m:t, so an equation is a good place for a
    constant to hide. NUM-3 lets a bare single digit through as notation and holds anything
    else to the ledger."""
    import importlib
    checks = importlib.import_module("checks")
    ledger = tmp_path / "number_ledger.json"
    ledger.write_text("{}")
    notation = checks.check_math_numbers("a_j = x^2 + b_1 - c_0", ledger, ROOT)
    assert notation == [], [str(f) for f in notation]
    hidden = checks.check_math_numbers("kappa = 10000", ledger, ROOT)
    assert [f.rule for f in hidden] == ["NUM-3"]


def test_omml_builds_real_word_math():
    """Fractions, radicals, n-ary operators and accents become their own OMML elements, not
    words in a sentence."""
    import importlib
    omml = importlib.import_module("omml")
    from lxml import etree
    M = omml.M
    node = omml.display_equation(r"T = \frac{\sqrt{n} \, \bar{R}}{sd(R)}")
    tags = {e.tag.split("}")[-1] for e in node.iter()}
    assert {"oMathPara", "oMath", "f", "num", "den", "rad", "acc"} <= tags, sorted(tags)
    etree.tostring(node)


def test_omml_symbols_do_not_leak_as_backslash_text():
    import importlib
    omml = importlib.import_module("omml")
    assert "\\" not in omml.plain_text(r"\Delta\delta = \delta_{\tau} - \epsilon")
    assert "\u2212" in omml.plain_text(r"a - b"), "a hyphen in math must render as a minus sign"


def test_math_extraction_separates_runs():
    """Joining runs without a separator merged an integral's limits into the constant 01."""
    import importlib
    omml = importlib.import_module("omml")
    text = omml.plain_text(r"\int_{0}^{1}{f}")
    assert "01" not in text


# ------------------------------------------------------- COV-3 literature coverage

def _cov3(tmp_path, blob, cited):
    """Run COV-3 against a coverage file written for the test."""
    import importlib, json, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts/manuscript"))
    review = importlib.import_module("review")
    f = tmp_path / "literature_coverage.json"
    f.write_text(json.dumps(blob))
    was, review.LIT_COVERAGE = review.LIT_COVERAGE, f
    try:
        return review.check_literature_coverage(cited)
    finally:
        review.LIT_COVERAGE = was


def test_cov3_fires_on_a_finding_with_no_disposition(tmp_path):
    """The whole point: a research finding nobody decided about must not pass silently."""
    found = _cov3(tmp_path, {"findings": {"x": {"what": "something"}}}, [])
    assert [f.rule for f in found] == ["COV-3"]
    assert "no disposition" in found[0].message


def test_cov3_fires_when_a_cited_finding_is_not_actually_cited(tmp_path):
    found = _cov3(tmp_path, {"findings": {"x": {"what": "y", "disposition": "cited",
                                                "doi": "10.9999/absent"}}}, [])
    assert [f.rule for f in found] == ["COV-3"]
    assert "not in the document" in found[0].message


def test_cov3_is_clean_when_every_finding_is_disposed(tmp_path):
    """The negative twin: a rule that fires on everything is not a working rule."""
    blob = {"findings": {
        "a": {"what": "p", "disposition": "cited", "doi": "10.1214/10-STS330"},
        "b": {"what": "q", "disposition": "discussion"},
        "c": {"what": "r", "disposition": "excluded", "why": "not needed"},
        "d": {"what": "s", "disposition": "unciteable", "why": "does not resolve"}}}
    assert _cov3(tmp_path, blob, ["10.1214/10-sts330"]) == []


def test_cov3_matches_the_doi_case_insensitively(tmp_path):
    """A DOI is case-insensitive and the store and the .ris disagree on case in practice."""
    blob = {"findings": {"a": {"what": "p", "disposition": "cited", "doi": "10.48550/ARXIV.1703.01365"}}}
    assert _cov3(tmp_path, blob, ["10.48550/arxiv.1703.01365"]) == []


def test_cov3_reports_a_missing_coverage_file_rather_than_passing(tmp_path):
    import importlib, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts/manuscript"))
    review = importlib.import_module("review")
    was, review.LIT_COVERAGE = review.LIT_COVERAGE, tmp_path / "absent.json"
    try:
        found = review.check_literature_coverage([])
    finally:
        review.LIT_COVERAGE = was
    assert [f.rule for f in found] == ["COV-3"]


def _callout_doc(*runs, section="Results", style="BodyText"):
    """A real Word paragraph with formatting boundaries independent of the callout text."""
    from types import SimpleNamespace
    from lxml import etree
    from docx_lib import W

    heading = etree.Element(W + "p")
    hpr = etree.SubElement(heading, W + "pPr")
    etree.SubElement(hpr, W + "pStyle").set(W + "val", "Heading1")
    etree.SubElement(etree.SubElement(heading, W + "r"), W + "t").text = section
    paragraph = etree.Element(W + "p")
    ppr = etree.SubElement(paragraph, W + "pPr")
    etree.SubElement(ppr, W + "pStyle").set(W + "val", style)
    for text, bold in runs:
        run = etree.SubElement(paragraph, W + "r")
        if bold is not None:
            rpr = etree.SubElement(run, W + "rPr")
            b = etree.SubElement(rpr, W + "b")
            if not bold:
                b.set(W + "val", "0")
        etree.SubElement(run, W + "t").text = text
    return SimpleNamespace(paras=[heading, paragraph], payload={})


@pytest.mark.parametrize("label", ["Methods, Assay analysis", "Fig. S1B,C", "Figure 2A",
                                    "Table S3", "Supplementary Table 3"])
def test_bold_callout_can_span_runs_while_its_parentheses_stay_plain(label):
    pivot = len(label) // 2
    d = _callout_doc(("See (", None), (label[:pivot], True), (label[pivot:], True),
                     (").", None))
    assert review.check_bold_callouts(d) == []


def test_plain_panel_letter_is_not_hidden_by_a_bold_callout_prefix():
    d = _callout_doc(("See (", None), ("Fig. S1", True), ("B,C", None), (").", None))
    assert [f.rule for f in review.check_bold_callouts(d)] == ["YAS-5"]


def test_explicit_bold_off_is_not_read_as_bold():
    d = _callout_doc(("See (", None), ("Methods, Assay analysis", False), (").", None))
    assert [f.rule for f in review.check_bold_callouts(d)] == ["YAS-5"]


def test_character_style_bold_is_honoured_and_direct_off_overrides_it():
    from lxml import etree
    from docx_lib import W

    d = _callout_doc(("(Fig. 1A)", None))
    styles = etree.Element(W + "styles")
    strong = etree.SubElement(styles, W + "style", {W + "styleId": "Strong",
                                                   W + "type": "character"})
    etree.SubElement(etree.SubElement(strong, W + "rPr"), W + "b")
    d.payload["word/styles.xml"] = etree.tostring(styles)
    run = d.paras[1].find(W + "r")
    rpr = etree.Element(W + "rPr")
    run.insert(0, rpr)
    etree.SubElement(rpr, W + "rStyle").set(W + "val", "Strong")
    assert review.check_bold_callouts(d) == []
    etree.SubElement(rpr, W + "b").set(W + "val", "false")
    assert [f.rule for f in review.check_bold_callouts(d)] == ["YAS-5"]


def test_see_prefix_stays_plain_while_the_callout_is_bold():
    assert review.check_bold_callouts(_callout_doc(("(see ", None), ("Table S3", True),
                                                 (")", None))) == []


@pytest.mark.parametrize("label", ["Fig. 2A", "Figure 3B,C", "Supplementary Table 6",
                                    "Table S3"])
def test_running_callouts_need_bold_and_can_span_runs(label):
    assert [f.rule for f in review.check_bold_callouts(
        _callout_doc(("As shown in ", None), (label, None), (", the result held.", None))
    )] == ["YAS-5"]
    assert review.check_bold_callouts(
        _callout_doc(("As shown in ", None), (label[:-1], True), (label[-1:], True),
                     (", the result held.", None))
    ) == []


def test_running_parser_does_not_bold_an_unqualified_table_or_a_following_word():
    text = "The table was checked. As shown in Figure 3, cognition was predictable."
    spans = review.callout_spans(text)
    assert [text[a:b] for a, b in spans] == ["Figure 3"]


@pytest.mark.parametrize("label", [
    "Supplementary Figures 7 to 9",
    "Tables S2–S4 and S7–S8",
    "Figures 2A to 2C and 3D–F",
    "Fig. 3A–C, 4D and 5A",
    "Supplementary Tables 1 through 3 and 5 to 7",
])
def test_compound_running_callout_span_includes_ranges_and_connectors(label):
    text = f"The comparisons appear in {label}, followed by ordinary prose."
    assert [text[a:b] for a, b in review.callout_spans(text)] == [label]
    # A bold prefix cannot hide an unbolded connector or final range endpoint.
    prefix, tail = label.rsplit(" ", 1)
    incomplete = _callout_doc(("See ", None), (prefix, True), (" " + tail, None), (".", None))
    assert [finding.rule for finding in review.check_bold_callouts(incomplete)] == ["YAS-5"]
    complete = _callout_doc(("See ", None), (prefix, True), (" " + tail, True), (".", None))
    assert review.check_bold_callouts(complete) == []


@pytest.mark.parametrize("tail", ["to be revised", "through careful review", "and a donor differed"])
def test_range_words_do_not_consume_following_prose(tail):
    text = "Figure 3 " + tail
    assert [text[a:b] for a, b in review.callout_spans(text)] == ["Figure 3"]


@pytest.mark.parametrize("tail", ["a donor differed.", "n = 516."])
def test_running_parser_does_not_treat_a_following_article_or_sample_size_as_a_panel(tail):
    text = "As shown in Figure 3, " + tail
    assert [text[a:b] for a, b in review.callout_spans(text)] == ["Figure 3"]


def test_parenthetical_and_running_matches_report_a_callout_once():
    d = _callout_doc(("See (Fig. 3B,C).", None))
    assert [f.rule for f in review.check_bold_callouts(d)] == ["YAS-5"]


def test_character_style_does_not_inherit_a_paragraph_style():
    from lxml import etree
    from docx_lib import W

    d = _callout_doc(("As shown in (Figure 1).", None))
    styles = etree.Element(W + "styles")
    paragraph = etree.SubElement(styles, W + "style", {W + "styleId": "BoldParagraph",
                                                      W + "type": "paragraph"})
    etree.SubElement(etree.SubElement(paragraph, W + "rPr"), W + "b")
    character = etree.SubElement(styles, W + "style", {W + "styleId": "InvalidInheritance",
                                                      W + "type": "character"})
    etree.SubElement(character, W + "basedOn").set(W + "val", "BoldParagraph")
    d.payload["word/styles.xml"] = etree.tostring(styles)
    run = d.paras[1].find(W + "r")
    rpr = etree.Element(W + "rPr")
    run.insert(0, rpr)
    etree.SubElement(rpr, W + "rStyle").set(W + "val", "InvalidInheritance")
    assert [f.rule for f in review.check_bold_callouts(d)] == ["YAS-5"]


@pytest.mark.parametrize("style,section,text", [
    ("BodyText", "Results", "The address is (https://example.test/Table1)."),
    ("BlockText", "Methods", "(Table 1)"),
    ("Caption", "Results", "(Fig. 1A)"),
    ("BodyText", "Acknowledgements", "The archive includes (Table 1)."),
])
def test_callout_check_does_not_read_urls_equations_captions_or_declarations(style, section, text):
    assert review.check_bold_callouts(_callout_doc((text, None), section=section, style=style)) == []


def test_citation_cached_result_is_neither_reformatted_nor_checked_as_a_callout():
    from lxml import etree
    from docx_lib import W

    d = _callout_doc(("A source follows: ", None))
    simple = etree.SubElement(d.paras[1], W + "fldSimple")
    simple.set(W + "instr", " CITATION example ")
    etree.SubElement(etree.SubElement(simple, W + "r"), W + "t").text = "(Table 1)"
    before = etree.tostring(d.paras[1])
    assert review.check_bold_callouts(d) == []
    assert etree.tostring(d.paras[1]) == before


def test_math_embedded_in_body_prose_is_outside_the_callout_check():
    from lxml import etree
    from docx_lib import W, OM

    d = _callout_doc(("The equation is displayed here.", None))
    equation = etree.SubElement(d.paras[1], OM + "oMath")
    etree.SubElement(etree.SubElement(equation, OM + "r"), OM + "t").text = "(Table 1)"
    assert review.check_bold_callouts(d) == []
