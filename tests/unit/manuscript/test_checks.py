"""The manuscript harness gates every save, so a defect here is silent in both directions.

A check that is too loose lets a wrong number into the .docx master, where there is no rebuild
behind a bad edit. A check that is too tight refuses every save and the writing stops. Both
happened before these tests existed: `ris_keys` flattened each record's ID, UR and DO lines into
separate keys, so a real 122-record library reported 243 uncited records and no save could pass.

Every test below states the defect it fails on. A pair of cases, one that must fire and one that
must stay silent, is the shape used wherever a rule has a legitimate near-neighbour.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
# `scripts/manuscript` is not a package and `checks` uses @dataclass, which resolves its own
# module through sys.modules, so a spec-loaded module with no sys.modules entry raises during
# class creation. Importing by name registers it.
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
checks = importlib.import_module("checks")


def rules(findings):
    return [f.rule for f in findings]


# --------------------------------------------------------------------------- citations

RECORD = """TY  - JOUR
AU  - Siletti, K.
TI  - Transcriptomic diversity of cell types across the adult human brain
JO  - Science
PY  - 2023
DO  - 10.1126/science.add7046
UR  - https://doi.org/10.1126/science.add7046
ER  -
"""


def test_a_record_carrying_both_a_doi_and_a_url_is_one_reference_not_two(tmp_path):
    """THE DEFECT: aliases counted as separate records made CIT-2 unpassable on any real library.

    The record below answers to a DOI and a URL. Citing it by the DOI satisfies it. Before the
    fix this returned one CIT-2 refusal for the URL, forever, with no way for an author to clear
    it short of deleting the UR line from every record.
    """
    ris = tmp_path / "references.ris"
    ris.write_text(RECORD)
    assert len(checks.ris_records(ris)) == 1
    assert len(checks.ris_keys(ris)) == 2, "the record really does carry two identifiers"
    assert checks.check_citations(["10.1126/science.add7046"], ris) == []
    assert checks.check_citations(["https://doi.org/10.1126/science.add7046"], ris) == [], (
        "either identifier must satisfy the record")


def test_an_uncited_record_still_refuses(tmp_path):
    """The fix must not buy its silence by disabling CIT-2."""
    ris = tmp_path / "references.ris"
    ris.write_text(RECORD + RECORD.replace("add7046", "zzz9999"))
    found = checks.check_citations(["10.1126/science.add7046"], ris)
    assert rules(found) == ["CIT-2"], f"expected exactly one uncited record, got {found}"


def test_a_field_with_no_record_refuses(tmp_path):
    ris = tmp_path / "references.ris"
    ris.write_text(RECORD)
    found = checks.check_citations(["10.1126/science.add7046", "10.0000/invented"], ris)
    assert rules(found) == ["CIT-1"]


def test_fields_with_no_ris_at_all_refuse(tmp_path):
    found = checks.check_citations(["10.1126/science.add7046"], tmp_path / "absent.ris")
    assert rules(found) == ["CIT-0"]


def test_no_citations_and_no_records_is_a_valid_state(tmp_path):
    """The manuscript starts here and must be editable before its first citation exists."""
    empty = tmp_path / "references.ris"
    empty.write_text("")
    assert checks.check_citations([], empty) == []
    assert checks.check_citations([], tmp_path / "absent.ris") == []


# --------------------------------------------------------------------------- style

@pytest.mark.parametrize("rule,fires,silent", [
    # STY-1: the em dash, refused outright.
    ("STY-1", "The model reaches 0.45 — well above the ridge.",
              "The model reaches 0.45, well above the ridge."),
    # STY-2: a dash as sentence punctuation. A hyphenated compound must survive.
    ("STY-2", "Occlusion is partial - the block is zeroed, not removed.",
              "Occlusion is cell-type-resolved and donor-level."),
    # STY-3: a semicolon welding two LONG clauses. Its near-neighbour is the join the operator
    # makes himself, two short adjacent clauses, which must stay silent.
    ("STY-3", "The tabular base accounted for most of the accuracy above; the encoder itself "
              "was fitted on one cohort, since its parameters cannot be estimated from a "
              "cohort of the size the external one reaches.",
              "It clears its floor; the glial types do not."),
    ("STY-4", "One result stands out: the neuronal split.",
              "One result stands out, the neuronal split."),
    # STY-5: an identity asserted by first denying a different one. A scientific negative stays.
    ("STY-5", "The ordering is not a power failure, but a property of the taxonomy.",
              "No gene was differentially expressed at padj below 0.05."),
    ("STY-5", "This is not merely an association but a moderation.",
              "The effect was not detected at this power."),
    ("STY-5", "The control is load-bearing rather than routine.",
              "No gene reached the threshold in any cell type."),
    ("STY-5", "It makes the measure interpretable as something other than a pathology readout.",
              "The measure is interpretable as a pathology readout."),
    # The comma before "but" is optional in English and so is optional in the rule; every
    # other STY-5 case here happens to carry one, which is how the plainest form of the
    # construction stayed exempt.
    ("STY-5", "The claim is not an importance but an ordering.",
              "The ordering was not recovered at this sampling depth."),
    ("STY-5", "The claim is an ordering and not an importance.",
              "None of the five glial types cleared its own comparison."),
    # STY-6: two hedges in one sentence. One precise qualifier is required, not forbidden.
    ("STY-6", "These findings may potentially suggest a synaptic mechanism.",
              "These findings suggest a synaptic mechanism."),
])
def test_each_style_rule_fires_on_its_defect_and_stays_silent_on_its_neighbour(rule, fires, silent):
    assert rule in rules(checks.check_style(fires)), f"{rule} missed: {fires!r}"
    assert rule not in rules(checks.check_style(silent)), f"{rule} false alarm: {silent!r}"


def test_the_refuse_and_warn_split_is_the_one_the_operator_set():
    """Conflating the two is how a guardrail becomes noise that gets routed around."""
    sev = {f.rule: f.severity for f in checks.check_style(
        "A — dash - here, and a clause long enough that the semicolon after it welds two "
        "long clauses rather than the two short ones the operator joins himself; a colon: it "
        "is not a power failure, but a taxonomy effect that may possibly hold.")}
    assert sev["STY-1"] == checks.REFUSE and sev["STY-2"] == checks.REFUSE
    for warn in ("STY-3", "STY-4", "STY-5", "STY-6"):
        assert sev[warn] == checks.WARN, f"{warn} must warn, not refuse"


# --- what STY-3 and STY-4 must not read as the author's punctuation --------
# Each of these fails on the pre-2026-09-09 rule, which fired on every semicolon and every
# colon in the raw text. The masking lived in `style_sweep_manuscript.py` alone, so `docx_edit`
# checking a single edited span saw a citation field as a register choice and warned on it.

def test_a_semicolon_inside_a_citation_field_is_the_reference_style_and_not_a_choice():
    """Fails on the old rule, which fired on all three of these semicolons."""
    text = ("Ageing cohorts quantify resilience as a residual (Yao et al., 2020; Mathys et al., "
            "2023; Yu et al., 2015), and both constructions are applied to the rate of decline.")
    assert "STY-3" not in rules(checks.check_style(text))


def test_a_semicolon_between_callouts_is_the_house_callout_style_and_not_a_choice():
    """Fails on the rule that masked only citation fields and addresses."""
    text = ("The cohort table reports clinical measures, sex, pathology and regional overlap for "
            "each donor set (Fig. 1A; Table S1; Methods, External cohort and longitudinal tissue "
            "analyses).")
    assert "STY-3" not in rules(checks.check_style(text))


def test_semicolons_between_figure_callouts_alone_are_house_style():
    """Fails on a callout mask that needs a word boundary after the abbreviation "Fig."."""
    text = ("The donor-by-population map and both gene-set mean summaries show this specificity "
            "alongside variation among paired donors (Fig. 5A; Fig. S5).")
    assert "STY-3" not in rules(checks.check_style(text))


def test_a_caption_abbreviation_glossary_is_not_a_welded_clause():
    """Fails on the rule that read every glossary separator as a semicolon between clauses."""
    text = ("Each point represents one donor's population-average profile across the three input "
            "sources. CDR, clinical dementia rating; DFC, dorsolateral prefrontal; MTG/ITG/STG, "
            "middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular "
            "gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual cortex.")
    assert "STY-3" not in rules(checks.check_style(text))


def test_a_prose_semicolon_beside_a_callout_is_still_read():
    """The callout mask must remove the parenthetical group and nothing else."""
    text = ("Serum metabolome profiles predicted pathology-adjusted cognition in donors outside "
            "the tissue-modelling sample at the reported strength (Fig. 4C); the lipidome and "
            "oxylipin panels gave weaker estimates in their own separately scored donor samples.")
    assert "STY-3" in rules(checks.check_style(text))


def test_a_colon_inside_a_url_scheme_is_an_address_and_not_punctuation():
    """Fails on the old rule. The data-availability section carries exactly one of these."""
    text = "Data were taken from the public bucket at s3://sea-ad-single-cell-profiling."
    assert "STY-4" not in rules(checks.check_style(text))


def test_a_prose_mark_beside_a_citation_is_still_read():
    """The mask must remove the citation and nothing else.

    The sweep's old suppression compared findings by (rule, context), and a context is a
    character window, so a real prose mark within 38 characters of a masked token was dropped
    as citation-internal. Three findings in the manuscript were hidden that way.
    """
    text = ("The approach is criticised (Elman et al., 2022; Birkenbihl et al., 2025), and one "
            "critique recommends moderation in its place, which is a product term on the slope: "
            "the term this design fits and reports across every cell type in the roster.")
    assert "STY-4" in rules(checks.check_style(text)), "a prose colon beside a citation is prose"
    assert "STY-3" not in rules(checks.check_style(text))


def test_the_style_mask_preserves_every_offset():
    """Blanking in place, never deleting, is what keeps a finding's context readable."""
    text = "A result held (Yao et al., 2020; Yu et al., 2015) and the bucket is s3://name/x."
    masked = checks._style_masked(text)
    assert len(masked) == len(text)
    assert "A result held" in masked and "and the bucket is" in masked
    assert "Yao" not in masked and "sea" not in masked.lower()


def test_a_semicolon_joining_two_short_clauses_is_the_operator_s_own_edit():
    """Fails on the old rule. He joins short adjacent sentences and cuts none."""
    assert "STY-3" not in rules(checks.check_style("It clears its floor; the glial types do not."))
    assert "STY-3" not in rules(checks.check_style(
        "Two measures had precedents; their combination does not."))


def test_a_semicolon_welding_two_long_clauses_still_fires():
    """The guard must fail on its own defect, or masking everything would pass every test."""
    text = ("Follow-up length differs between donors, so later groups rest on fewer of them; "
            "every group is reported on its own donors with the correlation it could resolve "
            "beside it, and none is excluded for being small.")
    assert "STY-3" in rules(checks.check_style(text))


def test_one_long_clause_is_enough_to_fire_whichever_side_it_sits_on():
    """A short clause welded to a long one is still a weld, so the test is on the longer side."""
    long_first = ("The encoder was fitted inside each fold on the training donors of that fold "
                  "alone and scored on the donors it had never seen; it held.")
    long_second = ("It held; the encoder was fitted inside each fold on the training donors of "
                   "that fold alone and scored on the donors it had never seen.")
    assert "STY-3" in rules(checks.check_style(long_first))
    assert "STY-3" in rules(checks.check_style(long_second))


# --------------------------------------------------------------------------- numbers

def _ledger(tmp_path, mapping, name="number_ledger.json"):
    # Distinct names matter: two ledgers written to one path in the same test silently
    # became the last one written, and the test then asserted against the wrong file.
    p = tmp_path / name
    p.write_text(json.dumps(mapping))
    return p


def test_a_number_with_no_ledger_entry_refuses(tmp_path):
    found = checks.check_numbers("The model reaches 0.4266.", _ledger(tmp_path, {}), ROOT)
    assert rules(found) == ["NUM-1"]


def test_a_ledger_entry_is_not_taken_on_trust(tmp_path):
    """THE DEFECT: trusting the ledger would let a number survive its artifact changing."""
    art = tmp_path / "value.json"
    art.write_text(json.dumps({"efficacy": {"nested": 0.4266}}))
    led = _ledger(tmp_path, {"0.4266": {"artifact": art.name, "key": ["efficacy", "nested"]}})
    assert checks.check_numbers("The model reaches 0.4266.", led, tmp_path) == []

    art.write_text(json.dumps({"efficacy": {"nested": 0.4111}}))
    found = checks.check_numbers("The model reaches 0.4266.", led, tmp_path)
    assert rules(found) == ["NUM-2"], "a number whose artifact moved must stop reproducing"


def test_one_value_can_mean_two_things_in_two_places(tmp_path):
    """THE DEFECT: a value-keyed ledger silently certified a sentence against the wrong artifact.

    128 names upper-layer intratelencephalic consensus genes in one Results paragraph and the
    PsychAD specificity comparator in another. With one entry per value the second sentence PASSED
    the gate while reproducing from the first sentence's artifact, and the only visible remedy was
    to stop quoting the number, which is what happened: the manuscript took a scientifically weaker
    comparator to fit the tool. A context-scoped entry binds the occurrence, not the value.
    """
    genes = tmp_path / "genes.json"
    genes.write_text(json.dumps({"upper_layer": {"n_consensus": 128}}))
    donors = tmp_path / "donors.json"
    donors.write_text(json.dumps({"comparator": {"n_b": 128}}))
    led = _ledger(tmp_path, {
        "128": {"artifact": genes.name, "key": ["upper_layer", "n_consensus"]},
        "__context__": {"128": [
            {"phrase": "donors whose impairment",
             "artifact": donors.name, "key": ["comparator", "n_b"]}]},
    })
    body = ("Upper-layer intratelencephalic neurons carried 128 such genes. "
            "Against the 128 donors whose impairment has another primary cause the difference was "
            "small.")
    assert checks.check_numbers(body, led, tmp_path) == [], (
        "each occurrence must certify against the artifact its own context names")

    # AND THE GUARD MUST STILL BITE. A context-scoped entry that does not reproduce has to refuse,
    # or the mechanism becomes a way to launder any number past the gate.
    donors.write_text(json.dumps({"comparator": {"n_b": 226}}))
    found = checks.check_numbers(body, led, tmp_path)
    assert rules(found) == ["NUM-2"], "a context-scoped entry whose artifact moved must refuse"


def test_a_context_scoped_entry_does_not_fire_on_the_wrong_occurrence(tmp_path):
    """THE DEFECT the phrase match could introduce: matching anywhere in the document.

    The window is local to the occurrence. A phrase sitting in a distant paragraph must not rebind
    a number that appears nowhere near it.
    """
    genes = tmp_path / "genes.json"
    genes.write_text(json.dumps({"n": 128}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"n": 999}))
    led = _ledger(tmp_path, {
        "128": {"artifact": genes.name, "key": ["n"]},
        "__context__": {"128": [
            {"phrase": "donors whose impairment", "artifact": other.name, "key": ["n"]}]},
    })
    far = "Neurons carried 128 such genes." + (" filler." * 200) + " donors whose impairment vary."
    assert checks.check_numbers(far, led, tmp_path) == [], (
        "a phrase 1,400 characters away must not rebind the occurrence")


def test_a_percentage_written_from_a_stored_proportion_reproduces(tmp_path):
    """THE DEFECT: with no unit conversion the checker refused every percentage in Results.

    The share is stored as 0.8256880733944955 and the manuscript writes 82.6 percent.
    `scale` declares the conversion, and the tolerance comes from the printed precision, so
    rounding to one decimal is accepted while a genuinely different value is not.
    """
    art = tmp_path / "identity.json"
    art.write_text(json.dumps({"SST": {"share_rank_1": 0.8256880733944955}}))
    led = _ledger(tmp_path, {"82.6": {"artifact": art.name, "key": ["SST", "share_rank_1"],
                                      "scale": 100}})
    assert checks.check_numbers("SST leads in 82.6 percent of donors.", led, tmp_path) == []

    wrong = _ledger(tmp_path, {"84.1": {"artifact": art.name, "key": ["SST", "share_rank_1"],
                                        "scale": 100}}, "wrong.json")
    found = checks.check_numbers("SST leads in 84.1 percent of donors.", wrong, tmp_path)
    assert rules(found) == ["NUM-2"], "a percentage off by 1.5 points must still refuse"


@pytest.mark.parametrize("tok,expected", [
    ("82.6", 0.05), ("0.4266", 5e-5), ("516", 0.5), ("+0.00267", 5e-6), ("1.6e-13", 0.5e-13),
])
def test_the_tolerance_is_half_a_unit_in_the_last_printed_place(tok, expected):
    assert checks._printed_tol(tok) == pytest.approx(expected)


def test_writing_more_digits_is_held_to_more_digits(tmp_path):
    """The precision rule must tighten as the author prints more, or it is a loophole."""
    art = tmp_path / "v.json"
    art.write_text(json.dumps({"r": 0.44123}))
    loose = _ledger(tmp_path, {"0.44": {"artifact": art.name, "key": ["r"]}}, "loose.json")
    tight = _ledger(tmp_path, {"0.4400": {"artifact": art.name, "key": ["r"]}}, "tight.json")
    assert checks.check_numbers("r 0.44", loose, tmp_path) == []
    assert rules(checks.check_numbers("r 0.4400", tight, tmp_path)) == ["NUM-2"]


def test_a_ledger_entry_naming_a_missing_artifact_refuses(tmp_path):
    led = _ledger(tmp_path, {"0.4266": {"artifact": "gone.json", "key": ["x"]}})
    found = checks.check_numbers("0.4266", led, tmp_path)
    assert rules(found) == ["NUM-2"] and "artifact missing" in found[0].message


@pytest.mark.parametrize("text", [
    "As shown in Figure 3, the ordering holds.",
    "Siletti et al. 2023 describe the supercluster.",
    "Consistent with prior reports (12, 14).",
    "Table 2 lists the roster.",
    "The comparator is TabPFN-2.6 on identical input.",
    "Deep-layer corticothalamic and 6b neurons carried the strongest gene.",
    "The gap sat against the null 95th percentile.",
    "The 1st and 2nd regions agreed.",
])
def test_structural_numbers_are_not_claims(text):
    """Figure numbers, years and reference callouts are labels. Checking them produced 221
    refusals on a real manuscript, which is the volume at which a guardrail stops being read."""
    assert checks.check_numbers(text, "/nonexistent/ledger.json", ROOT) == []


def test_the_year_mask_does_not_eat_the_decimals_of_a_measurement(tmp_path):
    """THE DEFECT: 0.1942 was masked to a bare 0, which then refused with no source.

    Two of the co-pathology replication figures have decimals beginning 19 and 20, so an
    unanchored year pattern removed exactly the digits that carry the result. The same hole
    let a genuine four-digit count through unchecked in the other direction.
    """
    art = tmp_path / "copath.json"
    art.write_text(json.dumps({"MTG": {"gap": 0.1942}}))
    led = _ledger(tmp_path, {"0.1942": {"artifact": art.name, "key": ["MTG", "gap"]}})
    assert checks.check_numbers("The gap reaches 0.1942 in MTG.", led, tmp_path) == []
    assert "0.1942" in checks._masked("The gap reaches 0.1942 in MTG.")
    assert "2023" not in checks._masked("Siletti et al. 2023 describe the supercluster.")


def test_scientific_notation_survives_the_version_mask(tmp_path):
    """THE DEFECT: the version mask ate the exponent of 1.56e-05 and left 1.56 unsourced.

    A mask that removes a false refusal must not manufacture a false claim. The whole number
    has to reach the ledger, so a Stouffer p written in exponent form is checked as one token.
    """
    art = tmp_path / "panel.json"
    art.write_text(json.dumps({"stouffer_min_p": 1.5554322373523618e-05}))
    led = _ledger(tmp_path, {"1.56e-05": {"artifact": art.name, "key": ["stouffer_min_p"]}})
    assert checks.check_numbers("Combined, p reaches 1.56e-05.", led, tmp_path) == []
    assert "1.56 " not in checks._masked("Combined, p reaches 1.56e-05.")


def test_a_power_of_ten_written_for_print_still_traces_to_its_artifact(tmp_path):
    """THE DEFECT this prevents: setting 1.56e-05 as 1.56 x 10 with a superscript exponent turns
    one number into three, and the exponent loses its provenance entirely. The manuscript prints
    the typeset form and the ledger holds the machine form, so the checker has to bridge them."""
    art = tmp_path / "panel.json"
    art.write_text(json.dumps({"stouffer_min_p": 1.5554322373523618e-05}))
    led = _ledger(tmp_path, {"1.56e-05": {"artifact": art.name, "key": ["stouffer_min_p"]}})
    for form in ("p reaches 1.56e-05.", "p reaches 1.56 \u00d7 10\u22125.", "p reaches 1.56 x 10-5."):
        assert checks.check_numbers(form, led, tmp_path) == [], form


def test_typeset_minus_preserves_a_negative_estimate_and_rejects_a_sign_change(tmp_path):
    art = tmp_path / "transport.json"
    art.write_text(json.dumps({"ordering_agreement": -0.07617647058823529}))
    led = _ledger(tmp_path, {"-0.0762": {"artifact": art.name, "key": ["ordering_agreement"]}})
    assert checks.check_numbers("Ordering agreement was −0.0762.", led, tmp_path) == []
    wrong = _ledger(tmp_path, {"-0.0762": {"artifact": art.name, "key": ["ordering_agreement"], "scale": -1}})
    assert rules(checks.check_numbers("Ordering agreement was −0.0762.", wrong, tmp_path)) == ["NUM-2"]
    assert rules(checks.check_numbers("Ordering agreement was 0.0762.", led, tmp_path)) == ["NUM-1"]


def test_a_version_number_does_not_swallow_the_measurement_beside_it():
    """The version mask must not become a way to smuggle a number past the ledger."""
    found = checks.check_numbers("TabPFN-2.6 reaches 0.4189 on the same folds.",
                                 "/nonexistent/ledger.json", ROOT)
    assert rules(found) == ["NUM-1"], "0.4189 is a claim even beside a version label"


def test_a_measurement_beside_a_figure_reference_is_still_checked():
    """The masking must not become a way to smuggle a number past the ledger."""
    found = checks.check_numbers("Figure 3 shows the ordering at 0.4266.",
                                 "/nonexistent/ledger.json", ROOT)
    assert rules(found) == ["NUM-1"], "0.4266 is a claim even next to a figure callout"


@pytest.mark.parametrize("reference", [
    "Supplementary Figures 5 and 6",
    "Supplementary Figures 7 to 9",
    "Tables S2–S4 and S7–S8",
    "Figures 2A to 2C and 3D–F",
])
def test_complete_reference_ranges_mask_labels_but_not_caption_measurements(reference):
    text = f"See ({reference}; r 0.0255 in 47 donors)."
    masked = checks._masked(text)
    assert "0.0255" in masked and "47" in masked
    found = checks.check_numbers(text, "/nonexistent/ledger.json", ROOT)
    assert rules(found) == ["NUM-1", "NUM-1"]
    assert any("0.0255" in finding.message for finding in found)
    assert any("47" in finding.message for finding in found)
    assert checks.check_numbers(reference, "/nonexistent/ledger.json", ROOT) == []


# --------------------------------------------------------------------------- docx assembly

def _docx(tmp_path):
    """A copy of the manuscript template, so a test never touches the master."""
    import shutil
    src = ROOT / "docs/manuscript/manuscript.docx"
    if not src.exists():
        pytest.skip("manuscript.docx not present")
    dst = tmp_path / "probe.docx"
    shutil.copy2(src, dst)
    return dst


def test_a_new_paragraph_inherits_the_style_and_none_of_the_donor_content(tmp_path):
    """THE DEFECT: cloning the donor whole carried its hyperlink and its footnote reference.

    Supply the donor content explicitly so the probe survives author template changes.
    Preserve paragraph formatting, while excluding donor hyperlinks and footnotes.
    """
    docx_lib = importlib.import_module("docx_lib")
    from lxml import etree

    d = docx_lib.Docx(_docx(tmp_path))
    donor = next(p for p in d.paras if docx_lib._style(p) == "BodyText")
    hyperlink = etree.SubElement(donor, docx_lib.W + "hyperlink")
    etree.SubElement(etree.SubElement(hyperlink, docx_lib.W + "r"),
                     docx_lib.W + "t").text = "Donor-only hyperlink."
    etree.SubElement(etree.SubElement(donor, docx_lib.W + "r"),
                     docx_lib.W + "footnoteReference").set(docx_lib.W + "id", "31")
    properties = etree.tostring(donor.find(docx_lib.W + "pPr"), method="c14n")
    i = d.add_paragraph("BodyText", "A paragraph that owns its own content.")
    new = d.paras[i]
    assert not list(new.iter(docx_lib.W + "hyperlink"))
    assert not list(new.iter(docx_lib.W + "footnoteReference"))
    assert [t.text for t in new.iter(docx_lib.W + "t")] == ["A paragraph that owns its own content."]
    assert etree.tostring(new.find(docx_lib.W + "pPr"), method="c14n") == properties
    assert d.paras[i].find(docx_lib.W + "pPr").find(docx_lib.W + "pStyle").get(
        docx_lib.W + "val") == "BodyText"


def test_a_style_that_no_paragraph_uses_is_still_available(tmp_path):
    """The style has to be defined, which is a fact about styles.xml rather than about the body.

    Requiring an example paragraph kept the placeholder scaffold alive purely as a donor pool,
    so the junk above the manuscript could never be deleted.
    """
    docx_lib = importlib.import_module("docx_lib")
    d = docx_lib.Docx(_docx(tmp_path))
    for p in [q for q in d.paras if docx_lib._style(q) == "BodyText"]:
        p.getparent().remove(p)
    d.paras = list(d.doc.iter(docx_lib.W + "p"))
    assert not [q for q in d.paras if docx_lib._style(q) == "BodyText"], "no example remains"
    i = d.add_paragraph("BodyText", "Still available.")
    assert d.paras[i].find(docx_lib.W + "pPr").find(docx_lib.W + "pStyle").get(
        docx_lib.W + "val") == "BodyText"


def test_an_undefined_style_is_refused(tmp_path):
    """A paragraph naming an undefined style renders as Normal, and the loss is silent."""
    docx_lib = importlib.import_module("docx_lib")
    d = docx_lib.Docx(_docx(tmp_path))
    with pytest.raises(docx_lib.EditRefused):
        d.add_paragraph("NoSuchStyle", "x")


# --------------------------------------------------------------------------- package validity

def test_the_template_is_structurally_valid(tmp_path):
    docx_validate = importlib.import_module("docx_validate")
    assert docx_validate.validate(_docx(tmp_path)) == []


def _add_table(d, docx_lib, n_cells=2):
    """A minimal valid table appended to the body, built rather than borrowed.

    The earlier version of the test below took the template's own table. When the scaffold was
    deleted from the master the fixture lost it and the test began SKIPPING, which is the same
    as having no guard at all for the one defect that reached the operator.
    """
    from lxml import etree
    W = docx_lib.W
    body = next(iter(d.doc.iter(W + "body")))
    tbl = etree.Element(W + "tbl")
    sect = body.find(W + "sectPr")           # w:sectPr must remain the body's last child
    body.insert(len(body) - 1, tbl) if sect is not None else body.append(tbl)
    etree.SubElement(tbl, W + "tblPr")
    row = etree.SubElement(tbl, W + "tr")
    cells = []
    for k in range(n_cells):
        tc = etree.SubElement(row, W + "tc")
        etree.SubElement(tc, W + "tcPr")
        cp = etree.SubElement(tc, W + "p")
        r = etree.SubElement(cp, W + "r")
        etree.SubElement(r, W + "t").text = f"cell {k}"
        cells.append(tc)
    d.paras = list(d.doc.iter(W + "p"))
    return tbl, cells


def test_emptying_a_table_cell_is_caught(tmp_path):
    """THE DEFECT: deleting a run of paragraphs emptied four table cells and Word refused the file.

    Every text-level check passed at that moment. The extracted text was right, style was clean,
    numbers were clean, and the zip round trip was byte-perfect. Only the package was wrong, so
    only a check that reads the package could have caught it.
    """
    docx_lib = importlib.import_module("docx_lib")
    docx_validate = importlib.import_module("docx_validate")
    d = docx_lib.Docx(_docx(tmp_path))
    d.skip_review = True     # structural test on a scratch package; no ledger lives beside it
    tbl, cells = _add_table(d, docx_lib)
    assert docx_validate.validate(d.save(tmp_path / "with_table.docx")) == []

    d = docx_lib.Docx(tmp_path / "with_table.docx")
    d.skip_review = True
    victim = next(iter(d.doc.iter(docx_lib.W + "tc")))
    for cp in victim.findall(docx_lib.W + "p"):
        victim.remove(cp)
    with pytest.raises(docx_lib.EditRefused, match="structurally invalid"):
        d.save(tmp_path / "out.docx")
    assert not (tmp_path / "out.docx").exists(), "an invalid package must not reach disk"
    assert not (tmp_path / "out.tmp.docx").exists(), "the temporary must be cleaned up"


def test_dropping_the_scaffold_takes_a_table_whole(tmp_path):
    """Deletion works on body children, so a table is removed entire rather than hollowed out."""
    docx_lib = importlib.import_module("docx_lib")
    docx_validate = importlib.import_module("docx_validate")
    d = docx_lib.Docx(_docx(tmp_path))
    d.skip_review = True     # structural test on a scratch package; no ledger lives beside it
    _add_table(d, docx_lib)
    i = d.add_paragraph("BodyText", "The only surviving paragraph.")
    d.drop_before(i)
    assert [p.text for p in d.listing()] == ["The only surviving paragraph."]
    assert not list(d.doc.iter(docx_lib.W + "tbl")), "the table should have gone whole"
    out = d.save(tmp_path / "trimmed.docx")
    assert docx_validate.validate(out) == []


def test_a_dangling_relationship_reference_is_caught(tmp_path):
    """An r:id with no declaration in the part's .rels is a package Word will not open."""
    import shutil
    import zipfile
    from lxml import etree
    docx_lib = importlib.import_module("docx_lib")
    docx_validate = importlib.import_module("docx_validate")
    src = _docx(tmp_path)
    root = etree.fromstring(zipfile.ZipFile(src).read("word/document.xml"))
    body = next(iter(root.iter(docx_lib.W + "body")))
    p = etree.SubElement(body, docx_lib.W + "p")
    etree.SubElement(p, docx_lib.W + "hyperlink").set(
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "rIdInvented")
    dst = tmp_path / "dangling.docx"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "word/document.xml":
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(info, data)
    problems = docx_validate.validate(dst)
    assert any("rIdInvented" in x for x in problems), problems


# --------------------------------------------------------- literature numbers

def test_a_literature_number_verifies_against_the_cited_source(tmp_path):
    """A figure quoted from a paper has no artifact and its provenance is the citation."""
    import importlib, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts/manuscript"))
    checks = importlib.import_module("checks")
    root = tmp_path
    (root / "docs/manuscript").mkdir(parents=True)
    (root / "docs/manuscript/references.ris").write_text(
        "TY  - JOUR\nDO  - 10.1002/ana.25123\nID  - boyle2018\nER  - \n")
    ok, detail = checks._reproduces({"literature": "10.1002/ana.25123"}, "43", root)
    assert ok, detail


def test_a_literature_number_whose_source_is_uncited_refuses(tmp_path):
    """The negative twin: the exemption must not be a way round provenance."""
    import importlib, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts/manuscript"))
    checks = importlib.import_module("checks")
    (tmp_path / "docs/manuscript").mkdir(parents=True)
    (tmp_path / "docs/manuscript/references.ris").write_text("TY  - JOUR\nDO  - 10.9999/other\nER  - \n")
    ok, detail = checks._reproduces({"literature": "10.1002/ana.25123"}, "43", tmp_path)
    assert not ok and "not a record" in detail


def test_a_literature_entry_with_no_ris_at_all_refuses(tmp_path):
    import importlib, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[3] / "scripts/manuscript"))
    checks = importlib.import_module("checks")
    ok, detail = checks._reproduces({"literature": "10.1002/ana.25123"}, "43", tmp_path)
    assert not ok and "does not exist" in detail
