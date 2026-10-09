"""Reporting contracts for the supplementary tables and ante-mortem summary."""

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def artifact(relative):
    return json.loads((ROOT / relative).read_text())


def script(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tables():
    return script("scripts/manuscript/build_supplementary_tables.py", "reporting_tables")


@pytest.fixture(scope="module")
def summary():
    return script("scripts/audit/build_antemortem_summary_docx.py", "reporting_summary")


def test_coverage_gap_direction_matches_covered_minus_absent(tables):
    source = artifact("outputs/canonical/coverage_selection_by_platform.json")
    table = tables.st3()
    column = "cognition gap, covered minus absent, in cohort sd"
    for row in source["per_platform"]:
        label = table["assay"] + " " + table["platform"]
        match = table[label.str.lower().str.contains(row["platform"].lower())]
        assert len(match) == 1
        reported = float(match.iloc[0][column])
        assert reported == math.copysign(row["gap_in_sd_of_cohort"], row["gap"])
        assert math.copysign(1, reported) == math.copysign(
            1, row["mean_covered"] - row["mean_absent"]
        )


def test_workbook_fitting_counts_are_source_bound_and_leave_union_blank(tables):
    import openpyxl

    frame = tables.st3()
    assert "fitting donors" not in frame.columns
    source = artifact("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
    expected = {"serum metabolome": source["metabolon|corrected"]["n_train"],
                "serum lipidome": source["baker|corrected"]["n_train"],
                "serum oxylipins": source["leiden|corrected"]["n_train"],
                "plasma proteome": source["somascan|corrected"]["n_train"],
                "monocyte transcriptome": artifact("outputs/monocyte_quant/resilience_arm.json")["n_train"],
                "any of the above": None}
    assert dict(zip(frame["assay"], frame.attrs["fitting_donors"])) == expected
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = tables.write_sheet(wb, 3, frame, display_number=5)
    headings = {cell.value: cell.column for cell in ws[3]}
    count_column = headings["Fitting donors"]
    assert ws.cell(4 + len(frame) - 1, count_column).value is None
    assert "fitting donors" not in frame.columns


def test_accuracy_aggregation_comes_from_the_derived_artifact(tables):
    source = artifact("docs/manuscript/derived_numbers.json")["efficacy"]
    table = tables.st8().set_index("figure")
    quantities = (
        "oracle_ceiling_seed42_fold_mean",
        "canonical_two_seed_fold_mean",
        "nested_pooled_oof",
        "nested_fold_mean",
        "tabular_base_pooled_oof",
        "tabular_base_fold_mean",
    )
    for quantity in quantities:
        entry = source[quantity]
        row = table.loc[f"{entry['value']:.4f}"]
        assert row["aggregation"] == entry["how"]
        assert row["what it is"] == entry["note"]
        assert row["source quantity"] == quantity
    assert "seed 42" in table.loc["0.4550", "stopping rule"]
    assert "scored fold" in table.loc["0.4550", "stopping rule"]
    assert "inner" in table.loc["0.4266", "stopping rule"]


def test_assay_summary_distinguishes_fitting_and_scoring_donors(summary):
    held = artifact("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
    for modality, key in (
        ("Serum metabolome", "metabolon"),
        ("Serum lipidome", "baker"),
        ("Serum oxylipins", "leiden"),
        ("Plasma proteome", "somascan"),
    ):
        row = next(row for row in summary.SUMMARY if row[0].startswith(modality))
        source = held[f"{key}|corrected"]
        assert f"{source['n_train']} fitting" in row[2]
        assert f"{source['n_heldout']} held out" in row[2]
        assert f"{source['r']:.4f}" in row[5]
    text = " ".join(point for _, points in summary.HIGHLIGHTS for point in points)
    assert "Four circulating assays" in text
    assert "194 held-out donors" in text


def test_clinical_summary_uses_the_matched_population(summary):
    source = artifact("outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json")
    rows = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 6."))
    model = next(row for row in rows if row[0] == "The model's own score")
    serum = next(row for row in rows if row[0] == "Serum metabolome, matched to the model")
    assert model[2] == serum[2] == str(source["n_common"])
    assert f"{source['model, UNFITTED (raw resilience score)']['auc']:.4f}" in model[1]
    assert f"{source['serum metabolome']['auc']:.4f}" in serum[1]


def test_summary_keeps_filter_arithmetic_and_assay_agreement_scopes_distinct(summary, tables):
    """A shared number must not broaden the procedure or biological claim it describes."""
    chromatin = next(row for row in summary.SUMMARY if row[0].startswith("Chromatin"))
    assert "standalone circulating-assay predictors" in chromatin[3]
    assert "every assay" not in chromatin[3]
    clinical = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 6."))
    shared = next(row for row in clinical if row[0].startswith("Serum added to a fit"))[1]
    assert "product of each score's Spearman correlation with the binary diagnosis" in shared
    assert "one shared quantity" not in shared
    protein = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 5."))
    agreement = next(row for row in protein if row[0].startswith("Agreement between"))[1]
    assert "empirical cross-platform agreement" in agreement
    assert "0.1653" in agreement and "0.6429" in agreement
    highlights = " ".join(point for _, points in summary.HIGHLIGHTS for point in points)
    assert "bounds every cross" not in agreement + highlights
    assert "accuracy quantities" in tables.TITLES[8]
    assert "efficacy" not in tables.TITLES[8]


def test_blood_encoder_summary_keeps_targets_and_comparators_separate(summary):
    cogn = artifact("outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json")
    residual = artifact("outputs/canonical/blood_encoder_composite/arm_vs_null.json")
    cognition = next(row for row in summary.SUMMARY if row[0].startswith("Blood encoder\n"))
    composite = next(row for row in summary.SUMMARY if row[0].startswith("Blood composite\n"))
    assert "272" in cognition[2] and "272" in composite[2]
    assert "raw global cognition" in cognition[3]
    assert "autopsy pathology and demographic inputs" in cognition[3]
    assert "Joint-input prediction" in cognition[6]
    assert "autopsy pathology" in cognition[6] and "donor characteristics" in cognition[6]
    assert f"{cogn['paired_difference']:.4f}" in cognition[5]
    assert "own label-shuffled" in cognition[5]
    assert "pathology-adjusted" in composite[3]
    assert "autopsy pathology and demographic inputs" in composite[3]
    assert f"{residual['base_alone_rho']:.4f}" in composite[5]
    assert f"{residual['encoder_increment_rho']:.4f}" in composite[5]
    assert "increment" in composite[5]


def test_summary_does_not_turn_nulls_into_absence_or_independence(summary):
    text = " ".join(
        [str(cell) for row in summary.SUMMARY for cell in row]
        + [point for _, points in summary.HIGHLIGHTS for point in points]
        + [str(cell) for _, _, rows in summary.DETAIL for row in rows for cell in row]
    ).lower()
    for phrase in (
        "blood adds nothing",
        "fusing blood into the model buys nothing",
        "so independent of it",
        "which sits below chance",
        "three of the four circulating assays reach it",
    ):
        assert phrase not in text
    model = next(row for row in summary.SUMMARY if row[0].startswith("Cross-attention model"))
    assert "seed-42 fold mean" in model[3]
    assert "pooled" in model[3] and "1,032" in model[3]


def test_temporal_rows_name_the_donors_in_each_lag_bin(summary):
    source = artifact("outputs/canonical/brain_signal_in_time.json")
    bins = {tuple(row["years_before_death"]): row for row in source["bins"]}
    rows = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 2."))
    composite = next(row for row in rows if row[0].startswith("Prediction vs composite 3 to 5"))
    assert composite[2] == str(bins[(3., 5.)]["n_donors"])
    assert composite[1] == f"{bins[(3., 5.)]['r_prediction_vs_composite_at_this_lag']:.4f}"
    partial = next(row for row in rows if row[0].startswith("Holding the composite"))
    assert partial[2] == (
        f"{bins[(1., 2.)]['n_donors']} at 1 to 2 y; {bins[(3., 5.)]['n_donors']} at 3 to 5 y"
    )
    for name, stratum in (("high", "high_pathology"), ("low", "low_pathology")):
        row = next(row for row in rows if row[0] == f"Residual, {name}-pathology third")
        endpoints = [next(x for x in bins[lag]["r_vs_residual_by_death_time_burden"]
                          if x["stratum"] == stratum) for lag in [(0., 1.), (10., 15.)]]
        assert row[2] == (
            f"{endpoints[0]['n']} in the last year; {endpoints[1]['n']} at 10 to 15 y"
        )


def test_srm_matched_size_is_a_training_count_and_a_distinct_panel(summary):
    source = artifact("outputs/canonical/modalities_snapshot/srm_matched_n.json")
    rows = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 5."))
    row = next(row for row in rows if row[0].startswith("Training-size-matched"))
    assert row[2] == f"{source['match_n']} training donors per fit; {source['repeats']} SRM subsets"
    assert f"{source['srm_matched_mean_r']:.4f}" in row[1]
    assert f"{source['tmt_r']:.4f}" in row[1]
    assert "67-protein SRM" in row[1] and "4,647-protein TMT" in row[1]
    assert "original held-out SRM scoring set was retained" in row[1]
    srm = next(row for row in summary.SUMMARY if row[0].startswith("Targeted brain proteome"))
    assert "out of fold within the modelling cohort" in srm[3]


def test_srm_summary_uses_changed_source_estimate_without_hardcoded_values(monkeypatch):
    source_path = ROOT / "outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json"
    original_read = Path.read_text

    def changed_result(path, *args, **kwargs):
        value = original_read(path, *args, **kwargs)
        if path == source_path:
            result = json.loads(value)
            row = result["SRM_round1_67prot"]
            row["n"] = 479
            row["srm_given_model"]["partial_r"] = .1234
            row["srm_given_model"]["z"] = 6.789
            return json.dumps(result)
        return value

    monkeypatch.setattr(Path, "read_text", changed_result)
    module = script("scripts/audit/build_antemortem_summary_docx.py", "changed_srm_summary")
    row = next(row for row in module.SUMMARY if row[0].startswith("Targeted brain proteome"))
    assert row[2] == "479"
    assert "0.1234" in row[5] and "6.789" in row[5]
    assert "0.1438" not in row[5] and "3.198" not in row[5]


def test_integration_rows_identify_their_comparators(summary):
    _, columns, rows = next(section for section in summary.DETAIL if section[0].startswith("Table 3."))
    assert "attributable" not in columns[1]
    conditioning = next(row for row in rows if row[0].startswith("Conditioning vector"))
    assert "against the cached scoring-fold-selected tissue predictor" in conditioning[1]
    tokens = next(row for row in rows if "four-seed mean" in row[1])
    assert "content-shuffled control" in tokens[1]
    source = artifact("outputs/canonical/am_tokens_attention_vs_gain.json")
    assert f"{source['accuracy_across_seeds']['four_seed_mean']:+.4f}" in tokens[1]
    assert "One learned representation per assay platform" in tokens[0]


def test_monocyte_scoring_columns_use_its_own_heldout_artifact(tables):
    source = artifact("outputs/monocyte_quant/resilience_arm.json")
    row = tables.st3().set_index("assay").loc["monocyte transcriptome"]
    assert row["donors the correlation is scored on, held out"] == source["n_test"]
    assert row["correlation with the residual on those donors"] == round(source["expression_vs_residual"]["r"], 4)
    assert row["out-of-sample R2 on those donors"] == round(source["expression_vs_residual"]["r2"], 4)


def test_summary_method_pointers_name_current_headings(summary):
    from docx import Document

    master = Document(ROOT / "docs/manuscript/manuscript.docx")
    # Methods names follow the author's current grouping and lowest heading level.
    headings = {paragraph.text for paragraph in master.paragraphs
                if paragraph.style.style_id in {"Heading2", "Heading3"}}
    references = [summary.ASSAY_METHODS, summary.CLINICAL_METHODS, summary.CROSS_ASSAY_METHODS, summary.INPUT_METHODS,
                  summary.BLOOD_METHODS, summary.MODEL_METHODS, summary.TIME_METHODS]
    for reference in references:
        assert reference.removeprefix("Methods, ") in headings
    text = " ".join(
        [str(cell) for row in summary.SUMMARY for cell in row]
        + [point for _, points in summary.HIGHLIGHTS for point in points]
        + [title for title, _, _ in summary.DETAIL]
    )
    assert not re.search(r"\bMethods\s+\d|\bpara\.?\s+\d", text)
    assert all(not re.fullmatch(r"[\d,\s]+", row[-1]) for row in summary.SUMMARY)


def test_completed_fifty_draw_nulls_keep_their_own_seed42_observation(tables):
    table = tables.st7()
    for arm in ("gpath_only", "multi_axis"):
        source = artifact(f"outputs/canonical/cogn_residual/{arm}/"
                          "permutation_test_n50_stacked/permutation_summary.json")
        row = table[table["residual target"] == arm].iloc[0]
        assert row["permutation draws"] == 50
        assert row["draws at or above observed"] == 0
        assert row["permutation p"] == round(1 / 51, 4)
        assert row["smallest p these draws allow"] == round(1 / 51, 4)
        assert row["permutation observed R2"] == round(source["canonical_mean_r2"], 4)
        assert "n50_stacked" in row["permutation source"]
    nested = artifact("outputs/canonical/cogn_residual/nested_variant_summary.json")
    for _, row in table.iloc[:4].iterrows():
        assert row["two-sided paired t-test p"] == round(
            nested[row["residual target"]]["paired_t_p"], 4)


def test_two_seed_slope_summary_does_not_borrow_the_single_seed_null(tables):
    rows = tables.st7()
    rows = rows[rows["residual target"] == "panel_slope_cogn_global"]
    assert len(rows) == 2
    two = rows[rows["scored-fold initialization seeds"] == "21, 42"].iloc[0]
    one = rows[rows["scored-fold initialization seeds"] == "42"].iloc[0]
    source = artifact("outputs/canonical/decline_arm_two_seed_score.json")
    assert two["R2, checkpoint selected on scored fold"] == source["two_seed"]["mean_r2"]
    assert two["Spearman, Fisher-z mean"] == source["two_seed"]["fisher_z_spearman"]
    assert two["donors"] == one["donors"] == 468
    assert one["permutation draws"] == 20
    assert math.isnan(two["permutation draws"])
    assert two["permutation source"] is None


def test_environment_inventory_does_not_certify_historical_run_versions(tables):
    rows = tables.st6()
    assert "historical" in tables.NOTES[6]
    installed = rows[~rows["package"].str.startswith(("initialization", "environment"))]
    assert installed["scope"].str.contains("reporting interpreter").all()
    seeds = rows[rows["package"] == "initialization seeds"]
    assert len(seeds) == 4
    assert seeds["scope"].str.contains("blood encoder").sum() == 1


def test_wide_workbook_protocols_remain_wrapped_and_printable(tables):
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for n, frame in ((7, tables.st7()), (8, tables.st8())):
        ws = tables.write_sheet(wb, n, frame)
        body = [cell for row in ws.iter_rows(min_row=4) for cell in row if cell.value is not None]
        assert body and all(cell.alignment.wrap_text for cell in body)
        assert ws.print_area and ws.page_setup.fitToWidth == 1
        assert ws.page_setup.fitToHeight == 0
        assert ws.row_dimensions[4].height > 15
    text = " ".join(str(cell.value) for row in wb["S7"] for cell in row if cell.value is not None)
    assert "Seed-42 scored-fold-selected permutation comparisons" in text
    assert "permutation_test_n50_stacked" in text
    assert "permutation_test_n20_stacked" in text


def test_summary_separates_history_postdraw_and_cognitive_comparators(summary):
    serum = artifact("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json")
    direct = artifact("outputs/canonical/decline_arm_two_seed_score.json")
    two_stage = artifact("outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json")
    text = " ".join(
        [str(cell) for row in summary.SUMMARY for cell in row]
        + [point for _, points in summary.HIGHLIGHTS for point in points]
        + [str(cell) for _, _, rows in summary.DETAIL for row in rows for cell in row]
    )
    assert "future decline at r 0.3359" not in text
    assert "prospective comparison: serum reached 0.3071" not in text
    assert "whole cognitive follow-up" in text and "retrospective" in text
    assert f"{serum['pred_vs_slope_r']:.4f}" in text and "86 outside-cohort" in text
    assert "0.0448" in text and "final assessment" in text
    assert f"{direct['two_seed']['fisher_z_spearman']:.4f}" in text
    assert "checkpoints selected on the scored fold" in text
    assert "minimum one-year gap" in text and "global cognitive composite" in text
    assert "diagnosis-trained five-fold logistic score" in text
    assert "cached nested tissue prediction of the global cognitive composite" in text
    for key in ("serum_metabolome", "srm_brain_panel"):
        assert f"{two_stage[key]['two_stage_minus_cognition']['delta_r']:.4f}" in text
        assert str(two_stage[key]["n_heldout"]) in text


def test_docx_tables_repeat_headers_and_keep_each_row_intact(summary):
    from docx import Document

    table = summary.add_table(Document(), ["Analysis", "Result", "Donors"],
                              [("fixture", "full result description", "86")], [2.8, 5.8, 1.4])
    assert table.rows[0]._tr.xpath("./w:trPr/w:tblHeader")
    assert all(row._tr.xpath("./w:trPr/w:cantSplit") for row in table.rows)
    assert table.autofit is False


def test_reporting_derivation_recovers_exact_family_p_and_matched_count():
    derived = script("scripts/manuscript/derive_manuscript_numbers.py", "reporting_derivations")
    values = derived.temporal_and_clinical_reporting()
    serum = values["serum_post_draw"]
    assert serum["reported_uncorrected_p"] == .0149
    assert serum["n_null"] == 200 and serum["n_null_at_or_above"] == 2
    assert serum["family_size"] == 3
    assert serum["add_one_denominator"] == 201
    assert serum["bonferroni_numerator"] == 9
    assert serum["bonferroni_p"]["value"] == 9 / 201
    assert round(serum["bonferroni_p"]["value"], 4) == .0448
    assert round(3 * serum["reported_uncorrected_p"], 4) == .0447
    assert values["matched_cognitive_benchmark"]["scoring_donors"]["value"] == 271
    assert values["direct_decline"]["scoring_donors"]["value"] == 468
    assert len(values["direct_decline"]["coverage_sources"]) == 3


def test_reporting_counts_preserve_prediction_rows_and_parameter_roles():
    values = artifact("docs/manuscript/derived_numbers.json")
    assert values["efficacy"]["nested_prediction_rows"]["value"] == 1032
    assert values["efficacy"]["nested_seeds"] == [21, 42]
    params = values["reporting_parameters"]
    assert params["interval_level_percent"]["bounds"] == [2.5, 97.5]
    assert params["interval_level_percent"]["value"] == 95
    assert params["fold_donor_bootstrap_level_percent"]["bounds"] == [2.5, 97.5]
    assert params["fold_donor_bootstrap_level_percent"]["value"] == 95
    assert params["cox_wald_level_percent"]["critical_value"] == 1.96
    assert params["cox_wald_level_percent"]["value"] == pytest.approx(95, abs=.001)
    assert params["technical_columns_before_quality"]["value"] == 61
    assert params["full_cohort_max_training_donors"]["per_fold"] == [412, 413, 413, 413, 413]


def test_quality_count_derivation_refuses_changed_proxy_contract(monkeypatch, tmp_path):
    derived = script("scripts/manuscript/derive_manuscript_numbers.py", "reporting_bad_proxy")
    folder = tmp_path / "interpretability"
    folder.mkdir()
    (folder / "rna_quality_nuisance.json").write_text(json.dumps({
        "quality_vs_target_and_prediction": {"mito_frac": {}, "unrelated_covariate": {}}
    }))
    monkeypatch.setattr(derived, "CANON", tmp_path)
    with pytest.raises(ValueError, match="two recorded mito/ribo proxies"):
        derived.reporting_parameters()


def test_classifier_recipe_binds_both_executed_serum_classifier_producers():
    derived = script("scripts/manuscript/derive_manuscript_numbers.py", "classifier_recipe")
    recipe = derived.reporting_parameters()["clinical_classifier_recipe"]
    assert recipe["serum_C"]["value"] == .01
    assert recipe["outer_folds"]["value"] == 5
    assert recipe["split_seed"]["value"] == 42
    assert recipe["positive_log_floor"]["value"] == 1e-12
    assert len(recipe["serum_C"]["sources"]) == 2


def test_classifier_recipe_refuses_conflicting_matched_parameter(monkeypatch):
    derived = script("scripts/manuscript/derive_manuscript_numbers.py", "classifier_recipe_mismatch")
    original_read = Path.read_text

    def changed_parameter(path, *args, **kwargs):
        content = original_read(path, *args, **kwargs)
        if path.name == "clinical_discrimination_model_vs_blood.py":
            assert '("serum", M, 0.01)' in content
            return content.replace('("serum", M, 0.01)', '("serum", M, 0.02)')
        return content

    monkeypatch.setattr(Path, "read_text", changed_parameter)
    with pytest.raises(ValueError, match="classifier recipes disagree"):
        derived.reporting_parameters()


def test_serum_future_tests_keep_adjustment_conversion_and_rosters_separate(summary):
    slope = artifact("outputs/canonical/cogn_residual/prognostic_cognitive_slope.json")
    conversion = artifact("outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json")
    rows = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 7."))
    slope_row = next(row for row in rows if "adjusted post-draw cognitive slope" in row[0])
    conversion_row = next(row for row in rows if "followed to dementia" in row[0])
    assert f"{slope['sig']['partial_r']:.4f}" in slope_row[1]
    assert f"{slope['sig']['p']:.4f}" in slope_row[1]
    assert str(slope['n']) in slope_row[2]
    assert "cognition at draw, age, sex, education" in slope_row[1]
    assert str(conversion['n_prognostic']) in conversion_row[2]
    assert f"{conversion['n_events']} events" in conversion_row[2]
    assert str(conversion['n_overlap_crossfitted']) in conversion_row[1]
    assert str(conversion['n_prognostic_in_no_fit']) in conversion_row[1]
    assert "Serum resilience signature" in slope_row[0] and "Serum resilience signature" in conversion_row[0]


def test_source_component_and_diagnosis_labels_preserve_the_executed_groups(tables, summary):
    cohort = tables.st1().iloc[0]
    assert cohort["contributing DLPFC-only dataset component alone"] == 405
    assert "contributing prefrontal cortex alone" not in cohort.index
    rows = next(rows for title, _, rows in summary.DETAIL if title.startswith("Table 6."))
    design = next(row for row in rows if row[0] == "Design")[1]
    assert "156 with dementia (cogdx>=4)" in design
    assert "Alzheimer's dementia" not in design
    assert "raw-cognition composite R2" in tables.NOTES[2]
    assert "baseline-minus-zeroed" in tables.NOTES[2]
    assert "tabular base held fixed" in tables.NOTES[2]


def test_small_positive_p_is_not_displayed_as_a_recorded_zero(tables):
    import openpyxl
    import pandas as pd

    ws = openpyxl.Workbook().active
    tables._table_block(ws, pd.DataFrame({"permutation p": [1e-9, 0.]}), 3)
    assert ws["A4"].value == 1e-9 and ws["A5"].value == 0
    assert "E" in ws["A4"].number_format
    assert "E" not in ws["A5"].number_format


def test_blank_reference_uncertainty_remains_blank_in_workbook(tables):
    import openpyxl
    import pandas as pd

    ws = openpyxl.Workbook().active
    tables._table_block(ws, pd.DataFrame({"r2_sem": ["", "0.123456789"]}), 3)
    assert ws["A4"].value in (None, "")
    assert ws["A5"].value == .123456789
    assert ws["A5"].number_format == "0.0000"


def test_remapped_table_keeps_family_layout_and_source_float_precision(tables):
    import openpyxl
    import pandas as pd

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    frame = pd.DataFrame({"model": ["source fixture"], "r2_mean": ["0.123456789"],
                          "r2_sem": [""]})
    ws = tables.write_sheet(wb, 4, frame, display_number=6)
    assert ws.title == "S6"
    assert ws["A1"].value.startswith("Supplementary Table 6 | Tissue-prediction")
    assert ws["B4"].value == .123456789 and ws["B4"].number_format == "0.0000"
    assert ws["C4"].value in (None, "")
    assert str(ws.page_setup.paperSize) == ws.PAPERSIZE_A3
    assert frame.iloc[0]["r2_mean"] == "0.123456789"


def test_table_numbering_rejects_an_incomplete_or_duplicate_family_map(tables, tmp_path):
    path = tmp_path / "numbering.json"
    path.write_text(json.dumps({"old_family_to_display": {str(n): 1 for n in range(1, 9)}}))
    with pytest.raises(ValueError, match="permutation of all nine"):
        tables.load_numbering(path)


def test_table_build_uses_one_display_map_for_csv_names_sheets_and_order(tables, monkeypatch, tmp_path):
    import csv

    import openpyxl
    import pandas as pd

    mapping = {str(family): displayed for displayed, family in enumerate([1, 4, 9, 7, 8, 2, 5, 3, 6], 1)}
    path = tmp_path / "numbering.json"
    path.write_text(json.dumps({"old_family_to_display": mapping}))
    monkeypatch.setattr(tables, "ROOT", tmp_path)
    monkeypatch.setattr(tables, "OUT", tmp_path / "csv")
    monkeypatch.setattr(tables, "XLSX", tmp_path / "tables.xlsx")
    monkeypatch.setattr(tables, "REBUILD_ROOT", tmp_path / "rebuild")
    monkeypatch.setattr("sys.argv", ["builder", "--numbering-map", str(path)])
    for family in range(1, 9):
        monkeypatch.setattr(tables, f"st{family}",
                            lambda family=family: pd.DataFrame({"family": [family],
                                                               "source_float": ["0.123456789"]}))

    def write_fixture(wb, family, frame, display_number=None):
        ws = wb.create_sheet(f"S{display_number}")
        ws.append([family, frame.iloc[0]["source_float"]])
        return ws

    monkeypatch.setattr(tables, "write_sheet", write_fixture)
    staged = {}

    def inspect_append_boundary(workbook, csv_source, stage_dir, *, master, csv_dir, numbering):
        # This test covers reporting-family ordering; the real gene stage and guarded
        # publication are exercised on source fixtures in the pipeline tests.
        assert master == tables.XLSX and csv_dir == tables.OUT
        assert not master.exists() and not csv_dir.exists()
        assert workbook.parent == stage_dir and csv_source.parent == stage_dir
        assert numbering == {int(k): v for k, v in mapping.items()}
        staged["workbook"] = openpyxl.load_workbook(workbook)
        staged["csvs"] = csv_source
        return {"readback": {"source_rows_checked": 4}, "master_backup": None}

    monkeypatch.setattr(tables, "append_and_promote", inspect_append_boundary)
    tables.main()
    wb = staged["workbook"]
    assert wb.sheetnames == [f"S{n}" for n in range(1, 10) if n != mapping["9"]]
    for family, displayed in mapping.items():
        if family == "9":
            continue
        with (staged["csvs"] / f"supplementary_table_{displayed}.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert row == {"family": family, "source_float": "0.123456789"}
        assert wb[f"S{displayed}"]["A1"].value == int(family)
