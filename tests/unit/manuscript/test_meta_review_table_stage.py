"""The meta-review table stage keeps every original cell, binds new values to artifacts, refuses drift."""
import copy
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pytest
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "meta_review_stage", ROOT / "scripts/manuscript/enrich_meta_review_tables_20261008.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
MR = stage.MR
FIX_KEYS = [("Astrocyte", "A2M"), ("Astrocyte", "AACS"), ("Splatter", "SST")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# Fixture: a nine-sheet workbook whose anchored cells hold the reviewed incoming values, a small
# complete gene sheet with its CSV, and an artifact tree with the real small JSON records.
# ------------------------------------------------------------------------------------------------
GENE_HEADER = ["cell_type", "gene"] + [f"f{i}" for i in range(3, 31)]


def gene_csv_rows():
    rows = []
    for i, (ct, gene) in enumerate(FIX_KEYS):
        rows.append([ct, gene] + [str(4 - i)] + [f"0.{i + 1}{j:02d}" for j in range(27)])
    return rows


def gene_sheet_xml(rows):
    ns = stage.NS
    last = 12 + len(rows)
    out = [f'<worksheet xmlns="{ns}"><dimension ref="A1:AD{last}"/><cols>']
    out += [f'<col min="{i}" max="{i}" width="18" customWidth="1"/>' for i in range(1, 31)]
    out.append("</cols><sheetData>")
    notes = {1: "Supplementary Table 3 | Fixture", 3: stage.GENE_NOTE_A3_OLD}
    for r in range(1, 11):
        text = notes.get(r, f"Fixture note {r}")
        out.append(f'<row xmlns="{ns}" r="{r}" ht="36" customHeight="1"><c r="A{r}" s="3" t="inlineStr">'
                   f'<is><t xml:space="preserve">{text}</t></is></c></row>')
    header = ["Cell type (source label)\ncell_type"] + [f"H{i}\ncode{i}" for i in range(2, 31)]
    out.append(f'<row xmlns="{ns}" r="12" ht="66" customHeight="1">' + "".join(
        f'<c r="{stage.column(j)}12" s="2" t="inlineStr"><is><t xml:space="preserve">{h}</t></is></c>'
        for j, h in enumerate(header, 1)) + "</row>")
    for k, row in enumerate(rows):
        r = 13 + k
        cells = [f'<c r="A{r}" s="3" t="inlineStr"><is><t xml:space="preserve">{row[0]}</t></is></c>',
                 f'<c r="B{r}" s="3" t="inlineStr"><is><t xml:space="preserve">{row[1]}</t></is></c>',
                 f'<c r="C{r}" s="4" t="n"><v>{row[2]}</v></c>']
        cells += [f'<c r="{stage.column(j)}{r}" s="8" t="n"><v>{v}</v></c>' for j, v in enumerate(row[3:], 4)]
        out.append(f'<row xmlns="{ns}" r="{r}" ht="30" customHeight="1">' + "".join(cells) + "</row>")
    out.append(f'</sheetData><autoFilter ref="A12:AD{last}"/><mergeCells count="10">')
    out += [f'<mergeCell ref="A{i}:AD{i}"/>' for i in range(1, 11)]
    out.append("</mergeCells></worksheet>")
    return "".join(out).encode()


def anchored_values():
    """Reviewed incoming values for every anchored or scanned label cell."""
    bundle = stage.load_bundle()
    values = {f: {c["cell"]: c["old"] for c in spec["cells"]} for f, spec in bundle["families"].items()}
    keep = {"cohort_characteristics": [("C", 102, 109, "Tauopathy")], "annotation_purity": [("H", 26, 75, "PFC")],
            "tissue_benchmarks": [("B", 4, 41, "CloudPred")]}
    for family, ranges in keep.items():
        for letters, first, last, value in ranges:
            for n in range(first, last + 1):
                values[family].setdefault(f"{letters}{n}", value)
    return values


def build_workbook(path, gene_rows):
    book = openpyxl.Workbook()
    book.remove(book.active)
    values = anchored_values()
    by_sheet = {stage.FAMILIES[f]: v for f, v in values.items()}
    widths = {"S4": 10, "S5": 14, "S2": 11}
    for i in range(1, 10):
        name = f"S{i}"
        sheet = book.create_sheet(name)
        sheet["A1"] = f"Supplementary Table {i} | Fixture"
        sheet["A3"] = "Header"
        sheet["B4"] = 0.125
        for address, text in by_sheet.get(name, {}).items():
            sheet[address] = text
        width = widths.get(name, 8)
        for j in range(1, width + 1):
            sheet.column_dimensions[stage.column(j)].width = 14
        sheet.merge_cells(f"A1:{stage.column(width)}1")
        sheet.print_area = f"A1:{stage.column(width)}{max(4, sheet.max_row)}"
    book.save(path)
    book.close()
    with ZipFile(path) as z:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(z)}
        members = [(info, z.read(info.filename)) for info in z.infolist()]
    with ZipFile(path, "w") as z:
        for info, data in members:
            z.writestr(info, gene_sheet_xml(gene_rows) if info.filename == parts["S3"] else data)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def build_artifacts(root, gene_csv, *, countmatched=None, seaad_zero=False):
    for rel in (f"{MR}/psychad_specificity.json", f"{MR}/rna_identity/rna_identity_exclusions.json",
                f"{MR}/serum_vgf/serum_vgf_conditioning.json", f"{MR}/assay_correlation_intervals.json",
                "src/analysis/replication/seaad_batch.py", f"{MR}/gene_covariates/provenance.json",
                f"{MR}/gene_covariates/REPORT.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    g = root / MR / "gene_covariates"
    write_csv(g / "per_gene_consensus_adjusted.csv",
              ["cell_type", "gene", "n_methods_used", "p_gcm_independence", "p_formal_mediation",
               "p_interaction_term_de", "p_quantile_regression", "n_methods_sig", "rra_p", "rra_q_storey"],
              [[ct, gene, "4", "0.01", "0.02", "0.03", "0.04", "4", "0.001", "0.05"] for ct, gene in FIX_KEYS])
    write_csv(g / "adjusted/gcm_independence/per_ct_gene.csv", ["cell_type", "gene", "T_stat", "n_used"],
              [[ct, gene, "nan" if gene == "SST" else "2.5", "515"] for ct, gene in FIX_KEYS])
    write_csv(g / "adjusted/interaction_term_de/per_ct_gene.csv",
              ["cell_type", "gene", "beta_interaction", "beta_interaction_ci_lo_95", "beta_interaction_ci_hi_95",
               "n_used"], [[ct, gene, "0.6", "0.1", "1.1", "515"] for ct, gene in FIX_KEYS])
    for method in ("formal_mediation", "quantile_regression"):
        write_csv(g / f"adjusted/{method}/per_ct_gene.csv", ["cell_type", "gene", "n_used"],
                  [[ct, gene, "515"] for ct, gene in FIX_KEYS])
    for variant in ("original", "adjusted"):
        write_csv(g / f"three_method_consensus/three_method_consensus_{variant}.csv",
                  ["cell_type", "gene", "rra3_q_storey", "rra4_q_storey"],
                  [[ct, gene, "0.0386" if variant == "original" else "0.0282", "1.0"] for ct, gene in FIX_KEYS])
    (g / "three_method_consensus/summary.json").write_text(json.dumps({
        "methods": ["p_gcm_independence", "p_formal_mediation", "p_interaction_term_de"],
        "inputs": {"original": {"sha256": sha(gene_csv)},
                   "adjusted": {"sha256": sha(g / "per_gene_consensus_adjusted.csv")}}}))
    if countmatched is not None:
        path = root / stage.COUNTMATCHED_REL
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(countmatched))
    if seaad_zero:
        (root / stage.SEAAD_ZERO_REL).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / stage.SEAAD_ZERO_REL, root / stage.SEAAD_ZERO_REL)
        (root / stage.REFERENCE_REL).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / stage.REFERENCE_REL, root / stage.REFERENCE_REL)


def countmatched_summary():
    seeds = [21, 42, 67, 426, 2000]
    def table(offset):
        pops = ["MGE interneuron", "Astrocyte", "Splatter"]
        return {"seeds": seeds, "per_population": {p: {
            "cost_mean": 0.001 * (i + 1) + offset, "rank_of_mean": i + 1, "cost_min": 0.0, "cost_max": 0.01,
            "ranks": [i + 1] * 5, "n_seeds_top3": 5 - i, "n_seeds_rank1": 0,
            "detectable_drop_per_seed": [0.002] * 5, "detectable_drop_seed42": 0.002,
            "detectable_drop_mean": 0.002} for i, p in enumerate(pops)},
            "order_of_mean": pops, "composite_r2_fold_mean_per_seed": [0.45] * 5,
            "composite_r2_fold_mean_mean": 0.45 + offset}
    return {"canonical": table(0.0), "precondition": {"max_abs_diff_vs_loco_reporting_table": 0.0},
            "arms": {arm: {"population": pop, "table": table(0.0005), "composite_r2_vs_canonical": [],
                           "per_model": {}} for arm, pop in stage.COUNTMATCHED_ARMS.items()}}


@pytest.fixture
def fixture(tmp_path, monkeypatch, request):
    monkeypatch.setattr(stage, "ROOT", tmp_path)
    rows = gene_csv_rows()
    gene_csv = tmp_path / "incoming" / stage.GENE_CSV.name
    write_csv(gene_csv, GENE_HEADER, rows)
    workbook = tmp_path / "incoming" / "supplementary_tables.xlsx"
    build_workbook(workbook, rows)
    artifacts = tmp_path / "artifacts"
    param = getattr(request, "param", None) or {}
    build_artifacts(artifacts, gene_csv, countmatched=param.get("countmatched"),
                    seaad_zero=param.get("seaad_zero", False))
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(stage.compose_bundle(workbook, artifact_root=artifacts, gene_csv=gene_csv)))
    out = tmp_path / ".scratchpad" / "meta" / "supplementary_tables.xlsx"
    kwargs = dict(gene_csv=gene_csv, edit_bundle=bundle_path, expected_bundle_sha256=sha(bundle_path),
                  artifact_root=artifacts)
    return workbook, out, kwargs


def small_values(path, name):
    with ZipFile(path) as z:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(z)}
        return stage.cells_of(etree.fromstring(z.read(parts[name])))


# ------------------------------------------------------------------------------------------------
def test_committed_bundle_is_pinned_and_rebinds_to_saved_artifacts():
    bundle = stage.load_bundle()
    assert bundle["scientific_scores_models_or_statistics_executed"] is False
    assert sum(len(s["cells"]) for s in bundle["families"].values()) == 90
    assert [c["name"] for c in bundle["gene_consensus"]["columns"]] == [c[0] for c in stage.GENE_COLUMNS]
    assert stage.verify_artifacts(bundle, ROOT) > 300
    assert {s["id"]: s["status"] for s in bundle["slots"]} == {
        "expression_zeroing_countmatched": "rendered", "annotation_purity_seaad_zero_pathology": "rendered"}


def test_committed_anchors_match_the_master_before_or_after_promotion():
    bundle = stage.load_bundle()
    for family, spec in bundle["families"].items():
        cells = small_values(ROOT / "docs/manuscript/supplementary_tables.xlsx", stage.FAMILIES[family])
        states = {"old" if cells[c["cell"]][0] == c["old"] else "new" if cells[c["cell"]][0] == c["new"] else "drift"
                  for c in spec["cells"]}
        assert states <= {"old"} or states == {"new"}, family


def test_stage_keeps_original_cells_and_appends_artifact_values(fixture):
    workbook, out, kwargs = fixture
    result = stage.enrich_bundle(workbook, out, expected_source_sha256=sha(workbook), **kwargs)
    assert result["status"] == "PASS"
    bundle = json.loads(kwargs["edit_bundle"].read_text())
    with ZipFile(workbook) as before, ZipFile(out) as after:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(before)}
        assert set(result["changed_parts"]) == {parts[n] for n in ("S1", "S3", "S4", "S5", "S6", "S7")} | {"xl/workbook.xml"}
        for name in before.namelist():
            if name not in result["changed_parts"]:
                assert before.read(name) == after.read(name)
    for family, spec in bundle["families"].items():
        name = stage.FAMILIES[family]
        old, new = small_values(workbook, name), small_values(out, name)
        edits = {c["cell"]: c["new"] for c in spec["cells"]}
        for ref, (value, style) in old.items():
            assert new[ref] == ((edits[ref], style) if ref in edits else (value, style)), ref
    s5 = small_values(out, "S5")
    assert any(v == ("Fisher-z intervals for the five standalone assay correlations", "1") for v in s5.values())
    assert any(v[0] == "Not defined" for v in small_values(out, "S4").values())
    csv_out = Path(result["candidate_gene_csv"])
    with csv_out.open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == GENE_HEADER + [c[0] for c in stage.GENE_COLUMNS]
    assert [r[:30] for r in rows[1:]] == gene_csv_rows()
    assert rows[3][30 + 7] == "" and rows[1][30 + 7] == "2.5"
    assert [r[-2:] for r in rows[1:]] == [["0.0386", "0.0282"]] * 3
    book = openpyxl.load_workbook(out, read_only=True)
    s3 = list(book["S3"].iter_rows(values_only=True))
    assert s3[10][0] == stage.GENE_NOTE_ROW11 and s3[2][0] == stage.GENE_NOTE_A3_NEW
    assert s3[11][30] == "Adjusted available methods before filling\nadjusted__n_methods_used"
    assert [row[30] for row in s3[12:]] == [4, 4, 4]
    book.close()


def test_repeat_application_is_refused_rather_than_duplicating_blocks(fixture):
    workbook, out, kwargs = fixture
    stage.enrich_bundle(workbook, out, **kwargs)
    bundle = json.loads(kwargs["edit_bundle"].read_text())
    with ZipFile(out) as z:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(z)}
        tree = etree.fromstring(z.read(parts["S5"]))
    with pytest.raises(ValueError, match="Block already present"):
        stage.plan_blocks(tree, bundle["families"]["assay_rosters"]["appended_blocks"])
    again = out.parent.parent / "again" / "supplementary_tables.xlsx"
    staged_csv = out.with_name(stage.GENE_CSV.name)
    with pytest.raises(ValueError):
        stage.enrich_bundle(out, again, **{**kwargs, "gene_csv": staged_csv})
    assert not again.exists()


def test_bundle_tamper_refuses_before_writing(fixture):
    workbook, out, kwargs = fixture
    altered = kwargs["edit_bundle"].with_name("altered.json")
    data = json.loads(kwargs["edit_bundle"].read_text())
    data["families"]["tissue_benchmarks"]["cells"][0]["new"] = "Something else"
    altered.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="review pin"):
        stage.enrich_bundle(workbook, out, **{**kwargs, "edit_bundle": altered})
    assert not out.exists()


def test_artifact_drift_after_review_is_refused(fixture):
    workbook, out, kwargs = fixture
    path = kwargs["artifact_root"] / MR / "psychad_specificity.json"
    data = json.loads(path.read_text())
    data["route_by_outcome"]["raw_route_composite__vs__raw_negative_cdr"]["spearman"] = 0.9
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed after review"):
        stage.enrich_bundle(workbook, out, **kwargs)
    assert not out.exists()


def test_pinned_value_that_differs_from_its_artifact_is_refused(fixture):
    workbook, out, kwargs = fixture
    data = json.loads(kwargs["edit_bundle"].read_text())
    block = data["families"]["assay_rosters"]["appended_blocks"][2]
    block["rows"][2]["values"][3] = 0.5
    altered = kwargs["edit_bundle"].with_name("value.json")
    altered.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differs from its artifact"):
        stage.enrich_bundle(workbook, out, **{**kwargs, "edit_bundle": altered, "expected_bundle_sha256": sha(altered)})


def test_label_anchor_drift_is_refused(fixture, tmp_path):
    workbook, out, kwargs = fixture
    drifted = tmp_path / "drifted.xlsx"
    with ZipFile(workbook) as z:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(z)}
        members = [(info, z.read(info.filename)) for info in z.infolist()]
    with ZipFile(drifted, "w") as z:
        for info, data in members:
            if info.filename == parts["S7"]:
                assert data.count(b"ElasticNet [A]<") == 1
                data = data.replace(b"ElasticNet [A]<", b"ElasticNet [Z]<")
            z.writestr(info, data)
    with pytest.raises(ValueError, match="reviewed incoming value"):
        stage.enrich_bundle(drifted, out, **kwargs)
    assert not out.exists()


def test_gene_worksheet_that_differs_from_its_csv_is_refused(fixture, tmp_path):
    workbook, out, kwargs = fixture
    rows = gene_csv_rows()
    rows[1][5] = "0.999"
    drifted = tmp_path / "gene_drift.xlsx"
    shutil.copyfile(workbook, drifted)
    with ZipFile(drifted) as z:
        parts = {s["name"]: s["part"] for s in stage.resolve_sheets(z)}
        members = [(info, z.read(info.filename)) for info in z.infolist()]
    with ZipFile(drifted, "w") as z:
        for info, data in members:
            z.writestr(info, gene_sheet_xml(rows) if info.filename == parts["S3"] else data)
    with pytest.raises(ValueError, match="differ from the incoming complete CSV"):
        stage.enrich_bundle(drifted, out, **kwargs)
    assert not out.exists() and not out.with_name(stage.GENE_CSV.name).exists()


def test_gene_csv_other_than_the_three_method_input_is_refused(fixture):
    workbook, out, kwargs = fixture
    other = kwargs["gene_csv"].with_name("other.csv")
    other.write_bytes(kwargs["gene_csv"].read_bytes().replace(b"0.100", b"0.101"))
    with pytest.raises(ValueError, match="different gene CSV"):
        stage.enrich_bundle(workbook, out, **{**kwargs, "gene_csv": other})
    assert not out.exists()


def test_unsanctioned_cell_change_fails_the_independent_readback(fixture, monkeypatch):
    workbook, out, kwargs = fixture
    original = stage.apply_cells

    def sloppy(tree, edits):
        heights = original(tree, edits)
        for cell in tree.iter(stage.M + "c"):
            if cell.get("r") == "B4" and cell.find(stage.M + "v") is not None:
                cell.find(stage.M + "v").text = "0.5"
        return heights
    monkeypatch.setattr(stage, "apply_cells", sloppy)
    with pytest.raises(ValueError, match="independent expectation"):
        stage.enrich_bundle(workbook, out, **kwargs)
    assert not out.exists()


def test_destination_outside_scratch_is_refused(fixture, tmp_path):
    workbook, _, kwargs = fixture
    with pytest.raises(ValueError, match="within project scratch"):
        stage.enrich_bundle(workbook, tmp_path / "elsewhere.xlsx", **kwargs)


@pytest.mark.parametrize("fixture", [{"countmatched": countmatched_summary()}], indirect=True)
def test_countmatched_slot_renders_once_both_arms_are_complete(fixture):
    workbook, out, kwargs = fixture
    bundle = json.loads(kwargs["edit_bundle"].read_text())
    assert bundle["slots"][0]["status"] == "rendered"
    result = stage.enrich_bundle(workbook, out, **kwargs)
    assert len(result["appended_rows"]["S2"]) == 2 + 4 + 2
    s2 = small_values(out, "S2")
    assert ("SST-enriched group", "3") in s2.values()


@pytest.mark.parametrize("fixture", [{"seaad_zero": True}], indirect=True)
def test_seaad_zero_pathology_slot_renders_after_the_input_note_and_rebinds(fixture):
    workbook, out, kwargs = fixture
    bundle = json.loads(kwargs["edit_bundle"].read_text())
    assert bundle["slots"][1]["status"] == "rendered"
    identities = [b["identity"] for b in bundle["families"]["annotation_purity"]["appended_blocks"]]
    assert identities.index("SEA-AD regional evaluation with all three pathology inputs set to zero") == \
        identities.index("SEA-AD regional pathology inputs") + 1
    assert identities[-1] == "SEA-AD staging references for the regional transport, same scored donors"
    assert identities[identities.index("PsychAD transport specificity and outcome scale") + 1] == \
        "PsychAD demographic references for the clinical rating"
    assert stage.verify_artifacts(bundle, kwargs["artifact_root"]) > 250
    result = stage.enrich_bundle(workbook, out, **kwargs)
    assert result["appended_rows"]["S4"]


def test_incomplete_countmatched_summary_stays_a_pending_slot():
    data = countmatched_summary()
    data["arms"].pop("Astrocyte")
    assert not stage.countmatched_ready(data)
    assert stage.countmatched_ready(json.loads((ROOT / stage.COUNTMATCHED_REL).read_text()))


def test_chain_binds_the_meta_review_readback_to_its_predecessor():
    spec = importlib.util.spec_from_file_location("table_builder_chain",
                                                  ROOT / "scripts/manuscript/build_supplementary_tables.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    report = {"refinement_readback": {"status": "PASS", "candidate_sha256": "r"},
              "reader_clinical_readback": {"status": "PASS", "incoming_sha256": "r", "candidate_sha256": "c",
                                           "existing_S4_all_rows_and_blocks_byte_exact": True,
                                           "complete_S3_gene_evidence_byte_exact": True,
                                           "old_cells_exact_except_allowlist": True},
              "reader_relabel_readback": {"status": "PASS", "incoming_sha256": "c", "candidate_sha256": "l",
                                          "complete_S3_gene_evidence_byte_exact": True,
                                          "old_cells_exact_except_allowlist": True,
                                          "unchanged_zip_parts_byte_exact": True},
              "meta_review_readback": {"status": "PASS", "incoming_sha256": "l", "candidate_sha256": "final",
                                       "candidate_gene_csv_sha256": "csv",
                                       "complete_S3_original_columns_exact": True,
                                       "old_cells_exact_except_allowlist": True,
                                       "unchanged_zip_parts_byte_exact": True}}
    builder.validate_reader_extension_chain(report, "final", "csv")
    for key, value in (("incoming_sha256", "unrelated"), ("candidate_gene_csv_sha256", "other"),
                       ("complete_S3_original_columns_exact", False)):
        broken = copy.deepcopy(report)
        broken["meta_review_readback"][key] = value
        with pytest.raises(ValueError):
            builder.validate_reader_extension_chain(broken, "final", "csv")
    assert builder.meta_review_enabled() in (True, False)


def _floor_report(clearing, ten_p):
    per_ct = {ct: {"p_add_one": p} for ct, p in ten_p.items()}
    count = {ct: {"p_add_one": 1 / 21} for ct in ten_p}
    return {"identity_reproduction": {"n_sig_rra_q_exact_matches": 16, "n_cell_types_compared": 16},
            "floor": {"n_draws": 20, "empirical_p_floor": 1 / 21,
                      "clears_its_own_floor": {"statistics_used": list(stage.FLOOR_STATS), "cell_types": clearing},
                      "n_rra_p_below_arm_threshold": {"per_cell_type": count},
                      "neglog10_rra_p_10th_smallest": {"per_cell_type": per_ct}}}


def _write_floor_reports(root, primary, adjusted):
    for rel, report in ((stage.FLOOR_PRIMARY_REL, primary), (stage.FLOOR_ADJUSTED_REL, adjusted)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(report))


def test_floor_note_names_the_populations_that_lost_the_criterion_and_the_statistic(tmp_path):
    _write_floor_reports(tmp_path, _floor_report(["A", "B", "C"], {"A": 1 / 21, "B": 1 / 21, "C": 1 / 21}),
                         _floor_report(["A", "B"], {"A": 1 / 21, "B": 1 / 21, "C": 2 / 21}))
    text, pins = stage.floor_note(tmp_path)
    assert "Of the 3 populations meeting the primary criterion, 2 met it again: A, B." in text
    assert ("C: 1 of 20 draws reached its tenth-smallest RRA strength (add-one p 0.0952), while no draw "
            "reached its fixed-threshold count.") in text
    assert set(pins) == {stage.FLOOR_PRIMARY_REL, stage.FLOOR_ADJUSTED_REL}


def test_floor_note_refuses_a_population_that_clears_only_after_adjustment(tmp_path):
    _write_floor_reports(tmp_path, _floor_report(["A"], {"A": 1 / 21, "B": 2 / 21}),
                         _floor_report(["A", "B"], {"A": 1 / 21, "B": 1 / 21}))
    with pytest.raises(ValueError, match="clears only in the adjusted"):
        stage.floor_note(tmp_path)
