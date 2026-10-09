"""The 20261008b (meta-review) figures: first-mention numbering after the Results reorder,
caption ceilings, values traced to their artifacts, the plot-text, colour and layout gates,
and one end-to-end render."""

import csv
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))
import framework_portfolio_20261008b as dispatcher
import portfolio_numbering as old_numbering
import portfolio_numbering_20261008b as numbering
import reader_revision_20261008b as revision
import render_selection_20261008b as selection

META = ROOT / "outputs/canonical/meta_review_20261008"
MANUSCRIPT = ROOT / "docs/manuscript/manuscript.docx"
TRANSPORT_OPENING = "PsychAD supplied an independent clinical endpoint"
NEURONAL_OPENING = "To locate the cellular expression information"


def load(path):
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- numbering
def test_family_keys_map_to_first_mention_display_keys():
    keys = selection.families(dispatcher.MAIN_MAPPING, dispatcher.SUPPLEMENTARY_MAPPING)
    assert keys["figure3"] == "figure2"  # transport family now displays second
    assert keys["figure2"] == "figure3"  # neuronal family now displays third
    assert [keys[f"figure{n}"] for n in (1, 4, 5, 6)] == ["figure1", "figure4", "figure5", "figure6"]
    assert keys["supplementary4"] == "supplementary/figure_S1"  # gene evidence, cited first in the neuronal section
    assert keys["supplementary2"] == "supplementary/figure_S2"  # SST-enriched identity, cited with Fig. 3D
    assert keys["supplementary10"] == "supplementary/figure_S5"
    for key, display in keys.items():  # the renderer's stems are the display stems
        assert revision.DISPLAY[key] == Path(display).name
    assert numbering.numbers_from_order(numbering.RESULTS_ORDER) == dispatcher.MAIN_MAPPING
    assert set(dispatcher.SUPPLEMENTARY_MAPPING) == set(old_numbering.SUPPLEMENTARY_FAMILIES.values())
    with pytest.raises(ValueError, match="displays 1-6"):
        selection.families(dict(dispatcher.MAIN_MAPPING, transport=3), dispatcher.SUPPLEMENTARY_MAPPING)


def test_manuscript_first_mentions_follow_the_new_order():
    """After moving the transport paragraphs behind the framework section (D3) and renumbering
    their callouts, main figures are first cited 1 to 6 and supplementary order is unchanged."""
    docx = pytest.importorskip("docx")
    paragraphs = [p.text for p in docx.Document(MANUSCRIPT).paragraphs]
    body = paragraphs[:next(i for i, t in enumerate(paragraphs) if t.startswith("Figure 6 |")) + 1]
    body = [t for t in body if not re.match(r"^(Supplementary )?Figure \d+ \|", t)]  # captions are not prose
    transport = [i for i, t in enumerate(body) if t.startswith(TRANSPORT_OPENING)]
    neuronal = [i for i, t in enumerate(body) if t.startswith(NEURONAL_OPENING)]
    if not transport or not neuronal:
        pytest.skip("Results paragraphs were rewritten; the reorder simulation no longer applies")
    if transport[0] > neuronal[0]:  # not yet reordered: simulate the move and the renumbering
        start = transport[0]
        moved = [start, start + 1]
        assert "Fig. 3D" in body[start + 1]
        block = [body[i] for i in moved]
        rest = [t for i, t in enumerate(body) if i not in moved]
        body = rest[:neuronal[0]] + block + rest[neuronal[0]:]
        body = [numbering.renumber_main_callouts(t, {2: 3, 3: 2}) for t in body]
    mentions = numbering.first_mention_numbers(body)
    assert mentions["main"] == ["1", "2", "3", "4", "5", "6"]


# The rewritten neuronal section's citation order (coordinator, 8 October): consensus paragraph
# (gene-evidence A), HES4 (3A), interactions (3B,C; gene-evidence B), SEA-AD sign agreement,
# enrichment, encoder paragraph (3D; identity A-D), cross-cohort ordering (attribution); the
# later sections cite input controls, myeloid sensitivity and clinical reference in that order.
PLANNED_SUPPLEMENTARY_ORDER = ("gene_methods", "gene_methods", "source_quality", "attribution_reference",
                               "input_controls", "myeloid_sensitivity", "clinical_reference")


def test_supplementary_numbers_follow_the_planned_first_mentions():
    order = list(dict.fromkeys(PLANNED_SUPPLEMENTARY_ORDER))
    assert dispatcher.SUPPLEMENTARY_MAPPING == {family: i + 1 for i, family in enumerate(order)}
    number = dispatcher.SUPPLEMENTARY_MAPPING
    paragraphs = [f"consensus (Fig. S{number['gene_methods']}A; Table S3)", "HES4 (Fig. 3A)",
                  f"interactions (Fig. 3B,C; Fig. S{number['gene_methods']}B)", "sign agreement", "enrichment",
                  f"encoder (Fig. 3D; Fig. S{number['source_quality']}A–D)",
                  f"ordering (Fig. S{number['attribution_reference']})", f"blood (Fig. S{number['input_controls']})",
                  f"monocyte (Fig. S{number['myeloid_sensitivity']})", f"history (Fig. S{number['clinical_reference']})"]
    assert numbering.first_mention_numbers(paragraphs)["supplementary"] == ["1", "2", "3", "4", "5", "6"]


def test_framework_portfolio_dispatch_keeps_7_and_8_october_bytes():
    import hashlib

    import dispatch_20261008b as dispatch
    import run_frozen_20261007 as frozen

    live = (HERE / "framework_portfolio.py").read_bytes()
    assert dispatch.BEGIN in live and frozen.strip_dispatch(live) == (frozen.FROZEN / "framework_portfolio.py").read_bytes()
    pinned = load(HERE / "reader_revision_selection_20261008.json")["code_sha256"]["scripts/manuscript/figures/framework_portfolio.py"]
    assert hashlib.sha256(dispatch.strip_20261008b(live)).hexdigest() == pinned != hashlib.sha256(live).hexdigest()
    assert hashlib.sha256(dispatch.strip_20261008b(live + b"x = 1\n")).hexdigest() != pinned
    archived = ROOT / "outputs/canonical/manuscript_figures/archive_20261008b/publication_contract.json"
    contract = archived if archived.exists() else HERE / "publication_contract.json"
    data, _pins = dispatch.load_selection_v2_live(load(contract), ROOT)
    assert data["schema"] == dispatch.V2_SCHEMA


def test_candidate_contract_is_display_keyed_and_loads_through_the_v3_loader():
    candidate = ROOT / ".scratchpad/metareview_20261008/figures/publication_candidate_20261008b.json"
    if not candidate.exists():
        pytest.skip("Candidate not yet written")
    data = load(candidate)
    mains = {r["key"]: r for r in data["figures"] if r["key"].startswith("figure")}
    assert mains["figure2"]["family_key"] == "figure3" and mains["figure2"]["caption"].startswith("Figure 2 |")
    assert mains["figure3"]["family_key"] == "figure2" and mains["figure3"]["caption"].startswith("Figure 3 |")
    supplements = {r["key"]: r for r in data["figures"] if r["key"].startswith("supplementary")}
    assert supplements["supplementary4"]["display_number"] == 1 and supplements["supplementary2"]["display_number"] == 2
    import dispatch_20261008b as dispatch
    import portfolio_sources

    loader = dispatch.configure_loader(data, ROOT, None)
    assert loader is selection.load_selection
    loader(data, ROOT)
    saved = dict(portfolio_sources.PUBLICATION)
    try:
        portfolio_sources.configure_publication(candidate)  # the catalogue checks accept it
    finally:
        portfolio_sources.configure_publication(portfolio_sources.Path(HERE / "publication_contract.json"))
    assert portfolio_sources.PUBLICATION["version"] == saved["version"]


def test_renumbering_rewrites_main_callouts_once_and_leaves_supplements():
    swap = {2: 3, 3: 2}
    assert numbering.renumber_main_callouts("Fig. 2A and Figure 3C; Supplementary Figure 2; Fig. S3", swap) == \
        "Fig. 3A and Figure 2C; Supplementary Figure 2; Fig. S3"
    assert numbering.renumber_main_callouts("Figs. 2 and 3", swap) == "Figs. 3 and 2"
    assert numbering.renumber_main_callouts("Fig. 2B, 2C and 2D", swap) == "Fig. 3B, 3C and 3D"
    assert numbering.renumber_main_callouts("Figures 2A–3C", swap) == "Figures 3A–2C"


# --------------------------------------------------------------------------- captions
def test_draft_captions_respect_the_caption_contract():
    captions = revision.CAPTIONS
    assert set(captions) == set(revision.ROUTES) - {"figure1"} == set(revision.PANELS)
    keys = selection.families(dispatcher.MAIN_MAPPING, dispatcher.SUPPLEMENTARY_MAPPING)
    for key, caption in captions.items():
        assert len(caption.split()) <= 260, key
        assert not caption.startswith((" ", "\t")) and "—" not in caption
        assert "Splatter" not in caption and "Focal mapped group" not in caption
        display = keys[key]
        if display.startswith("figure"):
            assert caption.startswith(f"Figure {display.removeprefix('figure')} |"), key
        else:
            assert caption.startswith(f"Supplementary Figure {display.removeprefix('supplementary/figure_S')} |"), key
        letters = list(revision.PANELS[key])
        # A panel opens at "X)", "X–Y)" or "W–X)", never at a parenthesized "(X)" inside text.
        positions = [min((m.start() for m in re.finditer(rf"(?<!\(){letter}\)|{letter}–[A-F]\)|[A-F]–{letter}\)",
                                                          caption)), default=-1) for letter in letters]
        assert all(p > 0 for p in positions) and positions == sorted(positions), (key, positions)


def test_neuronal_cross_references_use_the_new_numbers():
    assert "Figure 3B" in revision.CAPTIONS["supplementary4"] and "Figure 2B" not in revision.CAPTIONS["supplementary4"]


# --------------------------------------------------------------------------- values from artifacts
def test_transport_values_trace_to_saved_artifacts():
    v = revision.collect_transport()
    spec = load(META / "psychad_specificity.json")
    readings = {**spec["route_by_outcome"], **spec["scale_reference"]}
    for row in v["d_rows"]:
        assert row["spearman"] == readings[row["source_key"]]["spearman"]
        assert row["boot95"] == readings[row["source_key"]]["boot95"]
    shown = {(r["outcome"], r["label"]): round(r["spearman"], 4) for r in v["d_rows"]}
    assert shown[("−CDR", "−Braak stage")] == 0.5478 and shown[("−CDR", "−CERAD score")] == 0.5418
    assert shown[("Adjusted −CDR", "Cognition models")] == 0.3062 and shown[("−CDR", "Adjusted models")] == 0.4844
    assert shown[("−CDR", "Cognition models")] == 0.5773 and shown[("Adjusted −CDR", "Adjusted models")] == 0.3157
    nested = load(META / "rosmap_nested_predictions_display.json")
    assert v["nested"]["rows"] == nested["rows"] and len(nested["rows"]) == 516
    assert round(nested["pooled_r2_two_runs"], 4) == 0.4266 and round(nested["pearson_mean_vs_observed"], 4) == 0.6652
    assert len(v["regions"]) == 10
    assert len(v["d_rows"]) == 12 and sum(r["kind"] == "reference" for r in v["d_rows"]) == 4


def test_neuronal_values_trace_to_saved_artifacts():
    v = revision.collect_neuronal()
    intervals = load(META / "hes4_partial_association_intervals.json")["rows"]
    with (META / "gene_covariates/pairs21_original_vs_adjusted.csv").open() as handle:
        pairs = {(r["gene"], r["cell_type"]): r for r in csv.DictReader(handle)}
    for row in v["hes4"]:
        assert row["boot95"] == intervals[row["cell_type"]]["boot95"]
        assert row["original"] == pytest.approx(intervals[row["cell_type"]]["score"], abs=1e-12)
        assert row["adjusted"] == float(pairs[("HES4", row["cell_type"])]["gcm_independence__score__adj"])
        assert row["boot95"][0] > 0  # all seven intervals exclude zero
    assert sum(r["q_adjusted"] < 0.10 for r in v["hes4"]) == 6 and all(r["adjusted"] > 0 for r in v["hes4"])
    bundle = load(ROOT / "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007/figure2.data.json")
    sd = {(r["cell_type"], r["gene"]): r["expression_sd_ddof1"] for r in bundle["original_display"]["gene_interaction_scaled"]}
    for row in v["interaction"]:
        pair = pairs[(row["gene"], row["cell_type"])]
        scale = sd[(row["cell_type"], row["gene"])]
        assert row["adjusted_scaled"] == float(pair["interaction_term_de__est__adj"]) * scale
        assert row["adjusted_scaled_ci95"] == [float(pair["interaction_term_de__lo__adj"]) * scale,
                                               float(pair["interaction_term_de__hi__adj"]) * scale]
    # D's detectable drops are Table S2's 'Detectable R2 drop' column.
    openpyxl = pytest.importorskip("openpyxl")
    sheet = openpyxl.load_workbook(ROOT / "docs/manuscript/supplementary_tables.xlsx", read_only=True, data_only=True)["S2"]
    rows = list(sheet.iter_rows(values_only=True))
    header = next(i for i, r in enumerate(rows) if r and r[0] == "cell type")
    column = rows[header].index("Detectable R2 drop")
    body = []
    for r in rows[header + 1:]:  # the original table ends at its first empty row; appended blocks follow
        if not r or r[0] is None:
            break
        body.append(r)
    table = {r[0]: r[column] for r in body if r[column] is not None}
    for cell, entry in v["detectable"].items():
        drop = entry["table_s2_seed42"]
        assert round(drop, 5) == pytest.approx(table[revision.relabel(cell) if cell != "Splatter" else "SST-enriched group"], abs=1e-12), cell


def test_assay_and_identity_values_trace_to_saved_artifacts():
    a = revision.collect_antemortem()
    intervals = {r["assay"]: r for r in load(META / "assay_correlation_intervals.json")["rows"]}
    for row, key in zip(a["rows"], revision.ASSAY_INTERVAL_KEYS):
        assert (row["r"], row["fisher_95"], row["n_scoring"]) == (intervals[key]["r"], intervals[key]["fisher_95"],
                                                                  intervals[key]["n_scoring"])
    m = revision.collect_myeloid()
    exclusions = load(META / "rna_identity/rna_identity_exclusions.json")["exclusions"]
    drawn = [r for r in m["rows"] if r["kind"] == "identity_exclusion"]
    assert [r["label"] for r in drawn] == [label for _, label in revision.EXCLUSIONS]
    for row, (name, _) in zip(drawn, revision.EXCLUSIONS):
        part = exclusions[name]["microglia_expressed_genes"]
        assert row["gap"] == part["microglia_gap"] and row["rank"] == 1
        assert (row["null_mean"], row["null_sd"]) == (part["microglia_own_null"]["null_mean"],
                                                      part["microglia_own_null"]["null_sd"])


# --------------------------------------------------------------------------- gates fail on their defects
def test_plot_text_gate_refuses_explanatory_text():
    fig, ax = plt.subplots()
    ax.text(0.1, 0.1, "n=516")
    ax.text(0.2, 0.2, "MGE")
    assert revision.in_plot_text_gate(fig, allowed=("MGE",)) == []
    ax.text(0.3, 0.3, "Points: observed cognition")
    assert revision.in_plot_text_gate(fig, allowed=("MGE",)) == ["Points: observed cognition"]
    plt.close(fig)


def test_colour_gate_refuses_a_hue_outside_the_dictionary():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=revision.SST)
    ax.scatter([0], [0], color=revision.REP)
    assert revision.dictionary_violations(fig, hues=("sst_enriched",)) == {}
    ax.plot([0, 1], [1, 0], color="#7B3294")  # the retired S2B MEC purple
    assert "#7b3294" in revision.dictionary_violations(fig, hues=tuple(revision.DICTIONARY["categorical"]))
    plt.close(fig)


def test_n_label_allowance_is_only_a_count():
    fig, ax = plt.subplots()
    ax.text(0.1, 0.1, "n=516; pooled R2 0.4266")
    assert revision.in_plot_text_gate(fig) == ["n=516; pooled R2 0.4266"]
    fig.text(0.5, 0.5, "Outline: q<0.10")  # figure-level text that is not a panel letter
    assert "Outline: q<0.10" in revision.in_plot_text_gate(fig)
    plt.close(fig)


def test_colour_gate_refuses_a_dictionary_hue_the_figure_does_not_declare():
    fig, ax = plt.subplots()
    ax.scatter([0, 1], [0, 1], color="#0072B2")  # the retired model blue, now SEA-AD DFC
    assert revision.dictionary_violations(fig, hues=("dfc",)) == {}
    assert "#0072b2" in revision.dictionary_violations(fig, hues=())
    ax.set_xlabel("x", color=revision.SST)
    assert "#e69f00" in revision.dictionary_violations(fig, hues=("dfc",))
    plt.close(fig)


def test_legend_gate_refuses_a_legend_over_points():
    fig, ax = plt.subplots()
    ax.scatter(np.full(50, 0.95), np.linspace(0.85, 0.99, 50), label="points")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    assert revision.legends_over_data(fig)
    plt.close(fig)


def test_seaad_zero_pathology_hook_reads_only_matching_regions():
    stored = [0.40, 0.41, 0.42, 0.43, 0.44]
    regions = [{"region": "DFC", "scored_donors": 77, "spearman": stored},
               {"region": "MTG", "scored_donors": 81, "spearman": stored}]
    good = {"spearman": [0.1] * 5, "composite_spearman": list(stored), "n": [77] * 5, "extra": "kept"}
    payload = {"regions": {"DFC": good}}
    assert revision.read_seaad_zero(payload, regions) == {"readings": {"DFC": [0.1] * 5}, "missing": ["MTG"]}
    with pytest.raises(ValueError, match="E's donors"):
        revision.read_seaad_zero({"regions": {"DFC": dict(good, n=[70] * 5)}}, regions)
    with pytest.raises(ValueError, match="E's target"):  # composite readings must reproduce E
        revision.read_seaad_zero({"regions": {"DFC": dict(good, composite_spearman=[0.3] * 5)}}, regions)
    with pytest.raises(ValueError, match="regions mapping"):
        revision.read_seaad_zero({"regions": {}, "pathology_input": "composite"}, regions)
    assert revision.read_seaad_zero({"regions": {}}, regions) is None


def test_countmatched_hook_draws_only_complete_arms_with_their_band():
    per_model = {str(s): {"cost": {"MGE interneuron": 0.001 * i, "Splatter": 0.003 * i}}
                 for i, s in enumerate(revision.SEEDS)}
    table = {"per_population": {
        "MGE interneuron": {"cost_mean": 0.002, "detectable_drop_mean": 0.004, "detectable_drop_per_seed": [0.004] * 5},
        "Splatter": {"cost_mean": 0.006, "detectable_drop_mean": 0.005, "detectable_drop_per_seed": [0.005] * 5}}}
    summary = {"arms": {"MGE_interneuron": {"per_model": per_model, "table": table}}}
    arms = revision.read_countmatched(summary)
    thinned, sparse = arms["MGE interneuron"]["thinned"], arms["MGE interneuron"]["sparse_group"]
    assert thinned["detectable"]["plotted"] == 0.004 and len(thinned["costs"]) == 5
    assert sparse["detectable"]["plotted"] == 0.005 and sparse["mean"] == pytest.approx(0.006)
    partial = {"arms": {"MGE_interneuron": {"per_model": dict(list(per_model.items())[:3]), "table": table}}}
    assert revision.read_countmatched(partial) == {}
    live = revision.read_countmatched(load(META / "countmatched/zeroing_summary.json"))
    assert set(live) == {"MGE interneuron", "Astrocyte"}
    assert all(len(arm[part]["costs"]) == 5 for arm in live.values() for part in ("thinned", "sparse_group"))


def test_detectable_drop_band_is_the_mean_over_runs_and_records_table_s2():
    v = revision.collect_neuronal()
    canonical = load(META / "countmatched/zeroing_summary.json")["canonical"]["per_population"]
    power = {r["cell_type"]: r["detectable_drop"] for r in
             load(ROOT / "outputs/canonical/interpretability/loco_present_roster_power.json")["per_cell_type"]}
    for cell, entry in v["detectable"].items():
        assert entry["plotted"] == canonical[cell]["detectable_drop_mean"]
        assert entry["plotted"] == pytest.approx(np.mean(entry["per_run"]), abs=1e-15)
        assert entry["table_s2_seed42"] == power[cell]


def test_layout_gate_refuses_a_key_on_a_panel():
    fig = plt.figure(figsize=(4, 4))
    panel = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    panel.set_xlabel("x")
    revision.key(fig, 1.0, 1.5, 2.0, 0.5, [matplotlib.lines.Line2D([], [], label="entry")])
    assert revision.layout_collisions(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- end to end
@pytest.fixture
def stage():
    path = ROOT / ".scratchpad" / f"pytest_revision_20261008b_{uuid.uuid4().hex}"
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_transport_route_renders_with_its_gates(stage):
    assert revision.main(["--route", "figure3", "--output", str(stage)]) == 0
    record = load(stage / "figure2.contract.json")
    assert record["stem"] == "figure2" and record["display_number"] == 2
    assert record["caption_words"] <= 260 and record["minimum_word_font_pt"] >= 7
    assert record["plate_inches"][0] <= 7.25 and record["plate_inches"][1] <= 9
    assert set(record["in_plot_texts"]) <= {"n=516", "n=762", "−CDR", "Adjusted −CDR"}
    assert record["dictionary_hues"] == []
    kinds = {Path(p).name.split(".")[1] for p in record["proofs"]}
    assert kinds == {"normal", "grayscale", "deuteranopia", "protanopia", "tritanopia"}
    data = load(stage / "figure2.data.json")
    spec = load(META / "psychad_specificity.json")
    readings = {**spec["route_by_outcome"], **spec["scale_reference"]}
    assert all(row["spearman"] == readings[row["source_key"]]["spearman"] for row in data["D_rows"])
    assert str(META / "psychad_specificity.json") in record["source_inputs"]


def test_dispatcher_refuses_canonical_and_manuscript_destinations():
    for path in (ROOT / "outputs/canonical/manuscript_figures", ROOT / "docs/manuscript/figures"):
        with pytest.raises(ValueError, match="protected"):
            dispatcher.refuse_protected(path)


def test_selection_pins_and_refuses_a_mismatched_mapping():
    if not dispatcher.SELECTION.exists():
        pytest.skip("Selection not yet written")
    reference = {"path": str(dispatcher.SELECTION), "sha256": selection.sha(dispatcher.SELECTION)}
    publication = {"main_family_to_display": dispatcher.MAIN_MAPPING,
                   "supplementary_family_to_display": dispatcher.SUPPLEMENTARY_MAPPING,
                   "render_selection_contract": reference}
    data, pins = selection.load_selection(publication, ROOT)  # a stale pin fails here: rewrite the selection
    assert data["schema"] == selection.SCHEMA and len(data["routes"]) == 12
    assert {k for k, r in data["routes"].items() if r["mode"] == "proofs"} == {"figure1"}
    swapped = dict(publication, main_family_to_display=dict(dispatcher.MAIN_MAPPING, transport=3, neuronal_genes=2))
    with pytest.raises(ValueError, match="mapping differs"):
        selection.load_selection(swapped, ROOT)


# --------------------------------------------------------------------------- promotion (never applied here)
def test_promotion_plan_writes_a_contract_the_ordinary_entrypoints_load(stage):
    sys.path.insert(0, str(ROOT / "scripts/audit"))
    import promote_figures_20261008b as promote

    if promote.ARCHIVE.exists():
        pytest.skip("20261008b promotion applied; the live contract is the promoted one")
    if not promote.MANIFEST.exists():
        pytest.skip("Promotion manifest not yet written")
    steps = promote.plan(json.loads(promote.MANIFEST.read_text()))
    publication = steps["publication"]
    assert publication["meta_review_20261008"] is True and publication["reader_relabel_20261008"] is True
    records = {r["key"]: r for r in publication["figures"]}
    assert records["figure2"]["family_key"] == "figure3" and records["figure2"]["caption"].startswith("Figure 2 |")
    assert records["supplementary4"]["caption"].startswith("Supplementary Figure 1 |")
    targets = {Path(t).relative_to(ROOT).as_posix() for _s, t, _d in steps["copies"]}
    assert "outputs/canonical/manuscript_figures/figure2.png" in targets
    assert "outputs/canonical/manuscript_figures/proofs_20261008b/figure1.deuteranopia.word-width.png" in targets
    assert not any(t.endswith("figure1.png") for t in targets)  # Figure 1 is proofed, not replaced
    archived = {Path(s).resolve() for s, _t in steps["archive"]}
    assert promote.PUBLICATION.resolve() in archived and promote.SOURCE_MAP.resolve() in archived
    stage.mkdir(parents=True)
    path = stage / "publication_contract.json"
    path.write_bytes(dict(steps["writes"])[promote.PUBLICATION])
    import framework_portfolio
    import portfolio_captions

    try:
        framework_portfolio.configure_publication(path)  # v3 dispatch inside framework_portfolio.py
        assert portfolio_captions.MAIN_CAPTIONS[2].startswith("Figure 2 |")
        assert portfolio_captions.MAIN_CAPTIONS[3].startswith("Figure 3 |")
    finally:
        framework_portfolio.configure_publication(HERE / "publication_contract.json")
    assert portfolio_captions.MAIN_CAPTIONS[2].startswith("Figure 2 |")  # restored 8 October contract


def test_promotion_refuses_before_any_write_when_a_pin_differs(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts/audit"))
    import promote_figures_20261008b as promote

    if promote.ARCHIVE.exists() or not promote.MANIFEST.exists():
        pytest.skip("Promotion applied or manifest not yet written")
    manifest = json.loads(promote.MANIFEST.read_text())
    manifest["pins"]["finalized_captions"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Pinned file changed"):
        promote.plan(manifest)
    manifest = json.loads(promote.MANIFEST.read_text())
    manifest["routes"]["figure3"]["files"][0]["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Staged asset changed"):
        promote.plan(manifest)
    assert not promote.ARCHIVE.exists()
