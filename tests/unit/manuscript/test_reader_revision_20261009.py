"""The 9 October review-cycle figure fixes: staged captions are the contract's captions with the
drafted spans, the new marks read their saved artifacts, the added display arithmetic is the
stated closed form, the population-colour gate fails on its defect, and two routes render end to
end through every gate."""

import json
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
sys.path.insert(2, str(ROOT / "scripts/audit"))
import reader_revision_20261008b as previous
import reader_revision_20261009 as revision
import style as S

STAGE = ROOT / "outputs/canonical/review_cycle_20261009/figures"
CONTRACT = HERE / "publication_contract.json"


def load(path):
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- captions
def test_staged_captions_are_the_contract_captions_with_the_drafted_spans():
    edits_path = STAGE / "caption_edits.json"
    if not edits_path.exists():
        pytest.skip("caption_edits.json not staged")
    edits = load(edits_path)
    # After promotion the spans live in the contract; derive from the contract they were drafted on.
    archived = ROOT / "outputs/canonical/manuscript_figures/archive_20261009/publication_contract.json"
    contract = load(archived if archived.exists() else CONTRACT)
    current = {f["key"]: f["caption"] for f in contract["figures"]}
    if any(current[key].count(old) != 1 for key, spans in edits.items() for old, _ in spans):
        pytest.skip("Contract already carries (some of) the 9 October caption spans")
    staged = revision.staged_captions(contract, edits)
    # Promoted single-figure follow-ups then apply their own spans, in order.
    import promote_figures_20261009 as promote

    for followup in promote.FOLLOWUPS.values():
        spans = load(followup["spans"])
        relabelled = {"figures": [{"key": revision.CONTRACT_KEY[route], "caption": text} for route, text in staged.items()]}
        staged = revision.staged_captions(relabelled, spans)
    assert staged == revision.CAPTIONS  # the renderer's captions file is exactly this derivation
    for route, key in revision.CONTRACT_KEY.items():
        assert len(staged[route].split()) <= 260, key
        for _old, new in edits.get(key, []):
            assert new in staged[route] or new == ""
    assert set(revision.CAPTIONS) == set(revision.ROUTES)


def test_staged_captions_refuse_a_span_that_does_not_occur_once():
    contract = {"figures": [{"key": key, "caption": "Figure | A) x. B) x."} for key in revision.CONTRACT_KEY.values()]}
    with pytest.raises(ValueError, match="occurs 0 times"):
        revision.staged_captions(contract, {"figure2": [["absent", "new"]]})
    with pytest.raises(ValueError, match="occurs 2 times"):
        revision.staged_captions(contract, {"figure2": [["x.", "y."]]})
    with pytest.raises(ValueError, match="no route"):
        revision.staged_captions(contract, {"figure1": [["A)", "A)"]]})
    with pytest.raises(ValueError, match="words"):
        revision.staged_captions(contract, {"figure2": [["A) x.", "A) " + "word " * 300]]})


def test_coupled_spans_decode_every_new_mark():
    captions = revision.CAPTIONS
    assert "with donor-level 95% intervals from fold-and-donor resampling" in captions["figure4"]
    assert "five-fold bootstrap" not in captions["figure4"]
    assert "open black circles are −Braak stage" in captions["figure3"]
    assert "−global pathology and −age at death" in captions["figure6"]
    assert "Bars are Fisher 95% intervals" in captions["figure6"]
    assert "bars span robust 95% intervals" in captions["supplementary4"]
    assert "±1 robust standard error" not in captions["supplementary4"]
    assert "three ROSMAP input-source groups" in captions["supplementary2"]
    assert "D and E bars are 2,000-resample donor-bootstrap 95% intervals" in captions["figure3"]
    assert "ticks mark fold means" in captions["supplementary7"]
    assert "with Fisher 95% intervals" in captions["supplementary7"]


# --------------------------------------------------------------------------- dictionary
def test_dictionary_changes_only_the_expression_third_greys():
    old, new = previous.DICTIONARY, revision.DICTIONARY
    assert new["categorical"] == old["categorical"] and new["neutral"] == old["neutral"]
    greys = new["ordered"]["expression_thirds"]["greys"]
    assert greys != old["ordered"]["expression_thirds"]["greys"]

    def lightness(hex_):
        rgb = np.array(matplotlib.colors.to_rgb(hex_))
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        y = float(lin @ [0.2126, 0.7152, 0.0722])
        return 116 * y ** (1 / 3) - 16

    steps = np.diff([lightness(g) for g in greys])
    assert all(steps < -30), steps  # low -> middle -> high darkens by more than 30 L* each step
    assert all(not previous.chromatic(g) for g in greys)


def test_population_classes_take_one_colour_across_figures():
    """S2C and S3 colour populations through ``style.cell_color``; the 8b/9 figures use the
    dictionary. The two must agree so astrocytes and microglia keep the glia colour everywhere."""
    categorical = revision.DICTIONARY["categorical"]
    assert S.C["glia"].lower() == categorical["glia"]["hex"].lower()
    assert S.C["neuron"].lower() == categorical["neuron"]["hex"].lower()
    assert S.C["lead"].lower() == categorical["sst_enriched"]["hex"].lower()
    for population in ("Astrocyte", "Microglia", "Oligodendrocyte", "Oligodendrocyte precursor"):
        assert S.cell_color(population) == S.C["glia"]
    assert S.cell_color("MGE interneuron") == S.C["neuron"]


def test_population_colour_gate_fails_on_a_population_in_another_hue():
    fig, ax = plt.subplots()
    ax.set_yticks([0, 1], ["Microglia", "Deep-layer IT"])
    ax.get_yticklabels()[0].set_color(revision.GLIA)
    ax.get_yticklabels()[1].set_color(revision.INK)
    assert revision.population_colour_audit(fig) == []
    ax.text(0.5, 0.5, "Astrocyte", color=revision.NEURON)  # a glial population in the neuron hue
    assert revision.population_colour_audit(fig) == [("Astrocyte", revision.NEURON.lower())]
    ax.get_yticklabels()[0].set_color(revision.SST)
    assert ("Microglia", revision.SST.lower()) in revision.population_colour_audit(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- display arithmetic
def test_fisher_interval_is_the_closed_form_and_refuses_bad_inputs():
    lo, hi = revision.fisher_interval(0.2158, 147)
    half = 1.959963984540054 / np.sqrt(144)
    assert (lo, hi) == pytest.approx((np.tanh(np.arctanh(0.2158) - half), np.tanh(np.arctanh(0.2158) + half)), abs=1e-15)
    assert (hi - lo) / 2 == pytest.approx(0.154, abs=0.002)  # the verified list: about +/-0.16 at r 0.2158, n 147
    for bad in ((1.0, 50), (0.3, 3)):
        with pytest.raises(ValueError):
            revision.fisher_interval(*bad)


# --------------------------------------------------------------------------- values from artifacts
def test_braak_references_read_the_stored_readout_on_E_donors():
    v = previous.collect_transport()
    rows = revision.collect_braak(v["regions"])
    stored = load(revision.REFERENCE_READOUTS)["seaad_staging"]["regions"]
    assert [r["region"] for r in rows] == [r["region"] for r in v["regions"]]
    for row in rows:
        braak = stored[row["region"]]["staging"]["braak"]
        assert row["spearman_negated_braak"] == braak["spearman_negated_vs_outcome"]
        assert row["boot95"] == braak["boot"]["ci95"]
        assert row["five_model_mean_boot95"] == stored[row["region"]]["five_model_mean_spearman_boot"]["ci95"]
    by = {r["region"]: r for r in rows}
    assert round(by["DFC"]["spearman_negated_braak"], 4) == 0.5066 and round(by["LEC"]["spearman_negated_braak"], 4) == 0.4280
    assert round(by["HIP"]["spearman_negated_braak"], 4) == 0.5372
    shifted = [dict(r, scored_donors=r["scored_donors"] + 1) for r in v["regions"]]
    with pytest.raises(AssertionError):
        revision.collect_braak(shifted)


def test_figure6_reference_partials_read_the_stored_bins():
    brain = load(ROOT / "outputs/canonical/brain_signal_in_time.json")["bins"]
    rows = revision.collect_reference_partials(brain)
    assert [r["years_before_death"] for r in rows] == [[0, 1], [1, 2], [2, 3], [3, 5], [5, 7], [7, 10], [10, 15], [15, 22]]
    gpath = [r["negative_gpath"]["partial_r"] for r in rows]
    age = [r["negative_age_at_death"]["partial_r"] for r in rows]
    assert round(max(gpath), 4) == 0.1195 and round(age[0], 4) == 0.1207
    assert {round(a, 4) for a in age} >= {0.2392, 0.3035}
    with pytest.raises(AssertionError):
        revision.collect_reference_partials([dict(b, n_donors=b["n_donors"] + 1) for b in brain])


def test_figure5c_labels_name_exactly_the_ten_serum_supported_proteins():
    import reader_refinement_20261007 as R

    manifest = load(R.DEFAULT_DATA / "bundle_manifest.json")
    R.DATA_ROOT, R.MANIFEST, R.PINS = R.DEFAULT_DATA.resolve(), manifest, {}
    proteins = R.read_display(5)["proteins"]
    hits = {p["protein"] for p in proteins if p["is_exp171_hit"]}
    assert hits == set(revision.FIG5C_LABELS) and len(hits) == 10
    assert all(p["readability_q_BH"] < 0.05 for p in proteins if p["is_exp171_hit"])


def test_assay_names_follow_the_text_and_the_stored_platform_order():
    a = previous.collect_antemortem()
    assert [r["platform"] for r in a["rows"]] == list(revision.PLATFORMS)
    assert [r["label"] for r in a["rows"]] == list(revision.OLD_ASSAY_NAMES)
    assert revision.ASSAY_NAMES == ("Serum metabolome", "Serum lipidome", "Serum oxylipins", "Plasma proteome",
                                    "Monocyte RNA")


def test_s2d_rosmap_rows_read_the_component_file():
    component = load(revision.COMPONENT_MARKERS)["by_component"]
    dlpfc = component["dlpfc_only"]
    assert dlpfc["n_donors_scored"] == 327 and component["multiregion_only"]["n_donors_scored"] == 70
    assert round(dlpfc["target_markers"]["SST"]["share_rank_1"] * 100, 1) == 82.6
    assert round(dlpfc["target_markers"]["NOS1"]["share_rank_1"] * 100, 1) == 80.4
    assert "GAD1" in dlpfc["context_markers"] and "PLP1" in dlpfc["context_markers"]
    assert component["both"]["n_donors_scored"] == 40  # panel B's 'Both sources' carrying donors


# --------------------------------------------------------------------------- end to end
@pytest.fixture
def stage():
    path = ROOT / ".scratchpad" / f"pytest_revision_20261009_{uuid.uuid4().hex}"
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.mark.parametrize("route", sorted(revision.ROUTES))
def test_every_route_renders_through_every_gate(stage, route):
    assert revision.main(["--route", route, "--output", str(stage)]) == 0
    stem = previous.DISPLAY[route]
    record = load(stage / f"{stem}.contract.json")
    assert record["revision"] == "20261009" and record["population_colour_audit"] == "PASS"
    assert record["renderer_sha256"] == previous.sha(revision.__file__)
    assert record["plate_inches"][0] <= 7.25 and record["plate_inches"][1] <= 9 and record["minimum_word_font_pt"] >= 7
    assert record["caption"] == revision.CAPTIONS[route] and record["caption_words"] <= 260
    assert {Path(p).name.split(".")[1] for p in record["proofs"]} == {"normal", "grayscale", "deuteranopia",
                                                                      "protanopia", "tritanopia"}


def test_s2d_route_draws_three_rosmap_rows_above_seaad(stage):
    assert revision.main(["--route", "supplementary2", "--output", str(stage)]) == 0
    rows = load(stage / "figure_S2.data.json")["D_rosmap_component_rows"]
    assert [r["label"] for r in rows] == ["DLPFC only · n=327", "Multiregion only · n=70", "Both sources · n=40"]


def test_s1b_route_draws_robust_95_intervals(stage):
    assert revision.main(["--route", "supplementary4", "--output", str(stage)]) == 0
    rows = load(stage / "figure_S1.data.json")["B_robust_95"]
    assert len(rows) == 12
    for row in rows:
        half = 1.959963984540054 * row["standard_error_hc3"]
        assert row["robust_95"] == pytest.approx([row["beta"] - half, row["beta"] + half], abs=1e-15)


def test_transport_route_renders_with_braak_references(stage):
    assert revision.main(["--route", "figure3", "--output", str(stage)]) == 0
    record = load(stage / "figure2.contract.json")
    assert record["revision"] == "20261009" and record["population_colour_audit"] == "PASS"
    assert record["plate_inches"][0] <= 7.25 and record["plate_inches"][1] <= 9 and record["minimum_word_font_pt"] >= 7
    assert record["caption"] == revision.CAPTIONS["figure3"]
    data = load(stage / "figure2.data.json")
    assert len(data["E_braak_reference"]) == 10
    assert str(revision.REFERENCE_READOUTS.resolve()) in record["source_inputs"]
    xlim = data["DE_shared_xlim"]
    assert all(xlim[0] < r["boot95"][0] and r["boot95"][1] < xlim[1] for r in data["E_braak_reference"])


def test_clinical_route_renders_with_intervals_and_fold_means(stage):
    assert revision.main(["--route", "supplementary7", "--output", str(stage)]) == 0
    data = load(stage / "figure_S6.data.json")
    assert len(data["C_intervals"]) == 8
    for row in data["C_intervals"]:
        assert row["fisher_95"] == pytest.approx(revision.fisher_interval(row["r"], row["n_scoring"]), abs=1e-15)
    assert data["B_fold_means"]["1"] == pytest.approx(0.1321, abs=5e-5)


def test_figure4b_draws_the_donor_level_intervals_of_its_readout(stage):
    assert revision.main(["--route", "figure4", "--output", str(stage)]) == 0
    record, data = load(stage / "figure4.contract.json"), load(stage / "figure4.data.json")
    readout = load(revision.DONOR_INTERVALS)["targets"]
    rows = {row["target"]: row for row in data["B_neural"]}
    for label, name in (("Raw cognition", "raw_cognition"), ("Pathology-adjusted", "pathology_adjusted_level")):
        row, target = rows[label], readout[name]
        assert row["interval"] == target["fold_and_donor_cluster_bootstrap"]["ci95"]
        assert row["paired_difference"] == target["stored"]["paired_difference"]
        assert row["fold_bootstrap_interval_not_drawn"] == target["stored"]["interval_fold_bootstrap"]
    assert [round(v, 4) for v in rows["Raw cognition"]["interval"]] == [0.1834, 0.5333]
    assert [round(v, 4) for v in rows["Pathology-adjusted"]["interval"]] == [-0.0917, 0.2273]
    assert str(revision.DONOR_INTERVALS.resolve()) in record["source_inputs"]
    assert "donor-level" in record["panels"]["B"]
    assert record["caption"] == revision.CAPTIONS["figure4"]


def test_donor_interval_reader_refuses_a_readout_of_another_estimate():
    v = previous.collect_antemortem()
    assert revision.collect_donor_intervals(v)["adjusted"]["ci95"][0] < 0
    shifted = {**v, "raw": {**v["raw"], "paired_difference": v["raw"]["paired_difference"] + 1e-9}}
    with pytest.raises(AssertionError):
        revision.collect_donor_intervals(shifted)
    other_interval = {**v, "adjusted": {**v["adjusted"], "interval": [-0.01, 0.13]}}
    with pytest.raises(AssertionError):
        revision.collect_donor_intervals(other_interval)


def test_followup_caption_check_refuses_a_change_outside_its_record(tmp_path):
    import promote_figures_20261009 as promote

    current = load(CONTRACT)
    spans = {"figure4": [["Grey points are", "Grey dots are"]]}
    spans_path = tmp_path / "spans.json"
    spans_path.write_text(json.dumps(spans))
    svg = tmp_path / "figure4.svg"
    svg.write_text("<svg/>")
    manifest = {"routes": {"figure4": {"display_key": "figure4", "contract_key": "figure4",
                                       "files": [{"role": "svg", "source": str(svg)}]}},
                "main_family_to_display": load(CONTRACT)["main_family_to_display"],
                "pins": {"followup_spans": {"path": str(spans_path)}}}
    captions = revision.staged_captions(current, spans)
    assert promote.check_followup_captions(manifest, captions, current)  # the derivation itself passes
    moved = dict(captions, figure5=captions["figure5"] + " Extra.")
    with pytest.raises(ValueError, match="live captions with this follow-up"):
        promote.check_followup_captions(manifest, moved, current)
    spans_path.write_text(json.dumps({**spans, "figure5": [["Figure 5 |", "Figure 5 |"]]}))
    with pytest.raises(ValueError, match="other than figure4"):
        promote.check_followup_captions(manifest, captions, current)


def test_refuses_canonical_and_manuscript_destinations():
    for path in (revision.CANONICAL, ROOT / "docs/manuscript/figures"):
        with pytest.raises(ValueError, match="outside canonical"):
            revision.main(["--route", "figure4", "--output", str(path)])


def test_figure6_b_runs_in_a_time_direction(stage):
    """6A puts more years before death on the left; 6B's draw-to-death interval must too."""
    assert revision.main(["--route", "figure6", "--output", str(stage)]) == 0
    data = load(stage / "figure6.data.json")
    assert data["AB_x_inverted"] == [True, True]


# --------------------------------------------------------------------------- promotion (applied 9 October)
PROMOTED = ROOT / "outputs/canonical/manuscript_figures/archive_20261009"


@pytest.fixture
def promoted():
    if not PROMOTED.exists():
        pytest.skip("9 October promotion not applied")
    sys.path.insert(0, str(ROOT / "scripts/audit"))
    import promote_figures_20261009 as promote

    return promote


def test_promoted_contract_renders_every_plate_through_the_9_october_renderer(promoted):
    import dispatch_20261008b as dispatch
    import render_selection_20261008b as loader

    contract = load(CONTRACT)
    assert contract["version"] == "2026-10-09-review-cycle" and contract["review_cycle_20261009"] is True
    assert dispatch.configure_loader(contract, ROOT, None) is loader.load_selection
    data, _pins = loader.load_selection(contract, ROOT)
    routes = data["routes"]
    assert {k for k, r in routes.items() if r["mode"] == "external"} == set(revision.ROUTES)
    assert all(routes[k]["renderer"] == "reader_revision_20261009.py" for k in revision.ROUTES)
    assert routes["figure1"]["mode"] == "proofs"
    # The 8 October (b) contract, archived byte-identical, still loads under its own selection.
    archived = load(PROMOTED / "publication_contract.json")
    assert archived["version"] == "2026-10-08b-meta-review"
    loader.load_selection(archived, ROOT)


def test_promoted_captions_are_the_renderer_captions_and_keep_every_published_correction(promoted):
    import hashlib

    import framework_portfolio

    contract, archived = load(CONTRACT), load(PROMOTED / "publication_contract.json")
    records = {r["key"]: r for r in contract["figures"]}
    before = {r["key"]: r for r in archived["figures"]}
    edits = load(STAGE / "caption_edits.json")
    assert records["figure1"] == before["figure1"]  # author-owned
    for route, key in revision.CONTRACT_KEY.items():
        record = records[key]
        assert record["caption"] == revision.CAPTIONS[route] and len(record["caption"].split()) <= 260
        assert "caption_editorial_override" not in record and record["renderer"] == "reader_revision_20261009.py"
        history = record["caption_revision_20261009"]
        old = before[key]["caption"]
        assert history["previous_published_sha256"] == hashlib.sha256(old.encode()).hexdigest()
        assert history["superseded_editorial_override"]["published_text_sha256"] == history["previous_published_sha256"]
        text = old  # the published caption with exactly the reviewed spans
        for span_old, span_new in edits.get(key, []):
            text = text.replace(span_old, span_new)
        assert history["published_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        for followup in record.get("followups_20261009", []):  # then each promoted follow-up, in order
            assert followup["previous_published_sha256"] == hashlib.sha256(text.encode()).hexdigest()
            assert load(ROOT / followup["spans_file"]["path"])[key] == followup["spans"]
            for span_old, span_new in followup["spans"]:
                assert text.count(span_old) == 1
                text = text.replace(span_old, span_new)
            assert followup["published_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert text == record["caption"]
        assert framework_portfolio.published_caption(revision.CAPTIONS[route], key) == record["caption"]
    t3 = load(STAGE / "caption_edits_requires_table_T3.json")["figure3"]
    assert all(old in records["figure3"]["caption"] for old, _new in t3)  # waits for Table S2's five-run mean


def test_promoted_plates_are_the_staged_bytes(promoted):
    manifest = load(promoted.MANIFEST)
    applied = [f["name"] for f in load(CONTRACT)["promotion"].get("followups", [])]
    latest = {}  # a later follow-up's staged bytes replace the first promotion's for its route
    for name in applied:
        for item in next(iter(load(promoted.followup_paths(name)["manifest"])["routes"].values()))["files"]:
            latest[item["target"]] = item["source_sha256"]
    for route in manifest["routes"].values():
        for item in route["files"]:
            expected = latest.get(item["target"], item["source_sha256"])
            assert promoted.sha(ROOT / item["target"]) == expected, item["target"]
    assert manifest["routes"]["figure6"]["display_key"] == "figure6"
    shown = load(ROOT / "outputs/canonical/manuscript_figures/framework_display/source_contracts/"
                       "reader_revision_20261009/figure6.data.json")
    assert shown["AB_x_inverted"] == [True, True]


def test_promotion_refuses_a_second_run(promoted):
    with pytest.raises(ValueError, match="Archive already exists"):
        promoted.plan(load(promoted.MANIFEST))
    for followup in load(CONTRACT)["promotion"].get("followups", []):
        with pytest.raises(ValueError, match="Archive already exists"):
            promoted.plan_followup(load(promoted.followup_paths(followup["name"])["manifest"]))


def test_figure4_followup_archived_the_replaced_plate_and_contract(promoted):
    paths = promoted.followup_paths("fig4_donor_intervals")
    manifest = load(paths["manifest"])
    archive = load(paths["archive"] / "archive_manifest.json")["files"]
    previous = load(paths["archive"] / "publication_contract.json")
    assert previous["version"] == "2026-10-09-review-cycle" and "followups" not in previous["promotion"]
    for item in manifest["routes"]["figure4"]["files"]:
        stored = paths["archive"] / item["target"].removeprefix("outputs/canonical/manuscript_figures/")
        assert promoted.sha(stored) == item["target_sha256_at_staging"]
    assert len(archive) == 12  # 10 route files + contract + source map
    current = {r["key"]: r for r in load(CONTRACT)["figures"]}
    assert all(current[k] == r for k, r in ((r["key"], r) for r in previous["figures"]) if k != "figure4")
