"""Stage source-bound neuronal/regional plates and the enlarged existing S2.

Reads original arrays/estimates only. No fit, inference, test, null, bootstrap,
embedding or complete cognition curve is calculated. Slope contrasts use the
exact original raw-input interaction coefficient and cancel its fixed main term.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import biological_revision_20261006 as OLD
import cvd_check as CVD
import empirical_views as E
import style as S

from src.data.cohorts.seaad import SeaadCohort

DEFAULT_OUT = ROOT / ".scratchpad/framework_reframing_20261006/implementation/f23"
DEFAULT_PALETTE = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes/bilbao.txt"
INPUTS = {}
RECORDS = []
DATA = {}
NEURONS = OLD.NEURONS
GENES = OLD.GENES
REGIONS = OLD.REGIONS
POP_SHORT = ["MGE", "CGE", "CT/6b", "Deep IT", "Upper IT", "LAMP5-LHX6/\nChandelier", "Deep NP"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    INPUTS[key] = {"sha256": digest(path), "bytes": path.stat().st_size}
    return path


def js(path):
    return json.loads(tracked(path).read_text())


def csv_rows(path):
    with tracked(path).open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def title(fig, letter, x, top, label):
    OLD.header(fig, letter, x, top, label)


def plain_style():
    S.start()
    plt.rcParams.update({"font.size": 9.2, "axes.labelsize": 9.2, "xtick.labelsize": 8.8,
                         "ytick.labelsize": 8.8, "legend.fontsize": 8.6})


def signs(ax, values):
    maximum = float(np.max(np.abs(values)))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ink = "white" if abs(values[i, j]) > .62 * maximum else S.C["ink"]
            ax.text(j, i, "+" if values[i, j] > 0 else "−" if values[i, j] < 0 else "0",
                    ha="center", va="center", color=ink, fontsize=9)


def proof_images(png, out):
    im = Image.open(png).convert("RGB")
    width = 975
    im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
    stem = png.stem
    im.save(out / f"{stem}.word-width.png")
    im.convert("L").save(out / f"{stem}.grayscale.png")
    rgb = np.asarray(im, dtype=float) / 255
    lin = CVD.linear(rgb)
    for kind, matrix in CVD.SIM.items():
        transformed = lin @ (CVD.LMS2RGB @ matrix @ CVD.RGB2LMS).T
        colour = CVD.gamma(transformed)
        Image.fromarray(np.rint(colour * 255).astype("uint8")).save(out / f"{stem}.{kind}.png")


def save(fig, stem, caption, panels, out):
    assert fig.get_figwidth() <= 7.25 and fig.get_figheight() <= 9
    assert len(caption.split()) <= 260
    fig.canvas.draw()
    font_sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
                  if t.get_visible() and t.get_text()]
    assert min(font_sizes) * 6.5 / fig.get_figwidth() >= 7, min(font_sizes)
    width, height = fig.get_size_inches()
    text_artists = [t for ax in fig.axes for t in [*(S.drawn_texts(ax) if ax.axison else ax.texts), ax.title]
                    if t.get_visible() and t.get_text()]
    text_artists += [t for t in fig.texts if t.get_visible() and t.get_text()]
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    outside = []
    for text_artist in text_artists:
        bounds = text_artist.get_window_extent(renderer).transformed(inv)
        if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > width or bounds.y1 > height:
            outside.append({"text": text_artist.get_text(), "bounds_inches": list(bounds.bounds)})
    overlaps = S.no_text_overlaps(fig)
    png, svg = out / f"{stem}.png", out / f"{stem}.svg"
    fig.savefig(png, dpi=500)
    fig.savefig(svg)
    (out / f"{stem}.caption.txt").write_text(caption + "\n")
    proof_images(png, out)
    record = {"stem": stem, "caption": caption, "caption_words": len(caption.split()),
              "plate_inches": list(map(float, fig.get_size_inches())), "word_width_inches": 6.5,
              "minimum_word_width_font_pt": min(font_sizes) * 6.5 / fig.get_figwidth(),
              "png": str(png), "png_sha256": digest(png), "svg": str(svg), "svg_sha256": digest(svg),
              "panels": panels, "colourvision_proofs": ["normal", "grayscale", *CVD.SIM],
              "geometry": {"axes_bounds_fraction": [list(ax.get_position().bounds) for ax in fig.axes],
                           "rendered_text_outside_plate": outside, "text_overlap_probe": overlaps}}
    RECORDS.append(record)
    plt.close(fig)


def gene_sources(out):
    # Reuse the reviewed data-only loader. Its original method is unchanged;
    # include GRM8 among its observations in this process-local display call.
    OLD.ANCHORS = [("MGE interneuron", "SHISA6"), ("CGE interneuron", "GRM8"),
                   ("Deep-layer corticothalamic and 6b", "HES4")]
    selected = OLD.gene_sources(out)
    obs, scaled = OLD.expression_inputs(selected, out)
    gcm = {(r["cell_type"], r["gene"]): r for r in csv_rows(f"{OLD.FIT}/gcm_independence/per_ct_gene.csv")}
    hes = [gcm[(ct, "HES4")] for ct in NEURONS]
    for r in hes:
        n = int(r["n_used"])
        assert n == 516
        signed = float(r["effect_size"]) * float(r["effect_sign"])
        assert np.isclose(signed, float(r["T_stat"]) / np.sqrt(n), atol=1e-14, rtol=0)
    DATA["gene_interaction_scaled"] = scaled
    DATA["hes4_partial_association"] = {"rows": hes, "display": "effect_size*effect_sign = mean(R)/SD(R), where R is original pathology-adjusted residual product; not a correlation",
                                          "source_helper": "src/analysis/cohort_inference/gcm_independence.py::_fit_one_pair"}
    contrasts = []
    for ct, gene in OLD.ANCHORS[:2]:
        source_obs = [r for r in obs if (r["cell_type"], r["gene"]) == (ct, gene)]
        x = np.asarray([r["expression"] for r in source_obs], dtype=float)
        r = selected[(ct, gene)]
        reference = float(np.median(x))
        observed = np.unique(x)
        offset = observed - reference
        beta = float(r["beta_interaction"])
        lo, hi = float(r["beta_interaction_ci_lo_95"]), float(r["beta_interaction_ci_hi_95"])
        endpoints = np.stack([lo * offset, hi * offset])
        lower, upper = endpoints.min(0), endpoints.max(0)
        assert np.all(lower <= beta * offset) and np.all(beta * offset <= upper)
        contrasts.append({"cell_type": ct, "gene": gene, "n": len(x), "reference_median_expression": reference,
                          "observed_expression": x.tolist(), "population_present": [r["present"] for r in source_obs],
                          "curve_expression": observed.tolist(), "slope_change": (beta * offset).tolist(),
                          "pointwise_ci95_lower": lower.tolist(), "pointwise_ci95_upper": upper.tolist(),
                          "original_coefficient": beta, "original_coefficient_ci95": [lo, hi], "original_row": r})
    DATA["slope_contrasts"] = {"reference_design": "y=b0+bP*P+bE*E+bXP*P*E; original raw cognition/raw global pathology/raw mean-normalized-log expression",
                                "source_helper": "src/analysis/cohort_inference/interaction_term_de.py::_fit_one_pair",
                                "algebra": "dy/dP(E)-dy/dP(median(E))=[bP+bXP*E]-[bP+bXP*median(E)]=bXP*(E-median(E))",
                                "interval": "pointwise original HC3 coefficient95%CI times exact expression offset; endpoints sorted for negative offset; fixed observed median; not simultaneous bands",
                                "no_new_operation": "no regression/refit/intercept/main-coefficient recovery, clipping, smoothing or extrapolation; connect unique observed expression values only",
                                "records": contrasts}
    return scaled, hes, contrasts


def figure2(scaled, hes, contrasts, out):
    fig = plt.figure(figsize=(7.25, 8.95))
    title(fig, "A", .15, .12, "Population expression used in prediction")
    title(fig, "B", 3.85, .12, "Gene–pathology interactions")
    ref = js("outputs/canonical/interpretability/loco_reporting_table.json")
    records = {r["cell_type"]: r for r in ref["per_cell_type"]}
    source = js("outputs/canonical/interpretability/loco_ordering_by_cohort_component.json")["strata"]["all_donors"]
    floor = js("outputs/canonical/interpretability/moderation_abundance_floor_report.json")
    roster = list(floor["floor"]["n_sig_rra_q"]["per_cell_type"])
    roster += list(floor["floor"]["n_sig_rra_q"].get("deep_projection_populations", {}))
    cells = sorted(set(roster), key=lambda c: -records[c]["loco_mean_5seeds"])
    values = np.asarray([[source["delta_r2_canonical_minus_occluded"][seed][c]
                          for seed in OLD.RUN_KEYS] for c in cells])
    means = np.asarray([records[c]["loco_mean_5seeds"] for c in cells])
    assert len(cells) == 16 and np.allclose(values.mean(1), means, atol=1e-12, rtol=0)
    ax = S.place(fig, 1.72, .62, 1.82, 3.38)
    for j in range(5):
        ax.scatter(values[:, j], np.arange(16) + (j - 2) * .10, s=14, c="#929292", edgecolor="white", linewidth=.3)
    ax.plot(means, np.arange(16), "|", color=S.C["ink"], ms=8, mew=1.3)
    ax.set_yticks(range(16), [S.short(c).replace(" population", " group") for c in cells], fontsize=8.2)
    ax.set_ylim(15.6, -.6)
    ax.set_xlabel("Accuracy loss after\nexpression removal ($R^2$)", fontsize=9)
    ax.axvline(0, color="#AAAAAA", lw=.7)
    S.grid(ax, "x")
    DATA["population_expression_loss"] = {"cell_order": cells, "run_keys": OLD.RUN_KEYS,
                                           "values": values.tolist(), "means": means.tolist(), "n": 516}
    matrix = np.asarray([[next(r["scaled_beta"] for r in scaled if r["cell_type"] == ct and r["gene"] == gene)
                          for gene in GENES] for ct in NEURONS])
    limit = float(np.max(np.abs(matrix)))
    heat = S.place(fig, 5.24, .65, 1.73, 2.88)
    im = heat.imshow(matrix, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto", interpolation="none")
    heat.set_yticks(range(7), [S.short(c) for c in NEURONS], fontsize=8.3)
    heat.set_xticks(range(3), GENES, fontstyle="italic", fontsize=9)
    signs(heat, matrix)
    for i, ct in enumerate(NEURONS):
        for j, gene in enumerate(GENES):
            row = next(r for r in scaled if r["cell_type"] == ct and r["gene"] == gene)
            colour = "white" if abs(matrix[i, j]) > .62 * limit else "black"
            heat.plot(j + .31, i - .25, "o", ms=3.1, mfc=colour if row["q_storey"] < .1 else "none", mec=colour, mew=.8)
    cax = S.place(fig, 5.24, 3.88, 1.73, .12)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-limit, 0, limit])
    cb.ax.set_xticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"], fontsize=8.2)
    cb.set_label("Slope change per 1 SD expression", fontsize=8.4)
    fig.text(.53, .50, "● q < 0.10   ○ other q", fontsize=8.8)
    title(fig, "C", .15, 4.76, "Expression-dependent change in the pathology–cognition slope")
    for i, row in enumerate(contrasts):
        c = S.place(fig, .82 + 3.56 * i, 5.21, 2.49, 1.52)
        x = np.asarray(row["curve_expression"])
        y = np.asarray(row["slope_change"])
        c.fill_between(x, row["pointwise_ci95_lower"], row["pointwise_ci95_upper"], color="#DDDDDD", linewidth=0)
        c.plot(x, y, color=S.C["ink"], lw=1.3)
        c.axhline(0, color="#A8A8A8", lw=.6)
        c.axvline(row["reference_median_expression"], color="#A8A8A8", ls=":", lw=.8)
        c.plot(row["observed_expression"], np.full(row["n"], -.04), "|", transform=c.get_xaxis_transform(),
               ms=3, alpha=.28, color="#555555", clip_on=False)
        c.set_title(f"{row['gene']} · {S.short(row['cell_type'])}", fontstyle="italic", fontsize=9.5, pad=7)
        c.set_xlabel("Mean log-normalized expression", fontsize=9)
        c.set_ylabel("Slope change\n(relative to median)", fontsize=8.7)
        S.grid(c)
    title(fig, "D", .15, 7.45, "HES4 association with cognition after pathology adjustment")
    d = S.place(fig, .85, 7.87, 6.08, .49)
    effect = np.asarray([float(r["effect_size"]) * float(r["effect_sign"]) for r in hes])
    for j, row in enumerate(hes):
        value = effect[j]
        colour = plt.colormaps["PuOr_r"](.90 if value >= 0 else .10)
        d.plot([j, j], [0, value], color=colour, lw=2)
        d.plot(j, value, "o", ms=5.5, mfc=colour if float(row["q_storey"]) < .1 else "white", mec=colour, mew=1)
    d.axhline(0, color="#BBBBBB", lw=.6)
    d.set_xticks(range(7), POP_SHORT, fontsize=8.4)
    d.set_ylabel("Association\nscore", fontsize=8.4)
    d.set_ylim(min(0, float(effect.min())) - .15 * float(np.ptp(np.r_[effect, 0])), float(effect.max()) + .15 * float(np.ptp(np.r_[effect, 0])))
    d.set_xlim(-.4, 6.4)
    caption = ("Figure 2 | Population expression and gene relationships with cognition and pathology. "
               "A) Prediction-accuracy loss after zeroing pooled and regional population-average expression in sixteen median-present populations. "
               "Five identical grey dots are technical runs on the same 516 donors and folds; black marks are means. Foundation predictions, nucleus profiles, presence and communication remain available. "
               "B) Original mean-model expression×pathology coefficients multiplied by each population/gene's sample expression SD across all 516 inputs, including recorded zeros. Colour and signs show direction. "
               "C) Change in the cognition–pathology slope relative to the observed sample median expression, held fixed, for SHISA6/MGE and GRM8/CGE. B and C show the same mean-model fits. Lines equal the original raw-input interaction coefficient times the observed expression offset. "
               "Grey shading transforms its original robust 95% interval pointwise; rugs show donor input expression, including recorded zeros, and vertical dotted lines mark sample medians. "
               "D) HES4 conditional-association scores across the same seven neuronal populations. Scores are signed means of expression/cognition residual products divided by their SD, after separate linear pathology adjustment. "
               "Filled circles in B/D identify each method's global Storey q below 0.10; open circles show other q. Intervals are unavailable for D. "
               "IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; CGE/MGE, caudal/medial ganglionic eminence; OPC, oligodendrocyte precursor.")
    save(fig, "figure2", caption, {"A": "population_expression_loss", "B": "gene_interaction_scaled", "C": "slope_contrasts", "D": "hes4_partial_association"}, out)


def figure3(bilbao, out):
    region_rows = csv_rows("docs/manuscript/seaad_existing_full_model_metrics.csv")
    markers = js("outputs/canonical/interpretability/marker_identity_across_cohorts.json")["seaad_by_region"]
    cohort = SeaadCohort.from_config(tracked("configs/cohorts/seaad.yaml"), region="DFC")
    # Original pure endpoint/scale helpers; this does not request or fit a
    # pathology-adjusted outcome or build the adapter's full clinical frame.
    tracked(cohort._harmonized_xlsx)
    endpoint = cohort._harmonized_composite(cohort._endpoint_domains())
    gene_markers = ["SST", "NPY", "NOS1", "GAD1", "PLP1"]
    fig = plt.figure(figsize=(7.25, 8.87))
    title(fig, "A", .15, .12, "Cognitive ranking across ten regions")
    title(fig, "B", 3.95, .12, "Regional marker profiles")
    a = S.place(fig, 1.12, .68, 2.39, 3.25)
    regional = []
    for i, region in enumerate(REGIONS):
        rows = [r for r in region_rows if r["region"] == region]
        assert len(rows) == 5
        values = [float(r["stored_full_composite_spearman"]) for r in rows]
        for j, row in enumerate(rows):
            original = tracked(row["prediction_path"])
            assert digest(original) == row["prediction_sha256"]
            with np.load(original, allow_pickle=True) as z:
                target = endpoint.reindex(list(map(str, z["subject_ids"]))).to_numpy(np.float32).astype(np.float64)
                assert np.array_equal(target, z["y_true"], equal_nan=True), (region, j, "raw-harmonized target mismatch")
            a.plot(values[j], i + (j - 2) * .10, "o", ms=3.6, color="#999999", mec="white", mew=.25)
        a.plot(np.mean(values), i, "|", ms=8, mew=1.3, color=S.C["ink"])
        provenance = js(f"outputs/replication/seaad/whole_model/composite_predictions/{region}/provenance.json")
        assert provenance["base_bracket"] == "raw" and all("p5_canonical_seed42" in p for p in provenance["ckpt_per_fold"])
        regional.append({"region": region, "input_donors": int(rows[0]["input_donors"]), "scored_donors": int(rows[0]["scored_donors"]),
                         "spearman": values, "descriptive_five_model_mean": float(np.mean(values)), "original_rows": rows})
    a.set_yticks(range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regional], fontsize=8.8)
    a.set_ylim(9.6, -.6)
    a.set_xlim(.13, .59)
    a.set_xlabel("Predicted vs harmonized cognition (ρ)", fontsize=8.8)
    S.grid(a, "x")
    DATA["all_ten_regional_prediction"] = {"records": regional, "unit": "donor; five frozen models reuse each regional roster; means are display arithmetic, not ensemble predictions", "negative_absolute_r2_retained": True,
                                           "target": "unadjusted last-valid-visit four-domain harmonized cognition, original population-SD z-mean over available domains",
                                           "target_verification": "All50 y_true vectors exactly reproduce original _endpoint_domains/_harmonized_composite after the producer float32 batch cast; no pathology model fitted",
                                           "trained_model_target": "ROSMAP raw cogn_global; canonical raw-cognition foundation+neural correction",
                                           "producer": "scripts/resdec_mhe/whole_model/run_composite_predictions.py::process_fold + src/analysis/whole_model/batch_provider.py::build_seaad_region_batch"}
    h = S.place(fig, 4.64, .68, 1.85, 3.25)
    matrix = np.asarray([[OLD.marker_group(markers[r], g)["share_rank_1"] for g in gene_markers] for r in REGIONS])
    marker_counts = [markers[r]["n_donors_scored"] for r in REGIONS]
    assert all(OLD.marker_group(markers[r], g)["n"] == markers[r]["n_donors_scored"] for r in REGIONS for g in gene_markers)
    im = h.imshow(matrix, cmap=bilbao, vmin=0, vmax=1, aspect="auto", interpolation="none")
    h.set_xticks(range(5), gene_markers, rotation=35, ha="right", fontstyle="italic", fontsize=9)
    h.set_yticks(range(10), [f"{r} · n={n}" for r, n in zip(REGIONS, marker_counts)], fontsize=8.7)
    cax = S.place(fig, 6.70, .68, .10, 3.25)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, .5, 1])
    cb.ax.set_title("Fraction", fontsize=8.3, pad=6)
    DATA["all_ten_regional_markers"] = {"regions": REGIONS, "markers": gene_markers, "values": matrix.tolist(), "n_focal_population_input": marker_counts,
                                        "statistic": "share_rank_1 among other populations present in the same donor; not the cognitive scoring roster"}
    title(fig, "C", .15, 4.78, "Source-dependent expression of the mapped population")
    src = tracked("outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component_per_donor.npz")
    with np.load(src, allow_pickle=True) as z:
        obs = {k: z[k].copy() for k in z.files}
    assert Counter(map(str, obs["component"])) == Counter({"dlpfc_only": 327, "multiregion_only": 70, "both": 40})
    upper = float(max(obs["value_SST"].max(), obs["value_NOS1"].max()))
    colour_upper = float(obs["value_NPY"].max())
    source_views = {}
    for i, component in enumerate(OLD.SOURCE_NAMES):
        c = S.place(fig, .73 + 2.09 * i, 5.32, 1.73, 1.68)
        keep = obs["component"] == component
        c.scatter(obs["value_SST"][keep], obs["value_NOS1"][keep], c=obs["value_NPY"][keep],
                  cmap=bilbao, vmin=0, vmax=colour_upper, s=12, edgecolor="#555555", linewidth=.2, alpha=.85)
        c.set_xlim(-.08, upper + .08)
        c.set_ylim(-.08, upper + .08)
        c.set_title(f"{OLD.SOURCE_NAMES[component]} · n={int(keep.sum())}", fontsize=8.8, pad=7)
        c.set_xlabel("SST expression", fontstyle="italic", fontsize=9)
        c.set_ylabel("NOS1 expression" if i == 0 else "", fontstyle="italic", fontsize=9)
        S.grid(c)
        source_views[component] = {"n": int(keep.sum()), "SST": obs["value_SST"][keep].tolist(), "NOS1": obs["value_NOS1"][keep].tolist(), "NPY_colour": obs["value_NPY"][keep].tolist()}
    cax = S.place(fig, 6.76, 5.32, .10, 1.68)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, colour_upper), cmap=bilbao), cax=cax)
    cb.set_ticks([0, colour_upper])
    cb.ax.set_title("NPY", fontstyle="italic", fontsize=8.6, pad=6)
    DATA["source_marker_joint_observations"] = {"sources": source_views, "unit": "donor mean-log-normalized expression in one mapped group; not individual-cell coexpression", "shared_axes_and_colour": True}
    title(fig, "D", .15, 7.61, "Native cellular composition of the same mapped population")
    native = js("outputs/canonical/interpretability/native_class_crosswalk.json")["per_cell_type"]["Splatter"]
    d = S.place(fig, 1.72, 8.03, 4.93, .43)
    compositions = []
    for i, component in enumerate(["DLPFC", "multiregion"]):
        row = native[component]
        group = E.NATIVE_GROUPS[component]
        vals = [sum(row["shares"].get(k, 0) for k in group[g]) for g in ["neuronal", "glial_immune", "vascular"]]
        assert abs(sum(vals) - 1) < 1e-12
        left = 0
        for value, colour, hatch in zip(vals, [S.C["neuron"], S.C["glia"], S.C["other"]], ["", "///", "..."]):
            d.barh(i, value, left=left, height=.6, color=colour, hatch=hatch, edgecolor="#555555", linewidth=.3)
            left += value
        compositions.append({"component": component, "nuclei": row["n_cells"], "grouped_fractions": vals, "original": row})
    d.set_xlim(0, 1)
    d.set_yticks([0, 1], ["DLPFC · n=912", "Multiregion · n=17715"], fontsize=8.7)
    d.invert_yaxis()
    d.set_xticks([0, .5, 1])
    d.legend(handles=[Patch(facecolor=c, hatch=h, label=l) for c, h, l in zip([S.C["neuron"], S.C["glia"], S.C["other"]], ["", "///", "..."], ["Neuronal", "Glial/immune", "Vascular"])],
             ncol=3, bbox_to_anchor=(.5, -.38), loc="upper center", fontsize=8.6, handlelength=1.3, columnspacing=1.2)
    DATA["source_native_composition"] = compositions
    caption = ("Figure 3 | Independent regional prediction and molecular context. A) Spearman correlation of full-framework prediction with unadjusted last-visit harmonized cognition in all ten SEA-AD regions. "
               "Five grey dots are the original frozen ROSMAP fold models applied to the same regional donors; black marks show their arithmetic mean. "
               "n counts donors with finite cognitive endpoints. Regions share donors; absolute-scale R² values are retained in the regional table. "
               "B) Fraction of donors in which the mapped population leads each marker's expression among present populations. n counts donors with recorded focal-population input, separately from A. "
               "C) Actual SST, NOS1 and colour-coded NPY mean log-normalized expression in the mapped population, by ROSMAP input source. All three source panels share axes and colour scale. "
               "Each point contains population-average measurements from one donor. "
               "D) Original nuclear-class shares within that same mapped population. n counts nuclei; colour and hatching decode neuronal, glial/immune and vascular classes. "
               "The separate three-region gene estimates are shown in Supplementary Figure 2. "
               "DFC, dorsolateral prefrontal cortex; MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual cortex.")
    save(fig, "figure3", caption, {"A": "all_ten_regional_prediction", "B": "all_ten_regional_markers", "C": "source_marker_joint_observations", "D": "source_native_composition"}, out)


def supplementary2(out):
    fig = plt.figure(figsize=(7.25, 8.55))
    tracked("outputs/canonical/interpretability/native_class_crosswalk.json")
    title(fig, "A", .15, .12, "Native annotation mixtures")
    title(fig, "B", 3.86, .12, "Paired neuronal fractions")
    ternary = S.place(fig, .25, .75, 3.10, 3.20)
    profile = S.place(fig, 5.37, .75, 1.60, 3.20)
    E.draw_native(ternary, profile)
    for t in [*profile.get_yticklabels(), *ternary.texts]:
        t.set_color(S.C["ink"])
        t.set_fontsize(8.2)
    E.key(fig, .52, 4.35, 6.20, .18,
          [E.handle("DLPFC resource", S.C["ink"], "o", open_marker=True), E.handle("Multiregion resource", S.C["ink"], "s")], ncol=2, fontsize=8.6)
    E.key(fig, .52, 4.64, 6.20, .18,
          [E.handle(label, S.C[cls], band=True) for cls, label in [("lead", "SST/NPY/NOS1"), ("neuron", "Other neurons"), ("glia", "Glia"), ("other", "Other groups")]], ncol=4, fontsize=8.3)
    title(fig, "C", .15, 5.01, "Regional gene–pathology relationships")
    forest = js("outputs/replication/seaad_copath/forest_data.json")
    pools = {r: js(f"outputs/replication/seaad_copath/pooling_{r}.json") for r in ["DFC", "MTG", "MEC"]}
    keys = [("MGE interneuron", "SHISA6"), ("Deep-layer corticothalamic and 6b", "HES4"), ("CGE interneuron", "GRM8")]
    cohort_styles = [("ROSMAP", "#222222", "o"), ("DFC", S.C["model"], "s"), ("MTG", "#E69F00", "^"), ("MEC", "#7B3294", "D")]
    records = []
    c = S.place(fig, 1.46, 5.56, 5.41, 1.79)
    for i, key in enumerate(keys):
        f = next(r for r in forest["pairs"] if (r["cell_type"], r["gene"]) == key)
        for j, (cohort, colour, marker) in enumerate(cohort_styles):
            if cohort == "ROSMAP":
                beta, se, n = f["rosmap_beta"], f["rosmap_se"], 516
            else:
                p = pools[cohort]
                assert p["rosmap_outcome"] == "cogn_global" and p["seaad_outcome"] == "harmonized_composite_copath"
                row = next(r for r in p["pairs"] if (r["cell_type"], r["gene"]) == key)
                beta, se, n = row["seaad_beta"], row["seaad_se"], row["seaad_n_used"]
                assert beta == f["regions"][cohort]["seaad_beta"] and se == f["regions"][cohort]["seaad_se"]
            y = i + (j - 1.5) * .14
            c.plot([beta - se, beta + se], [y, y], color=colour, lw=1)
            c.plot(beta, y, marker, color=colour, ms=4.8)
            records.append({"cell_type": key[0], "gene": key[1], "cohort": cohort, "beta": beta, "standard_error": se, "n": n})
    c.axvline(0, color="#AAAAAA", lw=.7)
    c.set_yticks(range(3), ["SHISA6 / MGE", "HES4 / CT–6b", "GRM8 / CGE"], fontsize=9)
    c.set_ylim(2.5, -.5)
    c.set_xlabel("Standardized expression×pathology coefficient", fontsize=9)
    S.grid(c, "x")
    c.legend(handles=[Line2D([], [], color=colour, marker=marker, lw=1, label=cohort) for cohort, colour, marker in cohort_styles], ncol=4, loc="upper center", bbox_to_anchor=(.5, -.47), fontsize=8.8)
    DATA["three_region_gene_estimates"] = {"records": records, "source": "original unpooled estimates from forest_data/pooling_<region>.json",
                                           "units": "cognition/pathology/expression standardized separately within cohort at populationSD ddof0; original intervals displayed as±1standarderror, not95%CI",
                                           "producer": "scripts/resdec_mhe/resilience_ops/run_seaad_pooling.py::fit_pairs_z", "no_additional_region_estimate": True}
    DATA["native_all_population_mixtures"] = E.DISPLAY_DATA["native_label_mixtures"]
    caption = ("Supplementary Figure 2 | Native cellular mixtures and regional gene relationships. "
               "A–B) Original nuclear-class shares for sixteen assigned populations in the DLPFC and multiregion ROSMAP resources, grouped into neuronal, glial/immune and vascular classes. "
               "Ternary coordinates show the three shares; B gives neuronal fractions. Open circles and filled squares distinguish resources; connectors pair the same assigned population. "
               "All original assigned nuclei enter their resource shares without renormalization. "
               "C) Mean expression×pathology interaction estimates for SHISA6/MGE, HES4/CT–6b and GRM8/CGE in ROSMAP and three SEA-AD regions. "
               "Local colour and shape identify cohorts. Bars show ±1 robust standard error. Expression, pathology and cognition were standardized separately within each cohort. "
               "ROSMAP used raw global cognition and global pathology; SEA-AD used co-pathology-adjusted harmonized cognition and its neuropathological global-pathology mirror. "
               "Fits used 516 ROSMAP and 77/81/78 DFC/MTG/MEC donors; regional samples overlap. "
               "IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence; "
               "DFC, dorsolateral prefrontal cortex; MTG, middle temporal gyrus; MEC, medial entorhinal cortex.")
    save(fig, "figure_s2", caption, {"A": "native_all_population_mixtures", "B": "native_all_population_mixtures", "C": "three_region_gene_estimates"}, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output-dir", dest="output_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--palette-path", type=Path, default=DEFAULT_PALETTE)
    parser.add_argument("--figures", nargs="*", type=int, choices=[2, 3], default=[2, 3])
    parser.add_argument("--include-s2", action="store_true", help="Stage the enlarged existing supplementary family2")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    palette = tracked(args.palette_path)
    shutil.copyfile(palette, out / "bilbao.txt")
    bilbao = ListedColormap(np.loadtxt(palette), name="bilbao")
    for source in [__file__, OLD.__file__, S.__file__, E.__file__, CVD.__file__,
                   "src/analysis/cohort_inference/interaction_term_de.py", "src/analysis/cohort_inference/gcm_independence.py",
                   "scripts/resdec_mhe/resilience_ops/run_seaad_pooling.py", "src/data/cohorts/seaad.py",
                   "scripts/resdec_mhe/whole_model/run_composite_predictions.py", "src/analysis/whole_model/batch_provider.py"]:
        tracked(source)
    plain_style()
    if 2 in args.figures:
        scaled, hes, contrasts = gene_sources(out)
        figure2(scaled, hes, contrasts, out)
    if 3 in args.figures:
        figure3(bilbao, out)
    if args.include_s2:
        supplementary2(out)
    for path, value in OLD.SOURCES.items():
        INPUTS.setdefault(path, {"sha256": value, "bytes": (ROOT / path).stat().st_size})
    dump(out / "display_data.json", DATA)
    dump(out / "input_tensor_slices.private.json", OLD.SLICES)
    dump(out / "panel_contracts.json", {"status": "STAGED_RENDERED_CANDIDATES", "figures": RECORDS,
                                        "read_time_inputs": INPUTS, "slice_provenance": "input_tensor_slices.private.json",
                                        "no_scientific_execution": "No fit/inference/test/null/bootstrap/UMAP; only saved estimates, original inputs and explicit display arithmetic",
                                        "palette": {"sequential": "bilbao", "signed": "PuOr_r", "categorical": S.C}})
    dump(out / "numeric_report.json", {name: DATA[name] for name in ["slope_contrasts", "hes4_partial_association", "all_ten_regional_prediction", "all_ten_regional_markers", "source_native_composition", "three_region_gene_estimates"] if name in DATA})
    for record in RECORDS:
        record["source_inputs"] = INPUTS
        record["source_sha256"] = {path: value["sha256"] for path, value in INPUTS.items()}
        record["implementation"] = {"path": str(Path(__file__).resolve()), "sha256": digest(__file__)}
        record["selected_display_data"] = {key: DATA[key] for key in record["panels"].values() if key in DATA}
        record["display_record_path"] = str(out / "display_data.json")
        record["interval_and_units"] = "Explicit per-panel source/display records; no new inference or fit"
        dump(out / f"{record['stem']}_contract.json", record)
    assert all(digest(ROOT / path if not Path(path).is_absolute() else path) == value["sha256"] for path, value in INPUTS.items())
    print(json.dumps({"output": str(out), "figures": [{"stem": r["stem"], "caption_words": r["caption_words"]} for r in RECORDS], "input_pins": len(INPUTS)}))


if __name__ == "__main__":
    main()
