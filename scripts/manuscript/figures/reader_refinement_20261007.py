"""Render source-reviewed richer Figures 2/3/5 from portable stored display data.

No fitting, recovery, model evaluation, UMAP, null/test or reconstruction path
exists here. Original display values/curves are byte-pinned in the separate data
bundle. Archived scientific producers are provenance; they are never imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cvd_check as CVD
import matplotlib.pyplot as plt
import numpy as np
import style as S
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = S.ROOT
DEFAULT_DATA = (
    ROOT
    / "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007"
)
BUNDLE_SHA256 = "57d84c21871756a97ada1b300beea26353b821156e5482d63d04879ed1d85a07"
OUT = None
DATA_ROOT = None
MANIFEST = None
PINS = {}
RECORDS = []
CURRENT = None
SRC = ["dlpfc_only", "multiregion_only", "both"]
SRC_NAMES = ["DLPFC only", "Multiregion only", "Both sources"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_file(relative):
    path = DATA_ROOT / relative
    if sha(path) != MANIFEST["files"][relative]:
        raise ValueError(f"Portable display source changed: {relative}")
    PINS[str(path)] = sha(path)
    return path


def read_display(number):
    global CURRENT
    CURRENT = number
    return json.loads(read_file(f"figure{number}.data.json").read_text())


def start():
    S.start()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.2,
        }
    )


def ax(fig, x, y, w, h):
    return S.place(fig, x, y, w, h)


def text(fig, x, y, value, **kwargs):
    return fig.text(x / 7.25, 1 - y / fig.get_figheight(), value, va="top", **kwargs)


def head(fig, letter, x, y, value):
    text(fig, x, y, letter, fontsize=11, fontweight="bold")


def ecdf(axis, values, **kwargs):
    values = np.sort(np.asarray(values, float))
    axis.step(
        values, np.arange(1, len(values) + 1) / len(values), where="post", **kwargs
    )


def seq():
    return ListedColormap(np.loadtxt(read_file("lajolla.txt")), name="lajolla")


def finish(fig, stem, caption, data, purpose):
    number = int(stem.removeprefix("figure"))
    original = json.loads(read_file(f"figure{number}.data.json").read_text())
    if data != original:
        raise ValueError(f"Stored display values/order changed while rendering {stem}")
    source_caption = read_file(f"figure{number}.caption.txt").read_text().strip()
    if caption != source_caption:
        raise ValueError(f"Copied candidate caption differs for {stem}")
    caption = caption.replace(
        f"Figure {number} refined candidate |", f"Figure {number} |", 1
    )
    caption = caption.replace(f"Figure {number} candidate |", f"Figure {number} |", 1)
    if (
        len(caption.split()) > 260
        or fig.get_figwidth() > 7.25
        or fig.get_figheight() > 9
    ):
        raise ValueError("Author plate/caption ceiling exceeded")
    fig.canvas.draw()
    texts = [
        t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()
    ]
    minfont = min(t.get_fontsize() for t in texts) * 6.5 / fig.get_figwidth()
    if minfont < 7:
        raise ValueError("Font smaller than7pt at6.5inch Word placement")
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    outside = []
    for artist in texts:
        bounds = artist.get_window_extent(renderer).transformed(inv)
        if (
            bounds.x0 < -0.015
            or bounds.y0 < -0.015
            or bounds.x1 > 7.265
            or bounds.y1 > fig.get_figheight() + 0.015
        ):
            outside.append(
                {"text": artist.get_text(), "bounds_inches": list(bounds.bounds)}
            )
    overlaps = S.no_text_overlaps(fig)
    if outside or overlaps:
        raise ValueError(f"Plate text geometry failed: {outside}, {overlaps}")
    png = OUT / (stem + ".png")
    svg = OUT / (stem + ".svg")
    fig.savefig(png, dpi=450)
    fig.savefig(svg, metadata={"Date": None})
    (OUT / (stem + ".caption.txt")).write_text(caption + "\n")
    display = OUT / (stem + ".data.json")
    shutil.copyfile(read_file(f"figure{number}.data.json"), display)
    proof = Image.open(png).convert("RGB")
    proof = proof.resize(
        (975, round(proof.height * 975 / proof.width)), Image.Resampling.LANCZOS
    )
    proofs = OUT / "proofs"
    proofs.mkdir(exist_ok=True)
    proof.save(proofs / (stem + ".normal.word-width.png"))
    proof.convert("L").save(proofs / (stem + ".grayscale.word-width.png"))
    rgb = np.asarray(proof, dtype=float) / 255
    linear = CVD.linear(rgb)
    for kind, matrix in CVD.SIM.items():
        image = CVD.gamma(linear @ (CVD.LMS2RGB @ matrix @ CVD.RGB2LMS).T)
        Image.fromarray(np.rint(image * 255).astype("uint8")).save(
            proofs / (stem + "." + kind + ".word-width.png")
        )
    record = {
        "stem": stem,
        "figure_key": stem,
        "purpose": purpose,
        "caption": caption,
        "caption_word_count": len(caption.split()),
        "caption_words": len(caption.split()),
        "source_inputs": PINS.copy(),
        "source_provenance": MANIFEST["figures"][str(number)],
        "display_data_file": str(display),
        "display_data_sha256": sha(display),
        "display_transforms": "Only original geometry, markers/sign glyphs, local colour normalization and sortedECDF display of stored values; no recalculation of scientific estimates",
        "panel_letters": MANIFEST["figures"][str(number)]["panels"],
        "plate_inches": list(map(float, fig.get_size_inches())),
        "word_width_inches": 6.5,
        "minimum_word_font_pt": minfont,
        "rendered_text_outside_plate": outside,
        "text_overlap_probe": overlaps,
        "png_sha256": sha(png),
        "svg_sha256": sha(svg),
        "assets": {str(png): sha(png), str(svg): sha(svg)},
        "scientific_fits": 0,
        "evaluation_runs": 0,
        "new_clusters": 0,
        "KDE": False,
        "caption_editorial_change": "Only candidate/refined candidate lead removed; scientific caption unchanged",
        "proofs": ["normal", "grayscale", *CVD.SIM],
    }
    if number == 5:
        record["display_layout"] = {
            "stored_donor_gap_shape": [136, 31],
            "displayed_donor_gap_shape": [31, 136],
            "displayed_mean_shape": [31, 2],
            "order": "Exact original donor and population order; display transpose only",
            "protein_points": len(data["proteins"]),
            "VGF_observations": len(data["VGF_observations"]),
            "protein_annotation_coordinates": {
                row["protein"]: [row["readability_r"], row["relevance_r"]]
                for row in data["proteins"]
                if row["protein"] in {"VGF", "SYT12", "SYN1", "SYT1", "SV2B"}
            },
            "protein_panel_inches": [2.00, 1.88],
            "VGF_panel_inches": [1.26, 1.88],
            "caption_orientation_update": "Publication contract must decode population rows, donor columns and adjacent mean columns; frozen source caption remains unchanged",
        }
    (OUT / (stem + "_contract.json")).write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    RECORDS.append(record)
    plt.close(fig)


def render2():
    payload = read_display(2)
    d = payload["original_display"]
    rr = payload["SHISA6_MGE_observations"]
    obs = rr
    restoration = payload["restored_mean_fits"]
    assert (
        restoration["status"] == "PASS"
        and restoration["restored_original_fit_count"] == 2
    )
    assert all(
        all(v["bit_exact_roundtrip_float_equality"].values())
        for v in restoration["interaction_checks"]
    )
    fig = plt.figure(figsize=(7.25, 8.95))
    head(fig, "A", 0.12, 0.14, "")
    dep = d["population_expression_loss"]
    a = ax(fig, 1.91, 0.64, 1.40, 2.10)
    names = [
        S.short(n).replace("SST/NPY/NOS1 population", "Focal mapped group")
        for n in dep["cell_order"]
    ]
    for i, v in enumerate(dep["values"]):
        a.scatter(
            v, np.full(len(v), i), s=10, c="#999", edgecolors="white", linewidth=0.2
        )
        a.plot(dep["means"][i], i, "|", ms=7, c=S.C["ink"], mew=1.1)
    a.set_yticks(range(16), names)
    a.set_ylim(15.55, -0.55)
    a.axvline(0, c="#aaa", lw=0.6)
    a.set_xlabel("Accuracy loss (R²)")
    S.grid(a, "x")
    head(fig, "B", 3.61, 0.14, "")
    rows = d["gene_interaction_scaled"]
    cts = list(dict.fromkeys(r["cell_type"] for r in rows))
    genes = ["SHISA6", "HES4", "GRM8"]
    lookup = {(r["cell_type"], r["gene"]): r for r in rows}
    v = np.array([[lookup[(ct, g)]["scaled_beta"] for g in genes] for ct in cts])
    limit = float(np.max(abs(v)))
    b = ax(fig, 5.11, 0.64, 1.57, 2.10)
    im = b.imshow(
        v,
        cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        aspect="auto",
        interpolation="none",
    )
    b.set_yticks(
        range(7),
        [
            "MGE",
            "CGE",
            "CT/6b",
            "Deep IT",
            "Upper IT",
            "LAMP5-LHX6/\nChandelier",
            "Deep NP",
        ],
    )
    b.set_xticks(range(3), genes, rotation=25, ha="right", fontstyle="italic")
    for i, ct in enumerate(cts):
        for j, g in enumerate(genes):
            ink = "white" if abs(v[i, j]) > 0.62 * limit else S.C["ink"]
            b.text(
                j,
                i,
                "+" if v[i, j] > 0 else "−",
                ha="center",
                va="center",
                color=ink,
                fontsize=9,
            )
            b.plot(
                j + 0.28,
                i - 0.26,
                "o",
                ms=2.7,
                mfc=ink if lookup[(ct, g)]["q_storey"] < 0.1 else "none",
                mec=ink,
                mew=0.6,
            )
    text(fig, 4.72, 0.40, "● q<0.10   ○ other q", fontsize=8.2)
    cb = fig.colorbar(im, cax=ax(fig, 5.11, 3.12, 1.57, 0.10), orientation="horizontal")
    cb.set_ticks([-limit, 0, limit])
    cb.set_ticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"])
    cb.set_label("Slope change per expression SD", fontsize=8.2, labelpad=2)
    head(fig, "C", 0.12, 3.83, "")
    rr = [
        r for r in obs if (r["cell_type"], r["gene"]) == ("MGE interneuron", "SHISA6")
    ]
    assert len(rr) == 516
    x = np.array([r["pathology"] for r in rr])
    y = np.array([r["cognition"] for r in rr])
    c = ax(fig, 0.74, 4.37, 2.60, 2.30)
    c.scatter(x, y, c="#aaaaaa", s=10, alpha=0.44, linewidth=0)
    fit = next(r for r in restoration["fits"] if r["gene"] == "SHISA6")
    curve_keys = []
    for r, tone, ls in zip(fit["curves"], [0.35, 0.65, 0.95], [":", "--", "-"]):
        c.plot(
            r["observed_pathology_grid"],
            r["model_estimated_cognition"],
            color=seq()(tone),
            ls=ls,
            lw=1.5,
            label=f"{round(r['quantile'] * 100):d}th percentile",
        )
        curve_keys.append(
            {"quantile": r["quantile"], "linestyle": ls, "colour": list(seq()(tone))}
        )
    c.set_xlabel("Global AD pathology")
    c.set_ylabel("Cognition")
    S.grid(c)
    c.legend(
        title="Gene expression", loc="upper right", fontsize=8.2, title_fontsize=8.2
    )
    text(fig, 0.75, 7.17, "Points: observed cognition · n=516", fontsize=8.2)
    head(fig, "D", 3.61, 3.83, "")
    for k, r in enumerate(d["slope_contrasts"]["records"]):
        dd = ax(fig, 4.39, 4.39 + 1.82 * k, 2.40, 0.88)
        dd.fill_between(
            r["curve_expression"],
            r["pointwise_ci95_lower"],
            r["pointwise_ci95_upper"],
            color="#d8d8d8",
        )
        dd.plot(r["curve_expression"], r["slope_change"], c=S.C["ink"], lw=1.2)
        dd.axhline(0, c="#aaa", lw=0.6)
        dd.axvline(r["reference_median_expression"], c="#999", ls=":", lw=0.65)
        dd.set_xlim(
            min(r["curve_expression"]) - 0.04, max(r["curve_expression"]) + 0.04
        )
        dd.set_xticks(
            [0, 0.5, 1, 1.5, 2, 2.5] if k == 0 else [0, 0.2, 0.4, 0.6, 0.8, 1]
        )
        dd.set_ylabel("Slope change")
        dd.set_xlabel("Mean gene expression")
        dd.text(
            0, 1.09,
            r["gene"] + " · " + ("MGE" if k == 0 else "CGE"),
            transform=dd.transAxes,
            fontstyle="italic",
            fontsize=8.8,
            va="bottom",
        )
        S.grid(dd)
    head(
        fig,
        "E",
        0.12,
        7.96,
        "",
    )
    ee = ax(fig, 0.95, 8.37, 5.90, 0.25)
    for i, r in enumerate(d["hes4_partial_association"]["rows"]):
        val = float(r["effect_size"]) * float(r["effect_sign"])
        ee.plot([i, i], [0, val], c="#a85c1e", lw=1.0)
        ee.plot(
            i,
            val,
            "o",
            ms=3.7,
            c="#a85c1e",
            mfc="#a85c1e" if float(r["q_storey"]) < 0.1 else "white",
        )
    ee.set_ylim(0, 0.36)
    ee.set_yticks([0, 0.3])
    ee.set_ylabel("Score")
    ee.set_xticks(
        range(7), ["MGE", "CGE", "CT/6b", "Deep IT", "Upper IT", "LAMP5", "Deep NP"]
    )
    caption = (
        "Figure 2 refined candidate | Cellular expression and gene relationships with cognition. A) Accuracy loss after removing pooled and regional population-average expression in sixteen groups; five grey points are technical runs on the same 516 donors, and black marks are means. Other input routes remain available. "
        "B) Original mean-model expression×pathology coefficients multiplied by each gene/population expression SD. Signs indicate direction; filled/open circles identify global Storey q<0.10/other q. "
        "C) Actual cognition/pathology observations for 516 donors, with regression-estimated cognition at the predeclared 25th, 50th and 75th percentiles of SHISA6/MGE expression. Ordered colours and line styles identify expression levels. Lines depict the fitted linear expression–pathology interaction model. Grey points include the one absent population input recorded as zero expression; quantiles retain all original inputs and zeros. "
        "D) SHISA6/MGE and GRM8/CGE slope changes relative to each gene’s fixed observed median expression, calculated as the original interaction coefficient times its expression offset. Shading transforms the original robust 95% coefficient interval pointwise. B/C/D show the same mean-model fits. "
        "E) Original signed mean residual-product association scores for HES4 after separate linear pathology adjustment. Filled/open points use the same q threshold; intervals are unavailable. The focal mapped group is SST/NPY/NOS1-enriched in the DLPFC input component. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; CGE/MGE, caudal/medial ganglionic eminence; OPC, oligodendrocyte precursor; LAMP5, LAMP5-LHX6/Chandelier group."
    )
    finish(
        fig,
        "figure2",
        caption,
        {
            "original_display": d,
            "SHISA6_MGE_observations": rr,
            "restored_mean_fits": restoration,
            "curve_keys": curve_keys,
            "displayed_full_association": "SHISA6/MGE only; GRM8/CGE original contrast remains displayed",
        },
        "One source-restored clinical association view with expression-quartile lines; exact interaction contrasts and distinctHES4 conditional associations remain.",
    )


def render3():
    payload = read_display(3)
    regions = payload["regional_original_summaries"]
    vectors = payload["regional_vectors"]
    order = payload["donor_order"]
    mat = np.asarray(payload["rank_matrix"], dtype=float)
    assert payload["regional_fold_predeclared"] == 0 and mat.shape == (81, 10)
    marker = {
        "component": np.concatenate(
            [
                np.full(
                    payload["source_marker_observations"][group]["n"],
                    group,
                    dtype=object,
                )
                for group in SRC
            ]
        )
    }
    for key in ("SST", "NOS1", "NPY"):
        marker["value_" + key] = np.concatenate(
            [
                np.asarray(payload["source_marker_observations"][group][key])
                for group in SRC
            ]
        )
    m = {"source_censuses": payload["sample_scope"]}
    fig = plt.figure(figsize=(7.25, 8.90))
    head(fig, "A", 0.12, 0.15, "")
    a = ax(fig, 0.78, 0.67, 3.09, 2.38)
    cmap = seq()
    cmap.set_bad("#ececec")
    im = a.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="none")
    a.set_xticks(range(10), [r["region"] for r in regions], rotation=45, ha="right")
    a.set_yticks([0, 80], ["Higher", "Lower"])
    a.set_ylabel("Observed cognition order · n=81")
    fig.add_artist(
        Rectangle(
            (0.81 / 7.25, 1 - 0.49 / 8.9),
            0.12 / 7.25,
            0.09 / 8.9,
            transform=fig.transFigure,
            facecolor="#ececec",
            edgecolor="#b4b4b4",
            linewidth=0.4,
        )
    )
    text(fig, 1.00, 0.40, "Region unavailable", fontsize=8.2)
    cb = fig.colorbar(im, cax=ax(fig, 0.78, 3.52, 3.09, 0.10), orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.set_label("Within-region predicted rank", fontsize=8.2, labelpad=2)
    head(fig, "B", 4.20, 0.15, "")
    b = ax(fig, 5.07, 0.67, 1.82, 2.38)
    for i, r in enumerate(regions):
        b.scatter(r["spearman"], np.full(5, i), s=10, c="#999")
        b.plot(r["descriptive_five_model_mean"], i, "|", c=S.C["ink"], ms=7, mew=1.15)
    b.set_yticks(
        range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regions]
    )
    b.set_ylim(9.6, -0.6)
    b.set_xlabel("Prediction–cognition ρ")
    S.grid(b, "x")
    head(fig, "C", 0.12, 4.11, "")
    c = ax(fig, 0.79, 4.57, 3.05, 1.54)
    counts = {}
    linestyles = ["-", "--", ":"]
    for s, n, ls in zip(SRC, SRC_NAMES, linestyles):
        vv = np.asarray(payload["count_distributions"][s])
        counts[s] = vv.tolist()
        ecdf(
            c, np.log1p(vv), color=S.C["ink"], ls=ls, lw=1.2, label=f"{n}; n={len(vv)}"
        )
    c.set_xlabel("Assigned nuclei per donor")
    c.set_ylabel("Donor fraction")
    c.set_xticks(np.log1p([0, 1, 10, 100, 1000]), ["0", "1", "10", "100", "1000"])
    c.set_ylim(0, 1.03)
    S.grid(c)
    c.legend(loc="upper left", bbox_to_anchor=(1.06, 1.00), fontsize=8.2)
    text(fig, 4.13, 5.50, "437 / 516 carrying donors", fontsize=8.5)
    head(fig, "D", 0.12, 6.64, "")
    maxxy = float(max(marker["value_SST"].max(), marker["value_NOS1"].max()))
    maxc = float(marker["value_NPY"].max())
    source = {}
    for k, (s, name) in enumerate(zip(SRC, SRC_NAMES)):
        v = marker["component"] == s
        axis = ax(fig, 0.67 + 2.09 * k, 7.12, 1.59, 1.15)
        pts = axis.scatter(
            marker["value_SST"][v],
            marker["value_NOS1"][v],
            c=marker["value_NPY"][v],
            cmap=cmap,
            vmin=0,
            vmax=maxc,
            s=10,
            alpha=0.85,
            edgecolors="#777",
            linewidth=0.15,
        )
        axis.set_xlim(-0.08, maxxy + 0.08)
        axis.set_ylim(-0.08, maxxy + 0.08)
        axis.set_xticks([0, 2, 4])
        axis.set_yticks([0, 2, 4])
        axis.text(0, 1.09, f"{name} · n={int(v.sum())}", transform=axis.transAxes,
                  fontsize=8.4, va="bottom")
        axis.set_xlabel("SST expression", fontstyle="italic")
        axis.set_ylabel("NOS1 expression" if k == 0 else "", fontstyle="italic")
        S.grid(axis)
        source[s] = {
            "n": int(v.sum()),
            "SST": marker["value_SST"][v].tolist(),
            "NOS1": marker["value_NOS1"][v].tolist(),
            "NPY": marker["value_NPY"][v].tolist(),
        }
    cb = fig.colorbar(pts, cax=ax(fig, 6.65, 7.12, 0.10, 1.15))
    cb.set_ticks([0, maxc])
    cb.ax.set_title("NPY", fontsize=8.3, fontstyle="italic", pad=6)
    caption = (
        "Figure 3 candidate | Independent anatomical application and source-resolved molecular profiles. A) Predicted ranks from predeclared frozen ROSMAP fold 0, with all 81 SEA-AD donors having a scored tissue ordered by observed last-visit harmonized cognition. Columns are regions; pale blanks are unavailable scored tissues. Ranks are scaled within each region; no ensemble prediction or recalibration is made. "
        "B) Original correlations for all five frozen ROSMAP fold models; grey points reuse each region’s donors, and black marks are arithmetic means. These are separate from A. Original absolute-scale R² values are negative and retained in Table S4. "
        "C) Empirical distributions of assigned focal-group nuclei in the actual merged 516-donor ROSMAP sample, including zero rows. The x-axis uses log1p spacing with nucleus-count ticks. DLPFC-only, multiregion-only and both-source groups contain 405, 71 and 40 donors. Inputs are the Green DLPFC and Xiong 111-donor multiregion resources. The complete DLPFC resource contains 912 focal nuclei; its modelling-donor contribution is 880. "
        "D) All 437 carrying donors: actual population-average SST/NOS1 expression coloured by NPY on common scales. The focal group uses the reference Splatter label. Source grouping is unchanged; marker profiles describe group averages, rather than single-nucleus coexpression. DFC, dorsolateral prefrontal; MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual cortex."
    )
    finish(
        fig,
        "figure3",
        caption,
        {
            "regional_fold_predeclared": 0,
            "regional_vectors": vectors,
            "donor_order": order,
            "rank_matrix": [
                [None if np.isnan(v) else float(v) for v in row] for row in mat
            ],
            "regional_original_summaries": regions,
            "count_distributions": counts,
            "source_marker_observations": source,
            "sample_scope": m["source_censuses"],
        },
        "Expose shared-donor regional ranking and sparse source-resolved measurements; no independent-cohort designation for ROSMAP subsources.",
    )


def render5():
    payload = read_display(5)
    names = payload["population_names"]
    old = {
        "population_order": payload["display_column_order"],
        "proteins": payload["proteins"],
        "VGF_observations": payload["VGF_observations"],
    }
    order = [names.index(n) for n in old["population_order"]]
    gaps = np.asarray(payload["donor_gap_1633"])
    means = np.asarray(payload["means_1633_1714"])
    assert gaps.shape == (136, 31) and means.shape == (2, 31)
    limit = payload["donor_colour_range"][1]
    mlimit = payload["mean_colour_range"][1]
    r = {
        "monocyte_gap": np.asarray(payload["ECDF_monocyte_gap"]),
        "brain_gap": np.asarray(payload["ECDF_brain_gap"]),
    }
    z = {"donor_ids": np.asarray(payload["donor_order"])}
    report = payload["original_function_recovery"]
    fig = plt.figure(figsize=(7.25, 8.95))
    head(fig, "A", 0.12, 0.15, "")
    a = ax(fig, 2.02, 0.67, 3.60, 4.25)
    im = a.imshow(
        gaps.T,
        cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        aspect="auto",
        interpolation="none",
    )
    labels = [
        S.short(names[i]).replace("SST/NPY/NOS1 population", "Focal mapped group")
        for i in order
    ]
    a.set_xticks([0, 49, 99, 135], [1, 50, 100, 136])
    a.set_yticks(range(31), labels)
    a.set_xlabel("Donor order (n=136)")
    a.xaxis.tick_top()
    a.xaxis.set_label_position("top")
    cb = fig.colorbar(im, cax=ax(fig, 2.02, 5.12, 3.60, 0.10), orientation="horizontal")
    cb.set_ticks([-limit, 0, limit])
    cb.set_ticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"])
    cb.set_label("Same − other r", fontsize=8.2, labelpad=2)
    mm = ax(fig, 5.85, 0.67, 0.82, 4.25)
    im2 = mm.imshow(
        means.T,
        cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-mlimit, vcenter=0, vmax=mlimit),
        aspect="auto",
        interpolation="none",
    )
    mm.set_yticks([])
    mm.set_xticks([0, 1], ["1,633", "1,714"])
    mm.xaxis.tick_top()
    mm.xaxis.set_label_position("top")
    mm.set_xlabel("Shared genes", fontsize=8.2)
    for i in range(2):
        for j in range(31):
            ink = "white" if abs(means[i, j]) > 0.62 * mlimit else S.C["ink"]
            mm.text(
                i,
                j,
                "+" if means[i, j] > 0 else "−" if means[i, j] < 0 else "0",
                fontsize=8.2,
                color=ink,
                ha="center",
                va="center",
            )
    cb = fig.colorbar(im2, cax=ax(fig, 5.85, 5.12, 0.90, 0.10), orientation="horizontal")
    cb.set_ticks([0, mlimit])
    cb.set_ticklabels(["0", f"{mlimit:.3f}"])
    cb.set_label("Mean", fontsize=8.2, labelpad=2)
    head(fig, "B", 0.12, 5.96, "")
    b = ax(fig, 0.72, 6.15, 1.22, 1.88)
    ecdf(b, r["monocyte_gap"], color=S.C["assay"], lw=1.2)
    ecdf(b, r["brain_gap"], color=S.C["glia"], ls="--", lw=1.2)
    b.axvline(0, c="#999", lw=0.6)
    b.set_ylim(0, 1.03)
    b.set_xlabel("Same−other similarity")
    b.set_ylabel("Donor fraction")
    b.set_xticks([0, 0.2, 0.4])
    S.grid(b)
    fig.legend(
        handles=[
            Line2D([], [], c=S.C["assay"], lw=1.1, label="Monocyte–microglia"),
            Line2D([], [], c=S.C["glia"], ls="--", lw=1.1, label="Oligodendrocyte–microglia"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.72 / 7.25, 1 - 8.54 / 8.95),
        borderaxespad=0,
        fontsize=8.2,
    )
    head(fig, "C", 2.65, 5.96, "")
    proteins = old["proteins"]
    c = ax(fig, 2.75, 6.15, 2.00, 1.88)
    for hit in [False, True]:
        vv = [v for v in proteins if v["is_exp171_hit"] == hit]
        c.scatter(
            [v["readability_r"] for v in vv],
            [v["relevance_r"] for v in vv],
            s=21,
            facecolor=S.C["model"] if hit else "white",
            edgecolor=S.C["model"] if hit else "#999",
            lw=0.7,
        )
    c.axvline(0, c="#999", lw=0.6)
    c.axhline(0, c="#999", lw=0.6)
    c.set_xlim(-0.14, 0.35)
    c.set_ylim(-0.28, 0.37)
    c.set_xticks([0, 0.2])
    c.set_xlabel("Serum→brain prediction (r)")
    c.set_ylabel("Adjusted cognition (r)")
    S.grid(c)
    for name, dx, dy in [
        ("VGF", -0.01, 0.045),
        ("SYT12", -0.058, 0.055),
        ("SYN1", -0.14, -0.12),
        ("SYT1", 0.045, 0.012),
        ("SV2B", 0.055, -0.075),
    ]:
        q = next(v for v in proteins if v["protein"] == name)
        c.annotate(
            name,
            (q["readability_r"], q["relevance_r"]),
            xytext=(q["readability_r"] + dx, q["relevance_r"] + dy),
            fontsize=8.2,
            ha="center",
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "#999"},
        )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", lw=0, c=S.C["model"], label="Serum q<0.05"),
            Line2D(
                [], [], marker="o", lw=0, mfc="white", c="#999", label="Other proteins"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(3.00 / 7.25, 1 - 8.54 / 8.95),
        borderaxespad=0,
        fontsize=8.2,
    )
    head(fig, "D", 5.11, 5.96, "")
    vv = old["VGF_observations"]
    dd = ax(fig, 5.57, 6.15, 1.26, 1.88)
    pts = dd.scatter(
        [v["vgf"] for v in vv],
        [v["pathology_adjusted_cognition"] for v in vv],
        c=[v["pathology"] for v in vv],
        cmap=seq(),
        s=8,
        edgecolors="#777",
        linewidth=0.1,
        alpha=0.80,
    )
    dd.set_xlabel("Brain VGF (log₂)")
    dd.set_ylabel("Adjusted cognition")
    dd.set_xticks([-2, 0, 1])
    dd.text(0.05, 0.95, "n=487", transform=dd.transAxes, fontsize=8.2, va="top")
    S.grid(dd)
    cb = fig.colorbar(pts, cax=ax(fig, 6.92, 6.15, 0.08, 1.88))
    cb.set_ticks([0, 3])
    cb.ax.text(-0.9, 1.08, "Pathology", transform=cb.ax.transAxes, fontsize=8.2,
               va="bottom", ha="right")
    caption = (
        "Figure 5 refined candidate | Donor-level molecular correspondence between blood and brain. A) Each row is one of 136 matched donors and each column a mapped brain population. Colour shows the fully adjusted same-donor profile correlation minus that donor’s mean correlation with the other 135 brain donors, over 1,633 shared genes expressed in microglia. Rows retain library-depth order; columns follow population-mean ordering. Below, means use 1,633 or all 1,714 shared genes; signs give direction. Donor and mean colour keys have separate labelled ranges, both centred at zero. "
        "B) Empirical distributions for monocyte–microglia and the oligodendrocyte–microglia brain-input reference, each with 136 donors. Both RNA sides retain adjustment for sex, age, microglial nucleus count and monocyte sequencing depth, followed by across-donor gene standardization. Original recorded-zero population profiles remain included. "
        "C) All 67 measured proteins: sex-adjusted serum-metabolome prediction in scoring donors outside the tissue sample against association with cross-fitted co-pathology-adjusted cognition within it. Axes use disjoint donors; protein-specific fitting/scoring/cognitive n=240–250/162–195/467–487. Blue filled points identify ten serum-prediction Benjamini–Hochberg q<0.05 results; other proteins are open. "
        "D) All 487 measured brain VGF observations and original fold-specific cognitive targets, coloured by global pathology. VGF is log₂ relative abundance. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence; the focal mapped group uses the reference Splatter label."
    )
    finish(
        fig,
        "figure5",
        caption,
        {
            "population_names": names,
            "display_column_order": old["population_order"],
            "donor_order": z["donor_ids"].tolist(),
            "donor_gap_1633": gaps.tolist(),
            "means_1633_1714": means.tolist(),
            "donor_colour_range": [-limit, limit],
            "mean_colour_range": [-mlimit, mlimit],
            "original_function_recovery": report,
            "ECDF_monocyte_gap": r["monocyte_gap"].tolist(),
            "ECDF_brain_gap": r["brain_gap"].tolist(),
            "proteins": proteins,
            "VGF_observations": vv,
        },
        "Expose donor heterogeneity across all31 mapped populations, retain specificity and protein/VGF relationships.",
    )


def main():
    global OUT, DATA_ROOT, MANIFEST, PINS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--figures", nargs="*", type=int, choices=(2, 3, 5), default=[2, 3, 5]
    )
    args = parser.parse_args()
    OUT = args.out.resolve()
    DATA_ROOT = args.data_root.resolve()
    if OUT == DATA_ROOT or OUT.is_relative_to(DATA_ROOT):
        raise ValueError(
            "Render destination must be separate from immutable display bundle"
        )
    manifest_path = DATA_ROOT / "bundle_manifest.json"
    if sha(manifest_path) != BUNDLE_SHA256:
        raise ValueError("Portable bundle manifest differs from reviewed source")
    MANIFEST = json.loads(manifest_path.read_text())
    PINS = {
        str(manifest_path): sha(manifest_path),
        str(Path(__file__).resolve()): sha(__file__),
    }
    for path, expected in MANIFEST["runtime_shared_modules"].items():
        full = ROOT / path
        if sha(full) != expected:
            raise ValueError(f"Shared figure style/proof source changed: {path}")
        PINS[str(full)] = expected
    OUT.mkdir(parents=True, exist_ok=True)
    start()
    for number in args.figures:
        {2: render2, 3: render3, 5: render5}[number]()
    if any(sha(path) != expected for path, expected in PINS.items()):
        raise ValueError("Read-time source changed during render")
    (OUT / "panel_contracts.json").write_text(
        json.dumps(
            {
                "records": RECORDS,
                "source_inputs": PINS,
                "source_sha256": PINS,
                "display_only": True,
                "bundle_manifest_sha256": BUNDLE_SHA256,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "rendered": [r["stem"] for r in RECORDS],
                "output": str(OUT),
                "scientific_fits": 0,
                "display_only": True,
            }
        )
    )


if __name__ == "__main__":
    main()
