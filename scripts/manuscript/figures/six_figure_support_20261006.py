"""Selected supporting evidence for the six biological main-figure sequence.

Reads original test rows and saved model summaries. No fits, scores, permutation
draws or new intervals are computed. The four retained supplements are copied by
the integration driver; this module replaces gene-method and input support only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import biological_story_views as V
import build_portfolio as B
import matplotlib.pyplot as plt
import numpy as np
import style as S
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

GENES = ("SHISA6", "HES4", "GRM8")
POPULATIONS = (
    "CGE interneuron",
    "MGE interneuron",
    "LAMP5-LHX6 and Chandelier",
    "Deep-layer corticothalamic and 6b",
    "Deep-layer intratelencephalic",
    "Deep-layer near-projecting",
    "Upper-layer intratelencephalic",
)
METHODS = (
    "gcm_independence",
    "formal_mediation",
    "interaction_term_de",
    "quantile_regression",
)
FIT = "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
SOURCES: dict[str, str] = {}
RECORDS: list[dict] = []
DISPLAY: dict = {}


def read_rows(relative):
    path = S.ROOT / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as stream:
        return list(csv.DictReader(stream))


def label(fig, letter, title, x, top):
    V.section(fig, letter, x, top, title)


def contrasting_ink(rgb):
    """Choose outline ink from the literal rendered sRGB cell colour."""
    rgb = np.asarray(rgb, dtype=float)[:3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92,
                      ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


def finish(fig, number, family, caption, panels, paths):
    assert len(caption.split()) <= 260
    fig.canvas.draw()
    for ax in fig.axes:
        for text in S.drawn_texts(ax):
            if text.get_fontsize() < 8:
                text.set_fontsize(8)
    fonts = [text.get_fontsize() for ax in fig.axes for text in S.drawn_texts(ax)]
    fonts += [text.get_fontsize() for text in fig.texts if text.get_visible() and text.get_text()]
    minimum_word_font = min(fonts) * 6.5 / fig.get_figwidth()
    assert minimum_word_font >= 7
    assert fig.get_figwidth() <= 7.25 and fig.get_figheight() <= 9
    png, svg = S.write(fig, f"supplementary/figure_S{number}")
    for relative in paths:
        SOURCES[relative] = hashlib.sha256((S.ROOT / relative).read_bytes()).hexdigest()
    RECORDS.append(
        {
            "key": f"supplementary{family}",
            "number": family,
            "display_number": number,
            "scientific_family_id": "gene_methods" if number == 1 else "input_controls",
            "caption": caption,
            "panels": panels,
            "sources": list(dict.fromkeys(paths)),
            "path": str(png.relative_to(S.ROOT)),
            "svg_path": str(svg.relative_to(S.ROOT)),
            "sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
            "svg_sha256": hashlib.sha256(svg.read_bytes()).hexdigest(),
            "width_inches": float(fig.get_figwidth()),
            "height_inches": float(fig.get_figheight()),
            "embedding_width_inches": 6.5,
            "minimum_word_font_points": minimum_word_font,
            "panel_source_contracts": {
                letter: {
                    "description": description,
                    "sources": list(dict.fromkeys(paths)),
                    "independent_unit": "donor; technical runs reuse frozen donor folds",
                    "display_records": [f"six_support_S{number}"],
                }
                for letter, description in panels.items()
            },
            "display_encoding": {
                "unavailable_q": "× only where the original q is unavailable",
                "finite_weak_q": "Original Bilbao shade without unavailable marker",
                "support_outline_ink": "Black/white selected for maximum contrast from literal displayed sRGB luminance",
                "zero_q": "Original printed 0 convention",
            } if number == 1 else {},
        }
    )


def gene_methods():
    pairs = [(population, gene) for gene in GENES for population in POPULATIONS]
    original = {}
    paths = []
    for method in METHODS:
        path = f"{FIT}/{method}/per_ct_gene.csv"
        paths.append(path)
        original[method] = {
            (row["cell_type"], row["gene"]): row
            for row in read_rows(path)
            if (row["cell_type"], row["gene"]) in pairs
        }
    consensus_path = "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv"
    paths.append(consensus_path)
    consensus = {
        (row["cell_type"], row["gene"]): row
        for row in read_rows(consensus_path)
        if (row["cell_type"], row["gene"]) in pairs
    }
    values = np.full((len(pairs), 5), np.nan)
    n_used = []
    for i, pair in enumerate(pairs):
        counts = []
        for j, method in enumerate(METHODS):
            row = original[method].get(pair)
            if row is not None:
                raw_q = row["q_storey"].strip()
                if raw_q:
                    values[i, j] = float(raw_q)
                counts.append(
                    int(float(row["n_used"])) if row["n_used"].strip() else None
                )
        values[i, 4] = float(consensus[pair]["rra_q_storey"])
        n_used.append(counts)
    assert np.all(
        (values[np.isfinite(values)] >= 0) & (values[np.isfinite(values)] <= 1)
    )
    # Serialized exact zeros are decoded explicitly, not replaced with a floor.
    image_values = np.full_like(values, np.nan)
    positive = np.isfinite(values) & (values > 0)
    image_values[positive] = -np.log10(values[positive])
    maximum = float(np.nanmax(image_values))
    fig = plt.figure(figsize=(S.WIDTH, 7.7))
    ax = S.place(fig, 3.30, 0.90, 2.95, 5.68)
    cmap = S.sequential_palette().copy()
    cmap.set_bad("#e0e0e0")
    im = ax.imshow(image_values, cmap=cmap, vmin=0, vmax=maximum, aspect="auto")
    ax.set_yticks(
        range(len(pairs)),
        [rf"$\it{{{gene}}}$ · {S.short(population)}" for population, gene in pairs],
    )
    ax.set_xticks(
        range(5),
        [
            "Partial\nassoc.",
            "Mediation",
            "Mean\ninteraction",
            "Quantile\ncontrast",
            "Consensus",
        ],
    )
    ax.xaxis.tick_top()
    for i in range(len(pairs)):
        for j in range(5):
            if values[i, j] == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8)
            elif not np.isfinite(values[i, j]):
                ax.text(j, i, "×", ha="center", va="center", fontsize=10,
                        color=contrasting_ink(cmap.get_bad()))
            elif np.isfinite(values[i, j]) and values[i, j] < 0.1:
                edge = contrasting_ink(cmap(im.norm(image_values[i, j])))
                ax.add_patch(
                    Rectangle(
                        (j - 0.43, i - 0.43), 0.86, 0.86, fill=False, ec=edge, lw=0.8
                    )
                )
    for row in (6.5, 13.5):
        ax.axhline(row, color="white", lw=2)
    ax.axvline(3.5, color="white", lw=2)
    S.heatmap_frame(ax)
    cb = S.place(fig, 6.53, 0.90, 0.12, 5.68)
    fig.colorbar(im, cax=cb).set_label("−log10 Storey q")
    label(fig, "A", "", 0.16, 0.32)
    fig.text(
        0.63 / S.WIDTH,
        1 - 7.16 / 7.7,
        "Outlined: q < 0.10 · ×: Unavailable q · 0: serialized zero",
        fontsize=8,
    )
    DISPLAY["six_support_S1"] = {
        "pairs": pairs,
        "methods": list(METHODS) + ["RRA consensus"],
        "q_values": values.tolist(),
        "n_used_by_method": n_used,
        "original_method_rows": {
            method: [original[method].get(pair) for pair in pairs] for method in METHODS
        },
        "selection": "Three biological focal genes across seven donor-reference-supported neuronal populations; all matched pairs shown",
        "fit_changed": False,
        "transform": "−log10 strictly positive original q; serialized zero remains explicitly marked",
    }
    caption = (
        "Supplementary Figure 1 | Constituent evidence for the focal neuronal genes. "
        "A) SHISA6, HES4 and GRM8 across seven neuronal populations. Four columns show the original "
        "method-specific Storey q for partial association, mediation, mean pathology-by-expression "
        "interaction and the inter-quantile interaction difference. The separated column gives mixed-method "
        "robust-rank-aggregation consensus q. Shade shows minus log10 q; outlines identify q below 0.10. "
        "A cross identifies unavailable q; any printed zero retains a serialized q of zero. "
        "All matched gene–population pairs are displayed, including weak constituent evidence. "
        "Tests used the original 516-donor inputs; their actual method-specific counts, signed estimates "
        "and original confidence intervals are retained in Table S2. The four procedures estimate distinct "
        "relationships. Gene symbols identify RNA expression features. IT, intratelencephalic; NP, near-projecting; "
        "CT, corticothalamic; CGE/MGE, caudal/medial ganglionic eminence."
    )
    finish(
        fig,
        1,
        4,
        caption,
        {
            "A": "21 matched focal gene/population pairs; four original q and separate consensus q"
        },
        paths,
    )


def input_support():
    V.B = B
    cells, queries, platforms, pvals, _real, _gains, attention_paths = (
        V.attention_arrays()
    )
    function_rows = B.integration_rows(True)
    roster_path = "outputs/canonical/interpretability/loco_reporting_table.json"
    roster = B.load(roster_path)["per_cell_type"]
    selected = [r["cell_type"] for r in roster if r["median_cells"] > 0]
    assert len(selected) == 16
    indices = [cells.index(cell) for cell in selected]
    query = queries.mean(axis=3)[..., 0] - queries.mean(axis=3)[..., 1]
    matrix = query[indices].reshape(16, 8)
    assay = pvals.mean(axis=2)[..., 0] - pvals.mean(axis=2)[..., 1]
    fig = plt.figure(figsize=(S.WIDTH, 8.20))
    a = S.place(fig, 2.50, 0.80, 4.32, 2.18)
    concise = [
        "Blood columns",
        "Brain-protein columns",
        "Blood conditioning",
        "Brain-protein conditioning",
        "Platform tokens",
        "Pair alignment",
        "Full-panel tokens",
        "Outcome-bearing control",
    ]
    assert len(function_rows) == len(concise)
    for i, (row, name) in enumerate(zip(function_rows, concise)):
        _old, estimate, ci, color, marker = row
        y = len(function_rows) - i - 1
        a.plot(ci, [y, y], color=color, lw=1)
        a.plot(estimate, y, marker, color=color, ms=3.5)
    a.set_yticks(range(len(concise)), concise[::-1])
    a.axvline(0, color=S.C["field"], lw=0.7)
    a.set_xlabel("Raw-cognition ∆R²")
    S.grid(a, "x")
    label(fig, "A", "", 0.16, 0.32)
    b = S.place(fig, 1.89, 4.20, 2.73, 2.97)
    bound = float(np.max(np.abs(matrix)))
    im = b.imshow(
        matrix,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
    )
    b.set_yticks(range(16), [S.short(cell).replace("SST/NPY/NOS1 population", "Focal mapped group")
                            for cell in selected])
    b.set_xticks(range(8), list("ABCE") * 2)
    b.axvline(3.5, color="white", lw=2)
    S.heatmap_frame(b)
    for i in range(16):
        for j in range(8):
            v = matrix[i, j]
            b.text(
                j,
                i,
                "+" if v > 0 else "−" if v < 0 else "0",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.65 * bound else "black",
                fontsize=8,
            )
    fig.text(
        2.57 / S.WIDTH, 1 - 3.98 / 8.20, "Gene / communication", ha="center", fontsize=8
    )
    fig.text(3.94 / S.WIDTH, 1 - 3.98 / 8.20, "Nucleus", ha="center", fontsize=8)
    cb = S.place(fig, 1.89, 7.61, 2.73, 0.10)
    fig.colorbar(im, cax=cb, orientation="horizontal").set_label(
        "Real − content-shuffled attention"
    )
    c = S.place(fig, 6.00, 4.20, 0.96, 1.87)
    limit = float(np.max(np.abs(assay)))
    im2 = c.imshow(
        assay,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
    )
    platform_names = {
        "metabolon": "Serum metabolites",
        "baker": "Serum lipids",
        "leiden": "Serum oxylipins",
        "somascan": "Plasma proteins",
        "monocyte": "Monocyte RNA",
    }
    c.set_yticks(range(5), [platform_names[p] for p in platforms])
    c.set_xticks(range(4), list("ABCE"))
    S.heatmap_frame(c)
    for i in range(5):
        for j in range(4):
            v = assay[i, j]
            c.text(
                j,
                i,
                "+" if v > 0 else "−" if v < 0 else "0",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.65 * limit else "black",
                fontsize=8,
            )
    cb2 = S.place(fig, 5.63, 6.68, 1.34, 0.10)
    fig.colorbar(im2, cax=cb2, orientation="horizontal").set_label("Assay-key contrast")
    label(fig, "B", "", 0.16, 3.66)
    label(fig, "C", "", 5.18, 3.66)
    paths = list(dict.fromkeys(attention_paths + [roster_path] + list(B.INPUTS)))
    DISPLAY["six_support_S5"] = {
        "functional_rows": function_rows,
        "query_rows": selected,
        "query_values": matrix.tolist(),
        "query_original": queries.tolist(),
        "platforms": platforms,
        "platform_contrasts": assay.tolist(),
        "platform_original": pvals.tolist(),
        "aggregation": "Original mean over five matched folds within each technical run, then real−control",
        "biological_scope": "Separate learned query and assay marginals; no population×assay tensor inferred",
    }
    caption = (
        "Supplementary Figure 5 | Blood-input function and assay routing. "
        "A) Functional contrasts score raw cognition "
        "in 516 donors, including 346 blood-covered and 487 brain-protein-covered donors. Columns and tokens "
        "compare content shuffle; conditioning compares the cached scored-fold-selected predictor; alignment "
        "compares donor-pairing shuffle. The outcome-bearing control contains standardized pathology-adjusted "
        "cognition. Composite neural arms add their foundation predictions. Alignment uses final-epoch checkpoints. "
        "Points show mean accuracy differences; bars show 95% intervals. Seven non-token rows use two-stage "
        "fold-and-donor cluster bootstrap; platform tokens use a t procedure over four technical-run means. "
        "Other neural contrasts use scored-fold-selected checkpoints. B/C) Real-minus-content-shuffled attention, "
        "separately for sixteen population "
        "query positions in two operations and five assay keys. Each column averages five matched folds within "
        "Runs A/B/C/E (seeds 42/21/67/2000). Symmetric colour scales and signs decode the separate marginal quantities. Covered fold "
        "counts are 69/67/65/68/77; runs reuse frozen donor folds. Query positions persist without individual "
        "nucleus input; missing-platform zeros are retained. Keys contain standardized full-panel ridge "
        "predictions of pathology-adjusted cognition, with first-stage adjustment fitted on assay-covered "
        "modelling donors. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; OPC, oligodendrocyte "
        "precursor; CGE/MGE, caudal/medial ganglionic eminence."
    )
    finish(
        fig,
        5,
        8,
        caption,
        {
            "A": "Functional input comparisons",
            "B": "16×8 population-query attention contrasts",
            "C": "5×4 assay-key attention contrasts",
        },
        paths,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=[1, 5], default=[1, 5]
    )
    args = parser.parse_args()
    for source in (Path(__file__), Path(S.__file__), Path(V.__file__), Path(B.__file__),
                   S.ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes/bilbao.txt"):
        SOURCES[str(source.resolve().relative_to(S.ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    S.OUT = args.out.resolve()
    S.OUT.relative_to(S.ROOT)
    (S.OUT / "supplementary").mkdir(parents=True, exist_ok=True)
    S.start()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    if 1 in args.figures:
        gene_methods()
    if 5 in args.figures:
        input_support()

    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    (S.OUT / "support_contract.json").write_text(
        json.dumps(
            plain(
                {
                    "supplementary": RECORDS,
                    "source_sha256": SOURCES,
                    "display_data": DISPLAY,
                }
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "figures": [r["display_number"] for r in RECORDS],
                "captions": [len(r["caption"].split()) for r in RECORDS],
            }
        )
    )


if __name__ == "__main__":
    main()
