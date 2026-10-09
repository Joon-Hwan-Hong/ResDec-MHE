"""Source-pinned biological plates 2, 3 and 5 from existing measurements/estimates.

This renderer reads original donor tensors and stored inference outputs. It does
not fit a predictor, regression, null distribution or uncertainty procedure.
Expression-SD scaling, medians and plotting jitter are explicit display arithmetic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S

from src.data.constants import CELL_TYPE_ORDER

DEFAULT_OUT = ROOT / ".scratchpad/six_figure_revision_20261006/figures_f2_f3_f5"
FIT = "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
CONSENSUS = "outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/per_gene_consensus.csv"
FROZEN = "outputs/replication/frozen_substrate.csv"
GENES = ["SHISA6", "HES4", "GRM8"]
NEURONS = [
    "MGE interneuron",
    "CGE interneuron",
    "Deep-layer corticothalamic and 6b",
    "Deep-layer intratelencephalic",
    "Upper-layer intratelencephalic",
    "LAMP5-LHX6 and Chandelier",
    "Deep-layer near-projecting",
]
ANCHORS = [("MGE interneuron", "SHISA6"), ("Deep-layer corticothalamic and 6b", "HES4")]
SOURCE_MARKERS = {"dlpfc_only": "o", "multiregion_only": "s", "both": "^"}
SOURCE_NAMES = {
    "dlpfc_only": "DLPFC only",
    "multiregion_only": "Multiregion only",
    "both": "Both sources",
}
RUN_KEYS = [
    "seed42",
    "__p5_canonical_seed21",
    "__p5_canonical_seed67",
    "__p5_canonical_seed426",
    "__p5_canonical_seed2000",
]
RUN_COLOURS = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#AA3377"]
RUN_MARKERS = ["o", "s", "D", "^", "v"]
REGIONS = ["DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]
REGION_NAMES = {
    "DFC": "Dorsolateral frontal",
    "MTG": "Middle temporal",
    "MEC": "Medial entorhinal",
    "AnG": "Angular gyrus",
    "FI": "Frontoinsular",
    "HIP": "Hippocampus",
    "ITG": "Inferior temporal",
    "LEC": "Lateral entorhinal",
    "STG": "Superior temporal",
    "V1C": "Primary visual",
}
MARKERS = [
    "SST",
    "NPY",
    "NOS1",
    "CHODL",
    "PVALB",
    "VIP",
    "LAMP5",
    "GAD1",
    "SLC17A7",
    "PLP1",
    "CSF1R",
]
SOURCES: dict[str, str] = {}
SLICES: dict[str, dict] = {}
CHECKS: dict = {}
RECORDS: list[dict] = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    SOURCES[key] = sha(path)
    return path


def js(path):
    return json.loads(tracked(path).read_text())


def rows(path):
    with tracked(path).open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def text(fig, x, top, value, **kw):
    w, h = fig.get_size_inches()
    return fig.text(x / w, 1 - top / h, value, va="top", **kw)


def header(fig, letter, x, top, label):
    text(fig, x, top, letter, fontsize=12, fontweight="bold")
    text(fig, x + 0.26, top + 0.012, label, fontsize=10.5)


def style():
    S.start()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def legend(fig, x, top, width, height, handles, ncol=1, fontsize=9):
    ax = S.place(fig, x, top, width, height)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    return ax.legend(
        handles=handles,
        loc="upper left",
        ncol=ncol,
        borderaxespad=0,
        handletextpad=0.45,
        columnspacing=1,
        fontsize=fontsize,
    )


def handle(label, colour=S.C["ink"], marker="o", hollow=False, line=False):
    return Line2D(
        [],
        [],
        marker=marker,
        linestyle="-" if line else "",
        color=colour,
        markerfacecolor="white" if hollow else colour,
        markersize=5,
        linewidth=1,
        label=label,
    )


def reader_caption(caption):
    substitutions = {
        "Stored raw-cognition": "Raw-cognition",
        "Raw-cognition composite R² loss after prediction-time expression zeroing, with TabPFN held fixed.": "Raw-cognition composite R² loss after zeroing pooled and regional encoder population means. The TabPFN prediction, nucleus profiles, population presence and communication inputs remain fixed.",
        "Stored HC3 intervals are rescaled identically in the display sidecar; original estimates, intervals and all constituent procedures remain in Table S2.": "Table S2 provides the original estimates, HC3 confidence intervals and constituent-method results.",
        " No adjusted curves are drawn.": "",
        " No other region's gene coefficient is implied.": "",
        "Each row names its scoring donors; overlapping regional samples remain separate.": "Row counts are donors with recorded focal-population input, verified common to the five markers; overlapping regional samples remain separate.",
        "saved sex-adjusted": "sex-adjusted",
        "saved unadjusted": "unadjusted",
        "Protein names are measured proteins, not gene-expression labels.": "Protein names label measured proteins.",
        "Axis intervals were not exported by the original producer.": "Points show protein-level estimates.",
        "The target is assembled from each donor's recorded validation-fold residual; no regression or prediction is recomputed.": "Each donor's target is its residual from the recorded validation-fold pathology adjustment.",
        "These donor observations underlie the stored unadjusted protein/residual correlation of 0.2695, rather than the separately covariate-adjusted VGF coefficient.": "Their unadjusted protein/residual correlation is 0.2695.",
        "Raw SRM values are retained without transformation.": "SRM values are normalized log2 light/heavy ratios centred at the median, as documented by the provider.",
        " Neither panel identifies a causal molecular pathway.": "",
    }
    for old, new in substitutions.items():
        caption = caption.replace(old, new)
    if "HC3" in caption and "heteroskedasticity-consistent type 3 (HC3)" not in caption:
        caption = caption.replace(
            "HC3", "heteroskedasticity-consistent type 3 (HC3)", 1
        )
    caption = caption.replace(
        "All 67 measured SRM proteins.",
        "All 67 proteins measured by selected reaction monitoring (SRM).",
    )
    caption = caption.replace(
        "serum-based predictions", "serum metabolome-based predictions"
    )
    return caption


def refresh_captions(out):
    """Update the caption interface while preserving render-time source identities."""
    path = out / "panel_contract.json"
    before = sha(path)
    contract = json.loads(path.read_text())
    assets = {
        p: sha(ROOT / p)
        for record in contract["main"]
        for p in [record["path"], record["svg_path"]]
    }
    source_record = out / "source_manifest.json"
    source_pin = sha(source_record)
    for record in contract["main"]:
        record["caption"] = reader_caption(record["caption"])
        assert len(record["caption"].split()) <= 260
        number = record["number"]
        (out / f"figure{number}.caption.txt").write_text(record["caption"] + "\n")
        data = json.loads((out / f"figure{number}.data.json").read_text())
        data["caption"] = record["caption"]
        dump(out / f"figure{number}.data.json", data)
    contract.setdefault("caption_refresh_history", []).append(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "script_sha256": sha(Path(__file__)),
            "previous_contract_sha256": before,
            "preserved_render_source_manifest_sha256": source_pin,
            "scientific_arrays_and_pixels_changed": False,
        }
    )
    dump(path, contract)
    assert source_pin == sha(source_record)
    assert all(digest == sha(ROOT / p) for p, digest in assets.items())


def save(fig, number, caption, panel_data, out):
    caption = reader_caption(caption)
    assert len(caption.split()) <= 260
    actual_fonts = [
        float(t.get_fontsize()) for ax in fig.axes for t in S.drawn_texts(ax)
    ]
    actual_fonts += [
        float(t.get_fontsize()) for t in fig.texts if t.get_visible() and t.get_text()
    ]
    nominal_min = min(actual_fonts)
    assert nominal_min * 6.5 / fig.get_figwidth() >= 7, nominal_min
    approved_labels = {"Protein association with\npathology-adjusted cognition (r)"}
    normal = S.long_axis_labels

    def labels(figure):
        problems = normal(figure)
        for i, ax in enumerate(figure.axes):
            if ax.get_ylabel() in approved_labels:
                problems = [p for p in problems if not p.startswith(f"ax{i} ylabel ")]
        return problems

    S.OUT = out
    S.long_axis_labels = labels
    overlaps = S.no_text_overlaps(fig)
    try:
        paths = S.write(fig, f"figure{number}")
    finally:
        S.long_axis_labels = normal
    record = {
        "number": number,
        "caption": caption,
        "path": str(paths[0].relative_to(ROOT)),
        "svg_path": str(paths[1].relative_to(ROOT)),
        "sha256": sha(paths[0]),
        "svg_sha256": sha(paths[1]),
        "width_inches": float(fig.get_figwidth()),
        "height_inches": float(fig.get_figheight()),
        "minimum_font_pt_at_6p5in": nominal_min * 6.5 / fig.get_figwidth(),
        "panel_source_data": panel_data,
        "text_overlap_probe": overlaps,
        "numeric_strings": sorted(
            {
                str(round(float(v), 4))
                for p in panel_data.values()
                for v in p.get("reported_estimates", [])
            }
        ),
    }
    (out / f"figure{number}.caption.txt").write_text(caption + "\n")
    dump(out / f"figure{number}.data.json", record)
    RECORDS.append(record)


def gene_sources(out):
    consensus = rows(CONSENSUS)
    frozen = rows(FROZEN)
    all_by_pair = {(r["cell_type"], r["gene"]): r for r in consensus}
    frozen_set = {(r["cell_type"], r["gene"]) for r in frozen}
    assert len(consensus) == len(all_by_pair) == 148335
    assert len(frozen) == len(frozen_set) == 910
    assert frozen_set == {
        k for k, r in all_by_pair.items() if float(r["rra_q_storey"]) < 0.1
    }
    dump(out / "frozen_candidate_roster.json", frozen)
    means = {
        (r["cell_type"], r["gene"]): r
        for r in rows(f"{FIT}/interaction_term_de/per_ct_gene.csv")
    }
    table = {
        (r["cell_type"], r["gene"]): r
        for r in rows(
            "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv"
        )
    }
    selected = {(ct, gene): means[(ct, gene)] for ct in NEURONS for gene in GENES}
    for key, r in selected.items():
        assert int(r["n_used"]) == 516
        for col, value in r.items():
            field = "interaction_term_de__" + col
            if field in table[key]:
                assert value == table[key][field], (key, field)
    report = {
        "full_family_n": len(consensus),
        "frozen_candidate_n": len(frozen),
        "selection": "Three gene examples chosen for a synaptic-signalling/transcription contrast; all seven supported neuronal populations displayed for each.",
        "chosen_genes": GENES,
        "population_order": NEURONS,
        "candidate_rows": [
            r
            for r in frozen
            if r["gene"] in {"SHISA6", "HES4", "GRM8", "ITGB5", "ACVR1", "RTP5"}
        ],
        "primary_literature": [
            {
                "gene": "SHISA6",
                "url": "https://www.nature.com/articles/ncomms10682",
                "doi": "10.1038/ncomms10682",
                "role": "Retained anchor; AMPAR trafficking/desensitization mechanism in hippocampal/heterologous systems motivates a synaptic-information hypothesis, not a demonstrated human MGE mechanism.",
            },
            {
                "gene": "HES4",
                "url": "https://onlinelibrary.wiley.com/doi/full/10.1111/acel.13989",
                "doi": "10.1111/acel.13989",
                "role": "Retained contrasting anchor; human AD transcription and Drosophila dpn experiments are predominantly glial, so the CT/6b association is a hypothesis rather than inferred neuronal function.",
            },
            {
                "gene": "GRM8",
                "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11293446/",
                "doi": "10.1523/JNEUROSCI.0119-24.2024",
                "role": "Selected third example; functional receptor/circuit experiments motivate glutamatergic signalling questions. Mouse TRN/PV results do not establish the observed human CGE association's mechanism.",
            },
            {
                "gene": "ITGB5",
                "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10840702/",
                "role": "Considered; direct irisin/Aβ evidence involves astrocytic 3D culture, so not promoted as an adult MGE synaptic mechanism solely for a small q.",
            },
            {
                "gene": "ACVR1",
                "url": "https://pubmed.ncbi.nlm.nih.gov/23595735/",
                "role": "Considered; developmental dentate BMP biology is less directly aligned with adult CT/6b cognition. Retained complete evidence in Table S2.",
            },
        ],
        "self_critique": "This is an illustrative literature-informed roster, not an exhaustive functional ranking. The frozen family contains many other supported pairs; HES4's glial literature and GRM8's mouse circuit specificity limit mechanistic interpretation.",
    }
    dump(out / "gene_selection.json", report)
    return selected


def expression_inputs(selected, out):
    frame = pd.read_parquet(tracked("cache/metadata_cohort_filtered.parquet"))
    meta = pd.read_csv(tracked("data/metadata_ROSMAP/metadata.csv"), low_memory=False)
    meta["ROSMAP_IndividualID"] = meta["ROSMAP_IndividualID"].astype(str)
    meta = meta.set_index("ROSMAP_IndividualID")
    ids = frame["ROSMAP_IndividualID"].astype(str).tolist()
    assert len(ids) == len(set(ids)) == 516
    for col in ["gpath", "cogn_global"]:
        assert np.array_equal(
            frame[col].to_numpy(float), meta.loc[ids, col].to_numpy(float)
        )
    components = js("outputs/canonical/interpretability/loco_donor_component_map.json")[
        "assign"
    ]
    names = list(
        map(str, np.load(tracked("data/precomputed/gene_names.npy"), allow_pickle=True))
    )
    assert len(names) == len(set(names)) == 4785
    keys = list(selected)
    idx = [(list(CELL_TYPE_ORDER).index(ct), names.index(g)) for ct, g in keys]
    X = np.empty((516, len(keys)))
    masks = np.empty_like(X, dtype=bool)
    for i, sid in enumerate(ids):
        path = ROOT / "data/precomputed" / f"{sid}.pt"
        stat = path.stat()
        d = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
        assert d["pseudobulk"].shape == (31, 4785)
        assert list(d["cell_type_order"]) == list(CELL_TYPE_ORDER), sid
        entries = []
        for j, (cti, gi) in enumerate(idx):
            X[i, j] = float(d["pseudobulk"][cti, gi])
            masks[i, j] = bool(d["cell_type_mask"][cti])
            assert np.isfinite(X[i, j])
            if not masks[i, j]:
                assert X[i, j] == 0
            entries.append([cti, gi, X[i, j], bool(masks[i, j])])
        SLICES[str(path.relative_to(ROOT))] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "selected_entries": entries,
            "selected_entries_sha256": hashlib.sha256(
                json.dumps(entries).encode()
            ).hexdigest(),
        }
    for fold in range(5):
        d = np.load(
            tracked(f"data/canonical/tabpfn_outer_fold{fold}.npz"), allow_pickle=True
        )
        assert np.array_equal(
            d["y_true"],
            meta.loc[list(map(str, d["val_subject_ids"])), "cogn_global"].to_numpy(
                np.float32
            ),
        )
    obs = []
    for ct, gene in ANCHORS:
        j = keys.index((ct, gene))
        for i, sid in enumerate(ids):
            obs.append(
                {
                    "donor": sid,
                    "cell_type": ct,
                    "gene": gene,
                    "expression": X[i, j],
                    "present": bool(masks[i, j]),
                    "source": components[sid],
                    "pathology": float(frame.iloc[i]["gpath"]),
                    "cognition": float(frame.iloc[i]["cogn_global"]),
                }
            )
    scaled = []
    for j, key in enumerate(keys):
        r = selected[key]
        sd = float(np.std(X[:, j], ddof=1))
        assert sd > 0
        scaled.append(
            {
                "cell_type": key[0],
                "gene": key[1],
                "n": 516,
                "n_population_input": int(masks[:, j].sum()),
                "expression_sd_ddof1": sd,
                "beta": float(r["beta_interaction"]),
                "scaled_beta": float(r["beta_interaction"]) * sd,
                "scaled_ci95": [
                    float(r[c]) * sd
                    for c in ["beta_interaction_ci_lo_95", "beta_interaction_ci_hi_95"]
                ],
                "q_storey": float(r["q_storey"]),
                "original_row": r,
            }
        )
    dump(out / "gene_observations.private.json", obs)
    dump(out / "gene_interaction_display.json", scaled)
    CHECKS["genes"] = {
        "n_donors": 516,
        "n_scaled_pairs": len(scaled),
        "raw_target_matches_all5_canonical_caches": True,
        "no_input_anchor_counts": {
            g: sum(not r["present"] for r in obs if r["gene"] == g) for _, g in ANCHORS
        },
    }
    return obs, scaled


def figure2(obs, scaled, out):
    fig = plt.figure(figsize=(7.25, 8.85))
    header(fig, "A", 0.17, 0.12, "Cellular information used by ResDec-MHE")
    header(fig, "B", 3.78, 0.12, "Expression, pathology and cognition")
    src = "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
    d = js(src)["strata"]["all_donors"]
    original = js("outputs/canonical/interpretability/loco_reporting_table.json")[
        "per_cell_type"
    ]
    reports = {r["cell_type"]: r for r in original}
    cells = sorted(
        [c for c, r in reports.items() if r.get("loco_mean_5seeds") is not None],
        key=lambda c: -reports[c]["loco_mean_5seeds"],
    )
    floor = js(
        "outputs/canonical/interpretability/moderation_abundance_floor_report.json"
    )
    roster = list(floor["floor"]["n_sig_rra_q"]["per_cell_type"])
    roster += list(floor["floor"]["n_sig_rra_q"].get("deep_projection_populations", {}))
    cells = [c for c in cells if c in roster]
    assert len(cells) == 16
    vals = np.array(
        [
            [d["delta_r2_canonical_minus_occluded"][k][c] for k in RUN_KEYS]
            for c in cells
        ]
    )
    means = np.array([reports[c]["loco_mean_5seeds"] for c in cells])
    assert np.allclose(vals.mean(1), means, atol=1e-12, rtol=0)
    cost = S.place(fig, 1.67, 0.66, 1.73, 3.19)
    for j, (colour, marker) in enumerate(zip(RUN_COLOURS, RUN_MARKERS)):
        cost.scatter(
            vals[:, j],
            np.arange(16) + (j - 2) * 0.105,
            s=17,
            marker=marker,
            color=colour,
            edgecolor="white",
            linewidth=0.25,
        )
    cost.plot(means, np.arange(16), "|", color=S.C["ink"], ms=8, mew=1.2)
    cost.set_yticks(
        range(16), [S.short(c).replace(" population", "") for c in cells], fontsize=8.5
    )
    cost.set_ylim(15.7, -0.7)
    cost.set_xlabel(r"Expression-zeroing $R^2$ loss", fontsize=9)
    cost.axvline(0, color=S.C["field"], lw=0.7)
    span = float(np.ptp(vals))
    cost.set_xlim(vals.min() - span * 0.1, vals.max() + span * 0.1)
    S.grid(cost, "x")
    heat = S.place(fig, 5.14, 0.66, 1.77, 2.91)
    matrix = np.array(
        [
            [
                next(
                    r["scaled_beta"]
                    for r in scaled
                    if r["cell_type"] == ct and r["gene"] == g
                )
                for g in GENES
            ]
            for ct in NEURONS
        ]
    )
    maximum = float(np.max(np.abs(matrix)))
    im = heat.imshow(
        matrix,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum),
        aspect="auto",
        interpolation="none",
    )
    heat.set_yticks(range(7), [S.short(c) for c in NEURONS], fontsize=8.5)
    heat.set_xticks(range(3), GENES, fontstyle="italic", fontsize=9.5)
    for i, ct in enumerate(NEURONS):
        for j, gene in enumerate(GENES):
            r = next(x for x in scaled if x["cell_type"] == ct and x["gene"] == gene)
            colour = "white" if abs(r["scaled_beta"]) > 0.65 * maximum else "black"
            heat.text(
                j,
                i,
                "+" if r["scaled_beta"] > 0 else "−",
                color=colour,
                ha="center",
                va="center",
                fontsize=12,
            )
            heat.plot(
                j + 0.31,
                i - 0.26,
                "o",
                ms=3.5,
                mfc=colour if r["q_storey"] < 0.1 else "none",
                mec=colour,
                mew=0.8,
            )
    cax = S.place(fig, 5.15, 3.95, 1.76, 0.14)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Slope change per 1 SD expression", fontsize=9)
    cb.set_ticks([-maximum, 0, maximum])
    cb.ax.set_xticklabels([f"−{maximum:.2f}", "0", f"+{maximum:.2f}"], fontsize=8.5)
    legend(
        fig,
        0.70,
        4.33,
        6.18,
        0.55,
        [
            handle(f"Run {chr(65 + j)}", c, m)
            for j, (c, m) in enumerate(zip(RUN_COLOURS, RUN_MARKERS))
        ]
        + [handle("Stored mean", S.C["ink"], "|")],
        ncol=3,
        fontsize=8.5,
    )
    legend(
        fig,
        4.19,
        4.72,
        2.72,
        0.50,
        [handle("Mean-model q < 0.10"), handle("Other mean-model q", hollow=True)],
        fontsize=8.5,
    )
    text(fig, 0.76, 4.96, "n=516", fontsize=9)
    header(fig, "C", 0.17, 5.33, r"$\it{SHISA6}$ · MGE interneurons")
    header(fig, "D", 3.82, 5.33, r"$\it{HES4}$ · Deep-layer CT/6b")
    for k, (ct, gene) in enumerate(ANCHORS):
        data = [r for r in obs if r["cell_type"] == ct and r["gene"] == gene]
        ax = S.place(
            fig, 0.76 if k == 0 else 4.20, 5.82, 2.42 if k == 0 else 2.33, 2.11
        )
        norm = Normalize(0, max(r["expression"] for r in data))
        for source, marker in SOURCE_MARKERS.items():
            for present in [True, False]:
                part = [
                    r for r in data if r["source"] == source and r["present"] == present
                ]
                ax.scatter(
                    [r["pathology"] for r in part],
                    [r["cognition"] for r in part],
                    c=[r["expression"] for r in part] if present else None,
                    cmap="cividis" if present else None,
                    norm=norm if present else None,
                    marker=marker,
                    s=13,
                    linewidth=0.6,
                    facecolors=None if present else "none",
                    edgecolors="none" if present else S.C["ink"],
                    alpha=0.73,
                )
        ax.set_xlabel("Global pathology")
        ax.set_ylabel("Global cognition" if k == 0 else "")
        if k:
            ax.set_yticklabels([])
        S.grid(ax)
        cax = S.place(fig, 3.30 if k == 0 else 6.62, 5.85, 0.10, 2.03)
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap="cividis"), cax=cax
        )
        cb.set_label(f"{gene} expression", fontsize=8.5, labelpad=2)
        cb.ax.tick_params(labelsize=8.5)
    legend(
        fig,
        0.73,
        8.45,
        6.13,
        0.32,
        [handle(SOURCE_NAMES[s], marker=m) for s, m in SOURCE_MARKERS.items()]
        + [handle("No population input", hollow=True)],
        ncol=2,
        fontsize=8.5,
    )
    caption = "Figure 2 | Cellular and gene relationships with cognition and pathology. A) Stored raw-cognition composite R² loss after prediction-time expression zeroing, with TabPFN held fixed. Sixteen populations and five technical initializations share the same 516 donors and folds. Runs A–E correspond to seeds 42, 21, 67, 426 and 2000; black ticks mark their stored means. Negative losses indicate improved prediction after zeroing. B) One mean-model estimand, the expression×global-pathology coefficient in a cognition-outcome regression. Each coefficient is multiplied by that population/gene's sample expression SD across all 516 fitted donors, including recorded zero/input-mask entries. Shading shows the resulting pathology-slope change for one-SD higher expression; signs redundantly decode direction. Filled circles mark this method's global Storey q below 0.10; open circles mark other q values. Stored HC3 intervals are rescaled identically in the display sidecar; original estimates, intervals and all constituent procedures remain in Table S2. Genes illustrate synaptic-signalling and transcriptional hypotheses; all seven supported neuronal populations are shown. C–D) Measured raw pathology and cognitive-composite observations for the same 516 donors, coloured by exact SHISA6/MGE and HES4/CT–6b mean log-normalized expression. Circles, squares and triangles distinguish source components; hollow marks identify no recorded population input. Gene colour scales are separate. No adjusted curves are drawn. IT, intratelencephalic; CT, corticothalamic; NP, near-projecting; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence."
    save(
        fig,
        2,
        caption,
        {
            "A": {
                "sources": [
                    src,
                    "outputs/canonical/interpretability/loco_reporting_table.json",
                ],
                "fields": [
                    "strata.all_donors.delta_r2_canonical_minus_occluded",
                    "per_cell_type.loco_mean_5seeds",
                ],
                "population_order": cells,
                "values": vals.tolist(),
                "means": means.tolist(),
                "unit": "same516donors;5technicalruns",
                "reported_estimates": means.tolist(),
            },
            "B": {
                "sources": [
                    f"{FIT}/interaction_term_de/per_ct_gene.csv",
                    "data/precomputed/<donor>.pt",
                ],
                "field": "beta_interaction × sample SD(pseudobulk expression,ddof1)",
                "records": scaled,
                "range": [float(matrix.min()), float(matrix.max())],
                "clipping": False,
                "unit": "gene by population;all516fitdonors",
            },
            "C": {
                "sources": [
                    "cache/metadata_cohort_filtered.parquet",
                    "data/precomputed/<donor>.pt",
                ],
                "fields": [
                    "gpath",
                    "cogn_global",
                    "pseudobulk[MGE,SHISA6]",
                    "cell_type_mask",
                ],
                "n": 516,
                "unit": "donor",
                "data": "gene_observations.private.json",
            },
            "D": {
                "sources": [
                    "cache/metadata_cohort_filtered.parquet",
                    "data/precomputed/<donor>.pt",
                ],
                "fields": [
                    "gpath",
                    "cogn_global",
                    "pseudobulk[CT6b,HES4]",
                    "cell_type_mask",
                ],
                "n": 516,
                "unit": "donor",
                "data": "gene_observations.private.json",
            },
        },
        out,
    )


def marker_group(row, gene):
    for family in ["target_markers", "negative_markers", "context_markers"]:
        if gene in row[family]:
            return row[family][gene]
    raise KeyError(gene)


def figure3(out):
    path = "outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component_per_donor.npz"
    with np.load(tracked(path), allow_pickle=True) as z:
        data = {k: z[k].copy() for k in z.files}
    assert len(set(map(str, data["donor"]))) == len(data["donor"]) == 437
    counts = Counter(map(str, data["component"]))
    assert counts == Counter({"dlpfc_only": 327, "multiregion_only": 70, "both": 40})
    reference = js(
        "outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component.json"
    )
    for component in SOURCE_MARKERS:
        keep = data["component"] == component
        for gene in MARKERS:
            if gene == "CSF1R":
                continue
            rec = marker_group(reference["by_component"][component], gene)
            assert (
                float(np.mean(data["rank_" + gene][keep] == 1)) == rec["share_rank_1"]
            )
    fig = plt.figure(figsize=(7.25, 8.90))
    header(fig, "A", 0.15, 0.10, "SST/NPY/NOS1 population profiles")
    maximum = max(float(data["value_" + g].max()) for g in MARKERS)
    rng = np.random.default_rng(42)
    marker_snapshot = {}
    for j, component in enumerate(SOURCE_MARKERS):
        ax = S.place(fig, 0.81 + 2.10 * j, 0.81, 1.88, 2.05)
        keep = data["component"] == component
        medians = []
        for i, gene in enumerate(MARKERS):
            values = data["value_" + gene][keep]
            jitter = rng.uniform(-0.24, 0.24, len(values))
            ax.scatter(
                values, i + jitter, color=S.C["field"], s=5, alpha=0.35, linewidths=0
            )
            medians.append(float(np.median(values)))
            marker_snapshot[component + "/" + gene] = {
                "values": values.tolist(),
                "median": medians[-1],
            }
        ax.plot(medians, range(11), "|", color=S.C["ink"], ms=8, mew=1.4)
        ax.set_xlim(-0.12, maximum + 0.12)
        ax.set_ylim(10.7, -0.7)
        ax.set_xticks([0, 2, 4])
        ax.set_xlabel("Log-normalized expression", fontsize=9)
        ax.set_yticks(
            range(11), MARKERS if j == 0 else [], fontstyle="italic", fontsize=9
        )
        S.grid(ax, "x")
        text(
            fig,
            0.83 + 2.10 * j,
            0.51,
            f"{SOURCE_NAMES[component]} · n={counts[component]}",
            fontsize=9,
        )
    legend(
        fig,
        0.80,
        3.20,
        5.9,
        0.29,
        [handle("Donor measurement", S.C["field"]), handle("Median", marker="|")],
        ncol=2,
        fontsize=9,
    )
    header(fig, "B", 0.15, 3.57, "Original SST/NPY/NOS1 cell-class annotations")
    native_src = "outputs/canonical/interpretability/native_class_crosswalk.json"
    native = js(native_src)["per_cell_type"]["Splatter"]
    groups = {
        "DLPFC": [["Neuronal"], ["Glia", "Immune"], ["Vascular Niche"]],
        "multiregion": [["Exc", "Inh"], ["Ast", "Oli", "OPC", "Mic_Immune"], ["Vasc"]],
    }
    native_values = []
    mix = S.place(fig, 1.57, 4.03, 5.36, 0.53)
    colours = [S.C["neuron"], S.C["glia"], S.C["other"]]
    for i, component in enumerate(groups):
        rec = native[component]
        fractions = [
            sum(rec["shares"].get(label, 0) for label in group)
            for group in groups[component]
        ]
        assert abs(sum(fractions) - 1) < 1e-12
        left = 0
        for value, colour, hatch in zip(fractions, colours, ["", "///", "..."]):
            mix.barh(
                i,
                value,
                left=left,
                height=0.65,
                color=colour,
                hatch=hatch,
                edgecolor=S.C["ink"],
                linewidth=0.4,
            )
            left += value
        native_values.append(
            {
                "component": component,
                "n_nuclei": rec["n_cells"],
                "fractions": fractions,
                "native_shares": rec["shares"],
            }
        )
    mix.set_xlim(0, 1)
    mix.set_xticks([0, 0.5, 1])
    mix.set_yticks([0, 1], ["DLPFC · n=912", "Multiregion · n=17715"], fontsize=9)
    mix.invert_yaxis()
    mix.set_xlabel("Fraction of assigned nuclei", fontsize=9)
    legend(
        fig,
        1.28,
        4.97,
        5.65,
        0.27,
        [
            Patch(facecolor=c, hatch=h, edgecolor=S.C["ink"], label=l)
            for c, h, l in zip(
                colours, ["", "///", "..."], ["Neuronal", "Glial/immune", "Vascular"]
            )
        ],
        ncol=3,
        fontsize=9,
    )
    header(fig, "C", 0.15, 5.47, "Marker identity across SEA-AD regions")
    header(fig, "D", 3.92, 5.47, "Regional gene relationships")
    across_src = (
        "outputs/canonical/interpretability/marker_identity_across_cohorts.json"
    )
    across = js(across_src)["seaad_by_region"]
    genes = ["SST", "NPY", "NOS1", "GAD1", "PLP1"]
    marker_rosters = {
        region: {gene: marker_group(across[region], gene)["n"] for gene in genes}
        for region in REGIONS
    }
    assert all(
        all(n == across[region]["n_donors_scored"] for n in by_gene.values())
        for region, by_gene in marker_rosters.items()
    )
    heat = S.place(fig, 1.37, 5.98, 1.96, 2.18)
    vals = np.array(
        [
            [marker_group(across[r], gene)["share_rank_1"] for gene in genes]
            for r in REGIONS
        ]
    )
    im = heat.imshow(
        vals, cmap="cividis", vmin=0, vmax=1, aspect="auto", interpolation="none"
    )
    heat.set_xticks(
        range(5), genes, rotation=45, ha="right", fontstyle="italic", fontsize=9
    )
    heat.set_yticks(
        range(10),
        [f"{r} · n={across[r]['n_donors_scored']}" for r in REGIONS],
        fontsize=8.8,
    )
    cax = S.place(fig, 3.49, 5.98, 0.11, 2.18)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.set_label("Leading fraction", fontsize=8.5, labelpad=1)
    focal = [
        ("MGE interneuron", "SHISA6"),
        ("Deep-layer corticothalamic and 6b", "HES4"),
        ("CGE interneuron", "GRM8"),
    ]
    forest = js("outputs/replication/seaad_copath/forest_data.json")
    stored = {(r["cell_type"], r["gene"]): r for r in forest["pairs"]}
    pools = {
        r: js(f"outputs/replication/seaad_copath/pooling_{r}.json")
        for r in ["DFC", "MTG", "MEC"]
    }
    gene_records = []
    reg = S.place(fig, 4.64, 5.98, 2.30, 2.18)
    cohort_style = [
        ("ROSMAP", "#222222", "o"),
        ("DFC", "#0072B2", "s"),
        ("MTG", "#E69F00", "^"),
        ("MEC", "#7B3294", "D"),
    ]
    for i, key in enumerate(focal):
        f = stored[key]
        for j, (cohort, colour, marker) in enumerate(cohort_style):
            if cohort == "ROSMAP":
                beta, se = f["rosmap_beta"], f["rosmap_se"]
                n = 516
            else:
                p = pools[cohort]
                assert (p["rosmap_outcome"], p["seaad_outcome"]) == (
                    "cogn_global",
                    "harmonized_composite_copath",
                )
                row = next(r for r in p["pairs"] if (r["cell_type"], r["gene"]) == key)
                beta, se, n = row["seaad_beta"], row["seaad_se"], row["seaad_n_used"]
                assert (beta, se) == (
                    f["regions"][cohort]["seaad_beta"],
                    f["regions"][cohort]["seaad_se"],
                )
                assert (
                    row["rosmap_beta"] == f["rosmap_beta"]
                    and row["rosmap_n_used"] == 516
                )
            y = i + (j - 1.5) * 0.14
            reg.plot([beta - se, beta + se], [y, y], color=colour, lw=1)
            reg.plot(beta, y, marker, color=colour, ms=4.5)
            gene_records.append(
                {
                    "cell_type": key[0],
                    "gene": key[1],
                    "cohort": cohort,
                    "beta": beta,
                    "hc3_se": se,
                    "n": n,
                }
            )
    reg.axvline(0, color=S.C["field"], lw=0.7)
    reg.set_ylim(2.48, -0.52)
    reg.set_yticks(
        range(3),
        [
            r"$\it{SHISA6}$" + "\nMGE",
            r"$\it{HES4}$" + "\nCT/6b",
            r"$\it{GRM8}$" + "\nCGE",
        ],
        fontsize=9,
    )
    reg.set_xlabel("Standardized interaction β", fontsize=9)
    S.grid(reg, "x")
    legend(
        fig,
        4.17,
        8.48,
        2.79,
        0.37,
        [handle(c, col, m, line=True) for c, col, m in cohort_style],
        ncol=2,
        fontsize=8.5,
    )
    caption = "Figure 3 | Molecular identity across sources and brain regions. A) Each grey point is one donor's measured mean expression in the mapped SST/NPY/NOS1 population; black ticks show medians. Eleven markers are shown for 327 DLPFC-only, 70 multiregion-only and 40 overlapping-component donors. Zero values remain visible. Donor-profile co-occurrence is distinct from single-nucleus co-expression. B) Native annotations of nuclei assigned to that shared population, grouped into neuronal, glial/immune and vascular classes. Colour and hatching identify classes; the two resource components use their original full-precision shares, without renormalization. Counts refer to nuclei, independently of A's donor counts. C) The fraction of eligible donors whose mapped population has the highest expression of each marker among their present populations, in ten SEA-AD regions. Each row names its scoring donors; overlapping regional samples remain separate. D) Unpooled stored mean expression×pathology interaction coefficients for SHISA6/MGE, HES4/CT–6b and GRM8/CGE. Points identify ROSMAP and three SEA-AD regions; bars span one stored HC3 standard error. Cognition, pathology and expression were independently standardized within each cohort. ROSMAP used raw global cognition and global pathology; SEA-AD used co-pathology-adjusted harmonized cognition and neuropathological global-pathology mirror. Fits used 516 ROSMAP and 77/81/78 DFC/MTG/MEC donors. No other region's gene coefficient is implied. DFC, dorsolateral frontal; MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual; CT, corticothalamic; CGE/MGE, caudal/medial ganglionic eminence."
    save(
        fig,
        3,
        caption,
        {
            "A": {
                "sources": [path],
                "fields": ["value_*", "donor", "component"],
                "marker_order": MARKERS,
                "records": marker_snapshot,
                "component_n": dict(counts),
                "unit": "donor",
                "jitter": "seed42;±.24verticalplottingunits",
                "statistical_intervals": None,
            },
            "B": {
                "sources": [native_src],
                "field": "per_cell_type.Splatter.<component>.shares",
                "records": native_values,
                "unit": "assigned input nuclei by resource component",
                "group_mapping": groups,
            },
            "C": {
                "sources": [across_src],
                "fields": [
                    "seaad_by_region.<region>.*_markers.<gene>.share_rank_1",
                    "n_donors_scored",
                ],
                "regions": REGIONS,
                "markers": genes,
                "values": vals.tolist(),
                "unit": "eligible donor within region",
                "n": {r: across[r]["n_donors_scored"] for r in REGIONS},
                "per_marker_n_verified": marker_rosters,
            },
            "D": {
                "sources": [
                    "outputs/replication/seaad_copath/forest_data.json",
                    *[
                        f"outputs/replication/seaad_copath/pooling_{r}.json"
                        for r in ["DFC", "MTG", "MEC"]
                    ],
                ],
                "fields": [
                    "pairs.*.rosmap_beta/rosmap_se",
                    "pairs.*.seaad_beta/seaad_se/seaad_n_used",
                ],
                "records": gene_records,
                "cohort_colour_shape_key": cohort_style,
                "interval": "±1storedHC3SE;not95%CI",
                "targets": {
                    "ROSMAP": "cogn_global×gpath",
                    "SEA-AD": "harmonized_composite_copath×neuropath_gpath_mirror",
                },
                "reported_estimates": [r["beta"] for r in gene_records],
            },
        },
        out,
    )
    CHECKS["markers"] = {
        "donors_unique": 437,
        "component_n": dict(counts),
        "source_leadership_reproduces": True,
        "all10regional_marker_records": True,
    }


def vgf_observations(out):
    cache = "outputs/canonical/cogn_residual/copath_all/cache"
    splits = js("outputs/splits.json")["folds"]
    folds = []
    for f in range(5):
        with np.load(
            tracked(f"{cache}/residual_target_fold{f}.npz"), allow_pickle=True
        ) as z:
            folds.append({k: z[k].copy() for k in z.files})
    ids = list(map(str, folds[0]["subject_ids"]))
    assert len(ids) == len(set(ids)) == 516
    pos = {s: i for i, s in enumerate(ids)}
    target = np.full(516, np.nan)
    fold_ids = np.full(516, -1, dtype=int)
    for f, (z, spec) in enumerate(zip(folds, splits)):
        assert list(map(str, z["subject_ids"])) == ids
        for sid in map(str, spec["val"]):
            i = pos[sid]
            assert fold_ids[i] == -1
            target[i] = float(z["target"][i])
            fold_ids[i] = f
    assert np.isfinite(target).all() and (fold_ids >= 0).all()
    base = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
    clinical = pd.read_csv(
        tracked(base / "metadata/synapse_canonical/ROSMAP_clinical.csv"),
        low_memory=False,
    )
    p2i = {
        int(p): str(s)
        for p, s in zip(clinical["projid"], clinical["individualID"].astype(str))
        if pd.notna(p) and str(s) != "nan"
    }
    sr = pd.read_csv(
        tracked(base / "brain_proteomics_srm/srm_data_1226.txt"),
        sep="\t",
        low_memory=False,
    )
    sr = sr[sr["isControl"] != True].copy()
    sr["ID"] = sr["subject.id"].map(
        lambda v: p2i.get(int(float(v))) if pd.notna(v) else None
    )
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    meta = pd.read_csv(tracked("data/metadata_ROSMAP/metadata.csv"), low_memory=False)
    meta["ROSMAP_IndividualID"] = meta["ROSMAP_IndividualID"].astype(str)
    meta = meta.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    donor_ids = [
        s
        for s in sr.index
        if s in pos and np.isfinite(target[pos[s]]) and s in meta.index
    ]
    assert len(donor_ids) == len(set(donor_ids)) == 487
    observed = [
        {
            "donor": s,
            "vgf": float(sr.loc[s, "VGF"]),
            "pathology_adjusted_cognition": target[pos[s]],
            "fold": int(fold_ids[pos[s]]),
            "raw_cognition": float(meta.loc[s, "cogn_global"]),
            "pathology": float(meta.loc[s, "gpath"]),
        }
        for s in donor_ids
    ]
    assert all(
        np.isfinite(
            [
                r[k]
                for k in [
                    "vgf",
                    "pathology_adjusted_cognition",
                    "raw_cognition",
                    "pathology",
                ]
            ]
        ).all()
        for r in observed
    )
    artifact = js("outputs/canonical/modalities_snapshot/vgf_attack.json")["vgf"]
    readback = {}
    for col, field in [
        ("pathology_adjusted_cognition", "r_residual"),
        ("raw_cognition", "r_cognition"),
        ("pathology", "r_gpath"),
    ]:
        reconstructed = float(
            np.corrcoef([r["vgf"] for r in observed], [r[col] for r in observed])[0, 1]
        )
        assert round(reconstructed, 4) == artifact[field]
        readback[field] = {
            "stored": artifact[field],
            "reconstructed_join_check": reconstructed,
        }
    CHECKS["vgf"] = {
        "n": 487,
        "all5targets_assembled_by_original_val_donors": True,
        "source_estimate_join_readback": readback,
    }
    dump(out / "vgf_observations.private.json", observed)
    return observed


def figure5(out):
    joined_src = "outputs/canonical/modalities_snapshot/readable_vs_relevant.json"
    joined = js(joined_src)
    scan_src = "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
    scan = js(scan_src)
    primary = {r["protein"]: r for r in scan["rows"]}
    points = joined["per_protein"]
    assert (
        len(points) == len(primary) == 67
        and joined["axis_overlap_donors"] == 0
        and scan["sex_adjusted"]
    )
    for r in points:
        p = primary[r["protein"]]
        assert (r["readability_r"], r["readability_q_BH"], r["readability_n"]) == (
            p["r"],
            p["q_BH"],
            p["n_heldout"],
        )
        assert r["is_exp171_hit"] == (p["q_BH"] < 0.05)
    assert sum(r["is_exp171_hit"] for r in points) == 10
    observed = vgf_observations(out)
    fig = plt.figure(figsize=(7.25, 8.6))
    header(fig, "A", 0.15, 0.12, "Serum-accessible brain proteins and cognition")
    ax = S.place(fig, 0.94, 0.72, 5.97, 3.16)
    blue = "#0072B2"
    for supported in [False, True]:
        subset = [r for r in points if r["is_exp171_hit"] == supported]
        ax.scatter(
            [r["readability_r"] for r in subset],
            [r["relevance_r"] for r in subset],
            s=34,
            facecolor=blue if supported else "white",
            edgecolor=blue if supported else S.C["field"],
            lw=0.8,
        )
    ax.axhline(0, color=S.C["field"], lw=0.7)
    ax.axvline(0, color=S.C["field"], lw=0.7)
    ax.set_xlim(-0.13, 0.315)
    ax.set_ylim(-0.27, 0.315)
    ax.set_xlabel("Serum→brain protein prediction (r)")
    ax.set_ylabel("Protein association with\npathology-adjusted cognition (r)")
    S.grid(ax)
    label_positions = {
        "VGF": (0.219, 0.289),
        "SYT12": (0.269, 0.206),
        "SYN1": (0.224, -0.094),
        "SYT1": (0.219, 0.084),
        "SV2B": (0.274, 0.024),
        "STX1A": (0.072, 0.147),
        "IGFBP5": (0.107, -0.240),
    }
    for r in points:
        if r["protein"] in label_positions:
            x, y = label_positions[r["protein"]]
            ax.annotate(
                r["protein"],
                xy=(r["readability_r"], r["relevance_r"]),
                xytext=(x, y),
                ha="left" if x >= r["readability_r"] else "right",
                fontsize=9.5,
                arrowprops={"arrowstyle": "-", "lw": 0.6, "color": S.C["field"]},
            )
    legend(
        fig,
        0.95,
        4.40,
        5.98,
        0.28,
        [
            handle("Serum-prediction q < 0.05", blue),
            handle("Other measured proteins", S.C["field"], hollow=True),
        ],
        ncol=2,
    )
    header(fig, "B", 0.15, 4.97, "Measured VGF variation in brain")
    donor = S.place(fig, 0.94, 5.52, 5.59, 2.12)
    cloud = donor.scatter(
        [r["vgf"] for r in observed],
        [r["pathology_adjusted_cognition"] for r in observed],
        c=[r["pathology"] for r in observed],
        cmap="cividis",
        s=17,
        linewidths=0,
        alpha=0.80,
    )
    donor.set_xlabel("VGF (log₂ relative abundance)")
    donor.set_ylabel("Pathology-adjusted cognition")
    S.grid(donor)
    cax = S.place(fig, 6.62, 5.55, 0.12, 2.08)
    cb = fig.colorbar(cloud, cax=cax)
    cb.set_label("Global pathology", fontsize=9, labelpad=2)
    text(
        fig,
        1.03,
        8.12,
        "n=487",
        fontsize=9,
    )
    caption = "Figure 5 | Serum-accessible brain proteins and cognitive relationships. A) All 67 measured SRM proteins. Horizontal positions are saved sex-adjusted Pearson correlations between serum-based predictions and measured brain proteins, scored outside the modelling cohort. Vertical positions are saved unadjusted correlations of measured proteins with cross-fitted co-pathology-adjusted cognition inside that cohort. The axes use disjoint donor sets. Serum-model fitting and scoring pools contained 250 and 195 donors; actual per-protein fitting/scoring counts range from 240–250/162–195. Cognitive-association counts range from 467–487. Filled blue points identify the ten proteins with serum-prediction Benjamini–Hochberg q below 0.05; open grey points retain the other proteins. Protein names are measured proteins, not gene-expression labels. VGF, SYT12, SYN1, SYT1 and SV2B are discussed examples; STX1A and IGFBP5 supply contrasting signed cognitive associations. Axis intervals were not exported by the original producer. B) Each point is one of 487 donors with measured brain VGF and the original out-of-fold pathology-adjusted cognitive target. The target is assembled from each donor's recorded validation-fold residual; no regression or prediction is recomputed. Colour identifies measured global pathology. These donor observations underlie the stored unadjusted protein/residual correlation of 0.2695, rather than the separately covariate-adjusted VGF coefficient. Raw SRM values are retained without transformation. Neither panel identifies a causal molecular pathway."
    save(
        fig,
        5,
        caption,
        {
            "A": {
                "sources": [joined_src, scan_src],
                "fields": [
                    "per_protein.readability_r/relevance_r/readability_q_BH/readability_n/relevance_n",
                    "rows.n_train/n_heldout",
                ],
                "records": [
                    {**r, "n_train": primary[r["protein"]]["n_train"]} for r in points
                ],
                "labelled": list(label_positions),
                "unit": "protein; disjoint donor sets",
                "uncertainty": "point estimates; no stored intervals",
                "reported_estimates": [
                    r[k] for r in points for k in ["readability_r", "relevance_r"]
                ],
            },
            "B": {
                "sources": [
                    "/host/milan/tank/Joon/__datasets/ROSMAP/brain_proteomics_srm/srm_data_1226.txt",
                    "outputs/canonical/cogn_residual/copath_all/cache/residual_target_fold{0..4}.npz",
                    "outputs/splits.json",
                    "data/metadata_ROSMAP/metadata.csv",
                    "outputs/canonical/modalities_snapshot/vgf_attack.json",
                ],
                "fields": ["VGF", "target", "subject_ids", "folds.val", "gpath"],
                "data": "vgf_observations.private.json",
                "n": 487,
                "unit": "donor",
                "reported_estimates": [0.2695],
                "no_fitted_curve": True,
            },
        },
        out,
    )
    CHECKS["proteins"] = {
        "n_proteins": 67,
        "n_q_supported": 10,
        "all67_primary_prediction_rows_exact": True,
        "x_y_roster_overlap": 0,
        "fit_range": [
            min(r["n_train"] for r in primary.values()),
            max(r["n_train"] for r in primary.values()),
        ],
    }


def finish(out):
    for name, digest in SOURCES.items():
        assert sha(ROOT / name if not Path(name).is_absolute() else name) == digest, (
            name
        )
    for name, r in SLICES.items():
        stat = (ROOT / name).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (r["size"], r["mtime_ns"]), name
    contract_path = out / "panel_contract.json"
    previous = json.loads(contract_path.read_text()) if contract_path.exists() else {}
    source_manifest_path = out / "source_manifest.json"

    def archive_manifest(path):
        digest = sha(path)
        archive = out / "render_sources" / f"{digest}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            assert sha(archive) == digest
        else:
            archive.write_bytes(path.read_bytes())
        return str(archive.relative_to(ROOT)), digest

    old_identity = (
        archive_manifest(source_manifest_path)
        if source_manifest_path.exists()
        else None
    )
    retained = {r["number"]: r for r in previous.get("main", [])}
    for record in retained.values():
        if "render_source_manifest" not in record:
            assert old_identity is not None, (
                "Existing plate lacks its render-time source record"
            )
            (
                record["render_source_manifest"],
                record["render_source_manifest_sha256"],
            ) = old_identity
    source_path = Path(__file__).resolve()
    dump(
        source_manifest_path,
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "script": str(source_path.relative_to(ROOT)),
            "script_sha256": sha(source_path),
            "full_file_sha256": SOURCES,
            "selected_tensor_slices": SLICES,
            "tensor_tracking_scope": "Selected pseudobulk/mask entries and original file size/mtime; unused nucleus storage is not included in a full-file hash claim.",
            "checks": CHECKS,
            "scientific_execution": "No model/fit/null/inference/new uncertainty; existing source rendering and deterministic display arithmetic only.",
        },
    )
    current_identity = archive_manifest(source_manifest_path)
    for record in RECORDS:
        record["render_source_manifest"], record["render_source_manifest_sha256"] = (
            current_identity
        )
        retained[record["number"]] = record
    for record in retained.values():
        assert sha(ROOT / record["path"]) == record["sha256"]
        assert sha(ROOT / record["svg_path"]) == record["svg_sha256"]
        dump(out / f"figure{record['number']}.data.json", record)
    contract = dict(previous)
    contract.update(
        {
            "main": sorted(retained.values(), key=lambda r: r["number"]),
            "source_manifest": str(source_manifest_path.relative_to(ROOT)),
            "source_manifest_scope": "Latest invocation; each plate retains its own immutable render-time source record",
            "render_source_manifests": {
                r["render_source_manifest"]: r["render_source_manifest_sha256"]
                for r in retained.values()
            },
            "output_dir": str(out.relative_to(ROOT)),
            "canonical_changes": False,
            "scope": "Candidate existing-data Figures 2/3/5; parent owns manuscript, supporting allocation and promotion.",
        }
    )
    dump(
        contract_path,
        contract,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--refresh-captions", action="store_true")
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=[2, 3, 5], default=[2, 3, 5]
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    assert out.is_relative_to(ROOT / ".scratchpad")
    out.mkdir(parents=True, exist_ok=True)
    if args.refresh_captions:
        refresh_captions(out)
        return
    for p in [
        "scripts/manuscript/figures/style.py",
        "scripts/resdec_mhe/resilience_ops/run_seaad_pooling.py",
        "scripts/connection/modalities/vgf_attack.py",
        "scripts/connection/modalities/readable_vs_relevant.py",
        "src/analysis/cohort_inference/interaction_term_de.py",
        "src/data/constants.py",
        "src/analysis/pseudobulk_io.py",
        "src/data/cohorts/rosmap.py",
        "scripts/audit/splatter_marker_identity_deployed.py",
        "scripts/audit/marker_identity_across_cohorts.py",
        "/host/milan/tank/Joon/__datasets/ROSMAP/brain_proteomics_srm/PROVENANCE.yaml",
        "scripts/manuscript/figures/source_metadata/rosmap_srm_provider_wiki497814.json",
    ]:
        tracked(p)
    style()
    if 2 in args.figures:
        selected = gene_sources(out)
        obs, scaled = expression_inputs(selected, out)
        figure2(obs, scaled, out)
    if 3 in args.figures:
        figure3(out)
    if 5 in args.figures:
        figure5(out)
    finish(out)


if __name__ == "__main__":
    main()
