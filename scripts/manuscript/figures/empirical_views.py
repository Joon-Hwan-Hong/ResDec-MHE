"""Stored donor, seed, gene and annotation displays for the manuscript portfolio."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import style as S

DISPLAY_DATA: dict = {}
SEED_KEYS = [
    "seed42", "__p5_canonical_seed21", "__p5_canonical_seed67",
    "__p5_canonical_seed426", "__p5_canonical_seed2000",
]
SEED_NAMES = ["42", "21", "67", "426", "2000"]
SEED_MARKERS = ["o", "s", "D", "^", "v"]
GENE_SOURCE = (
    "outputs/canonical/cogn_residual/resilience_operationalization/"
    "moderation_only_consensus/per_gene_consensus.csv"
)
GENE_TYPES = [
    "Deep-layer intratelencephalic", "MGE interneuron",
    "Deep-layer corticothalamic and 6b", "Upper-layer intratelencephalic",
    "CGE interneuron", "LAMP5-LHX6 and Chandelier", "Deep-layer near-projecting",
    "Splatter",
]
METHOD_COLUMNS = [
    "p_gcm_independence", "p_formal_mediation", "p_interaction_term_de",
    "p_quantile_regression",
]
NATIVE_GROUPS = {
    "DLPFC": {
        "neuronal": ["Neuronal"], "glial_immune": ["Glia", "Immune"],
        "vascular": ["Vascular Niche"],
    },
    "multiregion": {
        "neuronal": ["Exc", "Inh"],
        "glial_immune": ["Ast", "Oli", "OPC", "Mic_Immune"],
        "vascular": ["Vasc"],
    },
}


def handle(label, color=None, marker="o", line=False, open_marker=False, band=False, linestyle="-"):
    color = color or S.C["ink"]
    if band:
        return Patch(facecolor=color, edgecolor=S.C["field"], label=label)
    return Line2D(
        [], [], color=color, marker="" if line else marker,
        markerfacecolor="white" if open_marker else color, markersize=4,
        markeredgewidth=0.6, linewidth=1 if line else 0,
        linestyle=linestyle, label=label,
    )


def key(fig, x, top, width, height, handles, ncol=1, fontsize=7.5):
    """Draw a measured local legend in its reserved plate rectangle."""
    ax = S.place(fig, x, top, width, height)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    for i, h in enumerate(handles):
        row, column = divmod(i, ncol)
        xx, yy = column * width / ncol, height - 0.08 - row * 0.18
        if isinstance(h, Patch):
            ax.add_patch(Rectangle((xx + 0.02, yy - 0.04), 0.13, 0.08,
                                   facecolor=h.get_facecolor(), edgecolor=h.get_edgecolor(), lw=0.5))
        else:
            marker = h.get_marker()
            ax.plot([xx + 0.02, xx + 0.15], [yy, yy], color=h.get_color(),
                    lw=h.get_linewidth(), ls=h.get_linestyle())
            if marker:
                ax.plot(xx + 0.085, yy, marker, ms=h.get_markersize(),
                        mfc=h.get_markerfacecolor(), mec=h.get_color(), mew=0.6)
        ax.text(xx + 0.22, yy, h.get_label(), fontsize=fontsize, va="center")
    return ax


def class_handles():
    return [handle(label, S.C[c], S.MARKER[c]) for c, label in [
        ("lead", "SST/NPY/NOS1"), ("neuron", "Other neurons"),
        ("glia", "Glia"), ("other", "Other populations"),
    ]]


def npz(relative: str, track):
    track(S.ROOT / relative)
    with np.load(S.ROOT / relative, allow_pickle=True) as z:
        return {k: z[k].copy() for k in z.files}


def seaad_data(track):
    paths = [
        "outputs/replication/seaad/efficacy_transport/base/raw/ensemble.npz",
        "outputs/replication/seaad/efficacy_transport/full/raw/composite_faithful/ensemble.npz",
        "outputs/replication/seaad/efficacy_transport/base/negative_control/raw/ensemble.npz",
    ]
    arrays = [npz(p, track) for p in paths]
    for a in arrays:
        assert len(a["val_subject_ids"]) == 77
        assert np.array_equal(a["val_subject_ids"], arrays[0]["val_subject_ids"])
        assert np.array_equal(a["y_true"], arrays[0]["y_true"])
    DISPLAY_DATA["seaad_donor_predictions"] = {
        "sources": paths, "unit": "donor", "n": 77,
        "prediction_field": "y_tabpfn; full-arm file stores the composite in this legacy field",
        "same_ids_and_targets": True,
    }
    return arrays


def draw_donor_support(joint, ecdf, summary, track):
    arrays = seaad_data(track)
    base, full, shuffled = arrays
    joint.scatter(base["y_tabpfn"], full["y_tabpfn"], s=12, c=S.C["model"],
                  edgecolors="white", linewidths=0.25, alpha=0.8)
    joint.plot([-3.3, 0.6], [-3.3, 0.6], "--", color=S.C["field"], lw=0.7)
    joint.set_xlim(-3.3, 0.6)
    joint.set_ylim(-3.3, 0.6)
    assert all(np.min(a["y_tabpfn"]) >= -3.3 and np.max(a["y_tabpfn"]) <= 0.6
               for a in [base, full])
    joint.set_xticks([-3, -1, 0])
    joint.set_yticks([-3, -1, 0])
    joint.set_xlabel("TabPFN score")
    joint.set_ylabel("ResDec-MHE score")
    S.grid(joint)
    errors = {}
    for a, name, colour, ls in zip(
        [base, full, shuffled], ["TabPFN", "ResDec-MHE", "Shuffled base"],
        [S.C["tabpfn"], S.C["model"], S.C["field"]], ["-", "--", ":"],
    ):
        e = np.sort(a["y_tabpfn"] - a["y_true"])
        assert np.isfinite(e).all()
        ecdf.step(e, np.arange(1, len(e) + 1) / len(e), where="post", color=colour, ls=ls)
        errors[name] = e.tolist()
    ecdf.set_ylim(0, 1.05)
    ecdf.set_yticks([0, 0.5, 1])
    ecdf.set_xlabel("Prediction − SEA-AD cognition")
    ecdf.set_ylabel("Empirical fraction")
    S.grid(ecdf)
    b = S.load("outputs/replication/seaad/efficacy_transport/base/report.json")["brackets"]["raw"]
    f = S.load("outputs/replication/seaad/efficacy_transport/full/report.json")["configs"]["primary"]["metrics"]
    metrics = [b["metrics"], f, b["negative_control"]]
    for j, (d, colour, marker) in enumerate(zip(
        metrics, [S.C["tabpfn"], S.C["model"], S.C["field"]], ["o", "D", "o"],
    )):
        summary.plot(d["spearman_ci"], [2 - j] * 2, color=colour, lw=1)
        summary.plot(d["spearman"], 2 - j, marker, color=colour, ms=4)
    summary.set_yticks([2, 1, 0], ["TabPFN", "ResDec-MHE", "Shuffled"])
    summary.set_ylim(-0.5, 2.5)
    summary.set_xlim(-0.25, 0.7)
    summary.set_xticks([0, 0.5])
    summary.axvline(0, color=S.C["field"], lw=0.7, ls="--")
    summary.set_xlabel("Rank correlation")
    S.grid(summary, "x")
    DISPLAY_DATA["seaad_joint_and_errors"] = {
        "unit": "same 77 donors", "error": "cached prediction minus cached SEA-AD target",
        "ecdf": "count of observed errors <= x divided by 77; no smoother or interval estimated",
        "sorted_errors": errors,
        "rank_intervals": [{"estimate": d["spearman"], "interval": d["spearman_ci"]} for d in metrics],
        "intervals": "read unchanged from the canonical report files",
    }


def seed_data():
    source = "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
    d = S.load(source)["strata"]["all_donors"]
    table = S.load("outputs/canonical/interpretability/loco_reporting_table.json")
    summaries = {r["cell_type"]: r for r in table["per_cell_type"]}
    assert set(SEED_KEYS) == set(d["orderings"])
    rows = sorted(summaries, key=lambda c: -summaries[c]["loco_mean_5seeds"])
    assert len(rows) == 16 and all(set(d["orderings"][s]) == set(rows) for s in SEED_KEYS)
    ranks = np.array([[d["orderings"][s].index(c) + 1 for s in SEED_KEYS] for c in rows])
    costs = np.array([[d["delta_r2_canonical_minus_occluded"][s][c] for s in SEED_KEYS] for c in rows])
    for c, values in zip(rows, costs):
        assert abs(float(values.mean()) - summaries[c]["loco_mean_5seeds"]) < 1e-12
        assert abs(float(values.min()) - summaries[c]["loco_min"]) < 1e-12
        assert abs(float(values.max()) - summaries[c]["loco_max"]) < 1e-12
    for seed in SEED_KEYS:
        ordered_costs = [d["delta_r2_canonical_minus_occluded"][seed][c]
                         for c in d["orderings"][seed]]
        assert np.all(np.diff(ordered_costs) <= 1e-12)
    DISPLAY_DATA["cell_type_seed_effects"] = {
        "source": source, "unit": "cell type by technical training seed", "n_donors": 516,
        "rows": rows, "seed_keys": SEED_KEYS, "ranks": ranks.tolist(), "costs": costs.tolist(),
        "metric": "raw-cognition composite R2, canonical minus expression-zeroed; fixed tabular base",
        "row_order": "descending stored five-seed mean loss",
    }
    return rows, ranks, costs


def draw_seed_views(heat, effects, colourbar):
    rows, ranks, costs = seed_data()
    im = heat.imshow(ranks, vmin=1, vmax=16, cmap="Blues_r", aspect="auto")
    for i, j in np.ndindex(ranks.shape):
        heat.text(j, i, str(ranks[i, j]), ha="center", va="center", fontsize=7.5,
                  color="white" if ranks[i, j] <= 6 else S.C["ink"])
    heat.set_yticks(range(16), [S.short(c) for c in rows])
    for t, c in zip(heat.get_yticklabels(), rows):
        t.set_color(S.cell_color(c))
        if c == S.LEAD:
            t.set_fontweight("bold")
    heat.set_xticks(range(5), SEED_NAMES, rotation=45, ha="right")
    heat.set_xlabel("Training seed")
    S.heatmap_frame(heat)
    for j, marker in enumerate(SEED_MARKERS):
        effects.scatter(costs[:, j], np.arange(16) + (j - 2) * 0.09, s=18,
                        marker=marker, c=S.C["model"], edgecolors="white", linewidths=0.3)
    for i, values in enumerate(costs):
        effects.plot(values.mean(), i, "|", ms=9, mew=1.2, color=S.C["ink"])
    effects.set_ylim(15.5, -0.5)
    heat.set_ylim(15.5, -0.5)
    effects.set_yticks([])
    effects.axvline(0, color=S.C["field"], lw=0.7, ls="--")
    effects.set_xlabel("Composite $R^2$ loss")
    S.grid(effects, "x")
    cb = heat.figure.colorbar(im, cax=colourbar, orientation="horizontal", ticks=[1, 8, 16])
    cb.set_label("Rank (greatest cost = 1)")
    return rows


def gene_data(track):
    track(S.ROOT / GENE_SOURCE)
    groups = {c: [] for c in GENE_TYPES}
    with (S.ROOT / GENE_SOURCE).open() as f:
        for row in csv.DictReader(f):
            if row["cell_type"] in groups:
                groups[row["cell_type"]].append(row)
    rows = []
    for cell in GENE_TYPES:
        assert len(groups[cell]) >= 2
        rows.extend(sorted(groups[cell], key=lambda r: (float(r["rra_p"]), r["gene"]))[:2])
    values = np.array([
        [float(r[k]) if r[k].strip() and r[k].lower() != "nan" else np.nan for k in METHOD_COLUMNS]
        for r in rows
    ])
    assert np.all((values[np.isfinite(values)] > 0) & (values[np.isfinite(values)] <= 1))
    q = np.array([float(r["rra_q_storey"]) for r in rows])
    assert all(int(r["n_methods_used"]) == 4 for r in rows)
    DISPLAY_DATA["selected_gene_method_evidence"] = {
        "source": GENE_SOURCE, "unit": "cell type by gene", "selection":
        "two lowest stored RRA p per seven supported populations and the sparse comparator; ties by gene name",
        "group_order": GENE_TYPES, "rows": rows, "method_columns": METHOD_COLUMNS,
        "shade": "minus log10 stored method p; only actual NaN cells are masked",
        "method_coverage": [int(r["n_methods_used"]) for r in rows],
        "upstream_encoding": "producer fills absent method entries with 0.5 before serialization; numeric 0.5 is preserved, never interpreted as missing",
        "consensus_symbol": "filled when stored RRA Storey q < 0.10, open otherwise",
    }
    return rows, values, q


def draw_gene_evidence(heat, consensus, colourbar, track):
    rows, p, q = gene_data(track)
    logp = -np.log10(p)
    cm = S.sequential_palette().copy()
    cm.set_bad("#E4E4E4")
    im = heat.imshow(logp, vmin=0, vmax=float(np.nanmax(logp)), cmap=cm, aspect="auto")
    heat.set_yticks(range(16), [r["gene"] for r in rows])
    for text in heat.get_yticklabels():
        text.set_fontstyle("italic")
    heat.set_xticks(range(4), ["Partial\nassociation", "Mediation", "Product\nterm", "Quantile\ndifference"])
    heat.tick_params(length=0)
    for g, cell in enumerate(GENE_TYPES):
        label = S.short(cell).replace("/Chandelier", "/\nChandelier").replace(" population", "\npopulation")
        heat.text(-2.70, g * 2 + 0.5, label,
                  ha="right", va="center", color=S.cell_color(cell), fontsize=7.5,
                  transform=heat.transData, clip_on=False)
        if g:
            heat.axhline(g * 2 - 0.5, color="white", lw=1.0)
    S.heatmap_frame(heat)
    for j, value in enumerate(q):
        consensus.plot(0, j, "o", ms=5, mfc=S.C["ink"] if value < 0.10 else "white",
                       mec=S.C["ink"], mew=0.8)
    consensus.set_ylim(15.5, -0.5)
    consensus.set_xlim(-0.5, 0.5)
    consensus.set_xticks([0], ["Consensus\nStorey q"])
    consensus.set_yticks([])
    for spine in consensus.spines.values():
        spine.set_visible(False)
    consensus.tick_params(length=0)
    cb = heat.figure.colorbar(im, cax=colourbar)
    cb.set_label(r"$-\log_{10}$ p")
    return rows


def native_data():
    source = "outputs/canonical/interpretability/native_class_crosswalk.json"
    data = S.load(source)
    records = []
    for cell, parts in data["per_cell_type"].items():
        for component, grouping in NATIVE_GROUPS.items():
            row = parts[component]
            if not row["n_cells"]:
                records.append({"cell_type": cell, "component": component, "missing": True})
                continue
            expected = set().union(*map(set, grouping.values()))
            shares = row["shares"]
            assert set(shares) <= expected, (cell, component, set(shares) - expected)
            values = [sum(shares.get(k, 0.0) for k in grouping[g])
                      for g in ["neuronal", "glial_immune", "vascular"]]
            assert abs(sum(values) - 1.0) < 1e-12
            assert abs(values[0] - row["neuronal_share"]) < 1e-12
            n, gi, v = values
            records.append({
                "cell_type": cell, "component": component, "n_cells": row["n_cells"],
                "native_shares": shares, "grouped_fractions": values,
                "x": 0.5 * n + v, "y": np.sqrt(3) * n / 2,
            })
    DISPLAY_DATA["native_label_mixtures"] = {
        "source": source, "unit": "assigned population by input-resource component",
        "population_count": len(data["per_cell_type"]), "groups": NATIVE_GROUPS,
        "derivation": "sum original full-precision shares; no renormalization; barycentric x=neuronal/2+vascular,y=sqrt(3)*neuronal/2",
        "records": records,
    }
    return records


def draw_native(ternary, profile):
    records = native_data()
    vertices = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ternary.plot(vertices[:, 0], vertices[:, 1], color=S.C["field"], lw=0.8)
    for fraction in [0.25, 0.5, 0.75]:
        for j in range(3):
            a, b, c = vertices[j], vertices[(j + 1) % 3], vertices[(j + 2) % 3]
            ends = [fraction * a + (1 - fraction) * b, fraction * a + (1 - fraction) * c]
            ternary.plot(*np.array(ends).T, color="#ECECEC", lw=0.5, zorder=0)
    by_cell = {}
    for r in records:
        if not r.get("missing"):
            by_cell.setdefault(r["cell_type"], []).append(r)
    for cell, pair in by_cell.items():
        ternary.plot([r["x"] for r in pair], [r["y"] for r in pair], color=S.C["field"], lw=0.5)
        for r in pair:
            marker = "o" if r["component"] == "DLPFC" else "s"
            ternary.plot(r["x"], r["y"], marker, ms=5 if cell in (S.LEAD, "Miscellaneous") else 3.5,
                         mfc="white" if marker == "o" else S.cell_color(cell),
                         mec=S.cell_color(cell), mew=0.8, alpha=0.9)
    ternary.text(0.5, 0.97, "Neuronal", ha="center", va="bottom")
    ternary.text(-0.01, -0.07, "Glial / immune", ha="left", va="top")
    ternary.text(1.01, -0.07, "Vascular", ha="right", va="top")
    ternary.text(1.04, 0.65, "SST/NPY/NOS1", color=S.C["lead"], ha="right", fontsize=7.5)
    ternary.text(0.01, 0.57, "Miscellaneous", color=S.C["other"], ha="left", fontsize=7.5)
    ternary.set_xlim(-0.08, 1.08)
    ternary.set_ylim(-0.12, 1.08)
    ternary.set_aspect("equal")
    ternary.axis("off")
    cells = list(by_cell)
    for i, cell in enumerate(cells):
        pair = by_cell[cell]
        positions = [i - 0.10 if r["component"] == "DLPFC" else i + 0.10 for r in pair]
        profile.plot([r["grouped_fractions"][0] for r in pair], positions,
                     color=S.C["field"], lw=0.5)
        for r, pos in zip(pair, positions):
            profile.plot(r["grouped_fractions"][0], pos,
                         "o" if r["component"] == "DLPFC" else "s", ms=3.5,
                         mfc="white" if r["component"] == "DLPFC" else S.cell_color(cell),
                         mec=S.cell_color(cell), mew=0.7)
    profile.set_yticks(range(len(cells)), [S.short(c) for c in cells])
    for t, c in zip(profile.get_yticklabels(), cells):
        t.set_color(S.cell_color(c))
    profile.set_ylim(len(cells) - 0.5, -0.5)
    profile.set_xlim(-0.04, 1.04)
    profile.set_xticks([0, 0.5, 1])
    profile.set_xlabel("Native neuronal fraction")
    S.grid(profile, "x")


def save_display_data(out_dir: Path):
    directory = out_dir / "display_data"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "empirical_display_contracts.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**previous, **DISPLAY_DATA}, indent=2, ensure_ascii=False) + "\n")
    if "selected_gene_method_evidence" in DISPLAY_DATA:
        original = (S.ROOT / GENE_SOURCE).read_bytes()
        destination = directory / "all_gene_method_evidence.csv"
        destination.write_bytes(original)
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == hashlib.sha256(original).hexdigest()
