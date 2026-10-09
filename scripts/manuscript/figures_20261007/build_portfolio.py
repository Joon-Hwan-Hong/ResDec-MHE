"""Render the approved figure portfolio from stored results and existing plot procedures.

The regional attribution matrix reuses its existing producer's exact contrast on stored
observed/shuffled traces. No estimator is fitted and no new permutation is generated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import empirical_views as E
import style as S
from portfolio_numbering import supplementary_family, supplementary_stem

INPUTS = {}
RENDERS = {}


def track(path):
    path = Path(path)
    relative = str(path.relative_to(S.ROOT))
    INPUTS[relative] = hashlib.sha256(path.read_bytes()).hexdigest()


_anchor = S.anchor


def anchor(token, scale=1.0):
    track(S.ROOT / S.LEDGER[token]["artifact"])
    return _anchor(token, scale)


S.anchor = anchor


def load(relative):
    path = S.ROOT / relative
    data = path.read_bytes()
    INPUTS[relative] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


S.load = load


def legacy(number):
    path = HERE / "legacy_20261003" / f"fig{number}.py"
    spec = importlib.util.spec_from_file_location(f"figure_legacy_{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = {n: legacy(n) for n in range(1, 7)}


def start():
    S.start()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
        }
    )


def finish(fig, stem, panels):
    for ax in fig.axes:
        model_names(ax)
        compact_counts(ax)
    for ax in fig.axes:
        for text in S.drawn_texts(ax):
            if text.get_fontsize() < 7:
                text.set_fontsize(7)
    if panels:
        S.letters(fig, panels)
    result = S.write(fig, stem)
    RENDERS[stem] = {"stem_at_render": stem, "source_sha256_at_read": dict(INPUTS)}
    return result


def recolor(ax, old, new):
    for line in ax.lines:
        if line.get_color() == old:
            line.set_color(new)
        if line.get_markerfacecolor() == old:
            line.set_markerfacecolor(new)
        if line.get_markeredgecolor() == old:
            line.set_markeredgecolor(new)
    for text in ax.texts:
        if text.get_color() == old:
            text.set_color(new)


def compact_counts(ax):
    def rewrite(value):
        value = re.sub(r"\b(\d+) (?:scoring )?donors\b", r"n=\1", value)
        return re.sub(r"\bn\s*=\s*(\d+)", r"n=\1", value)
    rewrite_labels(ax, rewrite)


def rewrite_labels(ax, rewrite):
    for text in list(ax.texts) + [ax.xaxis.label, ax.yaxis.label]:
        text.set_text(rewrite(text.get_text()))
    for axis, set_ticks in [(ax.xaxis, ax.set_xticks), (ax.yaxis, ax.set_yticks)]:
        old = [t.get_text() for t in axis.get_ticklabels()]
        new = [rewrite(t) for t in old]
        if new != old:
            set_ticks(axis.get_ticklocs(), new)


def model_names(ax):
    def rewrite(value):
        for old, new in [
            ("Nested tissue cognition", "Nested ResDec-MHE"),
            ("Tissue hybrid", "ResDec-MHE"), ("Tissue prediction", "ResDec-MHE"),
            ("Hybrid output", "ResDec-MHE output"), ("Hybrid", "ResDec-MHE"),
        ]:
            value = value.replace(old, new)
        return value
    rewrite_labels(ax, rewrite)


def interval(ax, estimate, ci, y, color, marker="o", size=4.5):
    if ci is not None:
        ax.plot(ci, [y, y], color=color, lw=1.2, zorder=2)
    ax.plot(estimate, y, marker, ms=size, mfc=color, mec="white", mew=0.6, zorder=3)


def forest(ax, rows, xlabel, limits=None, zero=0):
    for j, (label, estimate, ci, color, marker) in enumerate(rows):
        interval(ax, estimate, ci, len(rows) - 1 - j, color, marker)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[0] for row in rows[::-1]])
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.axvline(zero, color=S.C["field"], lw=0.7, ls="--")
    if limits:
        ax.set_xlim(*limits)
    ax.set_xlabel(xlabel)
    S.grid(ax, "x")


def box(ax, x, y, width, height, text, color=None, fontsize=8):
    color = color or S.C["ink"]
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=.015",
            linewidth=0.8,
            facecolor="white",
            edgecolor=color,
        )
    )
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=color,
        linespacing=1.25,
    )


def arrow(ax, start_xy, end_xy):
    ax.add_patch(
        FancyArrowPatch(
            start_xy,
            end_xy,
            arrowstyle="-|>",
            mutation_scale=8,
            lw=0.8,
            color=S.C["field"],
        )
    )


def _framework_reference():
    surface = load("outputs/canonical/modalities_snapshot/antemortem_surface.json")
    cohort = load("outputs/canonical/coverage_selection_by_platform.json")["n_donors"]
    raw_assay_union = surface["counts"]["union"]
    fig = plt.figure(figsize=(S.WIDTH, 7.15))
    axes = [
        S.place(fig, 0.18 + 3.55 * (j % 2), 0.33 + 2.25 * (j // 2), 3.3, 1.83)
        for j in range(6)
    ]
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        S.bare(ax)
    ax = axes[0]
    box(
        ax,
        0.04,
        0.48,
        0.92,
        0.45,
        f"ROSMAP\n{cohort} modelling donors\nbrain expression, pathology, cognition",
    )
    box(
        ax,
        0.04,
        0.04,
        0.92,
        0.31,
        f"Within-cohort assays: {raw_assay_union} donors\nExternal tissue cohorts\nSEA-AD / PsychAD",
    )
    ax = axes[1]
    box(ax, 0.025, 0.73, 0.305, 0.20, "Brain expression")
    box(ax, 0.025, 0.40, 0.305, 0.26, "Composition /\ncommunication")
    box(ax, 0.025, 0.065, 0.305, 0.26, "Pathology /\ndemographics")
    box(ax, 0.47, 0.67, 0.31, 0.22, "Tabular base", S.C["tabpfn"])
    box(ax, 0.47, 0.16, 0.31, 0.27, "Residual\nencoder", S.C["model"])
    arrow(ax, (0.33, 0.83), (0.46, 0.77))
    arrow(ax, (0.33, 0.73), (0.46, 0.39))
    arrow(ax, (0.33, 0.53), (0.46, 0.35))
    arrow(ax, (0.33, 0.20), (0.46, 0.26))
    ax.text(0.87, 0.57, "+", fontsize=15, ha="center", color=S.C["model"])
    arrow(ax, (0.78, 0.77), (0.86, 0.65))
    arrow(ax, (0.78, 0.29), (0.86, 0.5))
    arrow(ax, (0.87, 0.49), (0.88, 0.32))
    ax.text(
        0.88, 0.20, "Cognitive\nprediction", ha="center", fontsize=8, color=S.C["model"]
    )
    ax = axes[2]
    box(
        ax,
        0.025,
        0.56,
        0.95,
        0.34,
        "Encoder training residual\ncognition minus tabular prediction",
        S.C["model"],
    )
    box(
        ax,
        0.025,
        0.07,
        0.95,
        0.34,
        "Pathology-adjusted cognition\ncognition minus pathology prediction",
    )
    ax = axes[3]
    for j in range(6):
        ax.add_patch(
            Rectangle(
                (0.035, 0.23 + 0.09 * j),
                0.19,
                0.055,
                facecolor="white" if j == 2 else S.C["field"],
                edgecolor=S.C["ink"],
                lw=0.5,
                ls="--" if j == 2 else "-",
            )
        )
    box(ax, 0.36, 0.34, 0.27, 0.28, "Fixed\nmodel", S.C["model"])
    arrow(ax, (0.23, 0.48), (0.35, 0.48))
    arrow(ax, (0.64, 0.48), (0.78, 0.48))
    ax.text(0.88, 0.48, "Change in\naccuracy", ha="center", va="center", fontsize=8)
    ax.text(
        0.5,
        0.06,
        "Zero pooled/regional expression\nPresence and other model inputs retained",
        ha="center",
        va="bottom",
        fontsize=7.5,
    )
    ax = axes[4]
    ax.text(0.5, 0.94, "Expression, pathology and cognition", ha="center", fontsize=8)
    for j, name in enumerate(
        [
            "Partial association",
            "Mediation",
            "Interaction term",
            "Inter-quantile interaction",
        ]
    ):
        box(ax, 0.015, 0.67 - 0.16 * j, 0.60, 0.12, name, fontsize=7.5)
    box(ax, 0.72, 0.34, 0.26, 0.26, "Mixed\nconsensus", fontsize=7.5)
    ax.plot([0.65, 0.65], [0.22, 0.73], color=S.C["field"], lw=0.8)
    for y in [0.73, 0.57, 0.41, 0.25]:
        ax.plot([0.63, 0.65], [y, y], color=S.C["field"], lw=0.8)
    arrow(ax, (0.65, 0.47), (0.71, 0.47))
    ax.text(
        0.5, 0.02, "Sampling-depth-preserving comparison", ha="center", fontsize=7.5
    )
    ax = axes[5]
    ax.plot([0.04, 0.96], [0.76, 0.76], color=S.C["ink"], lw=0.8)
    for x in [0.08, 0.2, 0.32, 0.47, 0.60, 0.70, 0.82]:
        ax.plot(x, 0.76, "o", ms=3, mfc=S.C["field"], mec="white", mew=0.3)
    ax.plot(0.40, 0.76, "o", ms=5, color=S.C["assay"])
    ax.plot(0.94, 0.76, "o", ms=5, mfc="white", mec=S.C["ink"])
    for x, y, label in [
        (0.40, 0.88, "blood draw"),
        (0.77, 0.97, "final visit"),
        (0.94, 0.86, "autopsy"),
    ]:
        ax.text(x, y, label, ha="center", fontsize=7)
    for y, x1, x2, text in [
        (0.55, 0.08, 0.70, "Whole history, final visit excluded"),
        (0.34, 0.40, 0.82, "From draw onward"),
        (0.13, 0.40, 0.70, "Post-draw, final visit excluded"),
    ]:
        ax.plot(
            [x1, x1, x2, x2], [y + 0.04, y, y, y + 0.04], color=S.C["field"], lw=0.7
        )
        ax.text(0.51, y - 0.06, text, ha="center", va="top", fontsize=7)
    return finish(fig, "figure1", list(zip(axes, "ABCDEF")))


def framework():
    from figure1_html import render_framework

    for path in [HERE / "figure1_html.py", HERE / "figure1_framework.html", HERE / "render_figure1_html.mjs"]:
        track(path)
    for relative in [
        "outputs/canonical/modalities_snapshot/antemortem_surface.json",
        "outputs/canonical/coverage_selection_by_platform.json",
        "docs/manuscript/derived_numbers.json",
    ]:
        track(S.ROOT / relative)
    paths = render_framework(out_dir=S.OUT)
    RENDERS["figure1"] = {"stem_at_render": "figure1", "source_sha256_at_read": dict(INPUTS)}
    return paths


def nested(ax):
    d = load("docs/manuscript/derived_numbers.json")["efficacy"]
    base = np.array(d["per_fold_r2"]["tabular_base"])
    full = np.mean(
        [d["per_fold_r2"]["nested_seed21"], d["per_fold_r2"]["nested_seed42"]], axis=0
    )
    for b, f in zip(base, full):
        ax.plot([0, 1], [b, f], color="#BDBDBD", lw=0.6, zorder=1)
    ax.plot(np.zeros(5), base, "o", mfc="white", mec=S.C["tabpfn"], ms=4, zorder=3)
    ax.plot(np.ones(5), full, "o", mfc="white", mec=S.C["model"], ms=4, zorder=3)
    for x, value, key in [
        (0, d["tabular_base_fold_mean"]["value"], "tabpfn"),
        (1, d["nested_fold_mean"]["value"], "model"),
    ]:
        ax.plot([x - 0.16, x + 0.16], [value, value], color=S.C[key], lw=2, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["TabPFN", "Nested\nResDec-MHE"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.1, 0.65)
    ax.set_ylabel("Per-fold $R^2$")
    S.grid(ax)


def seaad(ax):
    b = load("outputs/replication/seaad/efficacy_transport/base/report.json")[
        "brackets"
    ]["raw"]
    f = load("outputs/replication/seaad/efficacy_transport/full/report.json")[
        "configs"
    ]["primary"]["metrics"]
    rows = [
        ("ResDec-MHE", f["spearman"], f["spearman_ci"], S.C["model"], "D"),
        (
            "TabPFN",
            b["metrics"]["spearman"],
            b["metrics"]["spearman_ci"],
            S.C["tabpfn"],
            "o",
        ),
        (
            "Shuffled base",
            b["negative_control"]["spearman"],
            b["negative_control"]["spearman_ci"],
            S.C["field"],
            "o",
        ),
    ]
    forest(ax, rows, "Rank correlation", (-0.25, 0.7))


def psychad(ax):
    d = load("outputs/canonical/psychad_transport.json")["arms"]
    rows = [
        (
            "Cognition → CDR",
            d["primary_drop_unmeasured::cognition_to_cdr"]["spearman"],
            None,
            S.C["tabpfn"],
            "o",
        ),
        (
            "Residual → residual",
            d["primary_drop_unmeasured::residual_to_residual"]["spearman"],
            None,
            S.C["tabpfn"],
            "s",
        ),
    ]
    forest(ax, rows, "Spearman in PsychAD, 762 donors", (0, 0.7))
    binding = [
        {"label": rows[0][0], "source_key": "primary_drop_unmeasured::cognition_to_cdr",
         "estimate": rows[0][1], "marker": "o", "y": 1},
        {"label": rows[1][0], "source_key": "primary_drop_unmeasured::residual_to_residual",
         "estimate": rows[1][1], "marker": "s", "y": 0},
    ]
    labels = dict(zip(ax.get_yticks(), [t.get_text() for t in ax.get_yticklabels()]))
    for r in binding:
        assert labels[r["y"]] == r["label"]
        assert r["estimate"] == d[r["source_key"]]["spearman"]
        assert any(line.get_marker() == r["marker"] and len(line.get_xdata()) == 1
                   and float(line.get_xdata()[0]) == r["estimate"]
                   and float(line.get_ydata()[0]) == r["y"] for line in ax.lines)
    E.DISPLAY_DATA["psychad_role_bindings"] = {"unit": "762 scored donors", "rows": binding}


def lag_labels(bins):
    return [
        f"{int(b['years_before_death'][0])}–{int(b['years_before_death'][1])}\n{b['n_donors']}"
        for b in bins
    ]


def earlier(ax, d=None):
    d = d or load("outputs/canonical/brain_signal_in_time.json")
    for j, b in enumerate(d["bins"]):
        ci = b["partial_r_interval"]["ci95"]
        value = b["partial_r_holding_the_death_composite_fixed"]
        ax.plot([j, j], ci, color=S.C["model"], lw=1)
        ax.plot(j, value, "o", mfc=S.C["model"], mec="white", mew=0.5, ms=4)
    ax.axhline(0, color=S.C["field"], lw=0.7, ls="--")
    ax.set_xticks(range(8))
    ax.set_xticklabels(lag_labels(d["bins"]), fontsize=7)
    ax.set_xlim(-0.4, 7.4)
    ax.set_ylim(-0.2, 0.8)
    ax.set_xlabel("Lag bin, years / donors")
    ax.set_ylabel("Endpoint-adjusted partial r")
    S.grid(ax)


def strata(ax):
    d = load("outputs/canonical/brain_signal_in_time.json")
    for name, color, marker, ls in [
        ("high_pathology", S.C["model"], "o", "-"),
        ("low_pathology", S.C["field"], "s", "--"),
    ]:
        rows = [
            next(
                a
                for a in b["r_vs_residual_by_death_time_burden"]
                if a["stratum"] == name
            )
            for b in d["bins"]
        ]
        vals = [a.get("r", np.nan) if a.get("r") is not None else np.nan for a in rows]
        ax.plot(
            range(8),
            vals,
            ls + marker,
            color=color,
            ms=3,
            mec="white",
            mew=0.5,
            label="High death-time pathology"
            if name.startswith("high")
            else "Low death-time pathology",
        )
    counts = []
    for b in d["bins"]:
        hi = next(
            x
            for x in b["r_vs_residual_by_death_time_burden"]
            if x["stratum"] == "high_pathology"
        )
        lo = next(
            x
            for x in b["r_vs_residual_by_death_time_burden"]
            if x["stratum"] == "low_pathology"
        )
        counts.append(
            f"{int(b['years_before_death'][0])}–{int(b['years_before_death'][1])}\n{hi['n']}/{lo['n']}"
        )
    ax.set_xticks(range(8))
    ax.set_xticklabels(counts, fontsize=7)
    ax.set_xlabel("Lag bin, years / high–low n")
    ax.set_ylabel("r with residual")
    ax.set_ylim(-0.25, 0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7)
    S.grid(ax)


def nuisance(ax, full=False):
    if full:
        OLD[2].panel_a(ax)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        labels = [
            x.replace("each cell type's PC1", "Expression PC1, 63 columns")
            .replace("with RNA-quality\nproxies", "Technical + quality, 63 columns")
            .replace("cognitive score", "Cognitive target, 92 columns")
            .replace("model's own output", "Hybrid output, 92 columns")
            for x in labels
        ]
        ax.set_yticklabels(labels, fontsize=7)
        return
    d = load("outputs/canonical/interpretability/nuisance_explains_prediction.json")
    q = load("outputs/canonical/interpretability/rna_quality_nuisance.json")[
        "block_level_with_quality"
    ]["target"]
    rows = [
        (
            "Cognitive target, 92 columns",
            d["TARGET ~ nuisance"]["cv_r2"],
            d["TARGET ~ nuisance"]["perm_95th"],
            S.C["field"],
        ),
        (
            "Hybrid output, 92 columns",
            d["PREDICTION ~ nuisance"]["cv_r2"],
            d["PREDICTION ~ nuisance"]["perm_95th"],
            S.C["model"],
        ),
        (
            "Cognitive target, 63 columns",
            q["cv_r2_technical_plus_quality"],
            q["perm_95th_with_quality"],
            S.C["field"],
        ),
    ]
    for j, (lab, r, p, col) in enumerate(rows):
        ax.plot(r, 2 - j, "o", color=col, ms=4)
        ax.plot(p, 2 - j, "|", color=S.C["ink"], ms=8)
    ax.set_yticks(range(3))
    ax.set_yticklabels([x[0] for x in rows[::-1]])
    ax.set_xlabel("Cross-validated $R^2$")
    ax.set_xlim(-0.02, 0.09)
    ax.set_ylim(-0.5, 2.5)
    S.grid(ax, "x")


def figure2():
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    a = S.place(fig, 0.70, 0.38, 2.8, 1.0)
    nested(a)
    E.key(fig, 4.25, 0.42, 2.7, 0.76, [
        E.handle("TabPFN", S.C["tabpfn"], open_marker=True),
        E.handle("Nested ResDec-MHE", S.C["model"], open_marker=True),
        E.handle("Matched fold", S.C["field"], line=True),
        E.handle("Fold mean", S.C["ink"], line=True),
    ])
    data = E.seaad_data(track)
    targets = data[0]["y_true"]
    all_predictions = np.concatenate([d["y_tabpfn"] for d in data])
    x_span = float(np.ptp(targets))
    y_span = float(np.ptp(all_predictions))
    x_bounds = (float(targets.min()) - 0.07 * x_span, float(targets.max()) + 0.07 * x_span)
    y_bounds = (float(all_predictions.min()) - 0.07 * y_span, float(all_predictions.max()) + 0.07 * y_span)
    donor_axes = []
    for j, (values, name, colour, marker) in enumerate(zip(
        data, ["TabPFN", "ResDec-MHE", "Shuffled base"],
        [S.C["tabpfn"], S.C["model"], S.C["field"]], ["o", "o", "o"],
    )):
        x = 0.70 + 2.20 * j
        ax = S.place(fig, x, 2.02, 1.92, 1.27)
        ax.scatter(values["y_true"], values["y_tabpfn"], s=12, marker=marker,
                   c=colour, alpha=0.78, edgecolors="white", linewidths=0.25)
        ax.set_xlim(*x_bounds)
        ax.set_ylim(*y_bounds)
        ax.set_xticks([-2, 0, 1])
        ax.set_yticks([-3, -1, 0])
        ax.set_xlabel("SEA-AD cognition")
        if j == 0:
            ax.set_ylabel("ROSMAP prediction")
        else:
            ax.set_yticklabels([])
        fig.text((x + 0.96) / S.WIDTH, 1 - 1.83 / 9, name, ha="center", fontsize=8,
                 color=colour)
        S.grid(ax)
        donor_axes.append(ax)
    E.key(fig, 0.78, 3.82, 6.1, 0.18, [
        E.handle("Donor prediction; shared n=77", S.C["ink"]),
    ])
    c = S.place(fig, 1.72, 4.20, 1.76, 0.82)
    d = S.place(fig, 5.63, 4.20, 1.31, 0.82)
    psychad(c)
    c.set_xlabel("PsychAD rank correlation")
    nuisance(d)
    d.set_yticklabels(["Target, 63", "ResDec-MHE, 92", "Target, 92"])
    d.set_xlabel("Covariate-fit $R^2$")
    E.key(fig, 0.83, 5.51, 6.15, 0.36, [
        E.handle("Cognition–CDR", S.C["tabpfn"], "o"),
        E.handle("Residual pairing", S.C["tabpfn"], "s"),
        E.handle("Target covariate fit", S.C["field"]),
        E.handle("Model covariate fit", S.C["model"]),
        E.handle("Perm. percentile", S.C["ink"], "|"),
    ], ncol=3)
    e = S.place(fig, 0.70, 6.02, 6.22, 1.01)
    earlier(e)
    e.set_xlabel("")
    e.set_ylabel("Endpoint-adjusted partial r")
    E.key(fig, 0.90, 7.42, 6.05, 0.18, [
        E.handle("Stored interval", S.C["model"], line=True),
        E.handle("High death-time pathology", S.C["model"], "o"),
        E.handle("Low death-time pathology", S.C["field"], "s"),
    ], ncol=3)
    f = S.place(fig, 0.70, 7.77, 6.22, 0.70)
    strata(f)
    if f.get_legend() is not None:
        f.get_legend().remove()
    f.set_xlabel("Lag bin, years / n high–low")
    f.set_yticks([-0.2, 0.3, 0.8])
    return finish(
        fig, "figure2", [(a, "A"), (donor_axes, "B"), (c, "C"), (d, "D"), (e, "E"), (f, "F")]
    )


def figure3():
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    heat = S.place(fig, 1.89, 0.35, 1.78, 2.84)
    costs = S.place(fig, 4.56, 0.35, 2.35, 2.84)
    cb = S.place(fig, 1.89, 3.73, 1.78, 0.08)
    E.draw_seed_views(heat, costs, cb)
    E.key(fig, 4.46, 3.58, 2.57, 0.40, [
        E.handle(seed, S.C["model"], marker)
        for seed, marker in zip(E.SEED_NAMES, E.SEED_MARKERS)
    ] + [E.handle("Mean", S.C["ink"], "|")], ncol=3)
    E.key(fig, 0.85, 4.22, 6.13, 0.18, [
        E.handle(label, S.C[cls], band=True) for cls, label in [
            ("lead", "SST/NPY/NOS1"), ("neuron", "Other neurons"),
            ("glia", "Glia"), ("other", "Other populations"),
        ]
    ], ncol=4)
    b = S.place(fig, 1.90, 4.80, 1.68, 1.83)
    c = S.place(fig, 4.56, 4.80, 2.34, 1.83)
    OLD[3].panel_b(b)
    for t in b.texts:
        if t.get_text().startswith("cell types whose"):
            t.set_text("Reference populations")
        elif t.get_text() == "markers it should lack":
            t.set_text("Negative markers")
        elif t.get_text() == "markers it should carry":
            t.set_text("Positive markers")
    OLD[2].panel_d(c)
    for t in c.texts:
        if "nuclei per donor" in t.get_text():
            t.set_text(S.LEAD_LABEL if "SST" in t.get_text() else "Astrocyte")
    E.key(fig, 4.53, 7.04, 2.48, 0.36, [
        E.handle("SST/NPY/NOS1", S.C["lead"], "D"),
        E.handle("Astrocyte", S.C["glia"], "s"),
    ])
    E.key(fig, 0.83, 7.04, 2.77, 0.36, [
        E.handle("Wilson interval", S.C["ink"], line=True),
        E.handle("Marker reference", S.C["field"], line=True, linestyle="--"),
    ])
    fig.text(4.53 / S.WIDTH, 1 - 7.45 / 9, "Numerals identify cell-type rank", fontsize=7.5)
    E.key(fig, 0.83, 7.49, 2.77, 0.18, [
        E.handle("Paired seed", S.C["field"], line=True),
    ])
    E.key(fig, 4.53, 7.60, 2.46, 0.18, [
        E.handle("Random ordering ± SD", S.C["null"], band=True),
    ])
    d = S.place(fig, 0.78, 7.88, 2.57, 0.62)
    e = S.place(fig, 4.73, 7.88, 2.19, 0.62)
    OLD[3].panel_d(d)
    d.set_xlabel("Expression zeroing scope")
    d.set_xticklabels(["DLPFC-only\ncomponent", "Whole\ncohort"])
    d.set_ylabel(r"Composite $R^2$ loss")
    OLD[4].panel_b(e)
    recolor(e, S.C["alt"], S.C["field"])
    e.set_yticklabels(["Resampling", "Retraining", "SEA-AD"])
    e.set_xticks([-0.4, 0, 0.4])
    e.set_xlabel("Ordering correlation")
    return finish(fig, "figure3", [((heat, costs, cb), "A"), (b, "B"), (c, "C"), (d, "D"), (e, "E")])


def contribution(ax):
    d = load(
        "outputs/audit_ig_baseline/transport_per_celltype_contribution_donor_mean.json"
    )
    rows = sorted(d["per_cell_type"], key=lambda x: x["mean_contribution"])
    for j, r in enumerate(rows):
        ax.plot(
            [0, r["mean_contribution"]],
            [j, j],
            color=S.cell_color(r["cell_type"]),
            lw=1,
        )
        ax.plot(
            r["mean_contribution"],
            j,
            S.cell_marker(r["cell_type"]),
            color=S.cell_color(r["cell_type"]),
            ms=3.5,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([S.short(r["cell_type"]) for r in rows])
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.axvline(0, color=S.C["field"], lw=0.7)
    ax.set_xlabel("Mean contribution to rank margin")
    S.grid(ax, "x")


def figure4():
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    heat = S.place(fig, 1.94, 1.15, 1.14, 2.03)
    bar = S.place(fig, 3.27, 1.15, 3.61, 2.03)
    cb = S.place(fig, 1.94, 3.42, 1.14, 0.08)
    b = S.place(fig, 0.70, 4.45, 2.65, 1.00)
    rug = S.place(fig, 0.70, 4.01, 2.65, 0.25)
    c = S.place(fig, 5.01, 4.45, 1.90, 1.00)
    OLD[5].panel_b(heat, bar, cb)
    OLD[5].panel_c(b, rug)
    OLD[5].panel_d(c)
    recolor(c, S.C["model"], S.C["assay"])
    for t in list(b.texts):
        if t.get_zorder() == 6:
            t.remove()
    for line in list(b.lines):
        if line.get_transform() is b.transAxes:
            line.remove()
    for patch in list(b.patches):
        if patch.get_zorder() == 5:
            patch.remove()
    E.key(fig, 0.78, 6.02, 6.19, 0.36, [
        E.handle("Clears both controls", S.C["ink"]),
        E.handle("Other population", S.C["ink"], open_marker=True),
        E.handle("Reassignment maximum", S.C["field"], "|"),
        E.handle("Permutation reference", S.C["null"], band=True),
        E.handle("Observed concordance", S.C["assay"], "D"),
        E.handle("Null median", S.C["field"], "|"),
    ], ncol=3)
    from fig4_alt_c import draw_matrix, matrix

    cells, regions, stored = matrix()
    regional = S.place(fig, 1.91, 6.46, 3.25, 1.91)
    means = S.place(fig, 5.96, 6.46, 0.96, 1.91)
    regional_cb = S.place(fig, 5.35, 6.46, 0.09, 1.91)
    draw_matrix(regional, means, regional_cb, cells, regions, stored)
    fig.text(0.40 / S.WIDTH, 1 - 6.43 / 9, "Rank-margin contribution", fontsize=7.5)
    E.key(fig, 0.80, 8.76, 6.1, 0.18, E.class_handles(), ncol=4)
    # The rug and interaction axes share a visual row despite different axes tops.
    for letter, x, top in [
        ("A", 0.04, 0.13),
        ("B", 0.04, 3.76),
        ("C", 4.68, 3.76),
        ("D", 0.04, 6.40),
    ]:
        fig.text(
            x / S.WIDTH,
            1 - top / 9.0,
            letter,
            fontsize=9,
            fontweight="bold",
            va="bottom",
            color=S.C["ink"],
        )
    return finish(fig, "figure4", [])


def assay_scores(ax):
    d = load("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
    mono = load("outputs/monocyte_quant/resilience_arm.json")
    names = [
        ("Serum metabolome", "metabolon"),
        ("Serum lipidome", "baker"),
        ("Serum oxylipins", "leiden"),
        ("Plasma proteome", "somascan"),
    ]
    rows = [
        (name, d[f"{key}|corrected"]["r"], d[f"{key}|corrected"]["n_heldout"], "D")
        for name, key in names
    ]
    rows.append(
        (
            "Monocyte transcriptome",
            mono["expression_vs_residual"]["r"],
            mono["n_test"],
            "o",
        )
    )
    for j, (name, r, n, m) in enumerate(rows):
        ax.plot([0, r], [4 - j, 4 - j], color=S.C["assay"], lw=1)
        ax.plot(
            r,
            4 - j,
            m,
            ms=3 + 3 * np.sqrt(n / max(x[2] for x in rows)),
            color=S.C["assay"],
        )
    ax.plot(mono["detectable_r_80pct"], 0, "|", ms=9, color=S.C["field"])
    ax.set_yticks(range(5))
    ax.set_yticklabels(
        [f"{x[0]}\nn={x[2]}" for x in rows[::-1]], fontsize=7.5
    )
    ax.set_xlim(-0.27, 0.5)
    ax.set_ylim(-0.65, 4.65)
    ax.set_xlabel("Pearson r with cognitive residual")
    S.grid(ax, "x")


def paired_history(ax):
    d = load("outputs/canonical/blood_stacked_signal_in_time.json")["arms"]
    rows = []
    for key, lab, col, mark in [
        ("blood", "Blood stack", S.C["assay"], "o"),
        ("brain_on_the_blood_donors", "ResDec-MHE", S.C["model"], "D"),
    ]:
        p = d[key]["what_the_partial_means"]
        for sub, outcome in [
            ("prediction_vs_the_donors_earliest_composite", "earliest"),
            ("prediction_vs_the_donors_own_decline_slope", "rate"),
        ]:
            x = p[sub]
            rows.append(
                (
                    f"{lab}: {outcome}\nn={x['n']}",
                    x["partial_holding_the_death_composite"],
                    x["partial_interval"]["ci95"],
                    col,
                    mark,
                )
            )
    rows = [rows[j] for j in [0, 2, 1, 3]]
    forest(ax, rows, "Endpoint-adjusted partial r", (-0.22, 0.45))


def figure5():
    fig = plt.figure(figsize=(S.WIDTH, 7.45))
    a = S.place(fig, 1.50, 0.33, 1.75, 2.18)
    b = S.place(fig, 4.91, 0.33, 2.05, 2.18)
    c = S.place(fig, 0.70, 3.68, 2.42, 2.46)
    d = S.place(fig, 5.12, 3.68, 1.84, 2.46)
    assay_scores(a)
    OLD[6].panel_b(b)
    recolor(b, S.C["model"], S.C["assay"])
    for t in b.texts:
        if "resolvable" in t.get_text():
            t.remove()
    b.set_yticklabels([t.get_text().replace("APOE4", "APOE ε4 dosage")
                       for t in b.get_yticklabels()])
    OLD[6].panel_c(c)
    recolor(c, S.C["model"], S.C["assay"])
    proteins = load("outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json")
    hits = sorted((r for r in proteins["rows"] if r["q_BH"] < 0.05),
                  key=lambda r: (-np.log10(r["q_BH"]), r["r"], r["protein"]), reverse=True)
    assert len(hits) == proteins["n_surviving_BH"] == 10
    for row, y in zip(hits, np.linspace(1.80, 0.55, len(hits))):
        c.plot([row["r"], 0.277], [-np.log10(row["q_BH"]), y],
               color=S.C["field"], lw=0.4, clip_on=False)
        c.text(0.284, y, row["protein"], ha="left", va="center",
               fontsize=7.5, color=S.C["assay"], clip_on=False)
    E.DISPLAY_DATA["named_brain_proteins"] = {
        "source": "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json",
        "n_tested": 67, "n_scoring_donors": 195, "annotated": [r["protein"] for r in hits],
        "criterion": "stored BH q < 0.05; point coordinates unchanged",
    }
    paired_history(d)
    E.key(fig, 0.82, 2.97, 6.05, 0.36, [
        E.handle("Circulating assay", S.C["assay"], "D"),
        E.handle("Monocyte expression", S.C["assay"], "o"),
        E.handle("Detectable correlation", S.C["field"], "|"),
        E.handle("Stored interval", S.C["assay"], line=True),
    ], ncol=2)
    E.key(fig, 0.80, 6.64, 6.13, 0.55, [
        E.handle("BH-surviving protein", S.C["assay"]),
        E.handle("Other protein", S.C["field"], open_marker=True),
        E.handle("ResDec-MHE", S.C["model"], "D"),
        E.handle("Blood stack", S.C["assay"]),
        E.handle("BH threshold", S.C["field"], line=True),
    ], ncol=2)
    return finish(fig, "figure5", [(a, "A"), (b, "B"), (c, "C"), (d, "D")])


def matched_auc(ax):
    d = load(
        "outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json"
    )
    w = load("outputs/canonical/cogn_residual/clinical_discrimination_resilient.json")
    m = d["model, UNFITTED (raw resilience score)"]
    s = d["serum metabolome"]
    wide = w["serum metabolome"]
    rows = [
        ("Nested tissue cognition\n113 donors", m["auc"], m["ci95"], S.C["model"], "D"),
        ("Serum classifier\n113 donors", s["auc"], s["ci95"], S.C["assay"], "o"),
        ("Serum classifier\n209 donors", wide["auc"], wide["ci95"], S.C["assay"], "s"),
    ]
    forest(ax, rows, "AUC in Braak IV–VI stratum", (0.45, 1), 0.5)


def cognitive_benchmark(ax):
    d = load("outputs/canonical/cogn_residual/matched_clinical_vs_composite.json")[
        "per_fold"
    ]
    a = d["r2_cognitive_score"]
    b = d["r2_composite_donor_matched"]
    for p, q in zip(a, b):
        ax.plot([0, 1], [p, q], color="#BBBBBB", lw=0.8)
    ax.plot(np.zeros(5), a, "s", ms=4, color=S.C["field"])
    ax.plot(np.ones(5), b, "D", ms=4, color=S.C["model"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Earlier cognitive\ncomposite", "Tissue level\npredictor"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(-0.05, 0.55)
    ax.set_ylabel("Per-fold $R^2$")
    S.grid(ax)


def two_stage(ax):
    d = load(
        "outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json"
    )
    rows = [
        (
            f"{name}\n{d[key]['n_heldout']} scoring donors",
            d[key]["two_stage_minus_cognition"]["delta_r"],
            None,
            S.C["assay"],
            marker,
        )
        for key, name, marker in [
            ("serum_metabolome", "Serum", "o"),
            ("srm_brain_panel", "Post-mortem brain\nproteins", "D"),
        ]
    ]
    forest(ax, rows, "Pearson r increment", (-0.002, 0.014))


def forecasts(ax):
    s = load("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json")
    p = load("outputs/canonical/blood_only_student_outside_the_cohort.json")
    adjusted = load("outputs/canonical/cogn_residual/prognostic_cognitive_slope.json")
    rows = [
        (
            "Serum, endpoint excluded\n86 scoring donors",
            s["pred_vs_slope_r"],
            None,
            S.C["assay"],
            "D",
        ),
        (
            "Serum, adjusted\n175 scoring donors",
            adjusted["sig"]["partial_r"],
            None,
            S.C["assay"],
            "^",
        ),
        (
            "Plasma, from draw onward\n528 scoring donors",
            p["arms"][0]["r"],
            None,
            S.C["assay"],
            "o",
        ),
        (
            "Cognition at plasma draw\n527 scoring donors",
            p["positive_controls"]["arms"][0]["r"],
            None,
            S.C["field"],
            "s",
        ),
    ]
    forest(ax, rows, "Post-draw slope correlation", (-0.07, 0.4))


def integration_rows(full=False):
    a = load("outputs/canonical/multiassay_fused_arms_with_scramble.json")["aggregate"][
        "all_donors"
    ]["contrasts"]["fused_minus_shuffled"]
    b = load("outputs/canonical/srm_fused_arms_with_scramble.json")["aggregate"][
        "all_donors"
    ]["contrasts"]["fused_minus_shuffled"]
    p = load("outputs/canonical/seam_plumbing_vs_tokens.json")["aggregate"]
    rows = [
        (
            "Blood columns − content shuffle",
            a["mean_d_r2"],
            a["mean_d_r2_ci95"],
            S.C["assay"],
            "o",
        ),
        (
            "SRM columns − content shuffle",
            b["mean_d_r2"],
            b["mean_d_r2_ci95"],
            S.C["assay"],
            "s",
        ),
    ]
    if full:
        for file, label in [
            ("multiassay_film_vs_deployed.json", "Blood conditioning − cached predictor"),
            ("srm_film_vs_deployed.json", "SRM conditioning − cached predictor"),
        ]:
            q = load("outputs/canonical/" + file)["aggregate"]
            rows.append(
                (label, q["mean_delta_r2"], q["delta_r2_ci95"], S.C["assay"], "o")
            )
        tokens = load("outputs/canonical/am_tokens_attention_vs_gain.json")[
            "accuracy_across_seeds"
        ]
        rows.append(
            (
                "Platform tokens − content shuffle",
                tokens["four_seed_mean"],
                tokens["constructions"]["t3_on_the_four_seed_means"]["ci95"],
                S.C["assay"],
                "o",
            )
        )
        for file, label in [
            ("am_align_vs_permuted_control_seed42.json", "Alignment − pairing shuffle"),
            (
                "am_panels_vs_shuffled_seed42.json",
                "Full-panel tokens − content shuffle",
            ),
        ]:
            q = load("outputs/canonical/" + file)["aggregate"]
            rows.append(
                (label, q["mean_delta_r2"], q["delta_r2_ci95"], S.C["assay"], "o")
            )
    rows.append(
        (
            "Outcome-bearing token control",
            p["mean_delta_r2"],
            p["delta_r2_ci95"],
            S.C["field"],
            "D",
        )
    )
    return rows


def figure6():
    fig = plt.figure(figsize=(S.WIDTH, 8.55))
    a = S.place(fig, 1.87, 0.32, 1.58, 1.85)
    b = S.place(fig, 5.30, 0.32, 1.66, 1.85)
    c = S.place(fig, 0.80, 3.68, 2.65, 1.55)
    d = S.place(fig, 5.12, 3.68, 1.86, 1.55)
    e = S.place(fig, 2.21, 6.30, 4.65, 1.15)
    forecasts(a)
    matched_auc(b)
    b.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cognitive_benchmark(c)
    two_stage(d)
    rows = integration_rows()
    rows = [(*r[:4], "D" if "control" in r[0] else "o") for r in rows]
    forest(e, rows, "Change in $R^2$ / stated comparator", (-0.05, 0.23))
    E.key(fig, 0.82, 2.78, 6.07, 0.60, [
        E.handle("Endpoint-excluded serum", S.C["assay"], "D"),
        E.handle("Adjusted serum", S.C["assay"], "^"),
        E.handle("Plasma", S.C["assay"], "o"),
        E.handle("Cognition at draw", S.C["field"], "s"),
        E.handle("Nested ResDec-MHE", S.C["model"], "D"),
        E.handle("Matched serum classifier", S.C["assay"], "o"),
        E.handle("Wider serum classifier", S.C["assay"], "s"),
        E.handle("Stored interval", S.C["ink"], line=True),
    ], ncol=3)
    E.key(fig, 0.82, 5.71, 6.06, 0.36, [
        E.handle("Paired fold", S.C["field"], line=True),
        E.handle("Serum increment", S.C["assay"], "o"),
        E.handle("Brain-protein increment", S.C["assay"], "D"),
        E.handle("Zero reference", S.C["field"], line=True, linestyle="--"),
    ], ncol=2)
    E.key(fig, 0.82, 8.03, 6.06, 0.18, [
        E.handle("Assay-input contrast", S.C["assay"], "o"),
        E.handle("Synthetic target control", S.C["field"], "D"),
        E.handle("Stored interval", S.C["ink"], line=True),
    ], ncol=3)
    return finish(fig, "figure6", [(a, "A"), (b, "B"), (c, "C"), (d, "D"), (e, "E")])


def learning(ax):
    d = load("outputs/canonical/learning_curve_k5/learning_curve_results.json")
    frozen = load("outputs/splits.json")["folds"]
    grouped = {}
    training_counts = {}
    for r in d:
        grouped.setdefault(int(r["N"]), []).extend(r["per_fold_r2"])
        counts = (
            [len(fold["train"]) for fold in frozen]
            if r["N"] == 516
            else [
                r["subsample_info"]["per_fold"][str(j)]["train_kept"] for j in range(5)
            ]
        )
        training_counts.setdefault(int(r["N"]), []).extend(counts)
    ns = sorted(grouped)
    vals = [grouped[n] for n in ns]
    positions = [float(np.mean(training_counts[n])) for n in ns]
    ax.boxplot(
        vals,
        positions=positions,
        widths=10,
        showfliers=False,
        boxprops={"color": S.C["field"]},
        medianprops={"color": S.C["model"]},
    )
    for j, v in enumerate(vals):
        ax.plot(
            np.array(training_counts[ns[j]]) + np.linspace(-2, 2, len(v)),
            v,
            "o",
            ms=2,
            mfc="white",
            mec=S.C["field"],
            mew=0.5,
        )
    ax.plot(positions, [np.mean(v) for v in vals], "-o", color=S.C["model"], ms=3)
    ax.axhline(S.anchor("0.2970"), color=S.C["field"], lw=1, ls=(0, (4, 2)))
    ax.set_xticks(positions)
    ax.set_xticklabels([str(n) if n != 516 else "412–413\n(full)" for n in ns])
    ax.get_xticklabels()[-2].set_ha("right")
    ax.get_xticklabels()[-1].set_ha("left")
    ax.set_xlim(80, 455)
    ax.set_xlabel("Training donors per fold")
    ax.set_ylabel("Per-fold $R^2$")
    S.grid(ax)


def supplementary1():
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    a = S.place(fig, 0.68, 0.3, 6.35, 2.15)
    b = S.place(fig, 0.78, 4.15, 2.65, 1.6)
    c = S.place(fig, 5.10, 4.15, 1.9, 1.6)
    OLD[1].panel_c(a)
    a.set_xticklabels(
        [
            "ResDec-MHE" if t.get_text() == "encoder" else t.get_text()
            for t in a.get_xticklabels()
        ]
    )
    a.set_ylabel("Per-fold $R^2$")
    learning(b)
    OLD[1].panel_e(c)
    c.set_xlabel("Scoring-fold-selected $R^2$")
    E.key(fig, 0.80, 3.40, 6.08, 0.54, [
        E.handle("Fold estimate", S.C["field"], open_marker=True),
        E.handle("ResDec-MHE mean", S.C["model"], "D"),
        E.handle("Fold t interval", S.C["ink"], line=True),
        E.handle("TabPFN", S.C["tabpfn"]),
        E.handle("Other model mean", S.C["field"]),
    ], ncol=2)
    E.key(fig, 0.82, 6.36, 6.0, 0.36, [
        E.handle("Fold observation", S.C["field"], open_marker=True),
        E.handle("Mean curve", S.C["model"], line=True),
        E.handle("Ridge reference", S.C["field"], line=True, linestyle="--"),
        E.handle("Null mean / SD", S.C["null"], band=True),
        E.handle("Domain fold", S.C["model"], "o", open_marker=True),
        E.handle("Domain mean", S.C["model"], "D"),
    ], ncol=3)
    joint = S.place(fig, 0.71, 7.15, 1.53, 1.08)
    ecdf = S.place(fig, 3.04, 7.15, 1.53, 1.08)
    summary = S.place(fig, 5.75, 7.15, 1.18, 1.08)
    E.draw_donor_support(joint, ecdf, summary, track)
    E.key(fig, 0.78, 8.75, 6.1, 0.18, [
        E.handle("TabPFN", S.C["tabpfn"], line=True),
        E.handle("ResDec-MHE", S.C["model"], line=True, linestyle="--"),
        E.handle("Shuffled base", S.C["field"], line=True, linestyle=":"),
        E.handle("Equal score", S.C["field"], line=True, linestyle="--"),
    ], ncol=4)
    return finish(fig, supplementary_stem(1), [(a, "A"), (b, "B"), (c, "C"), ((joint, ecdf, summary), "D")])


def supplementary2():
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    a = S.place(fig, 1.82, 0.35, 5.12, 1.72)
    b = S.place(fig, 0.80, 3.34, 2.52, 1.34)
    c = S.place(fig, 4.53, 3.34, 2.41, 1.34)
    nuisance(a, True)
    OLD[2].panel_b(b)
    OLD[2].panel_c(c)
    E.key(fig, 0.81, 2.66, 6.11, 0.36, [
        E.handle("Cell type", S.C["field"], open_marker=True),
        E.handle("Cell-type range", S.C["field"], line=True),
        E.handle("Permutation percentile", S.C["field"], "|"),
        E.handle("Model output", S.C["model"], "D"),
        E.handle("Cognitive target", S.C["alt"], "D"),
    ], ncol=3)
    E.key(fig, 0.83, 5.16, 6.1, 0.36, [
        E.handle("Full-feature reference", S.C["field"], line=True, linestyle="--"),
        E.handle("Enrichment fold", S.C["model"], "o", open_marker=True),
        E.handle("Detectable ratio", S.C["null"], line=True),
        E.handle("Ratio-one reference", S.C["ink"], line=True),
        E.handle("Enrichment mean", S.C["model"], line=True),
        E.handle("PC-reduced ridge", S.C["model"], "o"),
    ], ncol=3)
    ternary = S.place(fig, 0.70, 6.13, 2.50, 2.08)
    profile = S.place(fig, 5.45, 6.13, 1.47, 2.08)
    E.draw_native(ternary, profile)
    E.key(fig, 0.81, 5.73, 6.1, 0.18, [
        E.handle(label, S.C[cls], band=True) for cls, label in [
            ("lead", "SST/NPY/NOS1"), ("neuron", "Other neurons"),
            ("glia", "Glia"), ("other", "Other populations"),
        ]
    ], ncol=4)
    E.key(fig, 0.81, 8.78, 6.1, 0.18, [
        E.handle("DLPFC resource", S.C["ink"], "o", open_marker=True),
        E.handle("Multiregion resource", S.C["ink"], "s"),
        E.handle("Same assigned population", S.C["field"], line=True),
    ], ncol=3)
    return finish(fig, supplementary_stem(2), [(a, "A"), (b, "B"), (c, "C"), ((ternary, profile), "D")])


def full_plant(ax):
    d = load("outputs/canonical/interpretability/plant_signal_readout.json")["per_arm"]
    rows = sorted(
        d.values(), key=lambda x: (x["planted_cell_type"], x["alpha_achieved"])
    )
    for j, r in enumerate(rows):
        col = S.cell_color(r["planted_cell_type"])
        ax.plot(
            r["z_against_other_cell_types"],
            j,
            S.cell_marker(r["planted_cell_type"]),
            ms=4,
            color=col,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [f"{S.short(r['planted_cell_type'])}, {r['alpha_achieved']:.3f}" for r in rows],
        fontsize=7,
    )
    ax.set_xlabel("z relative to other cell types")
    ax.axvline(0, color=S.C["field"], lw=0.8)
    S.grid(ax, "x")


def supplementary3():
    fig = plt.figure(figsize=(S.WIDTH, 6.65))
    a = S.place(fig, 0.82, 0.35, 2.7, 2.25)
    b = S.place(fig, 4.6, 0.35, 2.36, 2.25)
    c = S.place(fig, 2.55, 3.67, 4.40, 2.1)
    OLD[3].panel_c(a)
    for text in a.texts:
        text.set_fontstyle("italic")
    a.set_xticklabels(["Zero", "Donor mean\nsquare-root"])
    OLD[3].panel_e(b)
    b.set_xticklabels(["Zero", "Donor mean\nsquare-root"])
    full_plant(c)
    E.key(fig, 0.81, 3.11, 6.1, 0.36, [
        E.handle("Zero reference", S.C["model"]),
        E.handle("Donor-mean reference", S.C["alt"]),
        E.handle("Mitochondrial gene", S.C["field"], "x"),
        E.handle("Three-target span", S.C["model"], line=True),
    ], ncol=2)
    E.key(fig, 0.81, 6.33, 6.1, 0.18, E.class_handles(), ncol=4)
    return finish(fig, supplementary_stem(3), [(a, "A"), (b, "B"), (c, "C")])


def external_markers(ax):
    d = load("outputs/canonical/interpretability/marker_identity_across_cohorts.json")[
        "seaad_by_region"
    ]
    rows = sorted(
        d.items(), key=lambda x: x[1]["target_markers"]["SST"]["share_rank_1"]
    )
    labels = []
    for j, (reg, row) in enumerate(rows):
        for val, col, marker in [
            (row["target_markers"]["SST"], S.C["lead"], "D"),
            (row["positive_controls"]["Microglia"], S.C["glia"], "s"),
        ]:
            n = val.get("n", row["n_donors_scored"])
            p = val["share_rank_1"]
            lo, hi = OLD[4].wilson(round(p * n), n)
            interval(ax, p * 100, [lo * 100, hi * 100], j, col, marker)
        labels.append(
            f"{'frontoinsular' if reg == 'FI' else OLD[4].REGION[reg]}  {row['target_markers']['SST'].get('n', row['n_donors_scored'])}/{row['positive_controls']['Microglia'].get('n', row['n_donors_scored'])}"
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Donors leading on marker, %")
    ax.set_xlim(-3, 106)
    S.grid(ax, "x")


def supplementary4():
    fig = plt.figure(figsize=(S.WIDTH, 8.25))
    a = S.place(fig, 1.91, 0.32, 4.97, 2.04)
    external_markers(a)
    E.key(fig, 0.81, 2.95, 6.11, 0.36, [
        E.handle("SST", S.C["lead"], "D"), E.handle("CSF1R", S.C["glia"], "s"),
        E.handle("Wilson interval", S.C["ink"], line=True),
    ], ncol=2)
    heat = S.place(fig, 2.83, 3.91, 2.57, 3.40)
    consensus = S.place(fig, 5.69, 3.91, 0.55, 3.40)
    cb = S.place(fig, 6.43, 3.91, 0.10, 3.40)
    E.draw_gene_evidence(heat, consensus, cb, track)
    E.key(fig, 0.82, 7.94, 6.06, 0.18, [
        E.handle("Consensus threshold met", S.C["ink"]),
        E.handle("Other consensus pair", S.C["ink"], open_marker=True),
    ], ncol=2)
    return finish(fig, supplementary_stem(4), [(a, "A"), ((heat, consensus, cb), "B")])


def supplementary5():
    d = load("outputs/canonical/brain_signal_in_time.json")
    b = load("outputs/canonical/blood_stacked_signal_in_time.json")
    s = load("outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json")
    fig = plt.figure(figsize=(S.WIDTH, 7.60))
    axes = [S.place(fig, 0.72, 0.35 + 2.36 * j, 6.15, 1.35) for j in range(3)]
    ax = axes[0]
    for key, label, col, ls in [
        (
            "r_prediction_vs_composite_at_this_lag",
            "Tissue prediction",
            S.C["model"],
            "-",
        ),
        (
            "cognition_autocorrelation_death_vs_this_lag",
            "Cognition autocorrelation",
            S.C["field"],
            "--",
        ),
    ]:
        ax.plot(
            range(8),
            [r[key] for r in d["bins"]],
            ls + "o",
            ms=3,
            color=col,
            label=label,
        )
    ax.set_xticks(range(8))
    ax.set_xticklabels(lag_labels(d["bins"]))
    ax.set_ylabel("Pearson r")
    ax.set_xlabel("Lag bin, years / donors")
    ax.legend(fontsize=7, loc="upper right")
    ax.get_legend().remove()
    S.grid(ax)
    ax = axes[1]
    for key, label, col, marker in [
        ("blood", "Blood stack", S.C["assay"], "o"),
        ("brain_on_the_blood_donors", "Tissue hybrid", S.C["model"], "D"),
    ]:
        bins = b["arms"][key]["bins"]
        ax.plot(
            range(8),
            [x["partial_r_holding_the_death_composite_fixed"] for x in bins],
            "-" + marker,
            color=col,
            ms=3,
            label=label,
        )
    ax.set_xticks(range(8))
    ax.set_xticklabels(lag_labels(b["arms"]["blood"]["bins"]))
    ax.set_xlabel("Lag bin, years / matched donors")
    ax.set_ylabel("Endpoint-adjusted partial r")
    ax.legend(fontsize=7)
    ax.get_legend().remove()
    S.grid(ax)
    ax = axes[2]
    data = s["by_tercile_for_reading_only"]
    rows = list(data.values())
    ax.plot(
        [v["median_interval_y"] for v in rows],
        [v["r"] for v in rows],
        "-o",
        color=S.C["assay"],
        ms=4,
    )
    ax.set_xlabel("Draw-to-death interval, years")
    ax.set_ylabel("Residual correlation")
    S.grid(ax)
    E.key(fig, 0.83, 2.26, 6.08, 0.18, [
        E.handle("ResDec-MHE", S.C["model"], line=True),
        E.handle("Cognition autocorrelation", S.C["field"], line=True, linestyle="--"),
    ], ncol=2)
    E.key(fig, 0.83, 4.62, 6.08, 0.18, [
        E.handle("Blood stack", S.C["assay"], "o"),
        E.handle("ResDec-MHE", S.C["model"], "D"),
    ], ncol=2)
    E.key(fig, 0.83, 7.05, 6.08, 0.18, [
        E.handle("Draw-interval third", S.C["assay"]),
        E.handle("Ordered thirds", S.C["assay"], line=True),
    ], ncol=2)
    return finish(fig, supplementary_stem(5), list(zip(axes, "ABC")))


def supplementary6():
    d = load("outputs/canonical/decline_arm_two_seed_score.json")
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    a = S.place(fig, 0.72, 0.35, 2.4, 1.7)
    b = S.place(fig, 4.5, 0.35, 2.43, 1.7)
    c = S.place(fig, 2.1, 3.13, 4.85, 1.8)
    e = S.place(fig, 2.1, 5.67, 4.85, 0.72)
    for j, (seed, row) in enumerate(d["per_seed"].items()):
        a.plot(
            np.full(5, j),
            row["per_fold_r2"],
            "o",
            ms=3,
            color=S.C["model"] if j == 0 else S.C["alt"],
        )
        a.plot(
            [j - 0.17, j + 0.17],
            [row["mean_r2"]] * 2,
            lw=2,
            color=S.C["model"] if j == 0 else S.C["alt"],
        )
    seed_rows = list(d["per_seed"].values())
    for left, right in zip(seed_rows[0]["per_fold_r2"], seed_rows[1]["per_fold_r2"]):
        a.plot([0, 1], [left, right], color=S.C["field"], lw=0.5, zorder=0)
    a.set_xticks([0, 1])
    a.set_xticklabels(["Seed42", "Seed21"])
    a.set_ylabel("Historical slope target $R^2$")
    a.axhline(0, color=S.C["field"], lw=0.7)
    S.grid(a)
    OLD[6].panel_f(b)
    b.set_ylabel("r with whole-history slope")
    recolor(b, S.C["model"], S.C["assay"])
    recolor(b, S.C["alt"], S.C["assay"])
    for text in b.texts:
        label = text.get_text().split("\n")[0]
        names = {
            "bulk brain": "Bulk brain",
            "serum metabolome": "Serum",
            "serum lipidome": "Lipidome",
            "serum oxylipins": "Oxylipins",
            "plasma proteome": "Plasma",
        }
        if label in names:
            text.set_text(text.get_text().replace(label, names[label]))
    serum = load(
        "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json"
    )
    others = load("outputs/canonical/modalities_snapshot/all_arms_vs_decline.json")
    rows = [
        ("Serum, 86 scoring donors", serum["pred_vs_slope_r"], None, S.C["assay"], "D"),
        ("Plasma, 423 scoring donors", others["plasma"]["r"], None, S.C["assay"], "o"),
        (
            "Lipidome, 66 scoring donors",
            others["lipidome"]["r"],
            None,
            S.C["assay"],
            "s",
        ),
    ]
    forest(c, rows, "r with endpoint-excluded slope", (-0.1, 0.4))
    direct = load("outputs/canonical/modalities_snapshot/serum_predicts_decline.json")
    forest(
        e,
        [("Slope-trained serum, 125 donors", direct["r"], None, S.C["assay"], "o")],
        "Pearson r with post-draw slope",
        (-0.2, 0.2),
    )
    conversion = load(
        "outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json"
    )
    co = S.place(fig, 2.1, 7.55, 4.85, 0.85)
    rows = [
        (
            "Serum signature",
            conversion["hr"]["sig"]["hr"],
            conversion["hr"]["sig"]["ci95"],
            S.C["assay"],
            "D",
        ),
        (
            "Cognition at draw",
            conversion["hr"]["cogn_draw"]["hr"],
            conversion["hr"]["cogn_draw"]["ci95"],
            S.C["field"],
            "s",
        ),
    ]
    forest(co, rows, "Dementia conversion hazard ratio", (0.2, 1.4), zero=1)
    E.key(fig, 0.83, 2.57, 6.08, 0.36, [
        E.handle("Seed 42", S.C["model"]), E.handle("Seed 21", S.C["alt"]),
        E.handle("Paired fold", S.C["field"], line=True),
        E.handle("Seed mean", S.C["model"], line=True),
    ], ncol=2)
    E.key(fig, 0.83, 5.27, 6.08, 0.18, [
        E.handle("Serum", S.C["assay"], "D"),
        E.handle("Plasma", S.C["assay"], "o"),
        E.handle("Lipidome", S.C["assay"], "s"),
    ], ncol=3)
    E.key(fig, 0.83, 6.98, 6.08, 0.18, [
        E.handle("Slope-trained serum", S.C["assay"]),
        E.handle("Zero reference", S.C["field"], line=True, linestyle="--"),
    ], ncol=2)
    E.key(fig, 0.83, 8.76, 6.08, 0.18, [
        E.handle("Serum signature", S.C["assay"], "D"),
        E.handle("Cognition at draw", S.C["field"], "s"),
        E.handle("Stored Cox interval", S.C["ink"], line=True),
    ], ncol=3)
    return finish(
        fig,
        supplementary_stem(6),
        [(a, "A"), (b, "B"), (c, "C"), (e, "D"), (co, "E")],
    )


def supplementary7():
    fig = plt.figure(figsize=(S.WIDTH, 4.1))
    a = S.place(fig, 0.70, 0.35, 2.5, 2.25)
    b = S.place(fig, 5.13, 0.35, 1.85, 2.25)
    OLD[6].panel_e(a)
    recolor(a, S.C["model"], S.C["assay"])
    OLD[6].panel_d(b)
    recolor(b, S.C["model"], S.C["assay"])
    recolor(b, S.C["alt"], S.C["model"])
    b.set_yticklabels(
        [
            "Nested ResDec-MHE\nn=113",
            "Serum classifier\n209 donors",
            "Education\n209 donors",
            "Sex\n209 donors",
            "Age at death\n209 donors",
        ]
    )
    b.set_xlabel("AUC in Braak IV–VI stratum")
    # Point identity is bound to its clinical row, independently of artist order.
    marker_rows = {4: ("D", S.C["model"]), 3: ("s", S.C["assay"])}
    for line in b.lines:
        if len(line.get_xdata()) == 1 and len(line.get_ydata()) == 1:
            y = float(line.get_ydata()[0])
            if y in marker_rows:
                marker, colour = marker_rows[y]
                assert line.get_markerfacecolor() == colour
                line.set_marker(marker)
    E.key(fig, 0.81, 3.02, 6.09, 0.78, [
        E.handle("Lowest flagged fraction", S.C["assay"], "D"),
        E.handle("Other recorded setting", S.C["assay"], "o", open_marker=True),
        E.handle("Prevalence reference", S.C["ink"], line=True),
        E.handle("Nested ResDec-MHE", S.C["model"], "D"),
        E.handle("Wider serum classifier", S.C["assay"], "s"),
        E.handle("Stored interval", S.C["ink"], line=True),
        E.handle("Demographic marginal", S.C["field"], "o"),
        E.handle("Chance reference", S.C["ink"], line=True, linestyle="--"),
    ], ncol=2)
    return finish(fig, supplementary_stem(7), [(a, "A"), (b, "B")])


def supplementary8():
    fig = plt.figure(figsize=(S.WIDTH, 8.0))
    ax = S.place(fig, 2.22, 0.35, 4.70, 3.05)
    forest(
        ax, [(*r[:4], "D" if "control" in r[0] else "o") for r in integration_rows(True)],
        "Change in $R^2$ / stated comparator", (-0.07, 0.23)
    )
    d = load("outputs/canonical/modality_shared_and_unique_signal.json")
    b = S.place(fig, 2.22, 4.28, 4.70, 1.48)
    c = S.place(fig, 2.22, 6.53, 4.70, 0.72)
    names = {
        "tissue_model": "Tissue",
        "srm": "SRM",
        "metabolon": "serum",
        "baker": "lipidome",
    }
    rows = [
        (
            " + ".join(names[x] for x in r["layers"]) + f"\n{r['n']} donors",
            r["gain_over_the_best_single"],
            r["gain_ci95"],
            S.C["assay"],
            "o",
        )
        for r in d["fusion"]["arms"]
    ]
    forest(b, rows, "Pearson increment / best layer", (-0.08, 0.065))
    rows = [
        (
            "All seven layers, 516 donors"
            if j == 0
            else "Four signal layers, 516 donors",
            r["gain_over_the_best_single_where_both_are_defined"],
            r["gain_ci95"],
            S.C["assay"],
            "s",
        )
        for j, r in enumerate(d["joint_latent"]["arms"])
    ]
    forest(c, rows, "Pearson increment / best layer", (-0.08, 0.065))
    E.key(fig, 0.82, 3.89, 6.07, 0.18, [
        E.handle("Assay-input contrast", S.C["assay"]),
        E.handle("Synthetic target control", S.C["field"], "D"),
        E.handle("Stored interval", S.C["ink"], line=True),
    ], ncol=3)
    E.key(fig, 0.82, 6.11, 6.07, 0.18, [
        E.handle("Score combiner", S.C["assay"]),
        E.handle("Zero reference", S.C["field"], line=True, linestyle="--"),
    ], ncol=2)
    E.key(fig, 0.82, 7.77, 6.07, 0.18, [
        E.handle("Joint latent", S.C["assay"], "s"),
        E.handle("Stored interval", S.C["ink"], line=True),
    ], ncol=2)
    return finish(fig, supplementary_stem(8), [(ax, "A"), (b, "B"), (c, "C")])


def supplementary9():
    a = load("outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json")
    b = load("outputs/canonical/blood_encoder_residual/arm_vs_null.json")
    c = load("outputs/canonical/blood_encoder_composite/arm_vs_null.json")
    fig = plt.figure(figsize=(S.WIDTH, 5.42))
    axes = [
        S.place(fig, 0.75 + 3.62 * (j % 2), 0.40 + 2.22 * (j // 2), 2.45, 1.40)
        for j in range(4)
    ]
    records = [
        a,
        b,
        c,
        {
            "paired_difference": c["encoder_increment_rho"],
            "interval": c["encoder_increment_interval"],
        },
    ]
    heads = [
        "Cognition: label comparison",
        "Residual: encoder labels",
        "Residual: composite labels",
        "Residual: base increment",
    ]
    for ax, row, head in zip(axes, records, heads):
        ax.text(
            0.02, 0.94, head, transform=ax.transAxes, ha="left", va="top", fontsize=7
        )
        ax.plot(row["interval"], [0, 0], color=S.C["assay"], lw=1.5)
        ax.plot(row["paired_difference"], 0, "D", color=S.C["assay"], ms=5)
        vals = list(row.get("per_fold_difference", {}).values())
        if vals:
            ax.plot(
                vals,
                np.linspace(-0.15, 0.15, len(vals)),
                "o",
                ms=3,
                mfc="white",
                mec=S.C["assay"],
            )
        ax.set_xlim(-0.3, 0.7)
        ax.set_ylim(-0.45, 0.45)
        ax.set_yticks([])
        ax.axvline(0, color=S.C["field"], lw=0.7, ls="--")
        ax.set_xlabel("Paired Spearman difference")
        S.grid(ax, "x")
    E.key(fig, 0.82, 4.96, 6.08, 0.36, [
        E.handle("Fold mean over four seeds", S.C["assay"], "o", open_marker=True),
        E.handle("Aggregate contrast", S.C["assay"], "D"),
        E.handle("Stored fold interval", S.C["assay"], line=True),
        E.handle("Zero reference", S.C["field"], line=True, linestyle="--"),
    ], ncol=2)
    return finish(fig, supplementary_stem(9), list(zip(axes, "ABCD")))


MAIN = {1: framework, 2: figure2, 3: figure3, 4: figure4, 5: figure5, 6: figure6}
SUPP = {
    1: supplementary1,
    2: supplementary2,
    3: supplementary3,
    4: supplementary4,
    5: supplementary5,
    6: supplementary6,
    7: supplementary7,
    8: supplementary8,
    9: supplementary9,
}


def registered_inputs():
    """Known direct legacy CSV/anchor reads, code, ledger and regional matrix traces."""
    paths = list(HERE.rglob("*.py"))
    paths += [
        S.ROOT / "docs/manuscript/number_ledger.json",
        S.ROOT / "tables/baseline_table.csv",
        S.ROOT / "outputs/pipeline/baseline_results_classical.csv",
    ]
    paths += [
        S.ROOT / f"outputs/baselines/{name}/results.csv"
        for name in (
            "cloudpred",
            "cloudpred_pertype",
            "gpio",
            "mixmil",
            "perceiver_io",
            "scphase",
        )
    ]
    consensus = (
        S.ROOT
        / "outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus"
    )
    paths += [consensus / "per_gene_consensus.csv", consensus / "summary.json"]
    # The helper imports the stored-trace producer for path/score functions only.
    from fig4_alt_c import SRC, producer

    p = producer()
    paths += [SRC, p.COV, S.ROOT / "src/analysis/whole_model/method_registry.py"]
    for region in p.REGIONS:
        paths += list(p.donor_mean_paths(region).values())
    for path in paths:
        if path.is_file():
            track(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", nargs="*", type=int, choices=range(1, 7))
    parser.add_argument("--supplementary", nargs="*", type=int, choices=range(1, 7))
    parser.add_argument("--map-only", action="store_true")
    parser.add_argument("--biological-story", action="store_true",
                        help="Compatibility alias: biological-story figures are now the default")
    parser.add_argument("--no-supplementary", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=S.OUT)
    parser.add_argument("--publication-contract", type=Path,
                        help="Explicit reviewed catalogue for staging; defaults to the current publication contract")
    args = parser.parse_args(argv)
    if args.publication_contract is not None:
        from framework_portfolio import configure_publication
        configure_publication(args.publication_contract)
    S.OUT = args.output_dir.resolve()
    S.OUT.mkdir(parents=True, exist_ok=True)
    start()
    (S.OUT / "supplementary").mkdir(exist_ok=True)
    registered_inputs()
    from biological_story_views import render
    from portfolio_captions import write_map

    if not args.map_only:
        all_plates = args.main is None and args.supplementary is None
        mains = list(range(1, 7)) if all_plates else (args.main or [])
        supps = list(range(1, 7)) if all_plates else (args.supplementary or [])
        if 1 in mains:
            framework()
        render(sys.modules[__name__], S.OUT, mains=[n for n in mains if n != 1],
               supplement=not args.no_supplementary,
               supplements=[supplementary_family(n) for n in supps])
    write_map(INPUTS, RENDERS, out_dir=S.OUT)


if __name__ == "__main__":
    main()
