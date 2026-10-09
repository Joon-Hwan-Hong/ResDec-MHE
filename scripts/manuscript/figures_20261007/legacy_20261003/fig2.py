"""Figure 2. Controls on the predictive signal, and recovery of a planted signal.

RUN: .venv/bin/python scripts/manuscript/figures/fig2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


def panel_a(ax):
    """What the handling covariates reach, on the target and on the model's own output."""
    nz = S.load("outputs/canonical/interpretability/nuisance_explains_prediction.json")
    q = S.load("outputs/canonical/interpretability/rna_quality_nuisance.json")
    ct = S.load("outputs/canonical/interpretability/celltype_row_vs_technical.json")
    assert abs(nz["TARGET ~ nuisance"]["cv_r2"] - S.anchor("-0.0013")) < 1e-9
    assert abs(nz["PREDICTION ~ nuisance"]["cv_r2"] - S.anchor("0.0696")) < 1e-9

    tech = [v["pc1_cv_r2"] for v in ct["per_cell_type"].values()]
    bio = [v["biology_pc1_cv_r2"] for v in ct["per_cell_type"].values()]
    rows = [
        ("cognitive score", nz["TARGET ~ nuisance"]["cv_r2"],
         nz["TARGET ~ nuisance"]["perm_95th"], "alt", None),
        ("model's own output", nz["PREDICTION ~ nuisance"]["cv_r2"],
         nz["PREDICTION ~ nuisance"]["perm_95th"], "model", None),
        ("with RNA-quality\nproxies",
         q["block_level_with_quality"]["target"]["cv_r2_technical_plus_quality"],
         q["block_level_with_quality"]["target"]["perm_95th_with_quality"], "alt", None),
        ("each cell type's PC1", None, None, "field", tech),
        ("PC1 from age, sex,\neducation", None, None, "field", bio),
    ]
    y = np.arange(len(rows))[::-1]
    for row, (label, est, perm, kind, cloud) in zip(y, rows):
        if cloud is not None:
            ax.plot(cloud, np.full(len(cloud), row), "o", ms=2.6, mfc="white",
                    mec=S.C[kind], mew=0.7, zorder=3)
            ax.plot([min(cloud), max(cloud)], [row, row], color=S.C[kind], lw=0.7, zorder=2)
        else:
            # The control is the reason this panel exists, and on the two rows where the estimate
            # sits at essentially zero the diamond covered it at the old ordering. Drawn over the
            # estimate, it reads as a tick through the marker rather than disappearing behind it.
            ax.plot(est, row, "D", ms=4.4, mfc=S.C[kind], mec="white", mew=0.5, zorder=4)
            ax.plot(perm, row, "|", ms=9, mec=S.C["field"], mew=1.2, zorder=5)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], linespacing=1.2)
    ax.set_ylim(-0.75, len(rows) - 0.25)
    ax.set_xlabel("$R^2$ from covariates")
    S.grid(ax, axis="x")


def panel_b(ax):
    """Accuracy against how many principal components the profile is reduced to."""
    d = S.load("outputs/canonical/interpretability/pseudobulk_pc_dimensionality.json")
    ks = sorted(int(k) for k in d["curve"])
    vals = [d["curve"][str(k)] for k in ks]
    ridge = S.anchor("0.2970")
    ax.axhline(ridge, color=S.C["field"], lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.axhline(0.9 * ridge, color=S.C["field"], lw=0.7, ls=(0, (1, 2)), zorder=2)
    ax.plot(ks, vals, "-o", color=S.C["model"], ms=3.2, mfc=S.C["model"],
            mec="white", mew=0.5, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 120])
    ax.set_xticklabels(["1", "3", "10", "30", "120"])
    ax.set_xlabel("principal components")
    ax.set_ylabel("cross-validated $R^2$")
    ax.set_ylim(-0.06, ridge * 1.22)
    ax.text(1.05, ridge, "all features", color=S.C["field"], fontsize=6, va="bottom")
    S.grid(ax)


def panel_c(ax):
    """Synaptic programmes in the model's feature selection, against a matched background."""
    d = S.load("outputs/canonical/interpretability/synaptic_programs_in_tabpfn_selection.json")
    labels = {"SynGO_2024": "SynGO", "GO_Cellular_Component_2025": "GO cellular\ncomponent"}
    assert abs(d["results"]["SynGO_2024"]["mean_ratio"] - S.anchor("0.851")) < 5e-4
    assert abs(d["results"]["GO_Cellular_Component_2025"]["mean_ratio"] - S.anchor("0.789")) < 5e-4

    x = np.arange(len(labels))
    for i, (key, label) in enumerate(labels.items()):
        r = d["results"][key]
        folds = [f["ratio"] for f in r["per_fold"].values()]
        ax.plot(np.full(len(folds), i), folds, "o", ms=2.8, mfc="white",
                mec=S.C["model"], mew=0.7, zorder=3)
        ax.plot([i - 0.22, i + 0.22], [r["mean_ratio"]] * 2, color=S.C["model"],
                lw=1.8, zorder=4)
        ax.plot([i - 0.22, i + 0.22], [r["detectable_ratio_80pct"]] * 2,
                color=S.C["null"], lw=1.4, zorder=2)

    ax.axhline(1.0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.text(-0.45, 1.0, "no enrichment", fontsize=5.8, color=S.C["ink"], va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels.values()), linespacing=1.2)
    ax.set_xlim(-0.55, len(labels) - 0.05)
    ax.set_ylabel("ratio to matched background")
    S.grid(ax)


def panel_d(ax):
    """Recovery of an artificial signal planted in a sparse and in an abundant cell type."""
    d = S.load("outputs/canonical/interpretability/plant_signal_readout.json")
    series = {"Splatter": ("lead", S.LEAD_LABEL), "Astrocyte": ("glia", "Astrocyte")}
    for cell, (kind, label) in series.items():
        arms = [v for k, v in d["per_arm"].items() if v["planted_cell_type"] == cell]
        arms.sort(key=lambda a: a["alpha_achieved"])
        xs = [a["alpha_achieved"] for a in arms]
        zs = [a["z_against_other_cell_types"] for a in arms]
        ax.plot(xs, zs, S.MARKER[kind], ms=5.2, mfc=S.C[kind], mec="white", mew=0.6, zorder=4)
        for a, x, z in zip(arms, xs, zs):
            ax.annotate(str(a["rank_within_arm"]), (x, z),
                        textcoords="offset points",
                        xytext=(0, 8 if kind == "lead" else -12), ha="center",
                        fontsize=5.6, color=S.C[kind])
        ax.text(0.055, 19.4 if kind == "lead" else 5.6,
                f"{label}, {arms[0]['median_cells']} nuclei per donor",
                fontsize=6.2, color=S.C[kind], fontweight="bold", ha="left", va="center")
    ax.axhline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_xlabel("planted signal strength")
    ax.set_ylabel("z against other cell types")
    ax.set_ylim(-3.6, 22.0)
    ax.set_xlim(0.045, 0.395)
    S.grid(ax)


def main() -> None:
    S.start()
    r1_y, r1_h = 0.22, 1.85
    r2_y = r1_y + r1_h + 0.72
    r2_h = 1.75
    height = r2_y + r2_h + 0.52

    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_a = S.place(fig, 1.18, r1_y, 2.30, r1_h)
    ax_b = S.place(fig, 4.60, r1_y, 2.35, r1_h)
    ax_c = S.place(fig, 1.18, r2_y, 2.20, r2_h)
    ax_d = S.place(fig, 4.60, r2_y, 2.35, r2_h)

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)
    S.letters(fig, ((ax_a, "A"), (ax_b, "B"), (ax_c, "C"), (ax_d, "D")))
    S.write(fig, "figure2")


if __name__ == "__main__":
    main()
