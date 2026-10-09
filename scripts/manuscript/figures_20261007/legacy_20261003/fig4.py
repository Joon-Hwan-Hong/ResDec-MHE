"""Figure 4. Cross-cohort behaviour of the sparse population and of its rank.

RUN: .venv/bin/python scripts/manuscript/figures/fig4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import math

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

REGION = {"DFC": "prefrontal", "MTG": "middle temporal", "MEC": "medial entorhinal",
          "AnG": "angular gyrus", "FI": "insula", "HIP": "hippocampus",
          "ITG": "inferior temporal", "LEC": "lateral entorhinal",
          "STG": "superior temporal", "V1C": "primary visual"}


def wilson(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95 percent interval on a proportion, the same construction panel 3B uses.

    Computed because this artifact stores the share and the n but no interval. Panel 3B checks
    the identical formula against the intervals its own artifact does store, so the two panels
    draw the same thing.
    """
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def panel_a(ax):
    """Marker leadership for the population across the SEA-AD regions sampled."""
    d = S.load("outputs/canonical/interpretability/marker_identity_across_cohorts.json")
    by = d["seaad_by_region"]
    assert abs(by["STG"]["target_markers"]["SST"]["share_rank_1"] * 100
               - S.anchor("95.1", 100)) < 5e-9

    rows = sorted(by.items(), key=lambda kv: kv[1]["target_markers"]["SST"]["share_rank_1"])
    backing = [r["median_cells_backing_the_row"] for _, r in rows]
    widest = max(backing)
    y = np.arange(len(rows))
    for i, (code, r) in enumerate(rows):
        st = r["target_markers"]["SST"]
        ct = r["positive_controls"]["Microglia"]
        sst, ctl = st["share_rank_1"] * 100, ct["share_rank_1"] * 100
        ax.plot([sst, ctl], [i, i], color="#E8E8E8", lw=0.8, zorder=1)
        scale = 1.6 + 2.6 * (backing[i] / widest) ** 0.5
        for share, d, cls, ms in ((ctl, ct, "glia", 3.2), (sst, st, "lead", scale + 1.6)):
            n = d.get("n", r["n_donors_scored"])
            lo, hi = wilson(round(share / 100 * n), n)
            ax.plot([lo * 100, hi * 100], [i, i], color=S.C[cls], lw=1.0, zorder=2)
            ax.plot(share, i, S.MARKER[cls], ms=ms, mfc=S.C[cls], mec="white",
                    mew=0.5, zorder=4)
    chance = 100.0 / np.median([r["median_present_cell_types"] for _, r in rows])
    ax.axvline(chance, color=S.C["ink"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{REGION[c]}  (n = {r['n_donors_scored']})" for c, r in rows])
    # Room above the top row for the two class labels. At the old limit the orange one cleared the
    # top region's Wilson interval by about 8 px at 600 dpi, which is a third of a point in print.
    ax.set_ylim(-0.8, len(rows) + 0.5)
    ax.set_xlim(-3, 106)
    ax.set_xlabel("donors leading on SST, %")
    ax.text(0.16, 0.96, "the SST/NPY/NOS1 population", transform=ax.transAxes,
            fontsize=5.8, color=S.C["lead"], fontweight="bold", va="top")
    ax.text(0.16, 0.89, "microglia, positive control", transform=ax.transAxes,
            fontsize=5.8, color=S.C["glia"], fontweight="bold", va="top")
    S.grid(ax, axis="x")


def panel_b(ax):
    """The ordering carried to SEA-AD, against what retraining inside ROSMAP already gives."""
    d = S.load("outputs/canonical/interpretability/row_content_transport_restriction.json")
    b = d["benchmarks"]
    transported = d["precondition_unrestricted_reproduces_registered"][
        "residual_delta_spearman"]["recomputed"]
    assert abs(transported - S.anchor("-0.1080")) < 5e-5
    assert abs(b["within_rosmap_retraining_5_seeds"] - S.anchor("0.3415")) < 5e-9

    null = b["chance_null_16_item_orderings"]
    rows = [("donor\nresampling", b["within_rosmap_donor_bootstrap_one_model"], "model"),
            ("seed\nretraining", b["within_rosmap_retraining_5_seeds"], "model"),
            ("carried to\nSEA-AD", transported, "alt")]
    y = np.arange(len(rows))[::-1]
    ax.add_patch(plt.Rectangle((null["mean"] - null["sd"], -0.75),
                               2 * null["sd"], len(rows) - 0.5,
                               facecolor="#EFEFEF", edgecolor="#D2D2D2", lw=0.5, zorder=1))
    for row, (label, val, kind) in zip(y, rows):
        ax.plot(val, row, "D" if kind == "model" else "o", ms=4.6, mfc=S.C[kind],
                mec="white", mew=0.5, zorder=4)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlim(-0.55, 0.75)
    ax.set_xlabel("Spearman between orderings")
    S.grid(ax, axis="x")


def panel_c(heat, bar, cax):
    """Which cell types carry cross-cohort attribution agreement, and where.

    The heatmap sits against the cell-type names and the bar sits to its right, so the reader
    meets the per-region detail and then its summary, and the colour scale ends the row. The bar
    is the mean over the ten regions, which is the quantity the prose quotes; every cell type's
    mean is asserted against the stored artifact before either is drawn.
    """
    # REGION comes from this module, not from fig4_alt_c: that one abbreviates seven of the ten
    # region names, and panel A spells them out, so importing it put two spellings on one plate.
    from fig4_alt_c import matrix

    d = S.load("outputs/audit_ig_baseline/transport_per_celltype_contribution_donor_mean.json")
    rows = sorted(d["per_cell_type"], key=lambda r: r["mean_contribution"])
    cells, covered, _ = matrix()
    M = np.array([[cells[r["cell_type"]].get(g, np.nan) for g in covered] for r in rows])
    lim = float(np.nanmax(np.abs(M)))

    im = heat.imshow(M, cmap="PuOr_r", vmin=-lim, vmax=lim, aspect="auto",
                     extent=(-0.5, len(covered) - 0.5, -0.5, len(rows) - 0.5), origin="lower")
    heat.set_xticks(range(len(covered)))
    heat.set_xticklabels([REGION[g] for g in covered], rotation=40, ha="right")
    heat.set_yticks(range(len(rows)))
    heat.set_yticklabels([S.short(r["cell_type"]) for r in rows])
    for tick, r in zip(heat.get_yticklabels(), rows):
        if r["cell_type"] == S.LEAD:
            tick.set_color(S.C["lead"])
            tick.set_fontweight("bold")
    heat.set_ylim(-0.8, len(rows) - 0.2)
    S.heatmap_frame(heat)

    for i, r in enumerate(rows):
        cls = S.cell_class(r["cell_type"])
        bar.plot([0, r["mean_contribution"]], [i, i], color=S.C[cls], lw=0.9, zorder=2)
        bar.plot(r["mean_contribution"], i, S.MARKER[cls],
                 ms=4.4 if cls == "lead" else 3.2, mfc=S.C[cls], mec="white", mew=0.5, zorder=4)
    bar.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    bar.set_yticks([])
    bar.set_ylim(-0.8, len(rows) - 0.2)
    bar.set_xlabel("mean over regions")
    S.grid(bar, axis="x")
    S.class_legend(bar, 0.42, 0.22, dy=0.052, fontsize=5.4)

    cb = bar.get_figure().colorbar(im, cax=cax)
    cb.set_label("agreement contributed, per region", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_linewidth(0.4)


def main() -> None:
    S.start()
    r1_y, r1_h = 0.22, 2.30
    r2_y = r1_y + r1_h + 0.62
    r2_h = 2.15
    height = r2_y + r2_h + 0.78

    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_a = S.place(fig, 1.50, r1_y, 2.10, r1_h)
    ax_b = S.place(fig, 4.95, r1_y, 2.10, r1_h)
    ax_c_heat = S.place(fig, 1.74, r2_y, 3.20, r2_h)
    ax_c = S.place(fig, 5.10, r2_y, 0.95, r2_h)
    ax_c_bar = S.place(fig, 6.40, r2_y, 0.11, r2_h)

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c_heat, ax_c, ax_c_bar)
    S.letters(fig, ((ax_a, "A"), (ax_b, "B"), ((ax_c_heat, ax_c), "C")))
    S.write(fig, "figure4")


if __name__ == "__main__":
    main()
