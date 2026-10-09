"""Figure 3. Single cell-type removal, and the identity of the cell type it places first.

RUN: .venv/bin/python scripts/manuscript/figures/fig3.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

SEEDS = ["seed42", "__p5_canonical_seed21", "__p5_canonical_seed67",
         "__p5_canonical_seed426", "__p5_canonical_seed2000"]


def wilson(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95 percent interval on a proportion.

    Computed rather than read because the artifact stores the interval for some rows and not
    others; the rows that do store one are asserted against this, so the panel's intervals are
    all the same construction.
    """
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def panel_a(ax):
    """Removal cost per cell type, across five independently trained models."""
    rows = S.load("outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]
    rows = sorted(rows, key=lambda r: r["loco_mean_5seeds"])
    # The range the Results quotes is ONE model's. Asserting it against this table's seed-42
    # column ties the panel to the prose and keeps the two artifacts honest with each other;
    # what the panel DRAWS is the five-model range, which is wider and is what the caption says.
    assert abs(min(r["loco_seed42"] for r in rows) - S.anchor("-0.00077")) < 5e-7
    assert abs(max(r["loco_seed42"] for r in rows) - S.anchor("0.00332")) < 5e-7
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        cls = S.cell_class(r["cell_type"])
        ax.plot([r["loco_min"], r["loco_max"]], [i, i], color=S.C[cls], lw=1.1,
                solid_capstyle="butt", zorder=2)
        ax.plot(r["loco_mean_5seeds"], i, S.MARKER[cls], ms=4.4 if cls == "lead" else 3.2,
                mfc=S.C[cls], mec="white", mew=0.5, zorder=4)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([S.short(r["cell_type"]) for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r["cell_type"] == S.LEAD:
            tick.set_color(S.C["lead"])
            tick.set_fontweight("bold")
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlabel("$\\Delta R^2$ when removed")
    S.class_legend(ax, 0.58, 0.40)
    S.grid(ax, axis="x")


def panel_b(ax):
    """How often this population leads its donor on a marker, against settled cell types."""
    m = S.load("outputs/canonical/interpretability/"
               "splatter_marker_identity_deployed_by_component.json")["by_component"]["dlpfc_only"]
    assert abs(m["target_markers"]["SST"]["share_rank_1"] * 100 - S.anchor("82.6", 100)) < 5e-9
    n_target = m["n_donors_scored"]

    groups = [
        ("markers it should carry", "lead",
         [(g, m["target_markers"][g]) for g in ("SST", "NPY", "NOS1")]),
        ("markers it should lack", "other",
         [(g, m["negative_markers"][g]) for g in ("PVALB", "VIP", "LAMP5")]),
        ("cell types whose\nidentity is settled", None,
         [(m["positive_controls"][c]["marker"], m["positive_controls"][c] | {"cell": c})
          for c in ("CGE interneuron", "Oligodendrocyte", "Microglia")]),
    ]
    labels, row = [], 0
    ticks = []
    heads = []
    for title, kind, entries in groups:
        for gene, d in entries:
            n = d["n"]
            share = d["share_rank_1"]
            lo, hi = wilson(round(share * n), n)
            if "share_rank_1_ci95_wilson" in d:
                stored = d["share_rank_1_ci95_wilson"]
                assert abs(lo - stored[0]) < 5e-3 and abs(hi - stored[1]) < 5e-3, \
                    f"{gene}: recomputed Wilson {lo:.4f},{hi:.4f} against stored {stored}"
            cls = kind or S.cell_class(d["cell"])
            ax.plot([lo * 100, hi * 100], [row, row], color=S.C[cls], lw=1.1, zorder=2)
            ax.plot(share * 100, row, S.MARKER.get(cls, "o"),
                    ms=2.4 + 2.6 * (n / 405) ** 0.5, mfc=S.C[cls], mec="white",
                    mew=0.5, zorder=4)
            labels.append(gene + (f", {S.short(d['cell'])}" if "cell" in d else ""))
            ticks.append(row)
            row += 1.28
        # Rows run bottom to top, so a heading sits just above its own block and well below the
        # next one, which is what tells a reader which block it names.
        heads.append((title, row - 1.28 + 0.70))
        row += 0.9
    chance = 100.0 / m["median_present_cell_types"]
    ax.axvline(chance, color=S.C["ink"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, linespacing=1.1)
    ax.set_ylim(-0.8, row - 0.2)
    ax.set_xlim(-3, 106)
    ax.set_xlabel("donors leading, %")
    # The three blocks are only distinguishable by their headings; without them the panel is
    # nine rows in three unexplained clumps and the caption's ordering is the sole key.
    for title, y in heads:
        ax.text(0, y, title.replace("\n", " "), ha="left", va="center",
                fontsize=5.4, color=S.C["field"])
    S.grid(ax, axis="x")
    return groups


def panel_c(ax):
    """The population's own attributed genes under the two reference points."""
    g = S.load("outputs/audit_ig_baseline/gene_lists_by_baseline.json")["arms"]
    left = g["zero_baseline"]["per_cell_type"][S.LEAD]["top_genes"][:10]
    right = g["donor_mean_sqrt"]["per_cell_type"][S.LEAD]["top_genes"][:10]
    pos_r = {gene: i for i, gene in enumerate(right)}
    for i, gene in enumerate(left):
        j = pos_r.get(gene)
        if j is not None:
            ax.plot([0, 1], [i, j], color=S.C["other"], lw=0.8, zorder=1)
    for x, genes, kind in ((0, left, "model"), (1, right, "alt")):
        for i, gene in enumerate(genes):
            mito = gene.startswith("MT-")
            ax.plot(x, i, "o" if not mito else "X", ms=3.6,
                    mfc=S.C["field"] if mito else S.C[kind], mec="white", mew=0.5, zorder=3)
            ax.text(x + (-0.13 if x == 0 else 0.13), i, gene, ha="right" if x == 0 else "left",
                    va="center", fontsize=5.8,
                    color=S.C["field"] if mito else S.C["ink"])
    ax.set_xlim(-1.55, 2.55)
    ax.set_ylim(len(left) - 0.4, -0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["zero", "corrected"])
    ax.set_xlabel("reference point")
    ax.set_ylabel("attribution rank")
    ax.set_yticks([0, 4, 9])
    ax.set_yticklabels(["1", "5", "10"])
    ax.tick_params(axis="y", pad=1.5)
    S.bare(ax) if False else None
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)


def panel_d(ax):
    """Removal inside the donors that carry the cell type, against removal across every donor."""
    o = S.load("outputs/canonical/interpretability/loco_donor_restricted_occlusion.json")
    per = o["per_mask"]["dlpfc_only"]
    restricted = [per[s]["Splatter_delta"] for s in SEEDS]
    cohort = [per[s]["Splatter_delta_cohort_wide_occlusion"] for s in SEEDS]
    assert abs(restricted[0] - S.anchor("0.00209")) < 5e-6
    assert abs(cohort[0] - S.anchor("0.00267")) < 5e-6
    for a, b in zip(restricted, cohort):
        ax.plot([0, 1], [a, b], color="#D8D8D8", lw=0.8, zorder=1)
    ax.plot([0] * 5, restricted, S.MARKER["lead"], ms=4.2, mfc=S.C["lead"],
            mec="white", mew=0.5, zorder=3)
    ax.plot([1] * 5, cohort, S.MARKER["lead"], ms=4.2, mfc=S.C["alt"],
            mec="white", mew=0.5, zorder=3)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["prefrontal\nonly", "all\ndonors"])
    ax.set_xlabel("cell type removed from")
    ax.set_ylabel("$\\Delta R^2$")
    S.grid(ax)


def panel_e(ax):
    """Attribution magnitude against abundance, and what correcting the reference point does."""
    # The three zero-reference points are three PREDICTION TARGETS under one scorer,
    # not three scorers. They used to be read from a hardcoded list in the coupling
    # producer; they are now read from the run that measured them.
    t = S.load("outputs/canonical/interpretability/track2_direction_recovery.json")["arms"]
    g = S.load("outputs/audit_ig_baseline/gene_lists_by_baseline.json")["arms"]
    zero = [t[a]["expression_confound"]["spearman_meanabs_vs_meanexpr"]
            for a in ("canonical_raw_cognition", "gpath_only_resilience",
                      "multi_axis_resilience")]
    # 5e-5, not 1e-9: the anchor carries four figures and the artifact full precision.
    assert abs(zero[1] - S.anchor("0.9242")) < 5e-5
    corrected = g["donor_mean_sqrt"]["measured_coupling"]
    assert abs(corrected - S.anchor("0.1551")) < 1e-9

    ax.plot(np.zeros(len(zero)), zero, "o", ms=3.8, mfc=S.C["model"], mec="white",
            mew=0.5, zorder=3)
    ax.plot([1], [corrected], "o", ms=3.8, mfc=S.C["alt"], mec="white", mew=0.5, zorder=3)
    ax.plot([-0.24, 0.24], [np.mean(zero)] * 2, color=S.C["model"], lw=1.6, zorder=4)
    ax.axhline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.08, 1.05)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["zero", "corrected"])
    ax.set_xlabel("reference point")
    ax.set_ylabel("Spearman with abundance")
    ax.annotate(f"n = {len(zero)}", (0.26, np.mean(zero)), textcoords="offset points",
                xytext=(2, 0), fontsize=6, color=S.C["model"], va="center")
    S.grid(ax)


def main() -> None:
    S.start()
    r1_y, r1_h = 0.22, 2.20
    r2_y = r1_y + r1_h + 0.78
    r2_h = 1.70
    height = r2_y + r2_h + 0.56

    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_a = S.place(fig, 1.55, r1_y, 1.95, r1_h)
    ax_b = S.place(fig, 5.10, r1_y, 1.95, r1_h)
    ax_c = S.place(fig, 1.05, r2_y, 1.90, r2_h)
    ax_d = S.place(fig, 4.20, r2_y, 1.15, r2_h)
    ax_e = S.place(fig, 6.15, r2_y, 0.95, r2_h)

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)
    panel_e(ax_e)
    S.letters(fig, ((ax_a, "A"), (ax_b, "B"), (ax_c, "C"), (ax_d, "D"), (ax_e, "E")))
    S.write(fig, "figure3")


if __name__ == "__main__":
    main()
