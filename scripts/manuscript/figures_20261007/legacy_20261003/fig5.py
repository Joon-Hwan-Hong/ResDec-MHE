"""Figure 5. Cell-type expression associated with pathology and cognition.

Panels B and C retain the four-method consensus and its abundance-preserving comparison.
Panel D separately shows external concordance of fitted pathology-by-expression interaction signs.

RUN: .venv/bin/python scripts/manuscript/figures/fig5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

REGION = {"MTG": "middle temporal", "MEC": "medial entorhinal", "DFC": "prefrontal"}


def moderation():
    return S.load("outputs/canonical/interpretability/moderation_abundance_floor_report.json")


def per_cell_type(stat: str) -> dict:
    """Merge the roster block with the deep-projection block the report keeps separately."""
    f = moderation()["floor"][stat]
    out = dict(f["per_cell_type"])
    out.update(f.get("deep_projection_populations", {}))
    return out


def panel_b(heat, bar, cax):
    """Genes reaching the consensus threshold per cell type, and how the four methods split it.

    The heatmap sits against the cell-type names and the bar to its right, matching panel 4C, so
    a reader meets the method detail and then the consensus count the paragraph ranks by. The
    per-method call is p below the consensus threshold, which reproduces the source file's own
    `n_methods_sig` for all of its rows.
    """
    pc = per_cell_type("n_sig_rra_q")
    assert pc["Deep-layer intratelencephalic"]["observed"] == S.anchor("225")
    assert pc["CGE interneuron"]["observed"] == S.anchor("67")
    rows = sorted(pc.items(), key=lambda kv: kv[1]["observed"])

    m = per_method().loc[[ct for ct, _ in rows]]
    im = heat.imshow(m.to_numpy(), cmap="cividis", aspect="auto",
                     extent=(-0.5, m.shape[1] - 0.5, -0.5, len(rows) - 0.5), origin="lower")
    heat.xaxis.set_ticks_position("top")
    heat.set_xticks(range(m.shape[1]))
    heat.set_xticklabels([METHOD_LABEL[c] for c in m.columns], rotation=90, ha="left")
    heat.set_yticks(range(len(rows)))
    heat.set_yticklabels([S.short(ct) for ct, _ in rows])
    for tick, (ct, _) in zip(heat.get_yticklabels(), rows):
        if ct == S.LEAD:
            tick.set_color(S.C["lead"])
            tick.set_fontweight("bold")
    heat.set_ylim(-0.8, len(rows) - 0.2)
    S.heatmap_frame(heat)
    cb = heat.get_figure().colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("genes per method", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_linewidth(0.4)

    for i, (ct, d) in enumerate(rows):
        cls = S.cell_class(ct)
        bar.plot([0, d["observed"]], [i, i], color=S.C[cls], lw=0.9, zorder=2)
        bar.plot(d["observed"], i, S.MARKER[cls], ms=4.4 if cls == "lead" else 3.2,
                 mfc=S.C[cls], mec="white", mew=0.5, zorder=4)
        bar.plot(d["floor_max"], i, "|", ms=6, mec=S.C["field"], mew=1.0, zorder=3)
    bar.set_yticks([])
    bar.set_ylim(-0.8, len(rows) - 0.2)
    bar.set_xlabel("consensus genes")
    S.grid(bar, axis="x")


METHOD_LABEL = {"p_gcm_independence": "partial association",
                "p_formal_mediation": "mediation",
                "p_interaction_term_de": "interaction",
                "p_quantile_regression": "quantile interaction"}


def per_method():
    """Genes below the consensus threshold per cell type per method, from the source table."""
    import pandas as pd
    src = S.ROOT / ("outputs/canonical/cogn_residual/resilience_operationalization/"
                    "moderation_only_consensus")
    thr = json.loads((src / "summary.json").read_text())["consensus_q_threshold"]
    df = pd.read_csv(src / "per_gene_consensus.csv")
    assert ((df[list(METHOD_LABEL)] < thr).sum(axis=1) == df["n_methods_sig"]).all(), \
        "p below the consensus threshold does not reproduce the file's own n_methods_sig"
    present = set(per_cell_type("n_sig_rra_q"))
    return (df[df.cell_type.isin(present)]
            .assign(**{m: df[m] < thr for m in METHOD_LABEL})
            .groupby("cell_type")[list(METHOD_LABEL)].sum())


def panel_c(ax, rug=None):
    """Each cell type against its abundance-preserving comparison, at its own sampling depth."""
    stat_a, stat_b = "n_rra_p_below_arm_threshold", "neglog10_rra_p_10th_smallest"
    pa, pb = per_cell_type(stat_a), per_cell_type(stat_b)
    clears = set(moderation()["floor"]["clears_its_own_floor"]["cell_types"])
    assert len(clears) == 7, f"expected seven cell types to clear, found {len(clears)}"

    for ct, d in pa.items():
        cls = S.cell_class(ct)
        cleared = ct in clears
        ax.plot(d["median_cells"], d["observed"], S.MARKER[cls],
                ms=5.4 if cls == "lead" else 4.2,
                mfc=S.C[cls] if cleared else "white",
                mec=S.C[cls] if cleared else S.C[cls], mew=0.9, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("median nuclei per donor")
    if rug is not None:
        # The sentence this panel supports is that the seven neurons clear at sampling depths
        # the glia overlap. A marginal rug puts that overlap on one axis instead of asking the
        # reader to compare x positions across a scatter.
        # Rug marks rather than the scatter's own glyphs. Drawn as filled circles and squares the
        # strip read as more data, and filled versus open is the scatter's encoding for whether a
        # cell type cleared its comparison, so the same shape meant two things a tenth of an inch
        # apart. A tick carries a position and nothing else.
        for cls, row in (("neuron", 1), ("glia", 0)):
            xs = [d["median_cells"] for ct, d in pa.items() if S.cell_class(ct) == cls]
            rug.plot(xs, [row] * len(xs), "|", ms=6.5, mec=S.C[cls], mew=1.3, clip_on=False)
        rug.set_xscale("log")
        rug.set_xlim(ax.get_xlim())
        rug.set_ylim(-0.7, 1.7)
        rug.set_yticks([0, 1])
        rug.set_yticklabels(["glia", "neuron"])
        rug.set_xticks([])
        rug.minorticks_off()
        # The left spine too: kept, it lines up with the scatter's and the two axes read as one,
        # so the composite ran "neuron, glia, 200, 150, 100" under a single label.
        for sp in ("top", "right", "bottom", "left"):
            rug.spines[sp].set_visible(False)
        rug.tick_params(axis="y", length=0)
        rug.grid(False)
    ax.set_ylabel("genes below threshold")
    S.class_legend(ax, 0.05, 0.92)
    S.grid(ax)


def panel_d(ax):
    """External concordance of OLS interaction signs in SEA-AD regions with co-pathology measures."""
    d = S.load("outputs/replication/seaad_copath/reporting_decision.json")["headline"]
    rep = S.load("outputs/replication/seaad_copath/replication_report.json")
    ns = {"MTG": S.anchor("81"), "MEC": S.anchor("78"), "DFC": 77}
    assert abs(d["MTG"]["gap"] - S.anchor("0.1942")) < 5e-5

    order = ["DFC", "MEC", "MTG"]
    y = np.arange(len(order))
    for i, code in enumerate(order):
        r = d[code]
        obs = r["null_q50"] + r["gap"]
        ax.plot([r["null_q50"], r["null_q95"]], [i, i], color=S.C["null"], lw=5.0,
                solid_capstyle="butt", zorder=1)
        ax.plot(r["null_q50"], i, "|", ms=8, mec=S.C["field"], mew=1.1, zorder=3)
        ax.plot(obs, i, "D", ms=4.6, mfc=S.C["model"], mec="white", mew=0.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{REGION[c]}  (n = {int(ns[c])})" for c in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0.54, 1.00)
    ax.set_xlabel("interaction sign concordance")
    S.grid(ax, axis="x")


def panel_a(ax):
    ax.imshow(plt.imread(S.OUT / "panels/fig5a_estimands.png"))
    S.bare(ax)


def main() -> None:
    S.start()
    img = plt.imread(S.OUT / "panels/fig5a_estimands.png")
    a_x, a_w, a_y = 0.28, 6.90, 0.22
    a_h = a_w * img.shape[0] / img.shape[1]
    # Full method names run vertically above the heatmap. The gap also clears the B/C letters,
    # which are aligned above those names, from the schematic's footer.
    r1_y = a_y + a_h + 1.34
    r1_h = 2.30
    r2_y = r1_y + r1_h + 0.78
    r2_h = 1.00
    height = r2_y + r2_h + 0.62

    assert height <= S.MAX_HEIGHT, f"figure 5 would be {height:.2f} in tall"
    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_a = S.place(fig, a_x, a_y, a_w, a_h)
    ax_b_heat = S.place(fig, 1.56, r1_y, 0.72, r1_h)
    ax_b = S.place(fig, 2.42, r1_y, 0.84, r1_h)
    ax_b_cb = S.place(fig, 1.56, r1_y + r1_h + 0.30, 0.72, 0.09)
    rug_h = 0.32
    ax_rug = S.place(fig, 4.55, r1_y, 2.45, rug_h)
    ax_c = S.place(fig, 4.55, r1_y + rug_h + 0.06, 2.45, r1_h - rug_h - 0.06)
    ax_d = S.place(fig, 1.56, r2_y, 5.40, r2_h)

    panel_a(ax_a)
    panel_b(ax_b_heat, ax_b, ax_b_cb)
    panel_c(ax_c, rug=ax_rug)
    panel_d(ax_d)
    S.letters(fig, ((ax_a, "A"), ((ax_b_heat, ax_b), "B"), ((ax_c, ax_rug), "C"), (ax_d, "D")))
    S.write(fig, "figure5")


if __name__ == "__main__":
    main()
