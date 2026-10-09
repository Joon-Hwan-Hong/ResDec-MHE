"""Figure 6. From post-mortem tissue to the living donor, and to a clinical decision.

RUN: .venv/bin/python scripts/manuscript/figures/fig6.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


def panel_a(ax):
    """What each ante-mortem assay reaches on cognitive resilience."""
    surf = S.load("outputs/canonical/modalities_snapshot/antemortem_surface.json")["counts"]
    baker = S.load("outputs/canonical/modalities_snapshot/attack_baker_leiden_corrected.json")
    soma = S.load("outputs/canonical/modalities_snapshot/attack_corrected.json")
    mono = S.load("outputs/monocyte_quant/resilience_arm.json")
    rows = [
        ("serum metabolome", S.anchor("0.3897"), "serum_metabolome", "model", None),
        ("serum lipidome", baker["baker"]["none"]["partial_r"], "lipidome", "model", None),
        ("serum oxylipins", baker["leiden"]["none"]["partial_r"], "oxylipins", "model", None),
        ("plasma proteome", soma["somascan"]["none"]["partial_r"], "plasma", "model", None),
        ("monocyte transcriptome", mono["expression_vs_residual"]["r"], "monocyte", "alt",
         mono["detectable_r_80pct"]),
    ]
    assert abs(rows[4][1] - S.anchor("-0.1599")) < 5e-5

    counts = [_count(surf, k) for _, _, k, _, _ in rows]
    biggest = max(counts)
    y = np.arange(len(rows))[::-1]
    for row, (label, r, key, kind, detect), n in zip(y, rows, counts):
        ax.plot([0, r], [row, row], color=S.C[kind], lw=1.0, zorder=2)
        ax.plot(r, row, "D" if kind == "model" else "o",
                ms=2.8 + 3.2 * (n / biggest) ** 0.5, mfc=S.C[kind],
                mec="white", mew=0.5, zorder=4)
        if detect is not None:
            ax.plot(detect, row, "|", ms=8, mec=S.C["field"], mew=1.2, zorder=3)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab}\n(n = {n})" for (lab, _, _, _, _), n in zip(rows, counts)],
                       linespacing=1.15)
    ax.set_ylim(-0.75, len(rows) - 0.25)
    ax.set_xlim(-0.28, 0.52)
    ax.set_xlabel("correlation with resilience")
    S.grid(ax, axis="x")


def _count(counts: dict, key: str) -> int:
    """The donor count this assay's own row carries, matched by name rather than by position."""
    for k, v in counts.items():
        if key.split("_")[0] in k.lower():
            return v
    raise KeyError(f"{key} matches no assay in the ante-mortem surface")


def fisher_ci(r: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """A 95 percent interval on a correlation, through Fisher's transform.

    Constructed rather than read because this artifact stores a permutation z and a floored p
    instead of an interval. It is available here only because the artifact also stores its n;
    the panel A assays do not, which is why they carry no interval.
    """
    a = np.arctanh(r)
    s_ = 1.0 / np.sqrt(max(n - 3, 1))
    return float(np.tanh(a - z * s_)), float(np.tanh(a + z * s_))


def panel_b(ax):
    """VGF against cognitive resilience, as covariates are entered."""
    d = S.load("outputs/canonical/modalities_snapshot/vgf_covariate_robustness.json")
    assert abs(d["arms"]["none"]["r"] - S.anchor("0.2695")) < 5e-5
    # The rows say what was adjusted FOR, so the axis carries the verb and the row carries the
    # covariate. The two that answer the question, nothing and everything, sit together at the
    # top rather than at opposite ends of the column.
    label = {"none": "none", "minus_all": "all five", "minus_age_death": "age at death",
             "minus_msex": "sex", "minus_pmi": "post-mortem interval",
             "minus_educ": "education", "minus_apoe4": "APOE4"}
    arms = [(label[k], d["arms"][k]) for k in label]
    y = np.arange(len(arms))[::-1]
    for row, (lab, v) in zip(y, arms):
        lo, hi = fisher_ci(v["r"], d["n"])
        ax.plot([lo, hi], [row, row], color=S.C["model"], lw=1.1, zorder=2)
        ax.plot(v["r"], row, "D" if lab in ("none", "all five") else "o", ms=4.2,
                mfc=S.C["model"], mec="white", mew=0.5, zorder=4)
    floor = arms[0][1]["floor"]
    ax.axvline(floor, color=S.C["field"], lw=0.9, ls=(0, (3, 2)), zorder=2)
    # The anchor sat at len(arms) - 0.05, above the ylim top of len(arms) - 0.15, and matplotlib
    # clips a data-coordinate annotation by default, so this label was built and never drawn. The
    # free strip below the last row is the only place on this panel that clears every interval.
    ax.annotate("smallest r resolvable here", (floor, -0.5),
                textcoords="offset points", xytext=(3, 0), fontsize=5.6,
                color=S.C["field"], va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms])
    ax.set_ylabel("adjusted for")
    ax.set_ylim(-0.85, len(arms) - 0.15)
    ax.set_xlim(0.09, 0.40)
    ax.set_xlabel("partial r with resilience")
    S.grid(ax, axis="x")


def panel_c(ax):
    """Brain proteins predicted from the serum metabolome, in donors held out of the cohort.

    A ranked strip carried the correlation and left the adjusted p to a fill colour. Both axes
    are real here, so the panel is a volcano and the surviving ten are a region rather than a
    shade.
    """
    d = S.load("outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json")
    assert d["n_heldout"] == S.anchor("195")
    rows = d["rows"]
    n_hit = sum(1 for r in rows if r["q_BH"] < 0.05)
    assert n_hit == d["n_surviving_BH"]
    floor = min(r["q_BH"] for r in rows if r["q_BH"] > 0)
    for r in rows:
        hit = r["q_BH"] < 0.05
        y = -np.log10(max(r["q_BH"], floor / 10))
        # The ten surviving proteins tie in pairs and triples on q at nearly identical r, so at
        # print size they merged into four blobs and the panel's own headline count could not be
        # read off it. A white ring separates touching markers without moving a data point.
        ax.plot(r["r"], y, "o", ms=3.2 if hit else 2.4,
                mfc=S.C["model"] if hit else "white",
                mec="white" if hit else S.C["field"], mew=0.7 if hit else 0.6,
                zorder=4 if hit else 3)
    ax.axhline(-np.log10(0.05), color=S.C["field"], lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_xlabel("correlation")
    ax.set_ylabel("$-\\log_{10}$ q")
    S.grid(ax)


def panel_d(ax):
    """Discrimination within the high-pathology stratum.

    THE TWO ARMS ARE ON DIFFERENT DONOR SETS and the panel says so on the axis. The serum and
    demographic figures are the whole Braak IV to VI stratum; the model's figure is the donors
    of that stratum who also carry serum, which is a smaller set. Drawing them on one axis
    without the n would invite the reader to difference two numbers with different denominators.
    """
    c = S.load("outputs/canonical/cogn_residual/clinical_discrimination_resilient.json")
    mv = S.load("outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json")
    assert abs(c["serum metabolome"]["auc"] - S.anchor("0.6415")) < 5e-5
    bm = c["baseline_marginals"]
    n_full = c["n_resilient"] + c["n_vulnerable"]
    n_model = mv["n_common"]
    model = mv["model, UNFITTED (raw resilience score)"]
    rows = [(f"post-mortem model score  (n = {n_model})", model["auc"], model["ci95"], "alt"),
            (f"serum metabolome  (n = {n_full})", c["serum metabolome"]["auc"],
             c["serum metabolome"]["ci95"], "model"),
            (f"education  (n = {n_full})", bm["educ"]["auc"], None, "field"),
            (f"sex  (n = {n_full})", bm["msex"]["auc"], None, "field"),
            (f"age at death  (n = {n_full})", bm["age_death"]["auc"], None, "field")]
    y = np.arange(len(rows))[::-1]
    for row, (lab, auc, ci, kind) in zip(y, rows):
        if ci:
            ax.plot(ci, [row, row], color=S.C[kind], lw=1.3, zorder=2)
        ax.plot(auc, row, "D" if kind == "model" else "o", ms=4.4, mfc=S.C[kind],
                mec="white", mew=0.5, zorder=4)
    ax.axvline(0.5, color=S.C["ink"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.85, len(rows) - 0.15)
    ax.set_xlim(0.33, 0.99)
    ax.set_xlabel("area under the curve, Braak IV-VI")
    S.grid(ax, axis="x")


def panel_e(ax):
    """What flagging a given share of donors would buy."""
    c = S.load("outputs/canonical/cogn_residual/clinical_discrimination_resilient.json")
    ops = sorted(c["operating_points"], key=lambda o: o["fraction_flagged"])
    chosen = min(ops, key=lambda o: o["fraction_flagged"])
    assert abs(chosen["fraction_flagged"] * 100 - S.anchor("12.9", 100)) < 5e-9
    assert abs(chosen["ppv_lift_over_prevalence"] - S.anchor("1.61")) < 5e-3

    xs = [o["fraction_flagged"] * 100 for o in ops]
    ys = [o["ppv_lift_over_prevalence"] for o in ops]
    ax.plot(xs, ys, "-", color=S.C["model"], lw=0.9, zorder=2)
    ax.plot(xs, ys, "o", ms=3.4, mfc="white", mec=S.C["model"], mew=0.8, zorder=3)
    ax.plot(chosen["fraction_flagged"] * 100, chosen["ppv_lift_over_prevalence"], "D",
            ms=5.0, mfc=S.C["model"], mec="white", mew=0.5, zorder=4)
    ax.axhline(1.0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_xlabel("donors flagged, %")
    ax.set_ylabel("enrichment over prevalence")
    ax.set_ylim(0.94, 1.78)
    ax.set_xlim(0, 92)
    S.grid(ax)


# The lipidome and the oxylipin panel sit almost on top of one another, so the labels are
# placed per arm rather than all above the point.
OFFSET = {"bulk_brain": (0, 9, "center"), "serum_metabolome": (7, -3, "left"),
          "serum_lipidome": (0, 9, "center"), "serum_oxylipins": (-7, -8, "right"),
          "plasma_proteome": (8, 0, "left")}

ARM = {"bulk_brain": "bulk brain", "serum_metabolome": "serum metabolome",
       "serum_lipidome": "serum lipidome", "serum_oxylipins": "serum oxylipins",
       "plasma_proteome": "plasma proteome"}


def panel_f(ax):
    """How well an arm predicts the residual against how well it predicts later decline.

    THE FIVE ARMS ARE NOT PANEL A's FIVE. This comparison carries bulk brain and drops the
    monocyte transcriptome, and its correlation with the residual is computed on its own donor
    set, so serum reads 0.3662 here against 0.3897 in A. The caption says so.

    Marker area carries the donors each arm was fitted on, which is the third dimension the
    artifact stores and a ranked column would throw away.
    """
    d = S.load("outputs/canonical/modalities_snapshot/prognostic_one_outcome.json")
    fit = S.load("docs/manuscript/derived_numbers.json")["prognostic"]
    arms = sorted(d, key=lambda a: -d[a]["r_vs_residual"])
    x = np.array([d[a]["r_vs_residual"] for a in arms])
    y = np.array([d[a]["r_vs_slope"] for a in arms])
    n = np.array([d[a]["n"] for a in arms], float)

    xs = np.linspace(x.min() - 0.04, x.max() + 0.04, 20)
    ax.plot(xs, fit["inheritance_slope"]["value"] * xs + fit["inheritance_intercept"]["value"],
            color=S.C["field"], lw=0.9, ls=(0, (4, 2)), zorder=1)
    for a, xi, yi, ni in zip(arms, x, y, n):
        kind = "alt" if a == "bulk_brain" else "model"
        ax.plot(xi, yi, "s" if a == "bulk_brain" else "o",
                ms=2.6 + 3.4 * (ni / n.max()) ** 0.5, mfc=S.C[kind], mec="white",
                mew=0.6, zorder=4)
        dx, dy, ha = OFFSET[a]
        # Marker area encodes the donor count, and a 1.4x range in diameter is not decodable by
        # eye. Panel B solves this by printing the n in the row label; this panel now does the
        # same, which also tells the two adjacent labels apart.
        ax.annotate(f"{ARM[a]}\n(n = {int(ni)})", (xi, yi), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=5.6, color=S.C[kind], linespacing=1.15)
    ax.set_xlabel("r with the residual")
    ax.set_ylabel("r with later decline")
    ax.set_xlim(0.04, 0.47)
    ax.set_ylim(0.0, 0.42)
    S.grid(ax)


def panel_timeline(ax):
    ax.imshow(plt.imread(S.OUT / "panels/fig6a_timeline.png"))
    S.bare(ax)


def main() -> None:
    S.start()
    img = plt.imread(S.OUT / "panels/fig6a_timeline.png")
    t_x, t_w, t_y = 0.28, 6.90, 0.22
    t_h = t_w * img.shape[0] / img.shape[1]
    # Two columns by three rows. A three-two split left the second row's first panel needing
    # 1.75 in of row labels and gave the sixth panel nowhere to sit.
    rh, gap = 1.58, 0.88
    top = t_y + t_h + 0.62
    r1, r2, r3 = top, top + rh + gap, top + 2 * (rh + gap)
    height = r3 + rh + 0.54
    assert height <= S.MAX_HEIGHT, f"figure 6 would be {height:.2f} in tall"

    # Each column ends on one right edge. Left starts differ because the row labels differ, and
    # D starts furthest right because its own row labels are the longest on the plate and would
    # otherwise run into C's frame.
    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_t = S.place(fig, t_x, t_y, t_w, t_h)
    ax_a = S.place(fig, 1.52, r1, 1.63, rh)
    ax_b = S.place(fig, 4.85, r1, 2.03, rh)
    ax_c = S.place(fig, 1.22, r2, 1.93, rh)
    ax_d = S.place(fig, 5.25, r2, 1.63, rh)
    ax_e = S.place(fig, 1.34, r3, 1.81, rh)
    ax_f = S.place(fig, 4.55, r3, 2.33, rh)

    panel_timeline(ax_t)
    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)
    panel_e(ax_e)
    panel_f(ax_f)
    S.letters(fig, ((ax_t, "A"), (ax_a, "B"), (ax_b, "C"), (ax_c, "D"), (ax_d, "E"),
                    (ax_e, "F"), (ax_f, "G")))
    S.write(fig, "figure6")


if __name__ == "__main__":
    main()
