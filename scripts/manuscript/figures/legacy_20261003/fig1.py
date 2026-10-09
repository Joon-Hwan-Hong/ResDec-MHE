"""Figure 1. Prediction of cognition from post-mortem expression, and the controls on it.

Every panel reads its values through `style.anchor`, which returns the number from the same
artifact the manuscript quotes and refuses if that artifact no longer formats to the printed
token. Nothing here is transcribed.

RUN: .venv/bin/python scripts/manuscript/figures/fig1.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

DOMAINS = [("cogn_ep_lv", "Episodic memory"), ("cogn_wo_lv", "Working memory"),
           ("cogn_se_lv", "Semantic memory"), ("cogn_ps_lv", "Perceptual speed"),
           ("cogn_po_lv", "Visuospatial ability")]


def panel_a(ax):
    ax.imshow(plt.imread(S.OUT / "panels/fig1a_schematic.png"))
    S.bare(ax)


# The baseline table labels its three feature sets [A], [C] and [A+C+E], which a reader cannot
# decode on the plate: two letters of the scheme never appear alone and the letters carry no
# meaning. The table keeps its labels, being the artifact of record; the figure names what each
# set contains. [C] is composition ALONE, so it must not be read as an addition to [A].
FEATURE_SET = {"[A+C+E]": "[all three]", "[A]": "[expression]", "[C]": "[composition]"}


def compact(display_name: str) -> str:
    """The plate has room for the method, not for its parenthetical or its full class name."""
    name = display_name.split(" (")[0].strip().replace(" standalone", "")
    for bracket, readable in FEATURE_SET.items():
        name = name.replace(bracket, readable)
    if "per-type" in display_name:
        name += "/type"          # two CloudPred rows otherwise compact to one label
    # THE PLATE MUST NOT NAME WHAT THE PROSE DOES NOT. "ResDec-MHE" is the model's internal
    # name and appears nowhere in the manuscript, which calls it a cross-attention encoder
    # throughout and whose Figure 1 caption calls it "the encoder". A tick a reader cannot
    # resolve against the text is a label with no referent.
    for long, short in (("RandomForest", "RF"), ("ElasticNet", "ENet"),
                        ("Perceiver-IO", "Perceiver"), ("ResDec-MHE, canonical", "encoder")):
        name = name.replace(long, short)
    return name.replace("ResDec-MHE,", "encoder").replace("ResDec-MHE", "encoder").strip()


def per_fold_scores() -> dict[str, list[float]]:
    """Each method's five fold scores, keyed by the baseline table's model id.

    The table stores a mean and an SD, so drawing the folds means going back to what each
    baseline actually wrote. Every list is checked against the table's own mean, so a mismatched
    join fails here rather than drawing the wrong points.
    """
    out: dict[str, list[float]] = {}
    classical = S.ROOT / "outputs/pipeline/baseline_results_classical.csv"
    slug = {"ElasticNet": "elasticnet", "PLS": "pls", "RandomForest": "randomforest",
            "Ridge": "ridge", "XGBoost": "xgboost"}
    for r in csv.DictReader(classical.open()):
        key = f"{slug[r['model']]}_{r['feature_set'].replace('+', '_')}"
        out.setdefault(key, []).append(float(r["r2"]))
    for name in ("cloudpred", "cloudpred_pertype", "gpio", "mixmil", "perceiver_io", "scphase"):
        f = S.ROOT / f"outputs/baselines/{name}/results.csv"
        if f.exists():
            out[name] = [float(r["r2"]) for r in csv.DictReader(f.open())]
    summary = S.load("outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json")
    out["p5_canonical_seed42"] = [f["ours"]["r2"] for f in summary["per_fold"]]
    out["tabpfn_2_6_standalone"] = [f["tab_ge"]["r2"] for f in summary["per_fold"]]
    return out


def panel_c(ax):
    """The encoder against the twenty-two established methods on the same folds."""
    rows = list(csv.DictReader((S.ROOT / "tables/baseline_table.csv").open()))
    ours = next(r for r in rows if r["model"] == "p5_canonical_seed42")
    external = [r for r in rows
                if not r["model"].startswith(("p5_", "current_")) and r["r2_mean"]]
    assert len(external) == 22, f"expected 22 external baselines, found {len(external)}"
    assert abs(float(ours["r2_mean"]) - S.anchor("0.4550")) < 1e-9

    t95 = 2.776445105                       # t(0.975, 4), five folds
    items = [(compact(ours["display_name"]), float(ours["r2_mean"]),
              t95 * float(ours["r2_sem"]), "model")]
    for r in external:
        name = compact(r["display_name"])
        kind = "tabpfn" if r["model"].startswith("tabpfn") else "field"
        items.append((name, float(r["r2_mean"]), t95 * float(r["r2_sem"]), kind))
    items.sort(key=lambda t: -t[1])

    folds = per_fold_scores()
    ids = [ours["model"]] + [r["model"] for r in external]
    order = sorted(range(len(items)), key=lambda i: i)          # items is already sorted
    by_name = {}
    for mid in ids:
        vals = folds.get(mid)
        if vals:
            row = next(r for r in [ours, *external] if r["model"] == mid)
            assert abs(float(np.mean(vals)) - float(row["r2_mean"])) < 5e-3, \
                f"{mid}: fold mean {np.mean(vals):.4f} against the table's {row['r2_mean']}"
            by_name[compact(row["display_name"])] = vals

    x = np.arange(len(items))
    rng = np.random.default_rng(0)
    for i, (name, m, half, kind) in enumerate(items):
        vals = by_name.get(name)
        if vals:
            jitter = rng.uniform(-0.17, 0.17, len(vals))
            ax.plot(i + jitter, vals, "o", ms=1.7, mfc="none",
                    mec=S.C["null"] if kind == "field" else S.C[kind], mew=0.55, zorder=2)
        ax.errorbar(i, m, yerr=half, fmt="none", ecolor=S.C[kind], elinewidth=0.8, zorder=3)
        ax.plot(i, m, "D" if kind == "model" else "o", ms=4.2 if kind == "model" else 3.2,
                mfc=S.C[kind], mec="white", mew=0.5, zorder=4)
    ax.axhline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _, _ in items], rotation=40, ha="right")
    for tick, (_, _, _, kind) in zip(ax.get_xticklabels(), items):
        if kind != "field":
            tick.set_color(S.C[kind])
            tick.set_fontweight("bold")
    ax.set_xlim(-0.8, len(items) - 0.2)
    ax.set_ylabel("held-out $R^2$")
    S.grid(ax)


def panel_d(ax):
    """Accuracy against cohort size, with the full-feature ridge as a reference."""
    lc = S.load("outputs/canonical/learning_curve_k5/learning_curve_results.json")
    by_n: dict[int, list[float]] = {}
    for row in lc:
        by_n.setdefault(int(row["N"]), []).extend(row["per_fold_r2"])
    sizes = sorted(by_n)
    means = [float(np.mean(by_n[n])) for n in sizes]
    bp = ax.boxplot([by_n[n] for n in sizes], positions=sizes, widths=34, showfliers=False,
                    medianprops=dict(color=S.C["field"], lw=0.8),
                    boxprops=dict(color=S.C["field"], lw=0.6),
                    whiskerprops=dict(color=S.C["field"], lw=0.6),
                    capprops=dict(lw=0), zorder=1)
    for n in sizes:
        ax.plot(np.full(len(by_n[n]), n) + np.random.default_rng(0).uniform(-9, 9, len(by_n[n])),
                by_n[n], "o", ms=1.8, mfc="none", mec=S.C["field"], mew=0.45, zorder=2)
    ax.plot(sizes, means, "-o", color=S.C["model"], ms=3.4, mfc=S.C["model"],
            mec="white", mew=0.5, zorder=4)
    ridge = S.anchor("0.2970")
    ax.axhline(ridge, color=S.C["field"], lw=1.0, ls=(0, (4, 2)), zorder=3)
    ax.set_xlabel("training donors")
    ax.set_ylabel("held-out $R^2$")
    ax.set_xticks(sizes)
    ax.set_xlim(60, 556)
    S.grid(ax)


def panel_e(ax):
    """Each cognitive domain modelled separately, against its own permutation null."""
    y = np.arange(len(DOMAINS))[::-1]
    for row, (code, label) in zip(y, DOMAINS):
        d = S.load(f"outputs/canonical/cogn_residual/domain_{code}/"
                   f"permutation_test_n20_stacked/permutation_summary.json")
        lo, hi = d["null_mean"] - d["null_std"], d["null_mean"] + d["null_std"]
        ax.add_patch(plt.Rectangle((lo, row - 0.32), hi - lo, 0.64, facecolor="#EFEFEF",
                                   edgecolor="#D2D2D2", lw=0.5, zorder=1))
        folds = np.asarray(d["canonical_per_fold_r2"], float)
        half = 2.776445105 * folds.std(ddof=1) / np.sqrt(folds.size)   # t(0.975, 4)
        ax.plot([folds.mean() - half, folds.mean() + half], [row, row], color=S.C["model"],
                lw=1.2, zorder=3)
        ax.plot(folds, [row] * folds.size, "o", ms=2.4, mfc="white",
                mec=S.C["model"], mew=0.7, zorder=4)
        ax.plot(d["canonical_mean_r2"], row, "D", ms=4.2, mfc=S.C["model"],
                mec="white", mew=0.5, zorder=5)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label in DOMAINS])
    ax.set_ylim(-0.7, len(DOMAINS) - 0.3)
    ax.set_xlabel("held-out $R^2$")
    S.grid(ax, axis="x")


def panel_f(ax):
    """Rank transfer of the ROSMAP-trained model to SEA-AD prefrontal cortex."""
    base = S.load("outputs/replication/seaad/efficacy_transport/base/report.json")
    full = S.load("outputs/replication/seaad/efficacy_transport/full/report.json")
    b = base["brackets"]["raw"]
    f = full["configs"]["primary"]["metrics"]
    rows = [("full model", f["spearman"], f["spearman_ci"], "model"),
            ("base model", b["metrics"]["spearman"], b["metrics"]["spearman_ci"], "alt"),
            ("shuffled-label\ncontrol",
             b["negative_control"]["spearman"], b["negative_control"]["spearman_ci"], "null")]
    assert abs(rows[0][1] - S.anchor("0.460")) < 1e-9
    assert abs(rows[1][1] - S.anchor("0.441")) < 1e-9
    assert abs(rows[2][1] - S.anchor("0.019")) < 1e-9

    y = np.arange(len(rows))[::-1]
    for row, (label, est, (lo, hi), kind) in zip(y, rows):
        col = S.C["field"] if kind == "null" else S.C[kind]
        ax.plot([lo, hi], [row, row], color=col, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot(est, row, "D" if kind == "model" else "o", ms=4.4, mfc=col,
                mec="white", mew=0.5, zorder=3)
    ax.axvline(0, color=S.C["ink"], lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Spearman with SEA-AD cognition")
    S.grid(ax, axis="x")


def main() -> None:
    S.start()
    img = plt.imread(S.OUT / "panels/fig1a_schematic.png")
    a_x, a_w = 0.28, 6.90
    a_h = a_w * img.shape[0] / img.shape[1]
    a_y = 0.22
    r1_y = a_y + a_h + 0.34
    r1_h = 1.80
    r2_y = r1_y + r1_h + 0.92 + 0.22
    r2_h = 1.55
    height = r2_y + r2_h + 0.42

    assert height <= S.MAX_HEIGHT, f"figure 1 would be {height:.2f} in tall"
    fig = plt.figure(figsize=(S.WIDTH, height))
    ax_a = S.place(fig, a_x, a_y, a_w, a_h)
    ax_b = S.place(fig, 0.68, r1_y, 3.75, r1_h)
    ax_c = S.place(fig, 5.35, r1_y, 1.65, r1_h)
    ax_d = S.place(fig, 1.12, r2_y, 2.28, r2_h)
    ax_e = S.place(fig, 4.62, r2_y, 2.40, r2_h)

    panel_a(ax_a)
    panel_c(ax_b)
    panel_d(ax_c)
    panel_e(ax_d)
    panel_f(ax_e)
    S.letters(fig, ((ax_a, "A"), (ax_b, "B"), (ax_c, "C"), (ax_d, "D"), (ax_e, "E")))
    S.write(fig, "figure1")


if __name__ == "__main__":
    main()
