"""Regional integrated-gradients rank-margin contributions and their recorded means.

The matrix uses the producer's observed/shuffled trace helpers and its exact leave-one-type
contrast. Recorded cell-type means are checked before drawing the regional values.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

SRC = S.ROOT / "scripts/audit/transport_per_celltype_contribution.py"
REGION = {"DFC": "prefrontal", "MTG": "mid temporal", "MEC": "med entorhinal",
          "AnG": "angular", "FI": "insula", "HIP": "hippocampus", "ITG": "inf temporal",
          "LEC": "lat entorhinal", "STG": "sup temporal", "V1C": "visual"}


def producer():
    spec = importlib.util.spec_from_file_location("tpcc", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def matrix():
    """contribution per (cell type, region) for the donor-mean arm, plus the covered regions."""
    p = producer()
    cov = {e["cell_type"]: e for e in
           __import__("json").loads(p.COV.read_text())["per_cell_type"]}
    keep = {c for c, e in cov.items() if e["median_cells"] >= 1}
    cells: dict[str, dict[str, float]] = {}
    covered = []
    for r in p.REGIONS:
        paths = p.donor_mean_paths(r)
        if not all(q.exists() for q in paths.values()):
            continue
        a_o, a_f = p.vec(paths["rosmap_observed"]), p.vec(paths["rosmap_floor"])
        b_o, b_f = p.vec(paths["region_observed"]), p.vec(paths["region_floor"])
        ks = [c for c in a_o if c in b_o and c in keep]
        if len(ks) < 6:
            continue
        covered.append(r)
        full = p.rho(a_o, b_o, ks) - p.rho(a_f, b_f, ks)
        for c in ks:
            rest = [k for k in ks if k != c]
            cells.setdefault(c, {})[r] = full - (p.rho(a_o, b_o, rest) - p.rho(a_f, b_f, rest))

    stored = {r["cell_type"]: r for r in S.load(
        "outputs/audit_ig_baseline/transport_per_celltype_contribution_donor_mean.json")["per_cell_type"]}
    for c, row in cells.items():
        want = stored[c]["mean_contribution"]
        got = float(np.mean(list(row.values())))
        assert abs(got - want) < 1e-9, f"{c}: recomputed {got:.6f} against stored {want:.6f}"
    return cells, covered, stored


def draw_matrix(heat, means, cax, cells, regions, stored):
    """Draw the signed regional matrix and a common-row zero-to-mean profile."""
    import empirical_views as E

    order = sorted(cells, key=lambda c: -stored[c]["mean_contribution"])
    values = np.array([[cells[c].get(r, np.nan) for r in regions] for c in order])
    lim = float(np.nanmax(np.abs(values)))
    assert lim > 0
    im = heat.imshow(values, cmap="PuOr_r", vmin=-lim, vmax=lim, aspect="auto")
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        if np.isfinite(value):
            heat.text(column, row, "+" if value > 0 else "−" if value < 0 else "0",
                      ha="center", va="center", fontsize=7.5,
                      color="white" if abs(value) > 0.45 * lim else S.C["ink"])
    heat.set_yticks(range(len(order)), [S.short(c) for c in order])
    for t, c in zip(heat.get_yticklabels(), order):
        t.set_color(S.cell_color(c))
        if c == S.LEAD:
            t.set_fontweight("bold")
    heat.set_xticks(range(len(regions)), regions, rotation=45, ha="right")
    heat.set_xlabel("Region")
    S.heatmap_frame(heat)
    mean_values = np.array([stored[c]["mean_contribution"] for c in order])
    for j, (c, value) in enumerate(zip(order, mean_values)):
        means.plot([0, value], [j, j], color=S.cell_color(c), lw=0.8)
        means.plot(value, j, S.cell_marker(c), color=S.cell_color(c), ms=3.5)
    means.set_ylim(len(order) - 0.5, -0.5)
    means.set_yticks([])
    means.axvline(0, color=S.C["field"], lw=0.7)
    means.set_xlabel("Mean")
    means.set_xticks([-0.01, 0, 0.02], ["−.01", "0", ".02"])
    S.grid(means, "x")
    cb = heat.figure.colorbar(im, cax=cax)
    cb.set_label("")
    E.DISPLAY_DATA["regional_ig_contributions"] = {
        "source": "outputs/audit_ig_baseline/transport_per_celltype_contribution_donor_mean.json",
        "trace_producer": "scripts/audit/transport_per_celltype_contribution.py",
        "rows": order, "regions": regions, "values": values.tolist(),
        "means": mean_values.tolist(),
        "metric": "observed-minus-shuffled rank margin with cell type minus margin without it",
        "means_reproduced_tolerance": 1e-9,
    }
    return order


def main() -> None:
    S.start()
    cells, covered, stored = matrix()
    order = sorted(cells, key=lambda c: -stored[c]["mean_contribution"])
    M = np.array([[cells[c].get(r, np.nan) for r in covered] for c in order])
    lim = float(np.nanmax(np.abs(M)))

    W, H = 4.30, 3.30
    fig = plt.figure(figsize=(W, H))
    ax = S.place(fig, 1.55, 0.18, 2.05, 2.05)
    im = ax.imshow(M, cmap="PuOr_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(covered)))
    ax.set_xticklabels([REGION[r] for r in covered], rotation=40, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([S.short(c) for c in order])
    for tick, name in zip(ax.get_yticklabels(), order):
        if name == S.LEAD:
            tick.set_color(S.C["lead"])
            tick.set_fontweight("bold")
    ax.tick_params(length=0)
    ax.grid(False)
    cax = S.place(fig, 3.70, 0.18, 0.10, 2.05)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("contribution", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.5)
    out = S.OUT / "compare/figure4_altC.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    print(f"  wrote {out.relative_to(S.ROOT)}  {M.shape[0]} cell types x {M.shape[1]} regions "
          f"({', '.join(covered)})")
    plt.close(fig)


if __name__ == "__main__":
    main()
