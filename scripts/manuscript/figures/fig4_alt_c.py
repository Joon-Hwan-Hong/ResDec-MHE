"""Alternative panel 4C: the region-by-cell-type matrix the lollipop collapses.

The live panel shows one mean contribution per cell type and a count of how many of the ten
region-method cells were positive. The producer already computes that per-cell value, it just
does not record WHICH region each came from before averaging. This recomputes with the labels
kept, reusing the producer's own helpers so the numbers are the producer's, not a second
implementation, and asserts the recovered means against the artifact on record.

RUN: .venv/bin/python scripts/manuscript/figures/fig4_alt_c.py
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
