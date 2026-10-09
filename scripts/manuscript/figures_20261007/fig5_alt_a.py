"""Alternative panel 5A: the method dimension its caption already promises.

The live panel plots one consensus count per cell type, while the caption says "across four
methods". The four methods are columns in
`moderation_only_consensus/per_gene_consensus.csv`, so the matrix is a read of a file already on
disk rather than a rerun. The per-method call is p below the consensus threshold, which
reproduces the file's own `n_methods_sig` for every one of its 148,335 rows.

RUN: .venv/bin/python scripts/manuscript/figures/fig5_alt_a.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

SRC = S.ROOT / ("outputs/canonical/cogn_residual/resilience_operationalization/"
                "moderation_only_consensus")
METHOD = {"p_gcm_independence": "conditional\nindependence",
          "p_formal_mediation": "mediation",
          "p_interaction_term_de": "interaction\nterm",
          "p_quantile_regression": "quantile\nregression"}


def matrix() -> pd.DataFrame:
    summary = json.loads((SRC / "summary.json").read_text())
    thr = summary["consensus_q_threshold"]
    df = pd.read_csv(SRC / "per_gene_consensus.csv")
    sig = (df[list(METHOD)] < thr).sum(axis=1)
    assert (sig == df["n_methods_sig"]).all(), \
        "p below the consensus threshold does not reproduce the file's own n_methods_sig"
    present = {r["cell_type"] for r in
               S.load("outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]}
    counts = (df[df.cell_type.isin(present)]
              .assign(**{m: df[m] < thr for m in METHOD})
              .groupby("cell_type")[list(METHOD)].sum())
    order = S.load("outputs/canonical/interpretability/"
                   "moderation_abundance_floor_report.json")["floor"]["n_sig_rra_q"]
    consensus = dict(order["per_cell_type"], **order.get("deep_projection_populations", {}))
    counts = counts.loc[sorted(counts.index,
                               key=lambda c: -consensus.get(c, {}).get("observed", 0))]
    return counts


def main() -> None:
    S.start()
    m = matrix()
    W, H = 3.60, 3.05
    fig = plt.figure(figsize=(W, H))
    ax = S.place(fig, 1.42, 0.18, 1.50, 1.95)
    im = ax.imshow(m.to_numpy(), cmap="cividis", aspect="auto")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels([METHOD[c] for c in m.columns], rotation=40, ha="right",
                       linespacing=1.1)
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels([S.short(c) for c in m.index])
    for tick, name in zip(ax.get_yticklabels(), m.index):
        if name == S.LEAD:
            tick.set_color(S.C["lead"])
            tick.set_fontweight("bold")
    ax.tick_params(length=0)
    ax.grid(False)
    cax = S.place(fig, 3.02, 0.18, 0.10, 1.95)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("genes", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.5)
    out = S.OUT / "compare/figure5_altA.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    print(f"  wrote {out.relative_to(S.ROOT)}  {m.shape[0]} cell types x {m.shape[1]} methods")
    plt.close(fig)


if __name__ == "__main__":
    main()
