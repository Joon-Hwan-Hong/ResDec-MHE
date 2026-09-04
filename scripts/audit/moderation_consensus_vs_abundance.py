"""Does the moderation-consensus per-cell-type ordering track cell abundance?

The four-method moderation-only consensus (EXP-067) ranks cell types by how many genes
reach RRA q_storey < 0.10 in that cell type. That is a COUNT at a threshold, and a count
inherits power: a cell type with more cells supports more detections at the same effect
size. Every sibling per-cell-type ordering in this project has been put through an
abundance control. This one never was.

Three statistics are scored against median cells per donor, because they carry power
differently:

  n_sig_rra_q   the gene COUNT the substrate ranking is actually built on
  n_sig_cct_q   the companion CCT count
  min_rra_p     the STRENGTH of the single best gene, which no threshold gates

The roster is the 16 cell types PRESENT in the tissue sampled. The other 15 of the 31
names have a median of zero cells and cannot carry a count, so including them would
manufacture the correlation this script is testing for (D597/D599).

A leading count under this design does not mean the substrate is unreal. It means the
STATISTIC is power-confounded, and the residuals against the abundance trend are where a
real effect would show. Those are emitted too.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LOCO_TABLE = ROOT / "outputs/canonical/interpretability/loco_reporting_table.json"
CONSENSUS = (
    ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus/per_ct_localization.csv"
)
OUT = ROOT / "outputs/canonical/interpretability/moderation_consensus_vs_abundance.json"

# Precondition: the abundance vector must reproduce a value this project already reports.
# Deep-layer intratelencephalic's median cells per donor is quoted at 391 in control-doc
# section 1.4c. If the vector we load disagrees, we are reading the wrong roster.
ANCHOR_CELL_TYPE = "Deep-layer intratelencephalic"
ANCHOR_MEDIAN_CELLS = 391.0


def load_abundance() -> dict[str, float]:
    """Median cells per donor, from the same artifact the LOCO abundance control uses."""
    payload = json.loads(LOCO_TABLE.read_text())

    def find_rows(obj):
        if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "median_cells" in obj[0]:
            return obj
        if isinstance(obj, dict):
            for value in obj.values():
                found = find_rows(value)
                if found:
                    return found
        return None

    rows = find_rows(payload)
    if rows is None:
        raise SystemExit(f"no rows carrying `median_cells` in {LOCO_TABLE}")
    return {row["cell_type"]: float(row["median_cells"]) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict", action="store_true",
        help="exit non-zero unless the anchor reproduces and all three statistics are computable",
    )
    args = parser.parse_args()

    median_cells = load_abundance()

    anchor = median_cells.get(ANCHOR_CELL_TYPE)
    if anchor != ANCHOR_MEDIAN_CELLS:
        raise SystemExit(
            f"PRECONDITION FAILED: {ANCHOR_CELL_TYPE} median cells is {anchor}, "
            f"expected {ANCHOR_MEDIAN_CELLS}. The abundance vector is not the one this "
            f"project reports; refusing to compute anything derived from it."
        )

    rows = list(csv.DictReader(CONSENSUS.open()))
    by_type = {r["cell_type"]: r for r in rows}
    present = [r["cell_type"] for r in rows if r["cell_type"] in median_cells]

    abundance = np.array([median_cells[c] for c in present])
    statistics = {
        "n_sig_rra_q": np.array([float(by_type[c]["n_sig_rra_q"]) for c in present]),
        "n_sig_cct_q": np.array([float(by_type[c]["n_sig_cct_q"]) for c in present]),
        # -log10 so that larger means stronger, matching the other two in direction
        "neglog10_min_rra_p": np.array(
            [-np.log10(float(by_type[c]["min_rra_p"])) for c in present]
        ),
    }

    out = {
        "estimand": (
            "Spearman between each moderation-consensus per-cell-type statistic and median "
            "cells per donor, over the cell types PRESENT in the tissue sampled."
        ),
        "roster": "16 present cell types (median cells per donor >= 1)",
        "n_present": len(present),
        "n_consensus_rows": len(rows),
        "anchor_check": {
            "cell_type": ANCHOR_CELL_TYPE,
            "median_cells": anchor,
            "reproduces": True,
        },
        "correlations": {},
        "per_cell_type": {},
        "reading": (
            "A gene count at a q threshold inherits power, so a positive correlation here says "
            "the STATISTIC is abundance-confounded, not that the substrate is unreal. The "
            "coverage control this arm relies on (Splatter, 0 consensus genes) is what a "
            "power-loaded count produces anyway at a median of 2 cells. Read the residuals."
        ),
    }

    for name, values in statistics.items():
        rho, pval = stats.spearmanr(abundance, values)
        out["correlations"][name] = {"spearman": float(rho), "p": float(pval)}

    # Residuals against the abundance trend, by rank, on the strength statistic. A real
    # effect surviving the confound shows up as a cell type ranking far above its abundance.
    abundance_rank = stats.rankdata(abundance)
    strength_rank = stats.rankdata(statistics["neglog10_min_rra_p"])
    for i, cell_type in enumerate(present):
        out["per_cell_type"][cell_type] = {
            "median_cells": float(abundance[i]),
            "n_sig_rra_q": float(statistics["n_sig_rra_q"][i]),
            "min_rra_p": float(by_type[cell_type]["min_rra_p"]),
            "strength_rank_minus_abundance_rank": float(strength_rank[i] - abundance_rank[i]),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"{len(present)} present cell types, from {len(rows)} consensus rows\n")
    for name, result in out["correlations"].items():
        print(f"  vs median cells/donor   rho {result['spearman']:+.4f}   p {result['p']:.4f}   {name}")

    print("\n  strongest residuals against the abundance trend (strength rank minus abundance rank):")
    ordered = sorted(
        out["per_cell_type"].items(),
        key=lambda kv: -kv[1]["strength_rank_minus_abundance_rank"],
    )
    for cell_type, record in ordered[:3] + ordered[-3:]:
        print(
            f"    {cell_type:42s} {record['median_cells']:8.0f} cells  "
            f"min_rra_p {record['min_rra_p']:.2e}  "
            f"gap {record['strength_rank_minus_abundance_rank']:+.1f}"
        )

    print(f"\nwrote {OUT}")

    if args.strict and len(out["correlations"]) != 3:
        raise SystemExit("strict: expected three statistics")


if __name__ == "__main__":
    main()
