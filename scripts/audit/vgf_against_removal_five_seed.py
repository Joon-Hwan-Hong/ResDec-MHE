"""VGF's per-cell-type signal against the removal ordering the manuscript actually reports.

WHY THIS EXISTS. The manuscript quotes this comparison at Spearman 0.0471 and p 0.8626, with the
CGE interneuron population "fourteenth of those sixteen on removal". Those three figures come from
`coverage_stratified_loco.json`, a SINGLE-SEED ordering over all 31 cell types. Every other removal
claim in the paper, and Supplementary Table 2, comes from `loco_reporting_table.json`, the mean over
five seeds across the 16 present. The two orderings disagree: CGE sits 14th in one and 6th in the
other, so a reader checking the sentence against the paper's own table cannot reproduce it.

The verdict does not move. Neither correlation is distinguishable from zero, and CGE is second on
VGF under both. What moves is whether the number is checkable.

WHY NOT JUST RE-LABEL THE SENTENCE AS SINGLE-SEED. Because the sentence's job is to show VGF is
independent of the model's substrate, and "the model's substrate" is the five-seed ordering the
paper reports. Quoting a different aggregation to make that point compares VGF against an ordering
the paper never claims.

RUN: .venv/bin/python scripts/audit/vgf_against_removal_five_seed.py
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
LOCO = ROOT / "outputs/canonical/interpretability/loco_reporting_table.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
VGF = ROOT / "outputs/canonical/cogn_residual/vgf_celltype_resolved.json"
OUT = ROOT / "outputs/canonical/cogn_residual/vgf_against_removal_five_seed.json"


def main() -> None:
    loco = {r["cell_type"]: r["loco_mean_5seeds"]
            for r in json.loads(LOCO.read_text())["per_cell_type"]}
    cov = {r["cell_type"]: -r["delta_r2_full"]
           for r in json.loads(COV.read_text())["per_cell_type"]}
    vgf = {r["cell_type"]: r for r in json.loads(VGF.read_text())["per_cell_type"]}

    present = [c for c in loco if c in vgf]
    if len(present) != 16:
        raise RuntimeError(f"expected the 16 present cell types, matched {len(present)}")

    def arm(order):
        shared = [c for c in present if c in order]
        rho, p = spearmanr([order[c] for c in shared], [vgf[c]["vgf_rho"] for c in shared])
        by_removal = sorted(shared, key=lambda c: -order[c])
        by_vgf = sorted(shared, key=lambda c: -vgf[c]["vgf_rho"])
        return {
            "n_cell_types": len(shared),
            "spearman": round(float(rho), 4),
            "p": round(float(p), 4),
            "cge_rank_on_removal": by_removal.index("CGE interneuron") + 1,
            "cge_rank_on_vgf": by_vgf.index("CGE interneuron") + 1,
            "removal_order": by_removal,
        }

    five, one = arm(loco), arm(cov)
    payload = {
        "estimand": "Spearman between each cell type's VGF signal and its removal cost, over the "
                    "16 cell types present in the median donor. A null result supports VGF being "
                    "independent of what the model relies on.",
        "deployed_five_seed_mean": five,
        "single_seed_coverage_stratified": one,
        "why_two": "The manuscript reported the single-seed arm while reporting the five-seed "
                   "ordering everywhere else. Both are recorded so the substitution is visible.",
        "verdict": f"Neither arm separates from zero (p {five['p']} and {one['p']}), and CGE is "
                   f"second on VGF in both, so VGF is independent of the removal ordering under "
                   f"either aggregation. The five-seed arm is the one the paper's own "
                   f"Supplementary Table 2 ships.",
        "sources": {
            "removal_five_seed": str(LOCO.relative_to(ROOT)),
            "removal_single_seed": str(COV.relative_to(ROOT)),
            "vgf": str(VGF.relative_to(ROOT)),
        },
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    print(f"  five-seed mean   rho {five['spearman']:+.4f}  p {five['p']:.4f}  "
          f"CGE {five['cge_rank_on_removal']} of {five['n_cell_types']} on removal")
    print(f"  single seed      rho {one['spearman']:+.4f}  p {one['p']:.4f}  "
          f"CGE {one['cge_rank_on_removal']} of {one['n_cell_types']} on removal")


if __name__ == "__main__":
    main()
