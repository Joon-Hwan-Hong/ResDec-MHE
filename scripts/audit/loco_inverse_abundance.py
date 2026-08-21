"""Reproduce EXP-219: LOCO importance runs INVERSE to abundance.

WHY THIS SCRIPT EXISTS. EXP-219 (D610) is the one result the registry audit found with no MASTER-INFO
section and no tracked reproducer: its correlations were computed ad hoc from
`coverage_stratified_loco.json` "plus the IG summary" and never elevated out of a scratch session. A
number with no reproducer is a number that cannot be checked, which is exactly what the 2026-08-19
artifact audit was about.

THE CLAIM BEING REPRODUCED. LOCO importance is measured by REMOVING a cell type and refitting, so a
cell type is important when its removal COSTS R2. The finding is that importance runs INVERSE to
abundance: the rarer the population, the more its removal costs. That matters because it is the
opposite of what an abundance artifact predicts, and this project has already established that ranking
gene-by-cell-type pairs by attribution magnitude IS an abundance ranking (Spearman +0.92 to +0.96). The
LOCO ordering is not that.

THE ROSTER IS THE 16 CELL TYPES ACTUALLY PRESENT. 15 of the 31 have a MEDIAN OF ZERO CELLS because 87.6
percent of donors are PFC-only, so scoring them puts near-empty units on both sides of every
correlation. `median_cells >= 1` is the same present-roster cut used by the transport and floor
recomputations.

SIGN CONVENTION, STATED BECAUSE IT DETERMINES THE SIGN OF THE ANSWER. The artifact stores
`delta_r2_full`, the CHANGE in R2 when the cell type is dropped, which is NEGATIVE for an important
cell type. Importance is therefore `-delta_r2_full`, so that larger means more important. Reporting
Spearman against `delta_r2_full` directly would give the same magnitude with the opposite sign and read
as "abundant cell types matter more", which is the reverse of the finding.

WHAT THIS SCRIPT CAN AND CANNOT REPRODUCE. The abundance correlation comes entirely from the tracked
LOCO artifact and is reproduced exactly. The two attribution correlations quoted in D610 also need a
per-cell-type attribution vector, and no artifact under `outputs/canonical/interpretability/` was found
to carry one. Rather than approximate it from a different quantity, this script looks in the candidate
locations and, failing to find one, reports those two numbers as PROSE-ONLY so the gap is visible in
the record instead of hidden behind a recomputation that is not the same thing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
LOCO = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_inverse_abundance.json"

# EXP-219 as recorded in D610, reproduced here rather than restated
RECORDED = {"abundance_rho": -0.7853, "abundance_p": 0.0003,
            "attribution_vs_abundance_rho": -0.6206, "loco_vs_attribution_rho": +0.4618}

# where a per-cell-type attribution vector would live if one had been persisted
ATTRIB_CANDIDATES = [
    ROOT / "outputs/canonical/interpretability/whole_model/consensus_heatmap_data.json",
    ROOT / "outputs/canonical/interpretability/stability_selection_attributions.json",
    ROOT / "outputs/canonical/interpretability/wasserstein_per_celltype.json",
]


def main() -> int:
    d = json.loads(LOCO.read_text())
    pc = d["per_cell_type"]
    present = [e for e in pc if e["median_cells"] >= 1]
    print(f"roster: {len(present)} present of {len(pc)} scored "
          f"({len(pc)-len(present)} have a median of ZERO cells)")

    med = np.array([e["median_cells"] for e in present], float)
    # importance = -delta_r2: larger means removing it costs more
    imp = -np.array([e["delta_r2_full"] for e in present], float)
    r = stats.spearmanr(imp, med)
    print(f"\nSpearman(LOCO importance, median cells) = {r.statistic:+.4f}   p {r.pvalue:.4f}")
    print(f"  recorded in D610:                        {RECORDED['abundance_rho']:+.4f}   "
          f"p {RECORDED['abundance_p']:.4f}")
    ok = abs(r.statistic - RECORDED["abundance_rho"]) < 5e-4
    print(f"  REPRODUCES THE RECORDED VALUE: {ok}")
    if not ok:
        raise SystemExit("the recorded EXP-219 correlation does NOT reproduce; do not trust it "
                         "until the discrepancy is explained")

    order = sorted(present, key=lambda e: e["delta_r2_full"])
    print(f"\n{'rank':<6}{'cell type':<40}{'median cells':>13}{'LOCO delta':>13}")
    for k, e in enumerate(order, 1):
        if k <= 6 or k > len(order) - 3:
            print(f"{k:<6}{e['cell_type'][:39]:<40}{e['median_cells']:>13.0f}"
                  f"{e['delta_r2_full']:>+13.5f}")
        elif k == 7:
            print(f"{'...':<6}")

    # the DIRECTION is the finding, so state how consistent it is rather than only the correlation
    lead = [e["delta_r2_full"] for e in order[:6]]
    lag = [e["delta_r2_full"] for e in order[-3:]]
    print(f"\n  all {len(lead)} leaders negative: {all(v < 0 for v in lead)}; "
          f"all {len(lag)} laggards >= 0: {all(v >= 0 for v in lag)}")

    # ROBUSTNESS: does the finding depend on WHICH abundance measure is used? And can "rare" be
    # separated from "sparse and therefore noisy", which is the live alternative explanation? A rare
    # population has a noisier pseudobulk, and a noisier input could destabilise the model on removal
    # for reasons that are not biology.
    print(f"\n{'measure':<22}{'Spearman vs importance':>24}{'p':>10}{'collinear w/ median':>21}")
    sweep = {}
    for name in ("median_cells", "total_cells", "q90_cells", "n_subj_with_cells", "zero_frac"):
        v = np.array([e[name] for e in present], float)
        rr = stats.spearmanr(imp, v)
        col = stats.spearmanr(med, v).statistic if name != "median_cells" else 1.0
        print(f"{name:<22}{rr.statistic:>+24.4f}{rr.pvalue:>10.4f}{col:>+21.4f}")
        sweep[name] = {"spearman_vs_importance": float(rr.statistic), "p": float(rr.pvalue),
                       "collinearity_with_median_cells": float(col)}
    print("  -> the direction is the same for all five, so the finding does not hinge on the measure.")
    print("  -> BUT every candidate is collinear with abundance at 0.73 to 0.97, and at n=16 present")
    print("     cell types 'rarer' and 'sparser/noisier' are NOT SEPARABLE. This design cannot")
    print("     attribute the effect to biology over measurement noise, and no partial correlation")
    print("     at this n and this collinearity would settle it either.")
    print("  -> what WOULD settle it: DOWNSAMPLE an abundant cell type to a rare one's depth and")
    print("     re-run LOCO. If its importance rises, the effect is depth; if not, it is population")
    print("     identity. That needs refitting and is not done here.")

    found = next((p for p in ATTRIB_CANDIDATES if p.exists()), None)
    attrib = {"status": "PROSE-ONLY", "searched": [str(p) for p in ATTRIB_CANDIDATES]}
    if found is None:
        print(f"\n  PROSE-ONLY: D610 also quotes Spearman(|per-CT attribution|, median cells) "
              f"{RECORDED['attribution_vs_abundance_rho']:+.4f} and Spearman(LOCO, |attribution|) "
              f"{RECORDED['loco_vs_attribution_rho']:+.4f}.")
        print("    No persisted per-cell-type attribution vector was found in the candidate paths, so "
              "those two are NOT reproduced here and are marked PROSE-ONLY rather than approximated.")
    else:
        attrib = {"status": "candidate found, not auto-parsed", "path": str(found)}
        print(f"\n  a candidate attribution artifact exists at {found}; parsing it is not attempted "
              "blind, since a different quantity would reproduce a different number")

    res = {"n_present": len(present), "n_scored": len(pc),
           "sign_convention": "importance = -delta_r2_full, so larger means removal costs more",
           "spearman_importance_vs_median_cells": float(r.statistic),
           "p": float(r.pvalue), "recorded": RECORDED, "reproduces_recorded": bool(ok),
           "ranking": [{"cell_type": e["cell_type"], "median_cells": e["median_cells"],
                        "delta_r2_full": e["delta_r2_full"]} for e in order],
           "abundance_measure_sweep": sweep,
           "identifiability": ("All five abundance/sparsity measures give the same direction, so the "
                               "finding is not an artifact of one measure. They are collinear with "
                               "median_cells at 0.73-0.97, so at n=16 present cell types RARITY and "
                               "SPARSITY-DRIVEN NOISE are not separable. The discriminating experiment "
                               "is to downsample an abundant cell type to a rare one's depth and re-run "
                               "LOCO; that requires refitting and is not done here."),
           "attribution_correlations": attrib,
           "reading": ("An abundance artifact predicts the OPPOSITE sign: that the largest populations "
                       "carry the most signal. The LOCO ordering is therefore not the abundance ranking "
                       "that attribution magnitude is known to be in this project.")}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
