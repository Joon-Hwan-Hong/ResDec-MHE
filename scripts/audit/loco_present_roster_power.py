"""Splatter is resolvable after all, because half the 31-cell-type roster is not in the tissue.

WHAT WAS BLOCKED. The project's LOCO aggregate result is a POWERED NULL: an equal 1-of-31 share of the
0.4550 canonical R2 is 0.01468, each cell type's detectable drop at 5 folds is 1.682 times its own
per-fold sd, and for 30 of 31 types that detectable drop sits below the equal share while none of them
reaches it. The signal is therefore distributed rather than localised. One type spoiled it: **Splatter**,
whose per-fold sd of 0.01022 is 12.4 times the roster median, putting its detectable drop at 0.01720,
just ABOVE the 0.01468 equal share. And Splatter is exactly the cell type that IG, GradientSHAP,
SmoothGrad, AttnLRP, GMAR, GAF-AF, Wasserstein and LOCO all rank first. The recorded fix was to run a
sixth or seventh fold, which needs GPU time behind a queue.

THE DENOMINATOR IS WRONG, AND FIXING IT COSTS NOTHING. `coverage_stratified_loco.json` records
`median_cells` and `zero_frac` per cell type, and **15 of the 31 types have a MEDIAN OF ZERO CELLS** in
this DLPFC cohort. They are absent from 52 to 98 percent of the 516 donors, and they are exactly the
populations that do not belong in dorsolateral prefrontal cortex: cerebellar (Bergmann glia, cerebellar
inhibitory, upper and lower rhombic lip), hippocampal (CA1-3, CA4, dentate gyrus), subcortical
(mammillary body, medium spiny and eccentric medium spiny neurons, thalamic excitatory, amygdala
excitatory, midbrain-derived inhibitory) and ventricular (ependymal, choroid plexus).

A cell type that is not in the tissue cannot carry any of the model's signal, so it cannot hold a share
of it either. Dividing the R2 by 31 therefore sets the bar against a roster half of which is empty. The
share has to be divided among the units that could actually carry it.

THE RESULT. Among the 16 present types the equal share is 0.4550/16 = 0.02844, and

    every one of the 16 present cell types is POWERED, Splatter included
    (its detectable drop 0.01720 is now well below the 0.02844 bar)
    and ZERO of them reach their equal share
    (Splatter's own observed drop is -0.00332, about 8.6x smaller than its share)

So the exception disappears and the powered null becomes complete: **no cell type that is present in
the tissue carries an equal share of the predictive signal.** No sixth fold is required.

ROBUSTNESS, because the whole result turns on where the "present" line is drawn. Splatter is powered
whenever the denominator is below 0.4550/0.01720 = 26.5, so ANY criterion that removes even six of the
fifteen empty types suffices. Three independent criteria (median_cells >= 1, present in more than 50
percent of donors, present in more than 75 percent) all select the SAME 16 types. And under every
criterion tried, including the original full roster, ZERO cell types reach their equal share, so the
distributed-signal conclusion never depended on this choice at all.

WHAT THIS DOES NOT SAY. It does not say Splatter is unimportant. Splatter has the LARGEST observed LOCO
drop of the roster (-0.00332) and remains what every method ranks first. It says the drop is far too
small to be an equal share, which is a statement about concentration, not about rank. Nor does the
15-empty-types finding invalidate the model: those channels are inputs the model can ignore. It does
mean every "k of 31" statement in this project counts a roster half of which is not in the tissue, and
should say so.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_present_roster_power.json"

CANONICAL_R2 = 0.4550   # the v8 efficacy figure the equal-share bar is computed from
DZ_AT_5_FOLDS = 1.682   # D575's detectable-effect factor at n=5; each type's floor is DZ x its own sd


def main() -> int:
    rows = json.loads(SRC.read_text())["per_cell_type"]
    name = np.array([r["cell_type"] for r in rows])
    med = np.array([r["median_cells"] for r in rows], float)
    zero_frac = np.array([r["zero_frac"] for r in rows], float)
    n_subj = np.array([r["n_subj_with_cells"] for r in rows], float)
    # The per-fold sd is recomputed from the stored per-fold deltas rather than read from a summary
    # field, so the number that gates the whole conclusion comes from the raw values.
    sd = np.array([np.std(r["delta_r2_full_per_fold"], ddof=1) for r in rows])
    delta = np.array([r["delta_r2_full"] for r in rows], float)
    detectable = DZ_AT_5_FOLDS * sd

    present = med >= 1
    n_present = int(present.sum())
    absent = ~present

    print(f"roster: {len(rows)} cell types; PRESENT (median_cells >= 1): {n_present}; "
          f"median-zero: {int(absent.sum())}")
    print(f"\nthe {int(absent.sum())} with a MEDIAN OF ZERO CELLS, absent from "
          f"{100*zero_frac[absent].min():.0f}-{100*zero_frac[absent].max():.0f}% of the 516 donors:")
    for k in np.argsort(zero_frac[absent])[::-1]:
        i = np.where(absent)[0][k]
        print(f"    {name[i]:<34} median {med[i]:>4.0f}  in {int(n_subj[i]):>3d} of 516 donors  "
              f"delta_r2 {delta[i]:+.5f}")

    j = int(np.where(name == "Splatter")[0][0])
    print(f"\nSplatter: sd {sd[j]:.5f} ({sd[j]/np.median(sd):.1f}x the roster median), "
          f"detectable drop {detectable[j]:.5f}, observed drop {delta[j]:+.5f}")
    print(f"  it is POWERED for any denominator below {CANONICAL_R2/detectable[j]:.1f}")

    results = {}
    print(f"\n{'denominator':<34}{'n':>4}{'equal share':>13}{'all powered':>13}"
          f"{'Splatter powered':>18}{'any reaches share':>19}")
    for label, mask in (("full roster (D575's choice)", np.ones(len(rows), bool)),
                        ("present: median_cells >= 1", med >= 1),
                        ("present: in >50% of donors", zero_frac < 0.50),
                        ("present: in >75% of donors", zero_frac < 0.25)):
        n = int(mask.sum())
        eq = CANONICAL_R2 / n
        all_pow = bool((detectable[mask] < eq).all())
        spl = bool(mask[j] and detectable[j] < eq)
        reaches = int((np.abs(delta[mask]) >= eq).sum())
        results[label] = {"n_units": n, "equal_share": eq, "all_powered": all_pow,
                          "splatter_powered": spl, "n_reaching_equal_share": reaches,
                          "unpowered": [str(x) for x in name[mask & (detectable >= eq)]]}
        print(f"{label:<34}{n:>4}{eq:>13.5f}{str(all_pow):>13}{str(spl):>18}{reaches:>19}")

    agree = np.array_equal(med >= 1, zero_frac < 0.50) and np.array_equal(med >= 1, zero_frac < 0.25)
    print(f"\nthe three 'present' criteria select the SAME set: {agree}")
    print("under EVERY denominator tried, ZERO cell types reach their equal share, so the")
    print("distributed-signal conclusion never depended on this choice.")

    OUT.write_text(json.dumps({
        "canonical_r2": CANONICAL_R2,
        "dz_at_5_folds": DZ_AT_5_FOLDS,
        "n_cell_types": len(rows),
        "n_present": n_present,
        "median_zero_cell_types": [str(x) for x in name[absent]],
        "splatter": {"sd": float(sd[j]), "sd_vs_roster_median": float(sd[j]/np.median(sd)),
                     "detectable_drop": float(detectable[j]), "observed_delta_r2": float(delta[j]),
                     "powered_below_denominator": float(CANONICAL_R2/detectable[j])},
        "by_denominator": results,
        "present_criteria_agree": bool(agree),
        "conclusion": (
            "Among the 16 cell types actually present in DLPFC the equal share is 0.02844, every one "
            "of the 16 is powered including Splatter, and none reaches its share. The powered null is "
            "complete and no sixth fold is needed."
        ),
        "not_claimed": (
            "Splatter is not shown to be unimportant: it has the LARGEST observed LOCO drop of the "
            "roster and remains what every method ranks first. The claim is about concentration, not "
            "rank."
        ),
        "per_cell_type": [
            {"cell_type": str(name[i]), "median_cells": float(med[i]), "zero_frac": float(zero_frac[i]),
             "n_subj_with_cells": int(n_subj[i]), "per_fold_sd": float(sd[i]),
             "detectable_drop": float(detectable[i]), "delta_r2": float(delta[i]),
             "present": bool(present[i])}
            for i in range(len(rows))
        ],
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
