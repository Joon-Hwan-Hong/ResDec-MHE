"""Does H1's "over 22 baselines at paired Wilcoxon p<=0.0625 per seed" hold, and on which estimator?

WHY THIS EXISTS. H1 states two things about the baseline panel that had never been checked against the
panel's own artifact: a universal per-seed significance bound, and, implicitly, that the comparison is
on the estimator the paper leads with. Both needed testing before anyone writes the sentence.

THE UNIVERSAL IS FALSE, in a bounded way. Nine of the 110 per-seed comparisons sit at 0.09375 rather
than at or below 0.0625, and all nine come from the two XGBoost variants, each winning 4 folds of 5.

THE PANEL IS ON THE ORACLE-EPOCH MODEL. Its TabPFN margin averages +0.0467 across seeds while the
epoch-selection premium measured separately is +0.0461 and the nested margin over TabPFN is +0.0026 at
p 0.80. The arithmetic closes, so every margin in this panel carries the premium.

WHAT SUBTRACTING THE PREMIUM CAN AND CANNOT SAY. It is a SENSITIVITY CHECK, not a re-run: the premium
was measured on the canonical arm, and the baselines got no oracle treatment of their own (TabPFN has
no epochs). It is worth doing because it identifies WHICH margins were ever at risk. The answer is one,
and that one has since been measured directly under nested selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
PANEL = ROOT / "outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json"
OUT = ROOT / "outputs/canonical/interpretability/baseline_panel_under_selection.json"
# measured epoch-selection premium, canonical arm, 2 seeds (D607/EXP-217). NOT a re-run of the panel.
SELECTION_PREMIUM = 0.0461
# the directly measured nested margin over TabPFN (D607/EXP-217). Recorded rather than only cited,
# because the argument that the panel is the ORACLE model rests on these three numbers closing.
NESTED_TABPFN_MARGIN = 0.0026
NESTED_TABPFN_P = 0.80


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bound", type=float, default=0.0625,
                    help="the per-seed significance bound H1 asserts (default: 0.0625)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the panel stops supporting what this script records")
    args = ap.parse_args()

    panel = json.loads(PANEL.read_text())["per_baseline"]
    cells = [(b, s, v["wilcoxon_p_one_sided_greater"], v["n_wins_of_5"])
             for b, e in panel.items() for s, v in e["per_seed"].items()]
    over = [c for c in cells if c[2] > args.bound]
    margins = {b: sum(v["mean_diff"] for v in e["per_seed"].values()) / len(e["per_seed"])
               for b, e in panel.items()}
    adjusted = {b: m - SELECTION_PREMIUM for b, m in margins.items()}

    payload = {
        "n_baselines": len(panel),
        "n_comparisons": len(cells),
        "bound_asserted": args.bound,
        "comparisons_at_or_below_bound": len(cells) - len(over),
        "comparisons_above_bound": len(over),
        "violations": [{"baseline": b, "seed": s, "p": p, "folds_won_of_5": w} for b, s, p, w in over],
        "p_distribution": {str(p): sum(1 for c in cells if c[2] == p)
                           for p in sorted({c[2] for c in cells})},
        "stouffer_max_p": max(e["stouffer_p_one_sided"] for e in panel.values()),
        "stouffer_min_p": min(e["stouffer_p_one_sided"] for e in panel.values()),
        "oracle_margins": margins,
        "margins_minus_selection_premium": adjusted,
        "selection_premium_subtracted": SELECTION_PREMIUM,
        "nested_tabpfn_margin": NESTED_TABPFN_MARGIN,
        "nested_tabpfn_p": NESTED_TABPFN_P,
        "n_margins_not_surviving_the_premium": sum(1 for v in adjusted.values() if v <= 0),
        "closest_after_premium": sorted(adjusted.items(), key=lambda kv: kv[1])[:3],
        "estimand": ("Per-seed paired one-sided Wilcoxon of ResDec-MHE against each of 22 baselines, "
                     "5 folds per seed, 5 seeds. The ORACLE-epoch model, so every margin carries the "
                     "selection premium."),
        "bounds": ("Subtracting a scalar premium is a SENSITIVITY CHECK, not a nested re-run: the "
                   "premium was measured on the canonical arm and the baselines got no oracle "
                   "treatment. Its use is to identify which margins were ever at risk. One was, and "
                   "TabPFN has since been measured directly under nested selection at +0.0026, "
                   "p 0.80, indistinguishable. n=5 folds also FLOORS the per-seed p at 0.03125, so a "
                   "per-seed test cannot resolve better than that however large the effect."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print(f"{payload['n_baselines']} baselines x {len(panel[list(panel)[0]]['per_seed'])} seeds "
          f"= {payload['n_comparisons']} comparisons")
    print(f"  at or below p {args.bound}: {payload['comparisons_at_or_below_bound']}")
    print(f"  ABOVE it            : {payload['comparisons_above_bound']}")
    for v in payload["violations"]:
        print(f"     {v['baseline']:22s} seed {v['seed']:>5}  p={v['p']}  wins {v['folds_won_of_5']}/5")
    print(f"  Stouffer-combined p: {payload['stouffer_min_p']:.3g} to {payload['stouffer_max_p']:.3g}")
    print(f"  margins not surviving the premium: {payload['n_margins_not_surviving_the_premium']}")
    print(f"  closest after it   : "
          f"{[(b, round(v, 4)) for b, v in payload['closest_after_premium']]}")
    print(f"wrote {OUT}")
    if args.strict and payload["n_baselines"] != 22:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
