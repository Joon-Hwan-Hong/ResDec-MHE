"""Which cell types stay in the top-3 across independently TRAINED models, and how surprising is that?

WHY THIS EXISTS. The H2 headline is that Splatter's leave-one-cell-type-out importance survives
retraining: top-3 in 5 of 5 independently trained models. That count and its chance probability were
computed inline and the probability, quoted as 0.00364, appears in no artifact and does not reproduce
from the stated combinatorics. This rebuilds both from the five per-seed caches and stamps them.

**THE CHANCE MODEL, stated because it is an assumption and not a measurement.** Under a null in which
the five orderings are INDEPENDENT uniform permutations of the present roster, a given cell type is in
the top-k of one ordering with probability k/n, of all five with (k/n)^5, and the probability that ANY
of the n achieves it is 1-(1-(k/n)^5)^n. Independence is what makes this computable and it is also its
weakness: five models trained on the SAME donors share the data's abundance structure, so real
orderings are positively correlated and the true chance probability is HIGHER than this. **Read it as a
lower bound on how surprising the count is, not as a p-value.**

**THE OTHER NUMBER IN THAT ARTIFACT IS NOT THIS ONE.** `loco_reporting_table.json` carries
`p_top3_bootstrap` at 0.818 for Splatter, which resamples DONORS within seed 42 and holds the model
fixed. It answers a different question and the two must never be quoted as if they were alternatives.

NO GPU, NO NEW COMPUTE. Reads the five `loco_rank_stability*` caches.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
INTERP = ROOT / "outputs/canonical/interpretability"
COV = INTERP / "coverage_stratified_loco.json"
OUT = INTERP / "loco_top3_survival.json"
SEEDS = ("", "__p5_canonical_seed21", "__p5_canonical_seed67",
         "__p5_canonical_seed426", "__p5_canonical_seed2000")


def chance_any(n: int, k: int, m: int) -> tuple[float, float]:
    """(exact, union bound) that ANY of n cell types is top-k in all m independent orderings."""
    p = (k / n) ** m
    return 1.0 - (1.0 - p) ** n, n * p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3, help="top-k the survival is counted over")
    args = ap.parse_args()

    present = {e["cell_type"] for e in json.loads(COV.read_text())["per_cell_type"]
               if e["median_cells"] >= 1}

    orderings: dict[str, list[str]] = {}
    for tag in SEEDS:
        p = INTERP / f"loco_rank_stability{tag}.json"
        if not p.exists():
            raise SystemExit(f"missing seed cache {p}; the count cannot be rebuilt from part of the set.")
        d = json.loads(p.read_text())
        # `full_ordering` is already sorted most-important first; the cache's own `sign_note` records
        # which delta convention produced it, so re-deriving it here would risk inverting the sign.
        order = [c for c in d["full_ordering"] if c in present]
        if len(order) != len(present):
            raise SystemExit(f"{p.name}: full_ordering covers {len(order)} of {len(present)} present "
                             f"cell types; the rosters do not match and the count would be over a "
                             f"different set than the one claimed.")
        orderings[tag or "seed42"] = order

    n = len(present)
    counts = {c: sum(c in o[:args.k] for o in orderings.values()) for c in sorted(present)}
    rank1 = {c: sum(o[0] == c for o in orderings.values()) for c in sorted(present)}
    m = len(orderings)
    survivors = [c for c, v in counts.items() if v == m]
    exact, union = chance_any(n, args.k, m)

    print(f"{m} independently trained models, {n} present cell types, top-{args.k}\n")
    print(f"{'cell type':<36}{'top-3 in':>10}{'rank-1 in':>11}")
    for c in sorted(counts, key=lambda c: (-counts[c], -rank1[c])):
        if counts[c]:
            print(f"{c[:35]:<36}{counts[c]:>7}/{m}{rank1[c]:>8}/{m}")
    print(f"\nin the top-{args.k} of ALL {m}: {survivors or 'none'}")
    print(f"chance that ANY of the {n} achieves that, independent orderings:")
    print(f"   exact 1-(1-(k/n)^m)^n = {exact:.5f}      union bound n(k/n)^m = {union:.5f}")
    print("   Independence is an ASSUMPTION. Five models share the donors and therefore the abundance")
    print("   structure, so real orderings are positively correlated and the true chance is HIGHER.")
    print("   Quote this as a lower bound on surprise, never as a p-value.")

    OUT.write_text(json.dumps({
        "n_models": m, "n_present_cell_types": n, "k": args.k,
        "orderings": orderings, "top_k_counts": counts, "rank1_counts": rank1,
        "survivors_in_all_models": survivors,
        "chance_any_exact": exact, "chance_any_union_bound": union,
        "estimand": (f"Count of independently TRAINED models (5 seeds) in whose residual-arm LOCO "
                     f"ordering a cell type appears in the top-{args.k}, over the {n} present types."),
        "bounds": ("The chance probability assumes the five orderings are independent uniform "
                   "permutations. They are not: the models share donors and abundance structure, so "
                   "correlated orderings make the true chance HIGHER than this. It is a lower bound "
                   "on surprise, not a p-value. It is also a DIFFERENT quantity from "
                   "`p_top3_bootstrap` in loco_reporting_table.json, which resamples donors within "
                   "one model and holds training fixed."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
