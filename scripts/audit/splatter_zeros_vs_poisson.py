"""Is Splatter's absence in some donors shallow sequencing, or a real between-donor difference?

WHY THIS EXISTS. EXP-265 answered this and named NO ARTIFACT: "same script family, from
`data/precomputed/*.pt` cell counts". Its headline, a 140x over-dispersion, has been quoted in the
control doc and the provenance index while living only in prose, and the provenance row inherited the
artifact of the row above it, which belongs to a DIFFERENT experiment. This makes the number a file.

THE TEST. Among donors who have any Splatter at all, measure its prevalence per nucleus. Then, at each
donor's OWN sequencing depth, ask how many donors Poisson sampling alone would leave with zero. If the
observed count of zero-Splatter donors far exceeds that, absence is a real between-donor difference in
whether the population is present, not a sampling artifact.

WHAT IT DOES NOT SETTLE. Zero-Splatter donors ARE shallower, so depth is a genuine covariate; the
Poisson expectation is computed at each donor's own depth precisely so that it is not the explanation.
Nothing here says WHY the population is absent.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SOURCE = ROOT / "outputs/canonical/interpretability/where_did_splatter_go.json"
OUT = ROOT / "outputs/canonical/interpretability/splatter_zeros_vs_poisson.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the over-dispersion no longer exceeds --min-fold")
    ap.add_argument("--min-fold", type=float, default=10.0,
                    help="the factor by which observed zero-donors must exceed the Poisson "
                         "expectation for absence to be called real (default: 10)")
    args = ap.parse_args()

    per_donor = json.loads(SOURCE.read_text())["per_donor"]
    have = {k: v for k, v in per_donor.items() if v["deployed_splatter_count"] > 0}
    zero = {k: v for k, v in per_donor.items() if v["deployed_splatter_count"] == 0}

    # prevalence is measured ONLY among donors who carry the population: including the zeros would
    # build the thing being tested into the rate.
    prevalence = (sum(v["deployed_splatter_count"] for v in have.values())
                  / sum(v["cells_in_merge"] for v in have.values()))
    expected_zero = sum(math.exp(-prevalence * v["cells_in_merge"]) for v in per_donor.values())
    observed_zero = len(zero)
    fold = observed_zero / expected_zero if expected_zero > 0 else float("inf")

    payload = {
        "n_donors": len(per_donor),
        "n_with_splatter": len(have),
        "n_zero_splatter": observed_zero,
        "prevalence_among_carriers": prevalence,
        "poisson_expected_zero_donors": expected_zero,
        "over_dispersion_fold": fold,
        "median_nuclei_zero_splatter": statistics.median(
            v["cells_in_merge"] for v in zero.values()),
        "median_nuclei_has_splatter": statistics.median(
            v["cells_in_merge"] for v in have.values()),
        "estimand": ("Expected number of donors with zero deployed Splatter nuclei under Poisson "
                     "sampling at each donor's OWN depth, at the prevalence observed among carriers, "
                     "against the number actually observed."),
        "bounds": ("Zero-Splatter donors are genuinely shallower, which is why the expectation is "
                   "computed per donor at that donor's depth rather than at a pooled rate. The "
                   "counts are the DEPLOYED ones the model sees, not the merged object's, so this "
                   "speaks to the model's input. It says absence is real; it does not say why. "
                   "`where_did_splatter_go.json` reports 78 zero-donors over its 445-donor usable "
                   "subset, where this is 79 over all 516: same donors, different denominator."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print(f"donors {payload['n_donors']}: {payload['n_with_splatter']} carry Splatter, "
          f"{observed_zero} have none")
    print(f"  prevalence among carriers      {prevalence * 100:.4f}%")
    print(f"  Poisson expects zero-donors    {expected_zero:.3f}")
    print(f"  observed                       {observed_zero}")
    print(f"  over-dispersion                {fold:.1f}x")
    print(f"  median nuclei, zero vs has     {payload['median_nuclei_zero_splatter']:.0f} "
          f"vs {payload['median_nuclei_has_splatter']:.0f}")
    print(f"wrote {OUT}")
    if args.strict and fold < args.min_fold:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
