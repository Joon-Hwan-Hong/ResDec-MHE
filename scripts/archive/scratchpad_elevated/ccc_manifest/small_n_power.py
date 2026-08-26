"""Is the CCC small-n sensitivity arm worth building? Priced before writing any of it.

D478 established that `ccc_moderation.py:753` skips the permutation null entirely below
`n_used` 40 (`G = min(10, n_used // 20)`, `if G < 2: return (nan, 0)`), so 11,419 channels in the
corrected SEA-AD arm were never asked. Recovering them means relaxing the 20-subjects-per-stratum
constant behind an optional flag.

Before building that, the question worth answering is whether the recovered channels could carry a
usable test at the n they actually have. This is the "detectable is not worth ranking" check: a
channel can be testable in principle and still be hopeless in practice, and finding that out costs
a few seconds here instead of a run.

The estimand is the interaction coefficient in

    cogn ~ lr + gpath + lr:gpath + comp_source + comp_target + size

so the test has 7 parameters including the intercept, leaving n - 7 residual degrees of freedom.
Two bars are computed:

  alpha 0.05          the bar for a single pre-specified channel, which is NOT the situation here
  BH-scale alpha      the bar a channel must clear inside a multiple-testing set of thousands,
                      approximated at the BH boundary as alpha * pi1 for a plausible non-null
                      fraction pi1, matching the approximation used for the blood arm

Reported as the smallest detectable standardised interaction slope (partial correlation form),
because the raw beta_int is not comparable across channels with different scales.

The permutation null actually used is coarser than the t approximation below, so these bars are
OPTIMISTIC. Read them as a ceiling on what the sensitivity arm could achieve, not a promise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "small_n_power.json"

# n_used values measured off the shipped artifacts (D478).
REGIONS = {
    "LEC": 30,
    "HIP": 35,
    "FI": 38,
    "AnG_below_cliff": 39,
    "AnG_above_cliff": 40,
    "STG": 40,
    "MEC": 75,
    "MTG": 79,
}
N_PARAMS = 7  # intercept, lr, gpath, lr:gpath, comp_s, comp_t, size


def detectable_partial_r(n: int, alpha: float, power: float = 0.80) -> float | None:
    """Smallest partial correlation detectable for one coefficient at the given alpha.

    Uses the noncentral-t relation between a partial correlation and the t statistic on
    df = n - N_PARAMS, solved by bisection rather than a closed form.
    """
    df = n - N_PARAMS
    if df < 3:
        return None
    t_crit = stats.t.ppf(1 - alpha / 2, df)

    def attained(r: float) -> float:
        # noncentrality of the t statistic for a partial correlation r
        ncp = r * np.sqrt(df / max(1e-12, 1 - r**2))
        return 1 - stats.nct.cdf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp)

    lo, hi = 1e-6, 0.999999
    if attained(hi) < power:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if attained(mid) < power:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def main() -> None:
    report: dict[str, object] = {
        "model_parameters": N_PARAMS,
        "note": (
            "bars are for the interaction coefficient; the permutation null in use is coarser "
            "than this t approximation, so these are optimistic ceilings"
        ),
        "regions": {},
    }
    for name, n in sorted(REGIONS.items(), key=lambda kv: kv[1]):
        row = {
            "n_used": n,
            "residual_df": n - N_PARAMS,
            "r_at_alpha_0.05": detectable_partial_r(n, 0.05),
            "r_at_bh_alpha_0.005": detectable_partial_r(n, 0.005),
            "r_at_bh_alpha_0.0005": detectable_partial_r(n, 0.0005),
        }
        for k, v in list(row.items()):
            if isinstance(v, float):
                row[k] = round(v, 4)
        report["regions"][name] = row

    below = [r for n, r in REGIONS.items() if r < 40]
    report["verdict_inputs"] = {
        "regions_below_the_cliff": sorted(below),
        "channels_never_tested_corrected_arm": 11419,
        "surviving_channels_uncorrected_arm_global_bh": 0,
        "surviving_channels_corrected_arm_global_bh": 2039,
    }
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
