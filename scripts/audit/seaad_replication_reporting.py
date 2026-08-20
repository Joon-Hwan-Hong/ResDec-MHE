"""How the SEA-AD co-pathology replication should be reported, decided by measurement rather than taste.

THE OPEN ITEM. The state-of-the-evidence doc lists "pre-specify a primary region, or report the null
gap rather than the p" as free and unresolved. It is a reporting decision, and reporting decisions in
this project have been wrong often enough that it deserves numbers rather than a preference.

FOUR THINGS MEASURED HERE, and together they settle it.

1. THE PERMUTATION FLOOR DOES NOT APPLY. This project has twice had a result changed by ties at
   1/(N+1), so it is checked first rather than assumed. Every p in the report is an exact multiple of
   1/1001, so N = 1000; the floor is 0.000999 and the smallest observed p is 4/1001, four times the
   floor, with ZERO values sitting on it. The p values here are real, not floored.

2. THE GAP IS THE STABLE QUANTITY AND THE p IS NOT. Across the three headline tests the gap over the
   null spans +0.1942 to +0.2338, a spread of 0.0396 on a mean of +0.2102. The p values span 0.0210 to
   0.1878, a NINE-FOLD range. One quantity is consistent across regions and the other is not.

3. THE p ORDERING IS ANTI-CORRELATED WITH THE EFFECT ORDERING, which is what makes ranking by p
   actively misleading rather than merely lossy. **DFC has the LARGEST gap (+0.2338) and the LARGEST
   p (0.1878).** A reader who ranks the regions by significance concludes DFC replicates worst; the
   effect size says it replicates best.

4. AND THE MECHANISM IS MEASURABLE, so this is not hand-waving about noise. DFC's null distribution is
   much WIDER: its q95 minus q50 is 0.294 against 0.186 for both MTG and MEC, about 58 percent wider.
   The same gap against a wider null buys less significance. DFC's p is large because its null is
   dispersed, not because its effect is small.

THE RECOMMENDATION. Report the GAP for all three regions with the null's q50 and q95 beside it, state
that two of three clear BH across the three headline tests, and never rank the regions by p. Do NOT
pre-specify a single primary region: the consistency across all three IS the replication evidence, and
picking one discards it.

WHAT MUST TRAVEL WITH IT. The three regions are tissues from largely the SAME donors, so the three
tests are NOT independent. They must never be combined by Fisher or Stouffer, both of which assume
independence, and "two of three" is a description rather than a 2-of-3 binomial result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
REPORT = ROOT / "outputs/replication/seaad_copath/replication_report.json"
OUT = ROOT / "outputs/replication/seaad_copath/reporting_decision.json"
REGIONS = ("DFC", "MTG", "MEC")


def all_p_values(o, acc: list[float]) -> list[float]:
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "p_interp":
                acc.append(float(v))
            elif isinstance(v, (dict, list)):
                all_p_values(v, acc)
    elif isinstance(o, list):
        for v in o:
            all_p_values(v, acc)
    return acc


def permutation_denominator(ps: np.ndarray, limit: int = 20001) -> int:
    """The smallest D for which every p is an exact multiple of 1/D, i.e. N+1.

    Inferred from ALL the p values jointly rather than from any single one. Taking 1/min(p) alone
    would be driven by whichever p happens to be largest and returns nonsense; this was tried first
    and reported N = 3 for a 1000-permutation run.
    """
    for D in range(2, limit):
        k = ps * D
        if np.all(np.abs(k - np.round(k)) < 1e-6):
            return D
    raise SystemExit("no denominator below the limit reproduces every p; are these analytic p values?")


def benjamini_hochberg(ps: np.ndarray) -> np.ndarray:
    m = len(ps)
    order = np.argsort(ps)
    q = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, ps[i] * m / (rank + 1))
        q[i] = running
    return q


def main() -> int:
    doc = json.loads(REPORT.read_text())
    ps_all = np.array(sorted(all_p_values(doc, [])))
    D = permutation_denominator(ps_all)
    floor = 1.0 / D
    at_floor = int(np.sum(np.abs(ps_all - floor) < 1e-9))

    print("1. PERMUTATION FLOOR")
    print(f"   {len(ps_all)} p values, all exact multiples of 1/{D}, so N = {D-1} permutations")
    print(f"   floor {floor:.6f}; smallest observed {ps_all.min():.6f} = {round(ps_all.min()*D)}/{D}; "
          f"values AT the floor: {at_floor}")
    print(f"   -> the floor defect does {'APPLY, stop and fix it' if at_floor else 'NOT apply'}")

    head = {r: doc["headline"][r] for r in REGIONS}
    gaps = np.array([head[r]["gap"] for r in REGIONS])
    ps = np.array([head[r]["p_interp"] for r in REGIONS])
    q50 = np.array([head[r]["null_q50_frac"] for r in REGIONS])
    q95 = np.array([head[r]["null_q95_frac"] for r in REGIONS])
    width = q95 - q50
    q = benjamini_hochberg(ps)

    print("\n2/3. THE HEADLINE TESTS")
    print(f"   {'region':<7}{'gap':>9}{'p':>9}{'BH q':>9}{'null q50':>10}{'null q95':>10}{'null width':>12}")
    for i, r in enumerate(REGIONS):
        print(f"   {r:<7}{gaps[i]:>+9.4f}{ps[i]:>9.4f}{q[i]:>9.4f}{q50[i]:>10.4f}{q95[i]:>10.4f}{width[i]:>12.4f}")
    print(f"   gaps: all positive, mean {gaps.mean():+.4f}, spread {gaps.max()-gaps.min():.4f}")
    print(f"   p   : {ps.min():.4f} to {ps.max():.4f}, a {ps.max()/ps.min():.1f}-fold range")
    print(f"   survive BH at 0.05: {int((q < 0.05).sum())} of {len(REGIONS)}")

    worst_p = REGIONS[int(np.argmax(ps))]
    best_gap = REGIONS[int(np.argmax(gaps))]
    print(f"\n4. MECHANISM")
    print(f"   largest p is {worst_p}; largest gap is {best_gap}"
          f"{'  <- THE SAME REGION, so ranking by p inverts the effect ordering' if worst_p == best_gap else ''}")
    print(f"   {worst_p}'s null is {100*width[REGIONS.index(worst_p)]/np.median(width) - 100:+.0f}% "
          f"wider than the median null width, so the same gap buys less significance")

    OUT.write_text(json.dumps({
        "permutation": {"n_permutations": D - 1, "floor_p": floor,
                        "n_p_at_floor": at_floor, "floor_defect_applies": bool(at_floor)},
        "headline": {r: {"gap": float(gaps[i]), "p": float(ps[i]), "bh_q": float(q[i]),
                         "null_q50": float(q50[i]), "null_q95": float(q95[i]),
                         "null_width": float(width[i])} for i, r in enumerate(REGIONS)},
        "gap_mean": float(gaps.mean()), "gap_spread": float(gaps.max() - gaps.min()),
        "p_fold_range": float(ps.max() / ps.min()),
        "n_surviving_bh": int((q < 0.05).sum()),
        "p_ordering_inverts_effect_ordering": bool(worst_p == best_gap),
        "recommendation": (
            "Report the GAP for all three regions with the null's q50 and q95 beside it; state that "
            "2 of 3 clear BH across the three headline tests; never rank regions by p. Do NOT "
            "pre-specify one primary region: the consistency across all three IS the evidence."
        ),
        "must_travel_with_it": (
            "The three regions are tissues from largely the SAME donors, so the tests are NOT "
            "independent: never combine by Fisher or Stouffer, and read '2 of 3' as a description "
            "rather than a binomial result."
        ),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
