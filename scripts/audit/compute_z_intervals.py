"""Compute every permutation arm's z interval with ONE method, so the arms are comparable.

WHY THIS FILE EXISTS. The 2026-08-19 artifact audit listed "T1 z CI [5.54, 10.70]" among the claims
with no artifact behind them: no producer in `scripts/` computed a z confidence interval and nothing on
disk carried one. The interval was not invented, it was computed once by hand and the method recorded
in prose, but a number whose producer does not exist cannot be re-derived, cannot be extended to a new
arm, and cannot be checked. This script is that producer.

THE METHOD, WHICH IS THE ONE ALREADY RULED ON AND NOT A NEW ONE. The four arms had been compared
across two different CI constructions, which makes the comparison meaningless; the ruling was to
recompute all of them from **the uncertainty in the null SD alone**, whose relative standard error for
a sample SD of N draws is 1/sqrt(2(N-1)). So with

    z = (observed - null_mean) / null_sd        and       k = 1.96 / sqrt(2(N-1))

the interval is z/(1+k) to z/(1-k). Reproducing the published values is a precondition here rather than
a hope: the script asserts against the four recorded pairs and fails if the method drifts.

WHAT THE INTERVAL DOES AND DOES NOT COVER, STATED BECAUSE IT IS NARROW. It propagates ONLY the sampling
uncertainty of the null's spread. It does NOT cover the observed value's own fold-to-fold variance, and
it does NOT cover the seed-to-seed variance of the observed value, which is measured elsewhere to be
larger than several of the effects this project argues about. So this interval is a floor on the
uncertainty, not an estimate of it, and a reader who treats it as the latter will be overconfident. It
is reported because comparability across arms was the problem it was chosen to solve, and it solves
that.

WHY p IS NOT THE COMPARABLE QUANTITY HERE. Every arm has zero null draws at or above the observed
value, so p is pinned at its floor of 1/(N+1) and differs between arms only because N differs. Quoting
p would rank the arms by how many permutations were run. z is what varies with the evidence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical")
OUT = ROOT / "cogn_residual/z_intervals.json"

# The four values the ruling published. Reproducing them is the test that this script implements the
# agreed method rather than a plausible-looking substitute.
PUBLISHED = {
    "gpath_only": (6.92, 10.33),
    "multi_axis": (6.03, 9.01),
    "copath_all": (5.54, 10.70),
    "copath_axis_tdp_st4": (5.70, 11.01),
}


def z_interval(z: float, n_perm: int, crit: float = 1.96) -> tuple[float, float]:
    """Interval on z from the null SD's sampling uncertainty alone.

    The relative SE of a sample standard deviation over `n_perm` draws is 1/sqrt(2(n_perm-1)). Since z
    is inversely proportional to that SD, a larger SD gives the LOWER z, which is why the bounds swap:
    dividing by (1+k) is the lower bound.
    """
    if n_perm < 2:
        raise ValueError(f"n_perm={n_perm} cannot support an SD, let alone its standard error")
    k = crit / math.sqrt(2 * (n_perm - 1))
    if k >= 1:
        raise ValueError(
            f"n_perm={n_perm} gives k={k:.3f} >= 1, so the upper bound would divide by a "
            "non-positive number. The normal approximation to the SD's error has failed at this N; "
            "report z without an interval rather than a nonsense one."
        )
    return z / (1 + k), z / (1 - k)


def main() -> int:
    # BOUNDED GLOB, not `**`. A recursive walk of `outputs/canonical` on this NFS mount takes minutes
    # and descends into every per-permutation shard directory to find files that only ever live two
    # levels down. The pattern below names the actual layout, `<target>/<arm>/permutation_test_*/`,
    # which is both faster and narrower: it cannot pick up a nested per-shard file that happens to
    # share the name.
    rows = []
    summaries = sorted(
        set(ROOT.glob("*/*/permutation_test_*/permutation_summary.json"))
        | set(ROOT.glob("*/permutation_test_*/permutation_summary.json"))
    )
    for summ in summaries:
        doc = json.loads(summ.read_text())
        obs = doc.get("canonical_mean_r2")
        mu, sd = doc.get("null_mean"), doc.get("null_std")
        n = doc.get("n_permutations")
        if obs is None or mu is None or not sd or not n:
            continue
        arm = summ.parent.parent.name
        z_recomputed = (obs - mu) / sd
        z_stored = doc.get("z_under_null")
        # Verify the verifier: the summary already stores z. If the recomputation disagrees, the
        # summary and this script mean different things by z and neither should be quoted.
        if z_stored is not None:
            assert abs(z_recomputed - z_stored) < 1e-6, (
                f"{summ}: recomputed z {z_recomputed:.6f} disagrees with the stored {z_stored:.6f}"
            )
        lo, hi = z_interval(z_recomputed, int(n))
        rows.append({
            "arm": arm,
            "summary": str(summ),
            "n_permutations": int(n),
            "observed_mean_r2": float(obs),
            "null_mean": float(mu),
            "null_sd": float(sd),
            "n_null_ge_canonical": doc.get("n_null_ge_canonical"),
            "z": float(z_recomputed),
            "z_lo": float(lo),
            "z_hi": float(hi),
            "p_floor_at_n": 1.0 / (int(n) + 1),
        })

    print(f"{'arm':<28}{'N':>5}{'obs R2':>10}{'null mean':>11}{'null sd':>9}"
          f"{'z':>8}{'z_lo':>8}{'z_hi':>8}{'nulls>=obs':>11}")
    for r in rows:
        print(f"{r['arm']:<28}{r['n_permutations']:>5}{r['observed_mean_r2']:>+10.4f}"
              f"{r['null_mean']:>+11.4f}{r['null_sd']:>9.4f}{r['z']:>8.2f}"
              f"{r['z_lo']:>8.2f}{r['z_hi']:>8.2f}{str(r['n_null_ge_canonical']):>11}")

    # Precondition, not a hope: the published pairs must come back out.
    by_arm = {r["arm"]: r for r in rows}
    checked = 0
    for arm, (plo, phi) in PUBLISHED.items():
        if arm not in by_arm:
            print(f"  NOTE: published arm {arm} has no permutation summary on disk; not checked")
            continue
        r = by_arm[arm]
        assert abs(r["z_lo"] - plo) < 0.01 and abs(r["z_hi"] - phi) < 0.01, (
            f"{arm}: recomputed [{r['z_lo']:.2f}, {r['z_hi']:.2f}] does not reproduce the published "
            f"[{plo}, {phi}]. The method has drifted; do not publish these values."
        )
        checked += 1
    print(f"\nreproduced {checked} of {len(PUBLISHED)} published intervals to within 0.01")

    OUT.write_text(json.dumps({
        "method": "interval from the null SD's sampling uncertainty alone, relative SE 1/sqrt(2(N-1)), z/(1+k) to z/(1-k), k=1.96/sqrt(2(N-1))",
        "covers": "the null SD's sampling error ONLY",
        "does_not_cover": "the observed value's fold variance, and its seed-to-seed variance, which is larger than several effects this project compares",
        "p_note": "every arm has 0 null draws at or above the observed value, so p is pinned at 1/(N+1) and differs between arms only because N differs; z is the comparable quantity",
        "published_intervals_reproduced": checked,
        "arms": rows,
    }, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
