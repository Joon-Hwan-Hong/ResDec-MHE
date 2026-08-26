"""Project the gradient-trio grid's total GPU-hours against the pilot plan's 12-hour gate.

This EXTRAPOLATES, and says so on every line. Its sibling ``grid/sum_costs.py`` refuses to
impute because a final total must be arithmetic over measured rows; a gate decision made
before the grid runs cannot be, so the honest form is to extrapolate from measured rows
under a NAMED scaling model and report what fraction of the total is measured.

SCALING MODEL, and its limits:

  Phase B (GradientSHAP + SmoothGrad, one producer run emitting both). Both cohorts batch
  ONE DONOR at a time, so work is proportional to donor-batches and scaling across cohorts
  is sound. ROSMAP contributes 516 donor-batches per arm (each donor attributed once,
  out-of-fold). Each SEA-AD region contributes 5 * roster_n, because every ROSMAP-trained
  fold attributes the FULL roster.

  Phase A (IG). NOT scalable across cohorts. ROSMAP IG iterates val batches of 24 while
  SEA-AD IG attributes the whole roster through a chunked encoder with one head call, so
  the per-donor cost differs in kind, not just in count. Each cohort therefore needs its
  own measured row, and a SEA-AD row scales to other regions by 5 * roster_n.

A projection is only as good as its rows. Anything unmeasured is reported as such rather
than filled in.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

GRID = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/grid")
sys.path.insert(0, str(GRID))
import grid_manifest as gm  # noqa: E402

N_FOLDS = 5
GATE_GPU_HOURS = 12.0  # pilot plan Task 3 Step 2


def donor_batches(inv) -> int:
    """Donor-batches one invocation performs, the unit both phases' work scales in."""
    if inv.cohort == "rosmap":
        return 516
    return N_FOLDS * int(inv.roster_n)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase-b-rosmap-min", type=float, required=True,
                   help="MEASURED wall minutes for one ROSMAP GS+SG invocation "
                        "(arm A of the tiling study is exactly this, at production "
                        "defaults).")
    p.add_argument("--phase-a-rosmap-min", type=float, default=None,
                   help="MEASURED wall minutes for one ROSMAP IG invocation.")
    p.add_argument("--phase-a-seaad-min", type=float, default=None,
                   help="MEASURED wall minutes for one SEA-AD IG invocation.")
    p.add_argument("--phase-a-seaad-region", default="DFC",
                   help="Which region the SEA-AD IG row was measured on.")
    p.add_argument("--lanes", type=int, default=2,
                   help="Concurrent jobs across both cards, for wall-clock only. "
                        "GPU-hours are unaffected by lanes.")
    args = p.parse_args()

    inv = gm.invocations()
    ig = [i for i in inv if i.phase == "A"]
    gssg = [i for i in inv if i.phase == "B"]

    ref_seaad = next((i for i in ig if i.region == args.phase_a_seaad_region), None)
    if args.phase_a_seaad_min is not None and ref_seaad is None:
        raise SystemExit(f"no phase-A invocation for region {args.phase_a_seaad_region!r}")

    rows, unmeasured = [], []

    # Phase B: one measured ROSMAP row scales to everything.
    rate_b = args.phase_b_rosmap_min / 516.0  # minutes per donor-batch
    for i in gssg:
        rows.append((i.ident, "B", i.cohort, i.region, i.arm,
                     donor_batches(i) * rate_b,
                     "MEASURED" if i.cohort == "rosmap" else "projected"))

    # Phase A: each cohort needs its own row.
    for i in ig:
        if i.cohort == "rosmap":
            if args.phase_a_rosmap_min is None:
                unmeasured.append(i.ident); continue
            rows.append((i.ident, "A", "rosmap", None, i.arm,
                         args.phase_a_rosmap_min, "MEASURED"))
        else:
            if args.phase_a_seaad_min is None:
                unmeasured.append(i.ident); continue
            rate_a = args.phase_a_seaad_min / donor_batches(ref_seaad)
            rows.append((i.ident, "A", "seaad", i.region, i.arm,
                         donor_batches(i) * rate_a,
                         "MEASURED" if i.region == args.phase_a_seaad_region
                         else "projected"))

    tot_min = sum(r[5] for r in rows)
    meas_min = sum(r[5] for r in rows if r[6] == "MEASURED")
    a_min = sum(r[5] for r in rows if r[1] == "A")
    b_min = sum(r[5] for r in rows if r[1] == "B")

    print(f"invocations covered : {len(rows)} of {len(inv)}")
    if unmeasured:
        print(f"UNMEASURED, EXCLUDED: {len(unmeasured)} -> {', '.join(unmeasured[:6])}"
              f"{' ...' if len(unmeasured) > 6 else ''}")
        print("  the total below is a FLOOR: it omits these entirely.")
    print(f"phase A (IG)        : {a_min/60:8.2f} GPU-h")
    print(f"phase B (GS+SG)     : {b_min/60:8.2f} GPU-h")
    print(f"TOTAL               : {tot_min/60:8.2f} GPU-h")
    print(f"  of which measured : {meas_min/60:8.2f} GPU-h "
          f"({100*meas_min/tot_min:.1f}% of the total; the rest is EXTRAPOLATED)")
    print(f"wall-clock at {args.lanes} lanes: {tot_min/60/args.lanes:8.2f} h "
          f"(GPU-hours are unchanged by lanes)")
    print()
    verdict = "EXCEEDS" if tot_min / 60 > GATE_GPU_HOURS else "is within"
    print(f"GATE (pilot plan Task 3 Step 2, ~{GATE_GPU_HOURS:.0f} GPU-h): "
          f"the projection {verdict} it.")
    if unmeasured:
        print("  NOTE: with rows excluded, an 'is within' verdict is NOT trustworthy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
