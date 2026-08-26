#!/usr/bin/env python
"""Total the grid's cost by ARITHMETIC over measured rows, and project the rest.

Reads ``costs.tsv`` (the placeholder table, filled in as rows are measured) and, if
present, ``costs_measured.tsv`` (appended automatically by ``run_invocation.sh``). Grid
rows whose ``wall_s`` is still ``?`` are reported as UNMEASURED and are excluded from the
measured total rather than being imputed: an imputed row is a guess wearing a
measurement's clothes.

The PROJECTED total is reported separately and is labelled projected on every line. It is
built from the ``M-*`` reference rows under a named scaling model:

  Phase B (GradientSHAP + SmoothGrad). Both cohorts batch ONE DONOR at a time
  (``gradient_shap_smoothgrad_attribution.py:750`` forces the loader batch to 1), so work
  is proportional to donor-batches and one ROSMAP row scales to every region. ROSMAP is
  516 donor-batches per arm; each SEA-AD region is 5 x roster, because every
  ROSMAP-trained fold attributes the full roster.

  Phase A (IG). NOT scalable across cohorts. ROSMAP IG iterates val batches of 24
  (``captum_composite_attribution.py:1021``) while SEA-AD IG attributes the whole roster
  in one Captum call through a chunked encoder, so per-donor cost differs in kind. Each
  cohort needs its own reference row, and the SEA-AD row scales to other regions by
  5 x roster.

A projection is only as good as its rows, so the fraction of the total that rests on a
measurement is printed beside it.

    .venv/bin/python .scratchpad/grid/sum_costs.py [--lanes 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

G = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/grid")
sys.path.insert(0, str(G))
import grid_manifest as gm  # noqa: E402

N_FOLDS = 5
ROSMAP_DONORS = 516
GATE_GPU_HOURS = 12.0  # pilot plan Task 3 Step 2

# Reference-row ids the projection is built from. A row whose id ends in "-pre" is a
# superseded arm kept for provenance and is never used to project the grid.
REF_A_ROSMAP = "M-A-rosmap"
REF_A_SEAAD = "M-A-seaad-DFC"
REF_B_ROSMAP = "M-B-rosmap"


def donor_batches(inv) -> int:
    """Donor-batches one invocation performs, the unit phase-B work scales in.

    Every ROSMAP donor is attributed once, out of fold. Every SEA-AD donor is attributed
    once per fold, because the fold ensemble runs the whole roster through all five.
    """
    if inv.cohort == "rosmap":
        return ROSMAP_DONORS
    return N_FOLDS * int(inv.roster_n)


def read_costs() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    table = G / "costs.tsv"
    if table.exists():
        lines = [ln for ln in table.read_text().splitlines() if ln and not ln.startswith("#")]
        header = lines[0].split("\t")
        for ln in lines[1:]:
            cells = ln.split("\t")
            rec = dict(zip(header, cells))
            rows[rec["id"]] = rec
    measured = G / "costs_measured.tsv"
    if measured.exists():
        for ln in measured.read_text().splitlines():
            cells = ln.split("\t")
            if len(cells) < 6:
                continue
            ident, gpu, rc, wall, peak, procs = cells[:6]
            rec = rows.setdefault(ident, {"id": ident})
            rec.update({"gpu": gpu, "rc": rc, "wall_s": wall,
                        "peak_vram_mib": peak, "max_procs": procs})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lanes", type=int, default=2,
                    help="Parallel lanes actually used, for the wall-clock estimate.")
    a = ap.parse_args()

    costs = read_costs()
    invs = gm.invocations()
    measured, unmeasured = [], []
    for inv in invs:
        rec = costs.get(inv.ident, {})
        raw = str(rec.get("wall_s", "?")).strip()
        try:
            measured.append((inv, float(raw)))
        except ValueError:
            unmeasured.append(inv)

    print(f"invocations         : {len(invs)}")
    print(f"measured (grid rows): {len(measured)}")
    print(f"unmeasured          : {len(unmeasured)}")
    if not measured:
        print("\nno GRID invocation has run yet, so there is no measured total. The "
              "projection below stands in for it.")
        project(costs, invs, a.lanes)
        return 0

    total_s = sum(w for _, w in measured)
    print(f"\nmeasured GPU-seconds: {total_s:.0f}  ({total_s/3600:.2f} GPU-h)")
    for phase, label in (("A", "IG"), ("B", "GradientSHAP + SmoothGrad"),
                         ("C", "attention family")):
        sub = [(i, w) for i, w in measured if i.phase == phase]
        if sub:
            s = sum(w for _, w in sub)
            print(f"  phase {phase} ({label}): {len(sub)} run(s), "
                  f"{s/3600:.2f} GPU-h, mean {s/len(sub)/60:.1f} min")
    for cohort in ("rosmap", "seaad"):
        sub = [(i, w) for i, w in measured if i.cohort == cohort]
        if sub:
            s = sum(w for _, w in sub)
            print(f"  {cohort:<7}: {len(sub)} run(s), {s/3600:.2f} GPU-h, "
                  f"mean {s/len(sub)/60:.1f} min")

    peaks = [float(costs[i.ident]["peak_vram_mib"])
             for i, _ in measured
             if str(costs.get(i.ident, {}).get("peak_vram_mib", "?")).replace(".", "").isdigit()]
    if peaks:
        print(f"\npeak VRAM on the card: max {max(peaks):.0f} MiB over {len(peaks)} row(s)")

    print(f"\nwall clock over {a.lanes} lane(s), MEASURED ROWS ONLY: "
          f"{total_s/a.lanes/3600:.2f} h")
    if unmeasured:
        print(f"\nTOTAL IS INCOMPLETE: {len(unmeasured)} invocation(s) carry no wall_s "
              "and are excluded, not imputed. Ids:")
        print("  " + " ".join(i.ident for i in unmeasured))
        project(costs, invs, a.lanes)
    return 0


def _ref_seconds(costs: dict, ident: str) -> float | None:
    try:
        return float(costs[ident]["wall_s"])
    except (KeyError, TypeError, ValueError):
        return None


def project(costs: dict, invs: list, lanes: int) -> None:
    """Print the PROJECTED grid total from the M-* reference rows.

    Separate from the measured total on purpose. The measured total answers "what has this
    grid cost so far"; this answers "what will it cost", which cannot be arithmetic over
    rows that do not exist yet and is therefore labelled projected on every line.
    """
    b_ros = _ref_seconds(costs, REF_B_ROSMAP)
    a_ros = _ref_seconds(costs, REF_A_ROSMAP)
    a_sea = _ref_seconds(costs, REF_A_SEAAD)
    if b_ros is None or a_ros is None or a_sea is None:
        print("\nno projection: costs.tsv is missing one of the reference rows "
              f"{REF_A_ROSMAP}, {REF_A_SEAAD}, {REF_B_ROSMAP}")
        return

    sea_ref = next(i for i in invs if i.phase == "A" and i.region == "DFC")
    rate_b = b_ros / ROSMAP_DONORS                 # s per donor-batch, both cohorts
    rate_a_sea = a_sea / donor_batches(sea_ref)    # s per donor-batch, SEA-AD IG only

    a_s = sum(a_ros if i.cohort == "rosmap" else rate_a_sea * donor_batches(i)
              for i in invs if i.phase == "A")
    b_s = sum(rate_b * donor_batches(i) for i in invs if i.phase == "B")
    total = a_s + b_s
    # The three reference rows price 3 of the 66 invocations directly.
    measured_s = a_ros + a_sea + b_ros

    print("\n--- PROJECTED grid total (every figure below is PROJECTED) ---")
    print(f"  reference rows       : {REF_A_ROSMAP} {a_ros:.0f}s, "
          f"{REF_A_SEAAD} {a_sea:.0f}s, {REF_B_ROSMAP} {b_ros:.0f}s")
    print(f"  phase A (IG)         : {a_s/3600:8.2f} GPU-h  "
          f"({100*a_s/total:.0f}% of the grid)")
    print(f"  phase B (GS+SG)      : {b_s/3600:8.2f} GPU-h  "
          f"({100*b_s/total:.0f}% of the grid)")
    print(f"  TOTAL                : {total/3600:8.2f} GPU-h")
    # Phase C has no reference row, so it is NAMED as unpriced rather than summed at
    # zero. A total that silently omits a third of the grid's invocations is worse than
    # no total, because it reads like one.
    n_c = len([i for i in invs if i.phase == "C"])
    if n_c:
        print(f"  phase C (attention)  :    UNPRICED  ({n_c} invocation(s) carry no "
              "reference row and are NOT in the total above)")
    print(f"    resting on measured: {measured_s/3600:8.2f} GPU-h "
          f"({100*measured_s/total:.1f}% of the total; the rest is extrapolated)")
    print(f"  wall clock at {lanes} lane(s): {total/3600/lanes:.2f} h "
          "(GPU-hours do not change with lanes)")
    verdict = "EXCEEDS" if total / 3600 > GATE_GPU_HOURS else "is within"
    print(f"  GATE (pilot plan Task 3 Step 2, ~{GATE_GPU_HOURS:.0f} GPU-h): "
          f"the projection {verdict} it, by "
          f"{total/3600/GATE_GPU_HOURS:.1f}x.")

    pre = _ref_seconds(costs, f"{REF_B_ROSMAP}-pre")
    if pre is not None:
        pre_b = b_s * pre / b_ros
        print(f"  at the superseded phase-B arm ({REF_B_ROSMAP}-pre, {pre:.0f}s): "
              f"{(a_s + pre_b)/3600:.2f} GPU-h. The difference is the price of the "
              "correctness decision, not of the grid design.")


if __name__ == "__main__":
    sys.exit(main())
