"""Does the row the model occludes denote the SAME population in ROSMAP and in SEA-AD?

WHY THIS IS THE MEASUREMENT THE TRANSPORT QUESTION NEEDS. The headline per-cell-type ordering does not
transport to SEA-AD (mean Spearman -0.1080 on the rank field, against +0.3415 across retraining inside
ROSMAP), and the standing explanation is that the shared Allen ABC / Siletti vocabulary names different
populations in the two cohorts. Every purity number behind that explanation is about CELLS and about
LABELS. The model reads neither. It reads a per-donor pseudobulk ROW, and our leave-one-cell-type-out is
zero-out ablation of exactly that row at inference with no refitting. So the question that decides
vocabulary against biology is whether the ROW carries the same signature in both cohorts.

THE INSTRUMENT IS THE ONE ALREADY ON RECORD, RUN ON THE OTHER COHORT. Per donor, rank the cell types the
donor actually has by single-marker expression in the deployed 4,785-gene panel, and report where the
focus row lands. 1 = highest. The SEA-AD pseudobulk was built to the same recipe against the same panel
file, so the two sides are the same computation on the same features.

WHY THIS IS NOT A SECOND INSTRUMENT. Both cohorts are scored inside this script by one function, and the
ROSMAP pooled block must reproduce the stored artifact before anything about SEA-AD is printed. A
cross-cohort comparison assembled from two producers would not be able to tell a cohort difference from a
code difference.

TEN SEA-AD REGIONS ARE TEN TISSUES FROM THE SAME APPROXIMATELY 84 DONORS. Agreement across them is
CONSISTENCY and never replication, and no denominator here multiplies regions by anything.

THE CONTROL DECIDES WHETHER A NEGATIVE IS READABLE. The same rank statistic is run on cell types whose
identity nobody disputes. If Microglia does not lead on CSF1R in a region, that region's instrument is
what failed, not its Splatter row.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT / "scripts/audit"))

# Reused rather than restated, so the two cohorts cannot drift apart in marker choice or in the
# summary statistic. TARGET is the long-range projecting GABAergic signature, NEGATIVE the other
# interneuron classes, CONTROLS the identities nobody disputes.
from splatter_marker_identity_deployed import (  # noqa: E402
    CONTEXT, CONTROLS, NEGATIVE, TARGET, summarise, wilson,
)

PRE = ROOT / "data/precomputed"
SEAAD_PB = ROOT / "outputs/replication/seaad/pseudobulk"
STORED_ROSMAP = ROOT / "outputs/canonical/interpretability/splatter_marker_identity_deployed.json"
STORED_BY_COMPONENT = (ROOT / "outputs/canonical/interpretability"
                       / "splatter_marker_identity_deployed_by_component.json")
OUT = ROOT / "outputs/canonical/interpretability/marker_identity_across_cohorts.json"

REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
REPRODUCE_TOL = 1e-12


def rank_rows(files, gene_index, focus: str) -> dict:
    """Per donor, the focus row's rank among the rows that donor has, for every marker.

    `files` is a list of per-donor `.pt` payloads carrying `pseudobulk`, `cell_counts` and
    `cell_type_order`. The rank definition is `(rows strictly greater).sum() + 1` over the present
    rows, which is the definition the stored ROSMAP artifact was computed with.
    """
    ranks: dict[str, list[int]] = {m: [] for m in gene_index}
    ctrl: dict[str, list[int]] = {c: [] for c in CONTROLS}
    zero_row: dict[str, list[bool]] = {m: [] for m in gene_index}
    n_present, n_backing, absent, order = [], [], 0, None
    scored: list[str] = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if order is None:
            order = list(d["cell_type_order"])
        elif list(d["cell_type_order"]) != order:
            raise RuntimeError(f"{f}: cell_type_order differs from the first donor's; a rank index "
                               f"would not mean the same thing across donors")
        pb, cnt = d["pseudobulk"].numpy(), d["cell_counts"].numpy()
        present = np.flatnonzero(cnt > 0)
        ti = order.index(focus)
        if cnt[ti] == 0:
            absent += 1
        else:
            n_present.append(len(present))
            n_backing.append(int(cnt[ti]))
            scored.append(Path(f).stem)
            for m, idx in gene_index.items():
                ranks[m].append(int((pb[present, idx] > pb[ti, idx]).sum()) + 1)
                zero_row[m].append(bool(pb[ti, idx] == 0.0))
        for ct, m in CONTROLS.items():
            if ct in order and cnt[order.index(ct)] > 0 and m in gene_index:
                ci = order.index(ct)
                ctrl[ct].append(int((pb[present, gene_index[m]] > pb[ci, gene_index[m]]).sum()) + 1)
    block = {
        "n_donors_scored": len(scored),
        "n_donors_without_the_focus_row": absent,
        "median_present_cell_types": float(np.median(n_present)) if n_present else None,
        "median_cells_backing_the_row": float(np.median(n_backing)) if n_backing else None,
        "target_markers": {m: summarise(ranks[m]) for m in TARGET if ranks[m]},
        "negative_markers": {m: summarise(ranks[m]) for m in NEGATIVE if ranks[m]},
        "context_markers": {m: summarise(ranks[m]) for m in CONTEXT if ranks[m]},
        "positive_controls": {ct: {"marker": CONTROLS[ct], **summarise(v)}
                              for ct, v in ctrl.items() if v},
        # A row holding exactly zero never takes rank 1, so a weak rank can mean absent rather than
        # not-leading. The detection share separates the two and is quoted beside every rank.
        "detection": {m: {"share_row_exactly_zero": float(np.mean(zero_row[m])),
                          "share_rank_1_among_detected": (
                              float(np.mean([r == 1 for r, z in zip(ranks[m], zero_row[m]) if not z]))
                              if any(not z for z in zero_row[m]) else None)}
                      for m in TARGET if ranks[m]},
    }
    for m in TARGET:
        if m in block["target_markers"]:
            s = block["target_markers"][m]
            block["target_markers"][m]["rank1_ci95"] = wilson(
                int(round(s["share_rank_1"] * s["n"])), s["n"])
    return block


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-type", default="Splatter",
                    help="the row whose identity is being compared across cohorts")
    ap.add_argument("--regions", nargs="*", default=list(REGIONS))
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the ROSMAP block fails to reproduce the stored artifact, or if a "
                         "positive control fails to lead in ROSMAP")
    args = ap.parse_args()

    genes = [str(x) for x in np.load(PRE / "gene_names.npy", allow_pickle=True)]
    want = [m for m in TARGET + NEGATIVE + CONTEXT + list(CONTROLS.values()) if m in genes]
    gi = {m: genes.index(m) for m in want}

    payload = {
        "cell_type": args.cell_type,
        "panel": {"file": str(PRE / "gene_names.npy"), "n_genes": len(genes),
                  "markers_found": sorted(gi)},
        "estimand": (
            "Rank of one cell type's pseudobulk row among the rows the same donor actually has, by "
            "single-marker expression in the deployed panel. 1 = highest. This is the row that "
            "leave-one-cell-type-out zeroes; our LOCO is zero-out ablation at inference with no "
            "refitting, so it is partial occlusion of this feature block."),
    }

    rosmap = rank_rows(sorted(glob.glob(str(PRE / "*.pt"))), gi, args.cell_type)
    payload["rosmap_pooled"] = rosmap

    # PRECONDITION. Reproduce the stored value before believing anything new.
    stored = json.loads(STORED_ROSMAP.read_text())
    checks = {}
    for m in TARGET:
        if m in stored["target_markers"] and m in rosmap["target_markers"]:
            a = stored["target_markers"][m]["share_rank_1"]
            b = rosmap["target_markers"][m]["share_rank_1"]
            checks[m] = {"stored": a, "recomputed": b, "abs_diff": abs(a - b),
                         "agree": abs(a - b) <= REPRODUCE_TOL}
    payload["precondition_rosmap_reproduces_stored"] = {
        "artifact": str(STORED_ROSMAP), "per_marker": checks,
        "all_agree": all(v["agree"] for v in checks.values()),
        "why": ("This script and the stored artifact must agree on the ROSMAP side before the SEA-AD "
                "side is read as a cohort difference. The rank definition is pure integer counting on "
                "float32 values already on disk, so exact agreement is the right instrument here and "
                "a tolerance would hide a real divergence."),
    }

    seaad = {}
    for region in args.regions:
        files = sorted(glob.glob(str(SEAAD_PB / region / "*.pt")))
        if not files:
            continue
        seaad[region] = rank_rows(files, gi, args.cell_type)
    payload["seaad_by_region"] = seaad

    # The comparison, stated on the quantity the identity claim is made in.
    by_comp = json.loads(STORED_BY_COMPONENT.read_text()) if STORED_BY_COMPONENT.exists() else None
    rows = []
    for m in TARGET:
        if m not in rosmap["target_markers"]:
            continue
        vals = [seaad[r]["target_markers"][m]["share_rank_1"] for r in seaad
                if m in seaad[r]["target_markers"]]
        rows.append({
            "marker": m,
            "rosmap_pooled_rank1": rosmap["target_markers"][m]["share_rank_1"],
            "seaad_region_rank1_min": float(min(vals)) if vals else None,
            "seaad_region_rank1_median": float(np.median(vals)) if vals else None,
            "seaad_region_rank1_max": float(max(vals)) if vals else None,
            "seaad_regions_leading_in_over_half_of_donors": int(sum(v > 0.5 for v in vals)),
            "n_seaad_regions": len(vals),
        })
    payload["comparison"] = {
        "per_marker": rows,
        "rosmap_component_strata_on_record": (
            {s: {m: blk["target_markers"][m]["share_rank_1"]
                 for m in TARGET if m in blk.get("target_markers", {})}
             for s, blk in by_comp["by_component"].items()}
            if by_comp and "by_component" in by_comp else None),
        "reading": (
            "The ROSMAP pooled figure is a mixture of two cohort components and is not a property of "
            "either, so it is carried here beside the per-component figures rather than alone. The "
            "SEA-AD figures are per region and ten regions are ten tissues from the same donors."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    pre = payload["precondition_rosmap_reproduces_stored"]
    print(f"PRECONDITION, ROSMAP reproduces the stored artifact: {pre['all_agree']}")
    for m, v in pre["per_marker"].items():
        print(f"    {m:6s} stored {v['stored']:.6f}  recomputed {v['recomputed']:.6f}  "
              f"diff {v['abs_diff']:.2e}")
    print(f"\n{args.cell_type} row, share of donors where it leads (rank 1)\n")
    hdr = (f"{'cohort / region':16s} {'donors':>7s} {'roster':>7s} {'cells/row':>10s}  " +
           "  ".join(f"{m:>7s}" for m in TARGET) + "   CSF1R-ctl")
    print(hdr)
    print("-" * len(hdr))

    def line(name, b):
        ctl = b["positive_controls"].get("Microglia", {}).get("share_rank_1")
        cells = b["target_markers"]
        body = "  ".join(f"{cells[m]['share_rank_1']:>6.1%} " if m in cells else f"{'--':>7s}"
                         for m in TARGET)
        tail = f"   {ctl:>6.1%}" if ctl is not None else "        --"
        print(f"{name:16s} {b['n_donors_scored']:>7d} "
              f"{b['median_present_cell_types'] or 0:>7.0f} "
              f"{b['median_cells_backing_the_row'] or 0:>10.0f}  {body}{tail}")

    line("ROSMAP pooled", rosmap)
    for r, b in seaad.items():
        line(f"SEA-AD {r}", b)
    print(f"\nwrote {OUT}")

    bad = [c for c, v in rosmap["positive_controls"].items() if v["median_rank"] > 3]
    if args.strict and (not pre["all_agree"] or bad):
        print(f"STRICT: reproduce={pre['all_agree']}, failing ROSMAP controls={bad}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
