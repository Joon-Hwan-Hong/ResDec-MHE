"""Does the cell type the model actually SAW as Splatter carry the long-range SST signature?

WHY THIS EXISTS. EXP-309 and EXP-310 found that the ABC label `Splatter` collects a four-class mixture
in the multiregion component, which holds 95.1 percent of its cells, and that it is the worst-agreeing
of all 16 present types there. That put H2's biological identity in doubt and it was dropped from the
claim text.

BUT THAT IS A QUESTION ABOUT THE SOURCE ANNOTATION, NOT ABOUT WHAT THE MODEL READ. The model does not
see labels. It sees a per-cell-type pseudobulk row, and LOCO occludes exactly that row. So the identity
question that matters for H2 is: does the SPLATTER ROW carry the long-range SST/NPY/NOS1 signature,
relative to the other rows the same donor has? That owes nothing to either label system.

THE TEST. Per donor, rank the present cell types by expression of each marker in the deployed 4,785-gene
panel. Report where the Splatter row lands. A long-range projecting SST interneuron population should
lead on SST, NPY and NOS1 and NOT on PVALB, VIP or LAMP5, which mark the other interneuron classes.

THE CONTROL, without which the ranking means nothing. The same instrument is run on cell types whose
identity is not in question: MGE interneuron should lead on PVALB, CGE interneuron on VIP,
Oligodendrocyte on PLP1, Microglia on CSF1R. If it cannot recover those, it cannot be trusted here.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
PRE = ROOT / "data/precomputed"
OUT = ROOT / "outputs/canonical/interpretability/splatter_marker_identity_deployed.json"

# the canonical long-range projecting GABAergic signature, plus the other interneuron classes as
# NEGATIVES: a population that leads on all six would just be "the interneuron row".
TARGET = ["SST", "NPY", "NOS1", "CHODL"]
NEGATIVE = ["PVALB", "VIP", "LAMP5"]
CONTEXT = ["GAD1", "SLC17A7", "PLP1"]
# each control pairs a cell type with a marker whose identity nobody disputes
CONTROLS = {"MGE interneuron": "PVALB", "CGE interneuron": "VIP",
            "Oligodendrocyte": "PLP1", "Microglia": "CSF1R"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-type", default="Splatter")
    ap.add_argument("--n-donors", type=int, default=0, help="0 = every donor (default)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the CONTROL cell types fail to lead on their own markers")
    args = ap.parse_args()

    genes = [str(x) for x in np.load(PRE / "gene_names.npy", allow_pickle=True)]
    want = [m for m in TARGET + NEGATIVE + CONTEXT + list(CONTROLS.values()) if m in genes]
    gi = {m: genes.index(m) for m in want}

    files = sorted(glob.glob(str(PRE / "*.pt")))
    if args.n_donors:
        files = list(np.random.default_rng(0).choice(files, size=min(args.n_donors, len(files)),
                                                     replace=False))
    ranks: dict[str, list[int]] = {m: [] for m in gi}
    ctrl: dict[str, list[int]] = {c: [] for c in CONTROLS}
    n_present, order, absent = [], None, 0

    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        order = order or list(d["cell_type_order"])
        pb, cnt = d["pseudobulk"].numpy(), d["cell_counts"].numpy()
        present = np.flatnonzero(cnt > 0)
        ti = order.index(args.cell_type)
        if cnt[ti] == 0:
            absent += 1
        else:
            n_present.append(len(present))
            for m, idx in gi.items():
                ranks[m].append(int((pb[present, idx] > pb[ti, idx]).sum()) + 1)
        for ct, m in CONTROLS.items():
            if ct in order and cnt[order.index(ct)] > 0 and m in gi:
                ci = order.index(ct)
                ctrl[ct].append(int((pb[present, gi[m]] > pb[ci, gi[m]]).sum()) + 1)

    def summarise(rs):
        rs = np.asarray(rs)
        return {"n": int(rs.size), "median_rank": float(np.median(rs)),
                "share_rank_1": float((rs == 1).mean()), "share_top_3": float((rs <= 3).mean())}

    payload = {
        "cell_type": args.cell_type,
        "n_donors_scored": len(n_present),
        "n_donors_with_none": absent,
        "median_present_cell_types": float(np.median(n_present)),
        "target_markers": {m: summarise(ranks[m]) for m in TARGET if m in ranks},
        "negative_markers": {m: summarise(ranks[m]) for m in NEGATIVE if m in ranks},
        "context_markers": {m: summarise(ranks[m]) for m in CONTEXT if m in ranks},
        "positive_controls": {ct: {"marker": CONTROLS[ct], **summarise(v)}
                              for ct, v in ctrl.items() if v},
        "estimand": ("Rank of this cell type's DEPLOYED pseudobulk row among the rows the same donor "
                     "actually has, by single-marker expression, in the 4,785-gene panel the model "
                     "reads. 1 = highest. This is the row LOCO occludes."),
        "bounds": ("A leading RANK is not a purity measure: a row can lead on SST while containing "
                   "cells that are not SST, because the row is a mean. It says the population the "
                   "model reads under this name is dominated by that signature, which is what an "
                   "identity claim about the LOCO result needs, and not that every cell is one type. "
                   "Says nothing about the SOURCE annotation, which EXP-309/EXP-310 measured "
                   "separately and found mixed."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print(f"{args.cell_type}: {payload['n_donors_scored']} donors scored, "
          f"{absent} with none, median {payload['median_present_cell_types']:.0f} present types\n")
    for label, block in (("TARGET (should LEAD)", "target_markers"),
                         ("NEGATIVE (should NOT lead)", "negative_markers"),
                         ("context", "context_markers")):
        print(f"  {label}")
        for m, v in payload[block].items():
            print(f"    {m:9s} median rank {v['median_rank']:>4.0f}   rank-1 {v['share_rank_1']:>6.1%}"
                  f"   top-3 {v['share_top_3']:>6.1%}")
    print("\n  POSITIVE CONTROLS, cell types whose identity nobody disputes")
    for ct, v in payload["positive_controls"].items():
        print(f"    {ct:22s} on {v['marker']:7s} median rank {v['median_rank']:>4.0f}"
              f"   rank-1 {v['share_rank_1']:>6.1%}")
    print(f"\nwrote {OUT}")
    bad = [c for c, v in payload["positive_controls"].items() if v["median_rank"] > 3]
    if args.strict and bad:
        print(f"STRICT: control cell types failed to lead on their own marker: {bad}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
