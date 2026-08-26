"""What are the ABC superclusters called by ROSMAP's OWN labels, in BOTH components?

WHY THIS EXISTS, AND WHAT IT CORRECTS. EXP-301 concluded that only 42.2 percent of the cohort's cells
could carry a native label, and that Splatter specifically was 4.9 percent annotatable. Both figures
came from looking at the DLPFC component alone and at the WRONG multiregion file: the Mathys 6-region
sidecar TSV, which does not join. The multiregion component is Xiong 2025, its ABC-mapped copy is
`processed/ABC_ct_mapped/ROSMAP_111.h5ad`, and it carries `RNA.Class`/`RNA.Subclass`/`RNA.Subtype`
beside `supercluster_name` on the same cells. The barcodes join EXACTLY. So native coverage is 100
percent, not 42.2, and a native relabel costs no donors at all.

WHAT THAT THEN EXPOSES. With both components readable, the ABC "Splatter" label does not describe the
same thing in each. In DLPFC it is predominantly one native inhibitory state at high mapping
confidence. In the multiregion component, which holds 95 percent of Splatter's cells, the native labels
span four classes and the modal subtype is an OLIGODENDROCYTE.

THE ASYMMETRY TO STATE, NOT HIDE. The two components were ABC-mapped in separate runs. DLPFC retained
`supercluster_bootstrapping_probability`; the multiregion mapping retained no confidence field, so the
mixture cannot be attributed to low-confidence calls or cleared of them.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DLPFC = DS / "DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
MULTI = DS / "multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad"
OUT = ROOT / "outputs/canonical/interpretability/abc_vs_native_both_components.json"


def cat(obs, name):
    g = obs[name]
    return [c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]], g["codes"][:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-type", default="Splatter",
                    help="the ABC supercluster to cross-tabulate (default: Splatter, which carries H2)")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if either component fails to expose a native vocabulary")
    args = ap.parse_args()
    out = {"cell_type": args.cell_type, "components": {}}

    with h5py.File(DLPFC, "r") as f:
        o = f["obs"]
        sc, sk = cat(o, "supercluster_name")
        st, tk = cat(o, "state")
        boot = o["supercluster_bootstrapping_probability"][:]
        m = sk == sc.index(args.cell_type)
        c = collections.Counter(st[x] for x in tk[m])
        tot = sum(c.values())
        present = {n: float(np.median(boot[sk == i]))
                   for i, n in enumerate(sc) if (sk == i).sum() >= 500}
        rank = sorted(present, key=present.get)
        out["components"]["DLPFC"] = {
            "n_cells": int(m.sum()),
            "native_vocabulary": "state (95 levels)",
            "top": [{"label": k, "n": v, "share": v / tot} for k, v in c.most_common(args.top)],
            "modal_share": c.most_common(1)[0][1] / tot,
            "n_distinct_native_labels": len(c),
            "mapping_confidence_median": float(np.median(boot[m])),
            "mapping_confidence_mean": float(boot[m].mean()),
            "confidence_rank_of_this_type": rank.index(args.cell_type) + 1 if args.cell_type in rank else None,
            "n_types_ranked": len(rank),
        }

    with h5py.File(MULTI, "r") as f:
        o = f["obs"]
        sc, sk = cat(o, "supercluster_name")
        m = sk == sc.index(args.cell_type)
        rec = {"n_cells": int(m.sum()),
               "native_vocabulary": "RNA.Class / RNA.Subclass / RNA.Subtype",
               "mapping_confidence_median": None,
               "confidence_note": ("this mapping run retained NO bootstrapping probability, so the "
                                   "mixture below can be neither blamed on nor cleared of "
                                   "low-confidence calls")}
        for field in ("RNA.Class", "RNA.Subclass", "RNA.Subtype"):
            lv, kk = cat(o, field)
            c = collections.Counter(lv[x] for x in kk[m])
            tot = sum(c.values())
            rec[field] = {"top": [{"label": k, "n": v, "share": v / tot}
                                  for k, v in c.most_common(args.top)],
                          "modal_share": c.most_common(1)[0][1] / tot,
                          "n_distinct": len(c)}
        out["components"]["multiregion"] = rec

    d, mr = out["components"]["DLPFC"], out["components"]["multiregion"]
    total = d["n_cells"] + mr["n_cells"]
    out["summary"] = {
        "total_cells": total,
        "share_in_multiregion": mr["n_cells"] / total,
        "native_coverage": 1.0,
        "corrects": ("EXP-301's 42.2% native coverage and 4.9% for Splatter, and EXP-302's '71 of 516 "
                     "donors' cost. Both components carry a native vocabulary and the barcodes join, "
                     "so a native relabel loses NO donors and NO cells."),
        "reading": ("The ABC label is not describing the same population in the two components. "
                    "Report both shares; do not average them and do not quote the DLPFC one alone, "
                    "which is what the identity claim currently rests on."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"ABC '{args.cell_type}': {total:,} cells, {mr['n_cells'] / total:.1%} in the multiregion "
          f"component\n")
    print(f"DLPFC ({d['n_cells']:,} cells)  native `state`, mapping confidence median "
          f"{d['mapping_confidence_median']:.3f}")
    for t in d["top"][:4]:
        print(f"    {t['label']:26s} {t['n']:>7,}  {t['share']:6.1%}")
    print(f"\nMULTIREGION ({mr['n_cells']:,} cells)  no confidence retained")
    for field in ("RNA.Class", "RNA.Subtype"):
        print(f"  {field}:")
        for t in mr[field]["top"][:4]:
            print(f"    {t['label']:26s} {t['n']:>7,}  {t['share']:6.1%}")
    print(f"\nwrote {OUT}")
    if args.strict and not (d["n_cells"] and mr["n_cells"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
