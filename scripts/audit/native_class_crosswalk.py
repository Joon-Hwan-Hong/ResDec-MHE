"""What class does ROSMAP's own annotation give each ABC supercluster, in both components?

WHY THIS AND NOT THE EXISTING SCRIPT. `abc_vs_native_both_components.py` answers the same question
for ONE supercluster at a time and reports its top-k native LABELS, so a share of the coarse class
has to be summed by hand across an unbounded label tail. The finding the supplementary table owes is
a class share for every supercluster, which is a different reduction over the same two files.

NO PARSING RULE IS NEEDED, which is the thing worth checking before inventing one. Both components
carry an explicit class column, `class` in DLPFC and `RNA.Class` in the multiregion resource, so the
share is read rather than derived from a label prefix. The two vocabularies differ: DLPFC names four
classes and the multiregion resource names seven, and they are reported apart for that reason.

The pooled share is over the cells, so it is dominated by whichever component holds more of that
supercluster, and each component's own count sits beside it.

RUN: .venv/bin/python scripts/audit/native_class_crosswalk.py
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DLPFC = DS / "DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
MULTI = DS / "multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad"
OUT = ROOT / "outputs/canonical/interpretability/native_class_crosswalk.json"
LOCO = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"

# Each component's own class column. The DLPFC resource groups every neuron under one label and
# the multiregion resource splits excitatory from inhibitory, so a pooled neuronal share has to
# add two of the multiregion classes and one of the DLPFC ones.
CLASS_COL = {"DLPFC": "class", "multiregion": "RNA.Class"}
NEURONAL = {"DLPFC": {"Neuronal"}, "multiregion": {"Exc", "Inh"}}
# The finest tier each component carries. They are NOT the same granularity, 95 levels
# against 67, and a coarser vocabulary raises purity mechanically, so the two fine-tier
# shares are reported side by side with their level counts and never differenced.
FINE_COL = {"DLPFC": "state", "multiregion": "RNA.Subtype"}


def cat(obs, name: str) -> tuple[list[str], np.ndarray]:
    g = obs[name]
    return [c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]], g["codes"][:]


def composition(path: Path, component: str, wanted: list[str]) -> dict[str, dict]:
    """Native class composition of every wanted supercluster in one component."""
    out: dict[str, dict] = {}
    with h5py.File(path, "r") as f:
        o = f["obs"]
        sc, sk = cat(o, "supercluster_name")
        cl, ck = cat(o, CLASS_COL[component])
        fn, fk = cat(o, FINE_COL[component])
        blank = {"n_cells": 0, "shares": {}, "modal_class": None, "neuronal_share": None,
                 "fine_vocabulary": FINE_COL[component], "n_fine_levels": len(fn),
                 "modal_fine_label": None, "modal_fine_share": None}
        for ct in wanted:
            if ct not in sc:
                out[ct] = dict(blank)
                continue
            m = sk == sc.index(ct)
            counts = collections.Counter(cl[x] for x in ck[m])
            tot = sum(counts.values())
            if not tot:
                out[ct] = dict(blank)
                continue
            shares = {k: v / tot for k, v in counts.most_common()}
            fine = collections.Counter(fn[x] for x in fk[m])
            out[ct] = {
                "n_cells": int(tot),
                "shares": shares,
                "modal_class": counts.most_common(1)[0][0],
                "modal_share": counts.most_common(1)[0][1] / tot,
                "neuronal_share": sum(v for k, v in shares.items() if k in NEURONAL[component]),
                "fine_vocabulary": FINE_COL[component],
                "n_fine_levels": len(fn),
                "modal_fine_label": fine.most_common(1)[0][0],
                "modal_fine_share": fine.most_common(1)[0][1] / tot,
            }
    return out


def main() -> int:
    loco = json.loads(LOCO.read_text())["per_cell_type"]
    present = [r["cell_type"] for r in loco if r["median_cells"] >= 1]
    by_cost = sorted(present, key=lambda ct: next(-r["delta_r2_full"] for r in loco
                                                  if r["cell_type"] == ct), reverse=True)
    print(f"{len(present)} superclusters present in the median donor", flush=True)

    comps = {"DLPFC": composition(DLPFC, "DLPFC", present),
             "multiregion": composition(MULTI, "multiregion", present)}
    report = {"class_columns": CLASS_COL, "neuronal_classes": {k: sorted(v)
                                                              for k, v in NEURONAL.items()},
              "per_cell_type": {}}
    for ct in by_cost:
        d, m = comps["DLPFC"][ct], comps["multiregion"][ct]
        tot = d["n_cells"] + m["n_cells"]
        pooled = None
        if tot and d["neuronal_share"] is not None and m["neuronal_share"] is not None:
            pooled = (d["neuronal_share"] * d["n_cells"] + m["neuronal_share"] * m["n_cells"]) / tot
        report["per_cell_type"][ct] = {"DLPFC": d, "multiregion": m, "n_cells_total": tot,
                                       "pooled_neuronal_share": pooled}
        print(f"  {ct:<38} n {tot:>7,}  DLPFC {d['modal_class'] or '-':<14} "
              f"{(d['modal_share'] if d['n_cells'] else float('nan')):>6.1%}   "
              f"multiregion {m['modal_class'] or '-':<11} "
              f"{(m['modal_share'] if m['n_cells'] else float('nan')):>6.1%}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
