"""For donors with no ABC "Splatter", where did those cells go in ROSMAP's own annotation?

THE OPERATOR'S POINT, which this script tests rather than assumes. 15.3 percent of donors have zero
ABC/Siletti `Splatter` and 54.8 percent have fewer than three. That is NOT a donor missing cells. The 31
deployed labels are superclusters assigned by `cell_type_mapper` ON TOP of each cohort's own annotation,
so every nucleus was sequenced and every nucleus was assigned somewhere. A donor with no Splatter has
cells that went to other superclusters, and ROSMAP's native `class`/`subset`/`state` says which cells
they were.

THE SHARP QUESTION. In SEA-AD and in ROSMAP, Splatter is dominated by one native inhibitory state:
ROSMAP `state` = **Inh.1** at 63.9 percent, SEA-AD `Subclass` = Sst Chodl at 72.1 percent. So Inh.1 is
the native population that ABC calls Splatter. Two very different worlds are consistent with a donor
having zero Splatter:

  A. **The donor genuinely lacks the population.** Their Inh.1 count is also zero or near zero. Then
     Splatter absence is a biological or sampling fact about that donor.
  B. **The donor HAS the population and the mapper put it elsewhere.** Their Inh.1 cells were assigned
     to some other supercluster. Then "zero Splatter" is a LABEL-TRANSFER outcome, the deployed feature
     row is empty for a donor who does have the cells, and the model is being denied real signal.

These have opposite implications for how the LOCO result should be described, and nothing measured so
far distinguishes them.

COVERAGE BOUNDS THIS AND IS REPORTED, NOT ASSUMED. Only the DLPFC component of the merged object
retains ROSMAP's native annotation. Donors are therefore reported with their own per-donor join
coverage, and any donor whose coverage is too low to interpret is excluded by a stated rule rather than
silently averaged in.

OBS ONLY. No expression matrix is read.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
MERGED = ROOT / "data/snRNAseq/adata_ROSMAP_merged.h5ad"
SOURCE = Path("/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC.h5ad")
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/where_did_splatter_go.json"

TARGET_LABEL = "Splatter"
# The native states that ABC's Splatter is built from, taken from the recorded cross-tab rather than
# guessed: Inh.1 is 63.9 percent of joined Splatter cells, then Inh.2, Inh.6, Inh.3, Inh.10.
NATIVE_CORE = ("Inh.1",)
MIN_JOINED_CELLS = 200      # a donor with fewer joined cells cannot support a composition statement


def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        codes = g["codes"][:]
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
        return np.array(cats, dtype=object)[codes]
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)


def main() -> int:
    cov = json.loads(COV.read_text())["per_cell_type"]
    c_idx = {e["cell_type"]: int(e["cell_type_index"]) for e in cov}[TARGET_LABEL]

    # per-donor deployed Splatter count, the quantity that is actually zero for 15.3 percent
    counts = {}
    for p in sorted((ROOT / "data/precomputed").glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        counts[p.stem] = int(d["cell_counts"].numpy()[c_idx])
    print(f"deployed roster: {len(counts)} donors, "
          f"{sum(v == 0 for v in counts.values())} with zero {TARGET_LABEL}", flush=True)

    m = h5py.File(MERGED, "r")
    sup = cat(m, "supercluster_name")
    mid = cat(m, "_index")
    donor = cat(m, "ROSMAP_IndividualID")
    print(f"merged obs: {len(sup):,} cells", flush=True)

    s = h5py.File(SOURCE, "r")
    sidx = cat(s, "_index")
    sstate = cat(s, "state")
    lut = dict(zip(sidx, sstate))
    print(f"native annotation: {len(sidx):,} cells", flush=True)

    native = np.array([lut.get(b) for b in mid], dtype=object)
    joined = native != None                                              # noqa: E711
    print(f"barcode join: {joined.sum():,} of {len(mid):,} ({100*joined.mean():.1f}%)\n", flush=True)

    # per donor: joined cells, native-core cells, and where those core cells landed in ABC
    per_donor: dict[str, dict] = {}
    core = np.isin(native.astype(str), NATIVE_CORE)
    for d in set(donor):
        if d not in counts:
            continue
        sel = donor == d
        j = sel & joined
        cc = sel & core
        dest = collections.Counter(sup[cc])
        per_donor[d] = {
            "deployed_splatter_count": counts[d],
            "cells_in_merge": int(sel.sum()),
            "cells_joined": int(j.sum()),
            "join_coverage": float(j.sum() / sel.sum()) if sel.sum() else 0.0,
            "native_core_cells": int(cc.sum()),
            "core_destinations": {str(k): int(v) for k, v in dest.most_common(6)},
        }

    usable = {k: v for k, v in per_donor.items() if v["cells_joined"] >= MIN_JOINED_CELLS}
    print(f"donors present in BOTH the merge and the deployed roster: {len(per_donor)}")
    print(f"of those, with >= {MIN_JOINED_CELLS} joined cells (usable): {len(usable)}\n")

    zero = {k: v for k, v in usable.items() if v["deployed_splatter_count"] == 0}
    has = {k: v for k, v in usable.items() if v["deployed_splatter_count"] > 0}
    print(f"usable donors with ZERO deployed {TARGET_LABEL}: {len(zero)}")
    print(f"usable donors WITH {TARGET_LABEL}:              {len(has)}\n")

    def summarise(group: dict, label: str) -> dict:
        if not group:
            print(f"{label}: no donors")
            return {}
        ncore = np.array([v["native_core_cells"] for v in group.values()], float)
        njoin = np.array([v["cells_joined"] for v in group.values()], float)
        rate = ncore / np.where(njoin > 0, njoin, np.nan)
        dest = collections.Counter()
        for v in group.values():
            dest.update(v["core_destinations"])
        tot = sum(dest.values())
        print(f"--- {label} (n={len(group)}) ---")
        print(f"  native {'/'.join(NATIVE_CORE)} cells per donor: median {np.median(ncore):.0f}, "
              f"mean {ncore.mean():.1f}, zero in {int((ncore == 0).sum())} donors")
        print(f"  as a share of joined cells: median {np.nanmedian(rate)*100:.3f}%")
        print(f"  where those {tot:,} cells land in the ABC taxonomy:")
        for k, v in dest.most_common(6):
            print(f"    {v:>8,}  {100*v/tot:5.1f}%  {k}")
        return {"n_donors": len(group),
                "native_core_per_donor_median": float(np.median(ncore)),
                "native_core_per_donor_mean": float(ncore.mean()),
                "donors_with_zero_native_core": int((ncore == 0).sum()),
                "native_core_share_of_joined_median": float(np.nanmedian(rate)),
                "core_destination_totals": {str(k): int(v) for k, v in dest.most_common(10)},
                "n_core_cells": int(tot)}

    out = {"target_label": TARGET_LABEL, "native_core_states": list(NATIVE_CORE),
           "min_joined_cells": MIN_JOINED_CELLS,
           "join_coverage_overall": float(joined.mean()),
           "n_donors_in_both": len(per_donor), "n_usable": len(usable)}
    out["zero_splatter_donors"] = summarise(zero, f"donors with ZERO deployed {TARGET_LABEL}")
    print()
    out["has_splatter_donors"] = summarise(has, f"donors WITH deployed {TARGET_LABEL}")

    # The verdict the two worlds imply, stated from the numbers rather than chosen.
    z, h = out["zero_splatter_donors"], out["has_splatter_donors"]
    if z and h:
        zr, hr = z["native_core_share_of_joined_median"], h["native_core_share_of_joined_median"]
        zdest = z["core_destination_totals"]
        to_splat = zdest.get(TARGET_LABEL, 0) / max(z["n_core_cells"], 1)
        out["verdict"] = (
            f"Donors with zero deployed {TARGET_LABEL} carry native {'/'.join(NATIVE_CORE)} cells at a "
            f"median {zr*100:.3f}% of their joined cells, against {hr*100:.3f}% for donors that do have "
            f"{TARGET_LABEL}. Of those donors' native core cells, {to_splat*100:.1f}% are labelled "
            f"{TARGET_LABEL} by the mapper and the rest go elsewhere. "
            + ("WORLD B: the population is present and the mapper placed it elsewhere, so an empty "
               "feature row understates a donor who has the cells."
               if zr > 0.2 * hr else
               "WORLD A: these donors genuinely carry far less of the population, so the empty row "
               "reflects the tissue rather than the label transfer."))
        print(f"\nVERDICT: {out['verdict']}")

    out["bounds"] = (
        f"Only the DLPFC component of the merged object retains ROSMAP's native annotation, so the "
        f"overall barcode join is {100*joined.mean():.1f}% and donors below {MIN_JOINED_CELLS} joined "
        f"cells are excluded rather than averaged in. `Inh.1` is the native state that dominates "
        f"{TARGET_LABEL} (63.9% of its joined cells) but {TARGET_LABEL} is not exclusively Inh.1 and "
        f"Inh.1 is not exclusively {TARGET_LABEL}; this measures where the DOMINANT native constituent "
        f"goes, not a one-to-one correspondence. Deployed counts come from the model's own tensors, so "
        f"they are the quantity that is actually zero in the feature row.")
    OUT.write_text(json.dumps({**out, "per_donor": per_donor}, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
