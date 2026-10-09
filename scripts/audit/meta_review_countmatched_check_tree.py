"""Read back a built count-matched tree and check every donor against its contract.

Per donor, for the thinned population P (n_d drawn nuclei, from COUNTMATCHED.json):
  cell_counts[P] == n_d == min(k_d, original P count), where k_d is the SST-enriched count;
  cell_type_mask[P] == (n_d > 0); stored nuclei for P == n_d if n_d >= 50 else 0;
  every region row of P equals the pooled row in a changed donor (a donor whose P count is at or
  below k_d is copied unchanged and keeps its true per-region rows);
  P carries CCC edges iff n_d >= 10 (LIANA min_cells);
  the stored nuclei, when present, average to the pooled row;
  every other population's pooled row, region rows, count, mask and nuclei are unchanged.
Writes `<tree>/CHECK.json` and exits non-zero on any violation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "data/precomputed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.tree / "COUNTMATCHED.json").read_text())
    c, S = meta["population_index"], meta["matched_index"]
    per = {r["donor"]: r for r in meta["per_donor"]}
    bad, n_all, k_all, dl = [], [], [], []
    for f in sorted(SRC.glob("*.pt")):
        sid = f.stem
        o = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        t = torch.load(a.tree / f.name, map_location="cpu", weights_only=False, mmap=True)
        k = int(o["cell_counts"][S])
        n = int(t["cell_counts"][c])
        want = min(k, int(o["cell_counts"][c]))
        off_o, off_t = o["cell_offsets"].numpy(), t["cell_offsets"].numpy()
        blk = t["cell_data"][int(off_t[c]): int(off_t[c + 1])]
        ei = t["ccc_edge_index"].numpy()
        touch = bool((ei == c).any()) if ei.size else False
        errs = []
        if not per[sid]["changed"] and not torch.equal(t["pseudobulk"], o["pseudobulk"]):
            errs.append("unchanged donor differs")
        if n != want or n != per[sid]["n"]:
            errs.append(f"count {n}, want {want}")
        if bool(t["cell_type_mask"][c]) != (n > 0):
            errs.append("mask")
        if blk.shape[0] != (n if n >= 50 else 0):
            errs.append(f"nucleus rows {blk.shape[0]}")
        if blk.shape[0] and not np.allclose(blk.double().mean(0).numpy(),
                                            t["pseudobulk"][c].double().numpy(), atol=1e-5):
            errs.append("nuclei do not average to the pooled row")
        if n == 0 and torch.count_nonzero(t["pseudobulk"][c]):
            errs.append("absent but nonzero row")
        if touch != (n >= 10):
            errs.append(f"edges touching P {touch} at n {n}")
        for key in t:
            if key.startswith("region_") and key.endswith("_pseudobulk"):
                ref = t["pseudobulk"][c] if per[sid]["changed"] else o[key][c]
                if not torch.equal(t[key][c], ref):
                    errs.append(f"{key} not the {'pooled' if per[sid]['changed'] else 'original'} row")
                others = [j for j in range(t[key].shape[0]) if j != c]
                if not torch.equal(t[key][others], o[key][others]):
                    errs.append(f"{key} other populations changed")
        others = [j for j in range(o["pseudobulk"].shape[0]) if j != c]
        if not (torch.equal(t["pseudobulk"][others], o["pseudobulk"][others])
                and torch.equal(t["cell_counts"][others], o["cell_counts"][others])
                and torch.equal(t["cell_type_mask"][others], o["cell_type_mask"][others])):
            errs.append("other populations changed")
        for j in others:
            if not torch.equal(t["cell_data"][int(off_t[j]): int(off_t[j + 1])],
                               o["cell_data"][int(off_o[j]): int(off_o[j + 1])]):
                errs.append(f"nuclei of population {j} changed")
                break
        if errs:
            bad.append({"donor": sid, "errors": errs})
        n_all.append(n)
        k_all.append(k)
        dl.append(len(o["available_regions"]) == 1)
    n_all, k_all, dl = np.array(n_all), np.array(k_all), np.array(dl)
    out = {"tree": str(a.tree), "population": meta["population"], "n_donors": len(n_all),
           "n_violations": len(bad), "violations": bad[:50],
           "median_n_dlpfc_only": float(np.median(n_all[dl])),
           "median_k_dlpfc_only": float(np.median(k_all[dl])),
           "n_equal_k": int((n_all == k_all).sum()), "n_absent": int((n_all == 0).sum()),
           "n_below_10": int((n_all < 10).sum()), "n_at_least_50": int((n_all >= 50).sum())}
    (a.tree / "CHECK.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "violations"}, indent=1))
    if bad:
        print(bad[:5])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
