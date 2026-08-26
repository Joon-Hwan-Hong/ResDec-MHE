"""CCC corrected-vs-uncorrected WITHOUT Storey, because Storey pi0 is invalid for this arm.

The shipped `significant` count in each manifest is `q_storey < 0.10`. This project recorded
Storey pi0 as INVALID here (independence assumed; dependence measured at per-pair z-sd 1.83),
with the standing instruction to cite this arm without Storey, never with. The corrected arm's
apparent doubling of significant channels (7,581 -> 16,397) is therefore not usable as stated.

Everything needed for a defensible readout is already on disk in per_channel.csv. Reported here:

  1. GLOBAL Benjamini-Hochberg on the permutation p within each region. BH needs no pi0 (it is
     the pi0 = 1 case), so it is conservative rather than unstable.
  2. `q_bh_per_pair`, the secondary per-cell-type-pair BH the project already computes.
  3. Calibration of the permutation p itself: the fraction at or below 0.05 against the 0.05
     expected under the null. A count far above expectation with a sane p histogram is signal;
     a degenerate histogram is a machinery problem, and the two look identical in any q-value.
  4. Effect size, so a verdict never travels without one.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path

REGIONS = ["AnG", "DFC", "FI", "HIP", "ITG", "LEC", "MEC", "MTG", "STG", "V1C"]
ARMS = {"uncorrected": "outputs/replication/seaad/ccc_moderation",
        "CORRECTED":   "outputs/replication/seaad_copath/ccc_moderation"}
ALPHA = 0.10


def bh(p: np.ndarray, alpha: float = ALPHA) -> int:
    """Number rejected by global Benjamini-Hochberg. No pi0 estimate involved."""
    p = np.sort(p[np.isfinite(p)])
    if p.size == 0:
        return 0
    thresh = alpha * np.arange(1, p.size + 1) / p.size
    hit = np.nonzero(p <= thresh)[0]
    return int(hit[-1] + 1) if hit.size else 0


rows = []
for arm, base in ARMS.items():
    for r in REGIONS:
        f = Path(base) / r / "per_channel.csv"
        if not f.is_file():
            continue
        d = pd.read_csv(f)
        d = d[d.status == "ok"] if "status" in d else d
        p = d["p_perm"].to_numpy(float)
        fin = np.isfinite(p)
        rows.append({
            "arm": arm, "region": r, "tested": int(fin.sum()),
            "storey<0.10": int((d["q_storey"] < ALPHA).sum()),
            "globalBH<0.10": bh(p),
            "pairBH<0.10": int((d["q_bh_per_pair"] < ALPHA).sum()),
            "frac_p<=0.05": float((p[fin] <= 0.05).mean()),
            "median_p": float(np.median(p[fin])),
            "median_|beta|": float(np.median(np.abs(d["beta_int"].to_numpy(float)))),
        })
t = pd.DataFrame(rows)

print("PER REGION  (alpha = 0.10)")
print(f"{'region':<7}{'arm':<12}{'tested':>8}{'Storey':>8}{'globalBH':>10}{'pairBH':>8}"
      f"{'p<=.05':>9}{'med p':>8}{'med|b|':>9}")
print("-" * 79)
for r in REGIONS:
    for arm in ARMS:
        s = t[(t.region == r) & (t.arm == arm)]
        if s.empty:
            continue
        s = s.iloc[0]
        print(f"{r:<7}{arm:<12}{s['tested']:>8}{s['storey<0.10']:>8}{s['globalBH<0.10']:>10}"
              f"{s['pairBH<0.10']:>8}{s['frac_p<=0.05']:>9.3f}{s['median_p']:>8.3f}"
              f"{s['median_|beta|']:>9.3f}")
    print()

print("TOTALS")
print(f"{'arm':<12}{'tested':>9}{'Storey':>9}{'globalBH':>10}{'pairBH':>9}{'mean p<=.05':>13}")
for arm in ARMS:
    s = t[t.arm == arm]
    print(f"{arm:<12}{s['tested'].sum():>9}{s['storey<0.10'].sum():>9}"
          f"{s['globalBH<0.10'].sum():>10}{s['pairBH<0.10'].sum():>9}"
          f"{s['frac_p<=0.05'].mean():>13.3f}")
print("\nUnder a true null the expected fraction with p<=0.05 is 0.05.")
t.to_csv(".scratchpad/copath/ccc_non_storey.csv", index=False)
