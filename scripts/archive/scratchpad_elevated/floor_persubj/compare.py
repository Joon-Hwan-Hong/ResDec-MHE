"""Is the per-subject residual ranking floor-reproduced, like every other one? (#431)

EXP-106 showed the batch-wide occlusion protocol suppressed the residual arm 1.963x and
changed its argmax from Splatter to Fibroblast. That retires the Splatter claim. It does
NOT establish the Fibroblast one: every per-cell-type ranking checked in this project so
far has been reproduced by its structural floor (EXP-097, EXP-100, EXP-102, EXP-104).

The floors here were computed UNDER THE SAME per-subject protocol as the observed arm, so
they differ from it in the structure variable alone. A batch-wide floor would differ in
the protocol too, which is the defect that makes a floor inadmissible.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis.whole_model.occlusion import per_ct_argmax_identifiability  # noqa: E402

BASE = ROOT / "outputs/canonical/interpretability/whole_model"
PS = BASE / "structural_floor_residual_per_subject/structural_floor.json"


def main() -> int:
    if not PS.exists():
        print(f"per-subject floor not written yet: {PS}")
        return 1
    d = json.load(PS.open())
    ct = np.asarray(d["cell_types"])
    obs = d["observed"]["per_ct_importance"]
    floors = d["structural_floor"]
    idr = d["input_driven"]

    print(f"{'arm':<34}{'BASE argmax':<36}{'RESIDUAL argmax'}")
    print("-" * 104)
    rows = [("observed (per-subject protocol)", obs["base"], obs["residual"])]
    for k in floors:
        rows.append((f"floor {k}", floors[k]["per_ct_importance"]["base"],
                     floors[k]["per_ct_importance"]["residual"]))
    for k in idr:
        rows.append((f"observed - {k}", idr[k]["base"], idr[k]["residual"]))
    for name, b, r in rows:
        b, r = np.asarray(b, float), np.asarray(r, float)
        print(f"{name:<34}{ct[b.argmax()][:34]:<36}{ct[r.argmax()][:34]}")

    print("\n=== does the floor RANK like the observed? (Spearman over 31 CTs) ===")
    for k in floors:
        for tgt in ("base", "residual"):
            rho = spearmanr(np.asarray(obs[tgt], float),
                            np.asarray(floors[k]["per_ct_importance"][tgt], float)).statistic
            print(f"  {k:<20} {tgt:<9} rho(observed, floor) = {rho:+.4f}")

    print("\n=== do the two floor-subtracted rankings AGREE with each other? ===")
    ks = list(idr)
    if len(ks) == 2:
        for tgt in ("base", "residual"):
            a = np.asarray(idr[ks[0]][tgt], float)
            b = np.asarray(idr[ks[1]][tgt], float)
            same = ct[a.argmax()] == ct[b.argmax()]
            print(f"  {tgt:<9} rho = {spearmanr(a, b).statistic:+.4f}   argmax "
                  f"{'SAME' if same else 'DIFFER'}  ({ct[a.argmax()][:28]} vs {ct[b.argmax()][:28]})")

    print("\n=== VERDICT for the residual arm ===")
    res_obs = np.asarray(obs["residual"], float)
    top = ct[res_obs.argmax()]
    repro = [k for k in floors
             if ct[np.asarray(floors[k]["per_ct_importance"]["residual"], float).argmax()] == top]
    print(f"  observed top = {top}")
    if repro:
        print(f"  REPRODUCED by floor(s): {', '.join(repro)}")
        print("  -> the per-subject ranking is NOT floor-separable either; do not cite it.")
    else:
        print("  reproduced by NEITHER floor.")
        print("  -> the FIRST per-CT ranking in this project to survive its floor. Verify")
        print("     before citing: check the floor-subtracted rankings agree above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
