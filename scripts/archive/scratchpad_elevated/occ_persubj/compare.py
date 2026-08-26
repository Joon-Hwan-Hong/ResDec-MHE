"""Compare the per-subject residual occlusion CONTROL against the deployed batch-wide arm.

EXP-098 / #423. The deployed residual arm zeroes a cell type for EVERY row of an NPT
batch, while the base arm zeroes only the query row, so the residual arm is attenuated
BY THE PROTOCOL rather than by biology. The control occludes one subject at a time
against an intact reference population, matching what the base arm's TabPFN context
already does.

What this answers: how much of the base-vs-residual gap is protocol. It does NOT answer
whether the ranking is separable from its floor (EXP-097/EXP-100) or whether it is
identifiable (EXP-101). Those are different questions and all three must hold.

Instrument: the two arms differ in a PROTOCOL, run on the same GPU with the same
checkpoint, so the comparison is statistical (rank correlation, magnitude ratio), not
bitwise. Nothing here should be read as an equality check.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from src.analysis.whole_model.occlusion import per_ct_argmax_identifiability  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/canonical/interpretability/whole_model"
DEPLOYED = BASE / "occlusion"
CONTROL = BASE / "occlusion_residual_per_subject"


def load(d: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(d / "occlusion_deltas.npz", allow_pickle=True)
    return z["base_delta"], z["residual_delta"], z["subject_ids"]


def main() -> int:
    if not (CONTROL / "occlusion_deltas.npz").exists():
        print(f"control arm not written yet: {CONTROL}")
        return 1

    b_dep, r_dep, sid_dep = load(DEPLOYED)
    b_con, r_con, sid_con = load(CONTROL)

    # Align on subject id rather than assuming row order.
    pos = {s: i for i, s in enumerate(sid_con)}
    missing = [s for s in sid_dep if s not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} deployed subjects absent from the control arm: {missing[:5]}")
    order = [pos[s] for s in sid_dep]
    b_con, r_con = b_con[order], r_con[order]

    ct = json.load((BASE / "structural_floor/structural_floor.json").open())["cell_types"]
    ct = np.asarray(ct)

    print(f"aligned on {len(sid_dep)} subjects\n")

    # The BASE arm is untouched by the flag: it is the control's own control.
    rho_base = spearmanr(np.abs(b_dep).mean(0), np.abs(b_con).mean(0)).statistic
    print(f"BASE arm, deployed vs control (should be ~1.0, the flag does not touch it): rho {rho_base:+.4f}")
    if rho_base < 0.99:
        print("  WARNING: the base arm moved. The flag was supposed to change the residual arm only.")

    imp_dep = np.abs(r_dep).mean(0)
    imp_con = np.abs(r_con).mean(0)
    print(f"\nRESIDUAL arm, deployed vs per-subject control: rho {spearmanr(imp_dep, imp_con).statistic:+.4f}")
    print(f"  mean |delta| deployed {imp_dep.mean():.6f}   control {imp_con.mean():.6f}   "
          f"ratio {imp_con.mean() / imp_dep.mean():.3f}x")
    print(f"  argmax deployed = {ct[imp_dep.argmax()]}")
    print(f"  argmax control  = {ct[imp_con.argmax()]}")

    # The protocol claim: an intact reference population should RAISE the residual signal.
    print("\n--- is the residual arm attenuated by the batch-wide protocol? ---")
    print(f"  control/deployed magnitude ratio = {imp_con.mean() / imp_dep.mean():.3f}"
          "   (>1 means the deployed protocol was suppressing it)")

    # Base-vs-residual gap, before and after, normalized per arm (the 22x -> 4.78x lesson).
    for nm, r in (("deployed", imp_dep), ("control", imp_con)):
        gap = np.abs(b_dep).mean(0).mean() / r.mean()
        print(f"  base/residual magnitude ratio, {nm:<9} = {gap:.2f}x")

    print("\n--- identifiability of each arm's argmax (EXP-101 instrument) ---")
    for nm, arr in (("residual deployed", r_dep), ("residual control", r_con)):
        got = per_ct_argmax_identifiability(arr, n_boot=10000, seed=42)
        print(f"  {nm:<18} top1={ct[got['top1']][:32]:<34} "
              f"margin {got['margin']*100:5.1f}%  P(argmax) {got['argmax_share'][got['top1']]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
