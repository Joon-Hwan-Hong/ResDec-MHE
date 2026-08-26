"""Linear vs gpath-squared CCC moderation, reported BESIDE each other (#427, D218).

The deployed permutation null is non-uniform, which is what makes the SEA-AD CCC
replication uninterpretable (EXP-092). Curvature in the cognition-pathology relationship
that a design linear in `gpath` leaves in the residual is the suspected cause. The
companion arm appends a `gpath**2` confound and changes nothing else.

The question is NOT "which arm gives more hits". It is whether the permutation p-vector
becomes better behaved, because a non-uniform null is what makes any hit count
unreadable. A companion arm that produced MORE hits on a still-broken null would be
worse, not better, so the uniformity diagnostics come first and the counts come last.

Both arms are compared on the SAME tested channels: the gate can admit slightly
different sets, and comparing p-distributions over different channel sets would confound
the specification change with the selection change.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import kstest, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIN = ROOT / "outputs/canonical/ccc_moderation"
SQ = ROOT / "outputs/canonical/ccc_moderation_gpath_squared"
KEY = ["source", "target", "ligand_complex", "receptor_complex"]


def uniformity(p: np.ndarray) -> dict:
    """How far the permutation p-vector is from the Uniform(0,1) a valid null gives."""
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return {"n": 0}
    ks = kstest(p, "uniform")
    return {
        "n": int(p.size),
        "mean": float(p.mean()),          # 0.5 under a calibrated null
        "median": float(np.median(p)),
        "frac_below_0.05": float((p < 0.05).mean()),   # 0.05 under a calibrated null
        "frac_below_0.01": float((p < 0.01).mean()),
        "ks_stat_vs_uniform": float(ks.statistic),
        "ks_p": float(ks.pvalue),
    }


def main() -> int:
    if not (SQ / "per_channel.csv").exists():
        print(f"companion arm not written yet: {SQ}")
        return 1

    lin = pd.read_csv(LIN / "per_channel.csv")
    sq = pd.read_csv(SQ / "per_channel.csv")

    # Same tested channels in both arms, so the specification change is the only
    # difference being measured.
    lt = lin[lin["status"] == "ok"].set_index(KEY)
    st = sq[sq["status"] == "ok"].set_index(KEY)
    common = lt.index.intersection(st.index)
    print(f"tested channels: linear {len(lt)}, gpath^2 {len(st)}, SHARED {len(common)}")
    if len(common) == 0:
        print("no shared tested channels; the gate moved, comparison is not well posed")
        return 1
    lt, st = lt.loc[common], st.loc[common]

    print("\n=== permutation-null uniformity (THE question) ===")
    ul, us = uniformity(lt["p_perm"].to_numpy()), uniformity(st["p_perm"].to_numpy())
    print(f"{'stat':<22}{'linear':>14}{'gpath^2':>14}   (calibrated)")
    for k, ideal in (("mean", "0.500"), ("median", "0.500"),
                     ("frac_below_0.05", "0.050"), ("frac_below_0.01", "0.010"),
                     ("ks_stat_vs_uniform", "0.000")):
        print(f"{k:<22}{ul[k]:>14.4f}{us[k]:>14.4f}   {ideal}")
    print(f"{'ks_p':<22}{ul['ks_p']:>14.3g}{us['ks_p']:>14.3g}   (large = uniform)")

    better = abs(us["ks_stat_vs_uniform"]) < abs(ul["ks_stat_vs_uniform"])
    print(f"\n  -> the gpath^2 null is {'CLOSER TO' if better else 'NOT closer to'} uniform")

    print("\n=== does the coefficient itself move? ===")
    rho = spearmanr(lt["beta_int"], st["beta_int"]).statistic
    print(f"  Spearman(beta_int linear, gpath^2) = {rho:+.4f}")
    print(f"  mean |beta_int|  linear {lt['beta_int'].abs().mean():.5f}   "
          f"gpath^2 {st['beta_int'].abs().mean():.5f}")

    print("\n=== hit counts, reported LAST and only because a reader will ask ===")
    for nm, d in (("linear", lt), ("gpath^2", st)):
        print(f"  {nm:<9} q_storey<0.10 {int((d['q_storey'] < 0.10).sum()):>5}   "
              f"q_bh_per_pair<0.10 {int((d['q_bh_per_pair'] < 0.10).sum()):>5}")
    print("\n  A hit count on a non-uniform null is not interpretable; read the top block first.")

    out = SQ / "linear_vs_gpath2_comparison.json"
    out.write_text(json.dumps(
        {"n_shared_tested": int(len(common)), "linear": ul, "gpath_squared": us,
         "spearman_beta_int": float(rho)}, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
