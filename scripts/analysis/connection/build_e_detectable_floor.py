"""BUILD E companion: the DETECTABLE-EFFECT FLOOR and the recovery ratio on all three scales.

WHY THIS EXISTS SEPARATELY. `build_e_virtual_biopsy.py` produces the arms, the nulls and the
paired comparisons. Two things a reader needs are pure arithmetic on top of that output and are
computed here rather than re-running twenty-five minutes of ridge fits: the effect a null arm
could have detected at its own n, and the recovery ratio expressed on every scale a reader
might mean by "how much of the tissue signal survives".

THE FLOOR. A null without its floor is uninformative. For each arm this reports, at that arm's
exact n, the correlation that would have reached p<0.05 (one and two sided) and the correlation
this test would have detected 80 percent of the time at one-sided 0.05. The 80 percent figure is
the honest "what could this have found", because a design that only reaches significance at its
own critical value finds it half the time.

THE THREE SCALES, and they tell different stories, so quoting one alone is misleading.
  r ratio      r_arm / r_ceiling. The largest of the three and the least relevant to
               substitution, because correlation is invariant to how badly scaled the
               predictions are.
  r^2 ratio    (r_arm / r_ceiling)^2. The fraction of the ceiling's EXPLAINED VARIANCE the
               imputed route recovers, ignoring calibration. This is the variance-scale answer
               to "can blood stand in for tissue".
  R2 ratio     R2_arm / R2_ceiling with R2 = 1 - SSE/SST. Stricter than the r^2 ratio because it
               also charges the arm for miscalibration, and the imputed arms are miscalibrated by
               construction: imputed protein values have compressed variance, so a resilience
               model trained on measured values produces predictions that are too flat. Report it,
               and report WHY it is the smaller number rather than presenting it as a separate
               finding.
"""
from __future__ import annotations
import json, os
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import stats

OUT = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/imputation")


def critical_r(n, alpha=0.05, sided=1):
    """Smallest correlation reaching p<alpha at this n, from the t distribution on n-2 df."""
    df = n - 2
    t = stats.t.isf(alpha / sided, df=df)
    return float(t / np.sqrt(df + t ** 2))


def detectable_r(n, alpha=0.05, power=0.80, sided=1):
    """Correlation this test detects with the stated power, via the Fisher z approximation."""
    z = (stats.norm.isf(alpha / sided) + stats.norm.isf(1 - power)) / np.sqrt(n - 3)
    return float(np.tanh(z))


def main():
    src = OUT / "build_e_virtual_biopsy.json"
    res = json.loads(src.read_text())
    # PROVENANCE OF THE EXP-171 COMPARISON COLUMN. The reference file
    # .scratchpad/modalities/serum_predicts_brain_proteins.json is written by a script running in
    # another build, and it was rewritten at 12:16:41 on 2026-08-19 while this build was in
    # flight, after that script gained an optional ADJUST_SEX branch. The rewritten values are
    # uniformly higher than the ones EXP-171 was recorded with, so the `r_exp171` field carried in
    # the per-protein fidelity table is NOT necessarily the unadjusted EXP-171 number. This build's
    # own `r_imputation` values are computed in-run and do not depend on that file.
    ref = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/modalities/"
               "serum_predicts_brain_proteins.json")
    summary = {"source": str(src), "donors": res["donors"], "protein_sets": {},
               "exp171_reference_file": str(ref),
               "exp171_reference_mtime": (
                   __import__("datetime").datetime.fromtimestamp(ref.stat().st_mtime).isoformat()
                   if ref.exists() else None),
               "exp171_reference_caveat": (
                   "rewritten by another build mid-run; values may be from the ADJUST_SEX branch, "
                   "so treat r_exp171 as provenance-uncertain and use r_imputation, which this "
                   "build computes itself")}
    for name, blk in res["protein_sets"].items():
        arms = blk["arms"]
        ceiling = arms["A_measured_ceiling"]
        rows = {}
        for arm, a in arms.items():
            n = a["n"]
            row = {
                "n": n, "r": a["r"], "r2_of_r": round(a["r"] ** 2, 4), "R2": a["r2"],
                "p_permuted_target": a["p_permuted_target"],
                "z_permuted_target": a["z_vs_permuted_target"],
                "floor_r_p05_onesided": round(critical_r(n, sided=1), 4),
                "floor_r_p05_twosided": round(critical_r(n, sided=2), 4),
                "floor_r_80pct_power_onesided": round(detectable_r(n), 4),
            }
            if arm != "A_measured_ceiling" and ceiling["r"] != 0:
                row["recovery_r_scale"] = round(a["r"] / ceiling["r"], 4)
                row["recovery_variance_scale_r2"] = round((a["r"] / ceiling["r"]) ** 2, 4)
                row["recovery_variance_scale_R2"] = (
                    round(a["r2"] / ceiling["r2"], 4) if ceiling["r2"] != 0 else None)
            rows[arm] = row
        # Sanitise the degenerate arm-A entry. Arm A never reads serum, so its shuffled-serum
        # null has zero spread; the z the producer recorded for it comes from numpy's mean of
        # identical floats landing one ulp off, not from any movement in the arm.
        # `build_e_arm_a_invariance.py` measured arm A as bit-identical in-process and across
        # joblib workers (r 0.2208777541, alpha 56.2341, no near-tie in the inner-CV SSE curve).
        shuf = json.loads(json.dumps(blk["shuffled_serum_null"]))
        a_null = shuf.get("A_measured_ceiling")
        if a_null is not None and a_null["null_sd_r"] == 0.0:
            a_null["z_vs_shuffled_serum"] = None
            a_null["invariant_under_serum_shuffle"] = True
            a_null["note"] = ("arm A does not read serum; zero spread is the expected result and "
                              "the check that the shuffle touched only the serum channel")
        summary["protein_sets"][name] = {
            "n_proteins_used": blk["n_proteins_used"], "arms": rows,
            "vs_ceiling": blk["vs_ceiling"], "shuffled_serum_null": shuf,
        }
        print(f"\n=== {name} ({blk['n_proteins_used']} proteins used) ===")
        print(f"  {'arm':32s} {'n':>4s} {'r':>8s} {'r^2':>7s} {'R2':>8s} "
              f"{'p':>7s} {'floor1s':>8s} {'floor80%':>9s} "
              f"{'rec_r':>7s} {'rec_r^2':>8s} {'rec_R2':>8s}")
        for arm, row in rows.items():
            print(f"  {arm:32s} {row['n']:4d} {row['r']:+8.4f} {row['r2_of_r']:7.4f} "
                  f"{row['R2']:+8.4f} {row['p_permuted_target']:7.4f} "
                  f"{row['floor_r_p05_onesided']:8.4f} {row['floor_r_80pct_power_onesided']:9.4f} "
                  f"{row.get('recovery_r_scale', float('nan')):7.4f} "
                  f"{row.get('recovery_variance_scale_r2', float('nan')):8.4f} "
                  f"{(row.get('recovery_variance_scale_R2') if row.get('recovery_variance_scale_R2') is not None else float('nan')):8.4f}")
    (OUT / "build_e_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT/'build_e_summary.json'}")


main()
