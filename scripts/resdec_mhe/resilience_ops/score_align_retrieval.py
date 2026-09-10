"""Did the alignment objective train? The five per-fold readouts, pooled, arm against control.

THIS IS THE GATE AND NOT A RESULT. If a held-out donor's tissue projection cannot find their own
ante-mortem blood among the candidates, the objective did not train and nothing this arm produces
says anything about blood, whatever the accuracy delta reads. That is the failure this arm exists
to avoid repeating: a blood-supervised head once sat at 0.980 of a fresh initialisation while its
arm-minus-control null was being written up as a fact about blood.

WHY A PRODUCER RATHER THAN A LINE IN A REPORT. Each fold writes its own retrieval artifact during
training. Reading five of them by hand into a sentence gives a number with no source, which cannot
be re-derived, differenced against the control, or checked against the permutation null that was in
force when it was computed. This reads the artifacts and writes one.

TWO READOUTS PER RUN, AND THEY DIFFER ONLY FOR THE CONTROL. The trained pairing is whatever blood
that run was trained to match; the true pairing is the donor's own. For the arm they are the same
numbers by construction. For the permuted control the first asks whether it learned the false
mapping it was given and the second is the one that must sit at chance.

POOLING IS BY STOUFFER OVER THE PER-FOLD PERMUTATION NULLS, not by averaging accuracies against a
single chance value. Each fold has its own covered donors, its own candidate count and therefore
its own chance, and partial coverage is the sample rather than a defect to average away.

RUN: ./py scripts/resdec_mhe/resilience_ops/score_align_retrieval.py \
       --arm outputs/canonical/stacked_key_align/p5_seed42 \
       --control outputs/canonical/stacked_key_align_permuted/p5_seed42 \
       --out outputs/canonical/align_retrieval_seed42.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps


def read_fold(root: Path, fold: int) -> dict:
    p = root / f"fold{fold}" / "align_retrieval_final.json"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing. It is written by the training run itself at every validation epoch, "
            f"so its absence means that fold did not finish a validation pass rather than that the "
            f"readout was skipped.")
    return json.loads(p.read_text())


def arm_rows(root: Path, folds: list[int]) -> tuple[list[dict], dict]:
    rows = []
    meta: dict = {}
    for f in folds:
        d = read_fold(root, f)
        true, trained = d["retrieval_true_pairing"], d["retrieval_trained_pairing"]
        z = ((true["top1_in_candidate_set"] - true["null_mean_in_candidate_set"])
             / true["null_sd_in_candidate_set"]
             if true["null_sd_in_candidate_set"] > 0 else float("nan"))
        rows.append({
            "fold": f,
            "epoch_read": int(d["epoch"]),
            "n_covered_heldout": int(true["n_covered_donors"]),
            "n_candidates": int(true["n_candidates"]),
            "chance": round(true["chance_in_candidate_set"], 4),
            "top1_true_pairing": round(true["top1_in_candidate_set"], 4),
            "top1_trained_pairing": round(trained["top1_in_candidate_set"], 4),
            "null_mean": round(true["null_mean_in_candidate_set"], 4),
            "null_sd": round(true["null_sd_in_candidate_set"], 4),
            "p_permutation": true["p_vs_permuted_pairing"],
            "z_over_null": round(z, 4),
            "percentile_rank": round(true["mean_percentile_rank"], 4),
            "top1_whole_fold": round(true["top1_whole_fold"], 4),
            "chance_whole_fold": round(true["chance_whole_fold"], 4),
            "drift_g_t": round(d["final_epoch"].get("drift_g_t", float("nan")), 4),
            "drift_g_b": round(d["final_epoch"].get("drift_g_b", float("nan")), 4),
        })
        meta = {"arm": d["arm"], "objective": d["objective"], "permutation": d["permutation"]}
    return rows, meta


def pooled(rows: list[dict]) -> dict:
    z = np.array([r["z_over_null"] for r in rows], float)
    stouffer = float(np.nansum(z) / np.sqrt(np.isfinite(z).sum()))
    return {
        "mean_top1_true_pairing": round(float(np.mean([r["top1_true_pairing"] for r in rows])), 4),
        "mean_chance": round(float(np.mean([r["chance"] for r in rows])), 4),
        "mean_gap_over_chance": round(float(np.mean(
            [r["top1_true_pairing"] - r["chance"] for r in rows])), 4),
        "n_folds_above_chance": int(sum(r["top1_true_pairing"] > r["chance"] for r in rows)),
        "n_folds": len(rows),
        "stouffer_z_over_the_per_fold_nulls": round(stouffer, 4),
        "stouffer_p_one_sided": float(sps.norm.sf(stouffer)),
        "mean_percentile_rank": round(float(np.mean([r["percentile_rank"] for r in rows])), 4),
        "total_covered_heldout_donors": int(sum(r["n_covered_heldout"] for r in rows)),
        "mean_drift_g_t": round(float(np.mean([r["drift_g_t"] for r in rows])), 4),
        "mean_drift_g_b": round(float(np.mean([r["drift_g_b"] for r in rows])), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--control", type=Path, default=None,
                    help="the permuted-pairing run at the matched seed. Optional, because the "
                         "arm's own permutation null already gates it; the control says whether a "
                         "run given a false pairing reaches the same place.")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows, meta = arm_rows(args.arm, args.folds)
    report = {
        "what": "out-of-fold retrieval of a donor's own ante-mortem blood by their tissue "
                "projection: the positive control that gates every other reading of this arm",
        "how_to_read_it": "at chance the objective did not train, and pre-registered outcome A "
                          "applies: report that and stop, because nothing about blood follows. "
                          "The drift figures separate an objective that never moved from one that "
                          "moved and still cannot retrieve.",
        "arm_dir": str(args.arm),
        "arm": meta.get("arm"),
        "objective": meta.get("objective"),
        "permutation": meta.get("permutation"),
        "per_fold": rows,
        "pooled": pooled(rows),
    }
    if args.control is not None:
        c_rows, c_meta = arm_rows(args.control, args.folds)
        deltas = [round(a["top1_true_pairing"] - b["top1_true_pairing"], 4)
                  for a, b in zip(rows, c_rows)]
        report["control_dir"] = str(args.control)
        report["control_permutation"] = c_meta.get("permutation")
        report["control_per_fold"] = c_rows
        report["control_pooled"] = pooled(c_rows)
        report["arm_minus_control"] = {
            "statistic": "top-1 retrieval of the donor's OWN blood, per fold",
            "per_fold": deltas,
            "mean": round(float(np.mean(deltas)), 4),
            "n_folds_arm_higher": int(sum(d > 0 for d in deltas)),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"{'fold':>5}{'n_cov':>7}{'k':>4}{'chance':>8}{'top1':>8}{'null':>8}{'sd':>7}"
          f"{'z':>7}{'p':>8}{'drift_gt':>10}{'drift_gb':>10}")
    for r in rows:
        print(f"{r['fold']:>5}{r['n_covered_heldout']:>7}{r['n_candidates']:>4}"
              f"{r['chance']:>8.4f}{r['top1_true_pairing']:>8.4f}{r['null_mean']:>8.4f}"
              f"{r['null_sd']:>7.4f}{r['z_over_null']:>7.2f}{r['p_permutation']:>8.4f}"
              f"{r['drift_g_t']:>10.4f}{r['drift_g_b']:>10.4f}")
    a = report["pooled"]
    print(f"\npooled: top-1 {a['mean_top1_true_pairing']:.4f} against a chance of "
          f"{a['mean_chance']:.4f} (gap {a['mean_gap_over_chance']:+.4f}), above chance in "
          f"{a['n_folds_above_chance']} of {a['n_folds']} folds, Stouffer z "
          f"{a['stouffer_z_over_the_per_fold_nulls']:+.3f} p {a['stouffer_p_one_sided']:.5f}, "
          f"mean percentile rank {a['mean_percentile_rank']:.4f} over "
          f"{a['total_covered_heldout_donors']} covered held-out donor-folds")
    if args.control is not None:
        c = report["control_pooled"]
        d = report["arm_minus_control"]
        print(f"control: top-1 {c['mean_top1_true_pairing']:.4f} against "
              f"{c['mean_chance']:.4f}, Stouffer z "
              f"{c['stouffer_z_over_the_per_fold_nulls']:+.3f}")
        print(f"arm minus control: {d['mean']:+.4f}, arm higher in {d['n_folds_arm_higher']} of "
              f"{len(d['per_fold'])} folds")
    print(f"\n[WROTE] {args.out}")


if __name__ == "__main__":
    main()
