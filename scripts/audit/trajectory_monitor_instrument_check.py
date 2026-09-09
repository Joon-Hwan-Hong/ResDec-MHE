"""Which metric can the trajectory arm's stopping rule actually be run on?

THE QUESTION IS ABOUT NOISE, NOT ABOUT WHICH METRIC IS RIGHT IN PRINCIPLE. The rate competes for
0.1599 of the visit variance where the level holds 0.6989, so a metric over the raw visits is about
four fifths a level metric and stopping on it leaves the rate output an auxiliary head under the main
task's stopping rule. The within-donor metric fixes that by construction: it is a function of the
rate output alone. What it cannot fix by construction is being too noisy epoch to epoch to stop on.

So this measures, on ONE fold run for the full epoch budget with no early stopping and every epoch
saved, how much each candidate metric moves between consecutive epochs. It reports:

  * the epoch-to-epoch standard deviation of the metric itself, and of its first difference, which
    is the quantity a patience-based rule is actually reading;
  * the range, so the swing is visible next to the spread;
  * the best epoch under each candidate rule, and whether they agree.

READ THE ANSWER AS A CHOICE BETWEEN STOPPING RULES, NOT AS A RESULT. One fold at one seed says what
the instrument does; it says nothing about the arm.

RUN: ./py scripts/audit/trajectory_monitor_instrument_check.py --metrics <fold0>/csv_logs/metrics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES = [
    ("val/r2", "the deployed level reading, dominated by the level by construction"),
    ("val/r2_visit", "the plain per-visit R2, about four fifths a level metric"),
    ("val/r2_within_donor", "a function of the RATE output alone; the proposed monitor"),
    ("val/r2_rate", "the rate output against the deployed decline target, on its own donors"),
    ("val/pearson_rate", "the same, as a correlation, which is scale-free"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, required=True,
                    help="Lightning CSVLogger metrics.csv from a single fold.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.metrics)
    present = [c for c, _ in CANDIDATES if c in df.columns]
    if not present:
        raise SystemExit(f"none of {[c for c, _ in CANDIDATES]} is in {args.metrics}")
    per_epoch = df.groupby("epoch")[present].max().dropna(how="all")

    report: dict = {
        "question": "which candidate metric is stable enough epoch to epoch to stop the "
                    "trajectory arm on",
        "source": str(args.metrics),
        "n_epochs": int(len(per_epoch)),
        "how_to_read_it": "sd_of_first_difference is what a patience rule reads. A metric whose "
                          "first difference is large against its own range needs a wider patience "
                          "or no online stopping rule at all, and never a substitution of a "
                          "level-dominated metric.",
        "metrics": [],
    }
    for name, what in CANDIDATES:
        if name not in per_epoch.columns:
            continue
        v = per_epoch[name].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        d = np.diff(v)
        best = int(np.nanargmax(per_epoch[name].to_numpy(dtype=float)))
        report["metrics"].append({
            "metric": name,
            "what_it_is": what,
            "mean": round(float(v.mean()), 4),
            "sd_across_epochs": round(float(v.std(ddof=1)), 4),
            "sd_of_first_difference": round(float(d.std(ddof=1)), 4),
            "range": [round(float(v.min()), 4), round(float(v.max()), 4)],
            "span": round(float(v.max() - v.min()), 4),
            # A metric whose epoch-to-epoch step is a large fraction of its whole span cannot
            # separate a real improvement from its own noise at patience 1.
            "step_over_span": round(float(d.std(ddof=1) / max(v.max() - v.min(), 1e-9)), 3),
            "best_epoch": int(per_epoch.index[best]),
        })

    chosen = {m["metric"]: m["best_epoch"] for m in report["metrics"]}
    report["best_epoch_by_rule"] = chosen
    report["the_rules_agree"] = len(set(chosen.values())) == 1

    print(json.dumps(report, indent=1))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[WROTE] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
