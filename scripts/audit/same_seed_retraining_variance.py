"""How much does a fixed-seed run move when you train it again? It depends on which epoch you read.

WHY THIS EXISTS. The project had measured SEED-TO-SEED spread (0.083 to 0.091 R2) and never RUN-TO-RUN
variance at a fixed seed. The planted-signal control produced the pair that answers it for free: its
CONTROL arm is the deployed canonical run's seed, tensors and config, trained a second time. Reading
that pair also corrected a 0.0217 figure that four documents carried and that matches no artifact in
either arm.

**THE ESTIMAND IS NOT ONE NUMBER, AND CONFLATING THE TWO IS THE POINT.** The checkpoint callback's
best-epoch value is a MAXIMUM over twenty epochs, and a maximum over a noisy trajectory is far more
stable than that trajectory's endpoint. So best-epoch retraining variance and final-epoch retraining
variance are different quantities that happen to be computed from the same two runs, and they differ
here by an order of magnitude. Reporting either alone is a criterion-shopped answer.

**IT DOES NOT COVER THE NESTED ESTIMATOR.** The deployable figure selects its epoch on an inner split,
which is neither column. Nothing here bounds its retraining variance.

**n IS ONE RETRAINED PAIR PER FOLD.** These are differences, not standard deviations. No interval.

Reads checkpoints and per-fold summaries only. No GPU, no training, no model loaded.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DEPLOYED = ROOT / "outputs/canonical/p5_canonical_seed42"
CONTROL = ROOT / "outputs/planted/CONTROL"
OUT = ROOT / "outputs/canonical/interpretability/same_seed_retraining_variance.json"
CKPT = re.compile(r"^best-(\d+)-([0-9.]+)\.ckpt$")


def read_arm(root: Path, folds: int) -> dict[int, dict]:
    """Best-epoch value from the checkpoint the callback kept, final-epoch value from the summary."""
    out = {}
    for f in range(folds):
        ck = sorted((root / f"fold{f}" / "checkpoints").glob("best-*.ckpt"))
        # EXACTLY ONE best checkpoint, or the comparison is against an arbitrary member of a set.
        # A superseded intermediate checkpoint left beside the final one is how the 0.0217 figure
        # this script corrects was produced in the first place.
        if len(ck) != 1:
            raise SystemExit(f"{root.name} fold{f}: expected 1 best-*.ckpt, found {len(ck)}: "
                             f"{[p.name for p in ck]}")
        m = CKPT.match(ck[0].name)
        if not m:
            raise SystemExit(f"{root.name} fold{f}: cannot parse epoch and R2 from {ck[0].name!r}")
        summary = json.loads((root / f"fold{f}" / "summary.json").read_text())
        out[f] = {"best_epoch": int(m.group(1)), "best_r2": float(m.group(2)),
                  "final_r2": float(summary["val_results"][0]["val/r2"]),
                  "config": summary.get("config"), "max_epochs": summary.get("max_epochs"),
                  "ckpt": ck[0].name}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deployed", type=Path, default=DEPLOYED,
                    help="the reference run's output root (default: the canonical seed-42 run)")
    ap.add_argument("--retrained", type=Path, default=CONTROL,
                    help="a second run of the SAME seed, tensors and config (default: the planted "
                         "control arm)")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    a, b = read_arm(args.deployed, args.folds), read_arm(args.retrained, args.folds)

    # SAME SEED MEANS SAME CONFIG. Comparing two runs that differ in config measures the config.
    for f in range(args.folds):
        if (a[f]["config"], a[f]["max_epochs"]) != (b[f]["config"], b[f]["max_epochs"]):
            raise SystemExit(f"fold{f}: configs differ, {a[f]['config']}@{a[f]['max_epochs']} vs "
                             f"{b[f]['config']}@{b[f]['max_epochs']}; this is not a retraining pair.")

    db = [abs(a[f]["best_r2"] - b[f]["best_r2"]) for f in range(args.folds)]
    df = [abs(a[f]["final_r2"] - b[f]["final_r2"]) for f in range(args.folds)]
    same_epoch = sum(a[f]["best_epoch"] == b[f]["best_epoch"] for f in range(args.folds))

    print(f"{'fold':<6}{'best ref':>10}{'ep':>4}{'best re':>10}{'ep':>4}{'|d|':>9}"
          f"{'final ref':>12}{'final re':>11}{'|d|':>9}")
    for f in range(args.folds):
        print(f"fold{f}{a[f]['best_r2']:>10.4f}{a[f]['best_epoch']:>4}"
              f"{b[f]['best_r2']:>10.4f}{b[f]['best_epoch']:>4}{db[f]:>9.4f}"
              f"{a[f]['final_r2']:>12.4f}{b[f]['final_r2']:>11.4f}{df[f]:>9.4f}")
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    print(f"\n  best-epoch   max {max(db):.4f}  mean {mean(db):.4f}   "
          f"same epoch chosen in {same_epoch}/{args.folds} folds")
    print(f"  final-epoch  max {max(df):.4f}  mean {mean(df):.4f}")
    print(f"  ratio of maxima: {max(df)/max(db):.1f}x")
    print(f"\n  5-fold mean best-epoch  reference {mean([a[f]['best_r2'] for f in range(args.folds)]):.4f}"
          f"   retrained {mean([b[f]['best_r2'] for f in range(args.folds)]):.4f}")
    print(f"  5-fold mean final-epoch reference {mean([a[f]['final_r2'] for f in range(args.folds)]):.4f}"
          f"   retrained {mean([b[f]['final_r2'] for f in range(args.folds)]):.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "reference_root": str(args.deployed), "retrained_root": str(args.retrained),
        "n_folds": args.folds, "per_fold": {str(f): {"reference": a[f], "retrained": b[f],
                                                     "best_abs_delta": db[f],
                                                     "final_abs_delta": df[f]}
                                            for f in range(args.folds)},
        "best_epoch": {"max_abs_delta": max(db), "mean_abs_delta": mean(db),
                       "same_epoch_chosen_in": same_epoch,
                       "mean_r2_reference": mean([a[f]["best_r2"] for f in range(args.folds)]),
                       "mean_r2_retrained": mean([b[f]["best_r2"] for f in range(args.folds)])},
        "final_epoch": {"max_abs_delta": max(df), "mean_abs_delta": mean(df),
                        "mean_r2_reference": mean([a[f]["final_r2"] for f in range(args.folds)]),
                        "mean_r2_retrained": mean([b[f]["final_r2"] for f in range(args.folds)])},
        "estimand": ("Absolute per-fold difference in validation R2 between two runs sharing seed, "
                     "tensors and config, read at the checkpoint callback's best epoch and at the "
                     "final epoch. These are two different quantities from the same pair of runs."),
        "bounds": ("One retrained pair per fold, so these are differences and not standard "
                   "deviations; no interval follows from them. The nested deployable estimator "
                   "selects its epoch on an inner split and is neither column, so nothing here "
                   "bounds its retraining variance. Seed-to-seed spread (0.083 to 0.091) is a "
                   "different quantity again and is not comparable cell-for-cell."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
