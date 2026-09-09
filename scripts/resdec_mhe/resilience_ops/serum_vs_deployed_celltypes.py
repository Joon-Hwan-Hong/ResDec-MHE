"""Does the model read the TISSUE differently when its encoder knows the donor's blood?

THE QUESTION ACCURACY CANNOT ANSWER, AND THE ONE THAT SURVIVES EXP-368. Serum conditioning moved the
deployed arm's accuracy by -0.0024 with an interval spanning zero, so on that scale the two arms are
the same model. They can still rely on different cell types: two arms can predict equally well from
different tissue. This runs the DEPLOYED occlusion on both and compares the orderings, which asks the
blood-to-brain question inside the instrument every cell-type claim in the manuscript comes from.

THE FLOOR IS THE ARM'S OWN RETRAIN, NOT ZERO. Two orderings of this instrument disagree substantially
even when nothing about the model changed: the deployed arm's residual LOCO agrees with itself across
five independently trained models at Spearman +0.3415 over the 16 present cell types (EXP-269), and
its donor-bootstrap figure within one model is +0.5735 (EXP-256). The serum arm differs from the
deployed one in the training draw AND the conditioning, so +0.3415 is the like-for-like comparator
and an agreement near it means the conditioning changed nothing readable.

READ THE PRESENT ROSTER. "31 cell types" is 16 present plus 15 whose median donor has zero cells;
both arms sit near zero on the absent ones and rank together for want of anything to rank.

AND CARRY EXP-369'S WARNING. Two ARBITRARY splits of this cohort already order the 16 present cell
types at about +0.90 on a Wasserstein statistic. That floor is for a different statistic than this
one, so it does not transfer numerically, but it is the reason an agreement here is reported against
a measured floor rather than against zero.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/serum_vs_deployed_celltypes.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.decline_vs_level_celltypes import (  # noqa: E402
    LEVEL_ACROSS_SEED, agreement, load, median_zero_cell_types, topk_overlap,
)

SERUM = _ROOT / "outputs/canonical/serum_film/interpretability/loco/loco_per_celltype.json"
DEPLOYED = _ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
OUT = _ROOT / "outputs/canonical/serum_vs_deployed_celltypes.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serum", type=Path, default=SERUM)
    ap.add_argument("--deployed", type=Path, default=DEPLOYED)
    ap.add_argument("--field", default="delta_r2_vs_canonical")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out = args.out.resolve()

    s, d = load(args.serum, args.field), load(args.deployed, args.field)
    shared = sorted(set(s) & set(d))
    present = [c for c in shared if c not in median_zero_cell_types()]

    rows = {
        "present_16": agreement(present, s, d, "present|serum_vs_deployed"),
        "all_31": agreement(shared, s, d, "all31|serum_vs_deployed"),
    }
    topk = [topk_overlap(present, s, d, k) for k in (3, 5)]
    order_s = sorted(present, key=lambda c: s[c])
    order_d = sorted(present, key=lambda c: d[c])

    report = {
        "question": "does conditioning the encoder on ante-mortem serum change which cell types the "
                    "model relies on, given that it did not change what the model predicts",
        "why_it_is_worth_asking": "EXP-368 measured the accuracy difference at -0.0024 with an "
                                  "interval spanning zero, so the two arms are the same model on "
                                  "that scale; two arms can predict equally well from different "
                                  "tissue",
        "arm": "residual LOCO in both, the deployed behaviour and the arm behind every ordering "
               "claim in the Results",
        "READ_AGAINST_THE_FLOOR": (
            f"the deployed arm agrees with ITSELF across five independently trained models at "
            f"{LEVEL_ACROSS_SEED:+.4f} over these 16 cell types (EXP-269). The serum arm differs in "
            f"the training draw as well as the conditioning, so an agreement near that value means "
            f"the conditioning changed nothing this instrument can read."),
        "agreement": rows,
        "topk_overlap": topk,
        "deployed_across_seed_floor": LEVEL_ACROSS_SEED,
        "n_present": len(present),
        "most_relied_on_by_serum_arm": order_s[:5],
        "most_relied_on_by_deployed": order_d[:5],
        "per_cell_type_present_roster": [
            {"cell_type": c, "deployed_delta": round(d[c], 6), "serum_delta": round(s[c], 6),
             "deployed_rank": order_d.index(c) + 1, "serum_rank": order_s.index(c) + 1}
            for c in present],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for name, e in rows.items():
        print(f"{name:11s} n {e['n_cell_types']:2d}: Spearman {e['spearman']:+.4f} "
              f"CI [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}], p {e['p']:.4g}")
    print(f"\ndeployed arm's own across-seed floor: {LEVEL_ACROSS_SEED:+.4f} (EXP-269)")
    for e in topk:
        print(f"  top-{e['k']}: {e['overlap']} of {e['k']} shared (chance {e['chance']:.2f}, "
              f"P>= {e['p_at_least_this_many']:.4f}) {e['shared']}")
    print(f"\n{'cell type':44s} {'deployed':>10s} {'serum':>10s} {'dep rk':>7s} {'ser rk':>7s}")
    for r in sorted(report["per_cell_type_present_roster"], key=lambda r: r["deployed_rank"]):
        print(f"{r['cell_type']:44s} {r['deployed_delta']:10.5f} {r['serum_delta']:10.5f} "
              f"{r['deployed_rank']:7d} {r['serum_rank']:7d}")
    print(f"\n[WROTE] {args.out}")


if __name__ == "__main__":
    main()
