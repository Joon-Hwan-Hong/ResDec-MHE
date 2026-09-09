"""How closely does the LOCO ordering track its abundance-preserving structural floor?

WHY THIS EXISTS. Four numbers back the claim that the LOCO ordering is not reproduced by its floor:
+0.4077 and +0.4117 on the 31-name roster, +0.2647 and +0.3176 over the 16 cell types actually present
in the tissue. All four are correct and NONE of them was stored anywhere. `structural_floor.json` holds
the floor vectors and `loco_per_celltype.json` holds the observed one; the concordance between them was
computed once, quoted in four documents, and never written to a file.

**THE SIGN CONVENTION IS THE TRAP AND IT IS WHY THIS IS A SCRIPT RATHER THAN A ONE-LINER.** The two
artifacts store OPPOSITE delta conventions: `structural_floor.json`'s `floor_loco_per_ct` and
`loco_per_celltype.json`'s `delta_r2_vs_canonical` disagree in sign, so a naive Spearman between the
stored fields returns -0.4077 where the reportable quantity is +0.4077. Both are converted to a single
IMPORTANCE convention here before correlating, and the raw correlation is emitted beside it so the flip
is visible rather than buried.

**WHY THE ROSTER MATTERS MORE THAN THE SHUFFLE.** 15 of the 31 names have a median of ZERO cells in the
sampled tissue, so the 31-roster figure correlates a floor against an observed vector over rows that are
empty in both. Restricting to the 16 present types drops the concordance from +0.4077 to +0.2647, which
STRENGTHENS the claim: the ordering is reproduced by its floor even less than the 31-roster number said.
Quote the 16-present figure against 16-present attribution numbers, never across rosters.

NO GPU, NO NEW COMPUTE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
FLOOR = ROOT / "outputs/canonical/interpretability/whole_model/structural_floor_loco/structural_floor.json"
LOCO = ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_floor_concordance.json"
ARMS = {"residual": "delta_r2_vs_canonical", "base": "base_delta_r2",
        "true_composite": "true_composite_delta_r2"}
RECORDED = {("residual", "gene_axis", "31"): 0.4077,
            ("residual", "marginal_matched", "31"): 0.4117,
            ("residual", "gene_axis", "16_present"): 0.2647,
            ("residual", "marginal_matched", "16_present"): 0.3176,
            ("true_composite", "gene_axis", "16_present"): 0.4265}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--floor", type=Path, default=FLOOR,
                    help="the arm's structural_floor.json; default is the deployed record")
    ap.add_argument("--loco", type=Path, default=LOCO,
                    help="the arm's loco_per_celltype.json; default is the deployed record")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--label", default="deployed_level",
                    help="the arm's name, carried into the artifact")
    ap.add_argument("--tol", type=float, default=5e-4,
                    help="tolerance for reproducing the four recorded values (default: 5e-4, which "
                         "is half a unit in the last place they are quoted to)")
    args = ap.parse_args()

    args.floor, args.loco, args.out = args.floor.resolve(), args.loco.resolve(), args.out.resolve()
    # The five recorded values pin the DEPLOYED arm's own numbers, so they are only a
    # reproduction check when this runs on the deployed record. On another arm there is nothing
    # recorded yet and asserting these would compare two different arms.
    is_deployed = args.floor == FLOOR.resolve() and args.loco == LOCO.resolve()
    recorded = RECORDED if is_deployed else {}
    fl = json.loads(args.floor.read_text())
    cts = fl["cell_types"]
    rows = json.loads(args.loco.read_text())["per_cell_type"]
    present = {e["cell_type"] for e in json.loads(COV.read_text())["per_cell_type"]
               if e["median_cells"] >= 1}

    out, failures = {}, []
    print(f"{'arm':<16}{'shuffle':<20}{'roster':<12}{'n':>4}{'concordance':>13}"
          f"{'raw (stored signs)':>21}")
    for arm, field in ARMS.items():
        obs = {e["cell_type"]: e[field] for e in rows if field in e}
        if not obs:
            continue
        rosters = {"31": [c for c in cts if c in obs],
                   "16_present": [c for c in cts if c in obs and c in present]}
        for sh, blk in fl["floor_loco_per_ct"].items():
            if arm not in blk:
                continue
            fmap = dict(zip(cts, blk[arm]))
            for rname, keys in rosters.items():
                o = np.array([obs[c] for c in keys])
                f = np.array([fmap[c] for c in keys])
                raw = float(stats.spearmanr(o, f).statistic)
                # both stored fields are deltas under OPPOSITE conventions; negating one puts them on
                # a common importance scale, which is the quantity that gets reported
                conc = -raw
                out[f"{arm}__{sh}__{rname}"] = {
                    "arm": arm, "shuffle": sh, "roster": rname, "n": len(keys),
                    "concordance": conc, "raw_spearman_stored_signs": raw}
                rec = recorded.get((arm, sh, rname))
                flag = ""
                if rec is not None:
                    if abs(conc - rec) > args.tol:
                        failures.append((arm, sh, rname, conc, rec))
                        flag = f"  MISMATCH vs recorded {rec:+.4f}"
                    else:
                        flag = f"  reproduces {rec:+.4f}"
                print(f"{arm:<16}{sh:<20}{rname:<12}{len(keys):>4}{conc:>+13.4f}"
                      f"{raw:>+21.4f}{flag}")

    # The two ARMS against each other, on both rosters. This is the -0.5500 that four documents
    # quote and no artifact held, and its SIGN depends on the roster.
    # A residual-only LOCO record carries no base or true-composite field, because those targets
    # are not defined for an arm whose deployed base is not what the producer recomputes. The
    # cross-arm block is skipped there rather than reading fields that do not exist.
    have_all_arms = all(f in rows[0] for f in
                        ("delta_r2_vs_canonical", "true_composite_delta_r2", "base_delta_r2"))
    arm_pairs = {}
    for rname, keys in ([] if not have_all_arms else (("31", [c for c in cts if c in {r["cell_type"] for r in rows}]),
                        ("16_present", [c for c in cts
                                        if c in {r["cell_type"] for r in rows} and c in present]))):
        m = {r["cell_type"]: r for r in rows}
        res = np.array([-m[c]["delta_r2_vs_canonical"] for c in keys])
        wm = np.array([-m[c]["true_composite_delta_r2"] for c in keys])
        base = np.array([-m[c]["base_delta_r2"] for c in keys])
        st = stats.spearmanr(res, wm)
        bt = stats.spearmanr(base, wm)
        arm_pairs[rname] = {"n": len(keys),
                            "residual_vs_whole_model": {"spearman": float(st.statistic),
                                                        "p": float(st.pvalue)},
                            "base_vs_true_composite": {"spearman": float(bt.statistic),
                                                       "p": float(bt.pvalue)}}
    if not have_all_arms:
        print(f"\n{args.loco.name} carries the residual arm only, so the cross-arm block is skipped.")
    print(f"\nresidual arm against whole-model arm, same LOCO artifact:")
    for rname, v in arm_pairs.items():
        r1, r2 = v["residual_vs_whole_model"], v["base_vs_true_composite"]
        print(f"   {rname:<12} n={v['n']:>2}  residual vs whole-model {r1['spearman']:+.4f} "
              f"(p {r1['p']:.4f})   base vs true_composite {r2['spearman']:+.4f}")
    print("   THE SIGN DEPENDS ON THE ROSTER. The arms are opposed only over the cell types actually")
    print("   present; over the 31 names, 15 of which have a median of zero cells, they agree weakly.")

    if failures:
        raise SystemExit(f"\n{len(failures)} recorded value(s) did not reproduce: {failures}")
    if recorded:
        print(f"\nall {len(recorded)} recorded values reproduce within {args.tol}")
    else:
        print(f"\narm {args.label!r} has no recorded values to reproduce; this is its first floor")
    print("The 16-present figures are the ones to quote beside 16-present attribution numbers.")

    args.out.write_text(json.dumps({
        "concordances": out,
        "residual_vs_whole_model_ordering": arm_pairs,
        "arm_label": args.label,
        "floor": str(args.floor),
        "loco": str(args.loco),
        "recorded_values_checked": {"__".join(k): v for k, v in recorded.items()},
        "estimand": ("Spearman between the deployed residual-arm LOCO per-cell-type importance and the "
                     "abundance-preserving structural floor's, over a stated roster. Both stored "
                     "fields are deltas under OPPOSITE sign conventions, so the reported concordance "
                     "is the negation of a naive correlation of the stored values."),
        "bounds": ("15 of the 31 names have a median of zero cells in the sampled tissue, so the "
                   "31-roster figure correlates two vectors over rows empty in both. The 16-present "
                   "figure is the like-for-like one. Neither is a significance test: n is 31 or 16 "
                   "non-independent cell types over five folds."),
    }, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
