"""Do the cell types that carry DECLINE differ from the ones that carry LEVEL?

THE QUESTION THE MANUSCRIPT'S FIRST SENTENCE POSES, ASKED OF A PHENOTYPE IT HAS NEVER BEEN ASKED OF.
Every cell-type claim in the paper, the SST/NPY/NOS1 population included, comes from a model trained
on cognition AT ONE INSTANT. `panel_slope_cogn_global` is the same architecture on the same folds
trained on the RATE a donor's cognition fell, and slope-versus-level is Spearman +0.726, so 47 percent
of the rank variance is a different ordering of the same donors. Whether the same cell types carry the
two is open, and it is answerable from two LOCO runs that differ only in the target.

WHAT IS COMPARED, AND WHY IT IS THE RESIDUAL ARM. LOCO writes three targets. `residual` is the
deployed behaviour and the arm behind every ordering claim in the Results; `base` runs the other way
across the roster by construction. Comparing anything but residual-to-residual would compare two
different instruments and call the difference biology.

THE COHORTS ARE NOT THE SAME DONORS AND THAT IS THE MEASUREMENT, NOT A DEFECT. The level arm scores
516 donors, the decline arm the 468 with at least three dated visits, on splits that preserve every
retained donor's fold. A slope does not exist for the other 48 and no engineering creates one. The
per-cell-type quantity is a delta in accuracy within each arm's own cohort, so the ORDERINGS are
comparable even though the levels are not, which is why this reports rank agreement and never a
difference of R2.

THE FLOOR IS MEASURED HERE, NOT QUOTED FROM ANOTHER ARM. A rank agreement between two orderings of
this instrument is low even when the phenotype does not change, so the question is not whether
decline-versus-level is below 1.0 but whether it is below what the SAME phenotype reaches across a
retrain. That floor is computed in this file from the decline arm's own two model seeds, over the same
roster with the same estimator. The level arm's published version of it is +0.3415 over 16 present
cell types across five independently trained models (EXP-269), and the deployed arm's donor-bootstrap
figure is +0.5735 (EXP-256); an earlier version of this file pinned +0.8353, which is the WHOLE-MODEL
arm's number and not this arm's.

AND THE DIFFERENCE IS TESTED DIRECTLY. "The seeds agree and the targets do not" compares two point
estimates and is not a test that they differ. The gap floor-minus-question is therefore resampled over
cell types, both correlations recomputed on each draw, so the interval is on the quantity the claim is
about.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/decline_vs_level_celltypes.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

LEVEL = _ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
_ARM = _ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global/interpretability"
DECLINE = _ARM / "loco/loco_per_celltype.json"
DECLINE_S2 = _ARM / "loco_seed21/loco_per_celltype.json"
OUT = _ROOT / "outputs/canonical/decline_vs_level_celltypes.json"
N_BOOT = 2000
# EXP-269, the level arm's residual LOCO across five independently trained models, 16 present cell
# types. The published comparator for a same-phenotype agreement; this file measures the decline
# arm's own.
LEVEL_ACROSS_SEED = 0.3415
LEVEL_ACROSS_SEED_CHANCE = (-0.0012, 0.2609)
# "31 cell types" is 16 PRESENT plus 15 whose median donor has zero cells. Both arms sit near zero on
# the absent ones, so they rank together for want of anything to rank and the agreement is inflated.
# The present roster is the reading.
PRESENT_ROSTER_SOURCE = _ROOT / "outputs/canonical/interpretability/loco_present_roster_power.json"


def seeded(label: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big"))


def median_zero_cell_types() -> set[str]:
    """The cell types whose median donor carries zero cells, from the project's own measurement."""
    if not PRESENT_ROSTER_SOURCE.exists():
        raise FileNotFoundError(
            f"{PRESENT_ROSTER_SOURCE} is missing; without it the 31-roster agreement cannot be "
            f"separated from the 16-present one, and the 31-roster number is the inflated one")
    return set(json.loads(PRESENT_ROSTER_SOURCE.read_text())["median_zero_cell_types"])


def agreement(cell_types: list[str], a: dict, b: dict, label: str) -> dict:
    """Rank agreement between two orderings over one roster, with a bootstrap interval."""
    x = np.array([a[c] for c in cell_types])
    y = np.array([b[c] for c in cell_types])
    rho = stats.spearmanr(x, y)
    rng = seeded(f"agreement|{label}")
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(cell_types), len(cell_types))
        if len(set(i.tolist())) > 2:
            v = stats.spearmanr(x[i], y[i]).statistic
            if np.isfinite(v):
                draws.append(v)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"comparison": label, "n_cell_types": len(cell_types),
            "spearman": round(float(rho.statistic), 4), "p": float(rho.pvalue),
            "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_boot_usable": len(draws)}


def gap(cell_types: list[str], q_a: dict, q_b: dict, f_a: dict, f_b: dict, label: str) -> dict:
    """Bootstrap the gap between the same-phenotype floor and the cross-target agreement.

    Both correlations are recomputed on each resampled roster, so the interval is on the DIFFERENCE
    rather than on two estimates read against each other.
    """
    qx = np.array([q_a[c] for c in cell_types]); qy = np.array([q_b[c] for c in cell_types])
    fx = np.array([f_a[c] for c in cell_types]); fy = np.array([f_b[c] for c in cell_types])
    obs = stats.spearmanr(fx, fy).statistic - stats.spearmanr(qx, qy).statistic
    rng = seeded(f"gap|{label}")
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(cell_types), len(cell_types))
        if len(set(i.tolist())) > 2:
            v = stats.spearmanr(fx[i], fy[i]).statistic - stats.spearmanr(qx[i], qy[i]).statistic
            if np.isfinite(v):
                draws.append(v)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"what": "same-phenotype-across-seed agreement MINUS decline-versus-level agreement",
            "observed": round(float(obs), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "n_boot_usable": len(draws)}


def topk_overlap(cell_types: list[str], a: dict, b: dict, k: int) -> dict:
    """How many of each ordering's top k the other also puts in its top k, against chance.

    A rank correlation over 16 units is dominated by the middle of the roster, where both arms have
    deltas near zero and nothing to order. EXP-269 read the level arm's cross-seed survival as a
    top-3 overlap for that reason, and this is the same instrument: chance for a k-of-n overlap is
    k*k/n, so the observed count is only informative beside it.
    """
    ta = {c for c in sorted(cell_types, key=lambda c: a[c])[:k]}
    tb = {c for c in sorted(cell_types, key=lambda c: b[c])[:k]}
    n, o = len(cell_types), len(ta & tb)
    hg = stats.hypergeom(n, k, k)
    return {"k": k, "n_roster": n, "overlap": o,
            "chance": round(k * k / n, 4),
            "p_at_least_this_many": round(float(hg.sf(o - 1)), 4),
            "p_at_most_this_many": round(float(hg.cdf(o)), 4),
            "shared": sorted(ta & tb),
            "only_first": sorted(ta - tb), "only_second": sorted(tb - ta)}


def load(path: Path, field: str) -> dict[str, float]:
    """`{cell type: delta}` for one arm, from the residual target."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the LOCO for that arm first")
    rows = json.loads(path.read_text())["per_cell_type"]
    if field not in rows[0]:
        raise KeyError(f"{path} rows carry {sorted(rows[0])}, not {field!r}")
    return {r["cell_type"]: float(r[field]) for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=Path, default=LEVEL)
    ap.add_argument("--decline", type=Path, default=DECLINE)
    ap.add_argument("--decline-seed2", type=Path, default=DECLINE_S2,
                    help="the decline arm's SECOND model seed, which supplies the same-phenotype "
                         "floor this comparison has to be read against")
    ap.add_argument("--field", default="delta_r2_vs_canonical",
                    help="the residual-arm per-cell-type delta all three files carry")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    lev, dec = load(args.level, args.field), load(args.decline, args.field)
    dec2 = load(args.decline_seed2, args.field)
    shared = sorted(set(lev) & set(dec) & set(dec2))
    if len(shared) < 20:
        raise RuntimeError(f"only {len(shared)} cell types in common; the rosters disagree and "
                           f"an ordering comparison over them would not be like for like")
    mz = median_zero_cell_types()
    present = [c for c in shared if c not in mz]

    rows = {
        "present_16": {
            "decline_vs_level": agreement(present, dec, lev, "present|decline_vs_level"),
            "decline_seed42_vs_seed21": agreement(present, dec, dec2, "present|decline_across_seed"),
            "gap": gap(present, dec, lev, dec, dec2, "present"),
            "topk_decline_across_seed": [topk_overlap(present, dec, dec2, k) for k in (3, 5)],
            "topk_decline_vs_level": [topk_overlap(present, dec, lev, k) for k in (3, 5)],
        },
        "all_31": {
            "decline_vs_level": agreement(shared, dec, lev, "all31|decline_vs_level"),
            "decline_seed42_vs_seed21": agreement(shared, dec, dec2, "all31|decline_across_seed"),
            "gap": gap(shared, dec, lev, dec, dec2, "all31"),
        },
    }

    order_l = sorted(present, key=lambda c: lev[c])
    order_d = sorted(present, key=lambda c: dec[c])
    order_d2 = sorted(present, key=lambda c: dec2[c])
    report = {
        "question": "Do the cell types the DECLINE prediction relies on differ from the ones the "
                    "LEVEL prediction relies on?",
        "why_it_matters": "every cell-type claim in the manuscript comes from a model trained on "
                          "cognition at one instant, and slope-versus-level is Spearman +0.726, so "
                          "47 percent of the rank variance is a different ordering of the donors",
        "arm": "residual LOCO in all three, the deployed behaviour; base LOCO runs the other way "
               "across the roster by construction and comparing across the two would compare "
               "instruments",
        "cohorts_differ_and_that_is_the_sample": "level scores 516 donors, decline the 468 with at "
                                                 "least three dated visits, folds preserved; the "
                                                 "quantity compared is each arm's ordering within "
                                                 "its own cohort, never a difference of R2",
        "READ_THE_PRESENT_ROSTER": "the 31 roster is 16 present cell types plus 15 whose median "
                                   "donor has zero cells; both arms sit near zero on the absent "
                                   "ones and rank together for want of anything to rank, which "
                                   "INFLATES the agreement. present_16 is the reading.",
        "READ_AGAINST_THE_FLOOR": "decline_seed42_vs_seed21 is the SAME phenotype through the SAME "
                                  "instrument across a retrain, so it is what agreement this "
                                  "measurement reaches when nothing about the target changed. The "
                                  "reportable quantity is the gap between it and decline_vs_level, "
                                  "with an interval on the gap itself.",
        "agreement": rows,
        "n_cell_types": len(shared),
        "n_present": len(present),
        "median_zero_cell_types": sorted(mz),
        "published_comparators": {
            "level_arm_across_five_seeds_16_present": LEVEL_ACROSS_SEED,
            "level_arm_across_seed_chance_band": {"mean": LEVEL_ACROSS_SEED_CHANCE[0],
                                                  "sd": LEVEL_ACROSS_SEED_CHANCE[1],
                                                  "source": "EXP-269, random 16-item orderings"},
            "note": "the level arm's own across-seed agreement, for scale; this file measures the "
                    "decline arm's directly rather than borrowing it",
        },
        "most_relied_on_by_decline_seed42": order_d[:5],
        "most_relied_on_by_decline_seed21": order_d2[:5],
        "most_relied_on_by_level": order_l[:5],
        "per_cell_type_present_roster": [
            {"cell_type": c, "level_delta": round(lev[c], 6),
             "decline_delta": round(dec[c], 6), "decline_seed21_delta": round(dec2[c], 6),
             "level_rank": order_l.index(c) + 1, "decline_rank": order_d.index(c) + 1,
             "decline_seed21_rank": order_d2.index(c) + 1}
            for c in present],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for roster in ("present_16", "all_31"):
        r = rows[roster]
        print(f"\n{roster} (n {r['decline_vs_level']['n_cell_types']}):")
        for k in ("decline_vs_level", "decline_seed42_vs_seed21"):
            e = r[k]
            print(f"  {k:28s} Spearman {e['spearman']:+.4f} "
                  f"CI [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}], p {e['p']:.4g}")
        g = r["gap"]
        print(f"  {'floor MINUS question':28s} {g['observed']:+.4f} "
              f"CI [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}], excludes zero: {g['excludes_zero']}")
    print("\ntop-k survival on the present roster (the middle of a 16-unit ordering carries deltas "
          "near zero in both arms, so a rank correlation is dominated by it):")
    for tag in ("topk_decline_across_seed", "topk_decline_vs_level"):
        for e in rows["present_16"][tag]:
            print(f"  {tag:28s} k {e['k']}: {e['overlap']} of {e['k']} shared "
                  f"(chance {e['chance']:.2f}, P>= {e['p_at_least_this_many']:.4f}, "
                  f"P<= {e['p_at_most_this_many']:.4f}) {e['shared']}")
    print(f"\nPRESENT ROSTER is the reading; all_31 is inflated by 15 median-zero cell types.")
    print(f"Level arm's own across-seed agreement for scale: {LEVEL_ACROSS_SEED:+.4f} (EXP-269).")
    print(f"\n{'cell type':44s} {'level':>9s} {'dec s42':>9s} {'dec s21':>9s} "
          f"{'lvl rk':>7s} {'d42 rk':>7s} {'d21 rk':>7s}")
    for r in sorted(report["per_cell_type_present_roster"], key=lambda r: r["decline_rank"]):
        print(f"{r['cell_type']:44s} {r['level_delta']:9.5f} {r['decline_delta']:9.5f} "
              f"{r['decline_seed21_delta']:9.5f} {r['level_rank']:7d} {r['decline_rank']:7d} "
              f"{r['decline_seed21_rank']:7d}")
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
