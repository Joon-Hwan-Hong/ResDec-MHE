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

WHAT WOULD MAKE A DIFFERENCE REAL RATHER THAN NOISE. Two things are reported beside the correlation
and neither is optional. A rank correlation between two 31-length orderings is unstable, so its
bootstrap interval is given. And the deployed arm has a measured floor: EXP-271 puts its own
bootstrap rank stability at a median Spearman of +0.8353, so two orderings of the SAME phenotype
already disagree that much, and a decline-versus-level agreement must be read against that rather
than against 1.0.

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
DECLINE = (_ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global"
           / "interpretability/loco/loco_per_celltype.json")
OUT = _ROOT / "outputs/canonical/decline_vs_level_celltypes.json"
N_BOOT = 2000
# EXP-271: the deployed arm's own bootstrap rank stability, the floor two orderings of the SAME
# phenotype reach. An agreement below this is not evidence that the phenotypes differ.
SAME_PHENOTYPE_FLOOR = 0.8353
# "31 cell types" is 16 PRESENT plus 15 whose median donor has zero cells. Both arms sit near zero on
# the absent ones, so they rank together for want of anything to rank and the agreement is inflated:
# measured here at +0.4730 over 31 against +0.0971 over the 16. The present roster is the reading.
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


def agreement(cell_types: list[str], lev: dict, dec: dict, label: str) -> dict:
    """Rank agreement between the two orderings over one roster, with a bootstrap interval."""
    a = np.array([lev[c] for c in cell_types])
    b = np.array([dec[c] for c in cell_types])
    rho = stats.spearmanr(a, b)
    rng = seeded(f"agreement|{label}")
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(cell_types), len(cell_types))
        if len(set(i.tolist())) > 2:
            v = stats.spearmanr(a[i], b[i]).statistic
            if np.isfinite(v):
                draws.append(v)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"roster": label, "n_cell_types": len(cell_types),
            "spearman": round(float(rho.statistic), 4), "p": float(rho.pvalue),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_boot_usable": len(draws),
            "clears_the_same_phenotype_floor": bool(hi < SAME_PHENOTYPE_FLOOR)}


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
    ap.add_argument("--field", default="delta_r2_vs_canonical",
                    help="the residual-arm per-cell-type delta both files carry")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    lev, dec = load(args.level, args.field), load(args.decline, args.field)
    shared = sorted(set(lev) & set(dec))
    if len(shared) < 20:
        raise RuntimeError(f"only {len(shared)} cell types in common; the two rosters disagree and "
                           f"an ordering comparison over them would not be like for like")
    mz = median_zero_cell_types()
    present = [c for c in shared if c not in mz]
    full_row = agreement(shared, lev, dec, "all_31")
    pres_row = agreement(present, lev, dec, "present_16")

    order_l = sorted(present, key=lambda c: lev[c])
    order_d = sorted(present, key=lambda c: dec[c])
    report = {
        "question": "Do the cell types the DECLINE prediction relies on differ from the ones the "
                    "LEVEL prediction relies on?",
        "why_it_matters": "every cell-type claim in the manuscript comes from a model trained on "
                          "cognition at one instant, and slope-versus-level is Spearman +0.726, so "
                          "47 percent of the rank variance is a different ordering of the donors",
        "arm": "residual LOCO in both, the deployed behaviour; base LOCO runs the other way across "
               "the roster by construction and comparing across the two would compare instruments",
        "cohorts_differ_and_that_is_the_sample": "level scores 516 donors, decline the 468 with at "
                                                 "least three dated visits, folds preserved; the "
                                                 "quantity compared is each arm's ordering within "
                                                 "its own cohort, never a difference of R2",
        "READ_THE_PRESENT_ROSTER": "the 31 roster is 16 present cell types plus 15 whose median "
                                   "donor has zero cells; both arms sit near zero on the absent "
                                   "ones and rank together for want of anything to rank, which "
                                   "INFLATES the agreement. present_16 is the reading.",
        "agreement": {"present_16": pres_row, "all_31": full_row},
        "n_cell_types": len(shared),
        "n_present": len(present),
        "median_zero_cell_types": sorted(mz),
        "same_phenotype_floor": {
            "value": SAME_PHENOTYPE_FLOOR,
            "source": "EXP-271, the deployed arm's own bootstrap rank-stability median",
            "why": "two orderings of the SAME phenotype already disagree this much, so read the "
                   "agreement above against this rather than against 1.0",
            "present_roster_below_the_floor": pres_row["clears_the_same_phenotype_floor"],
        },
        "most_relied_on_by_decline": order_d[:5],
        "most_relied_on_by_level": order_l[:5],
        "per_cell_type_present_roster": [
            {"cell_type": c, "level_delta": round(lev[c], 6), "decline_delta": round(dec[c], 6),
             "level_rank": order_l.index(c) + 1, "decline_rank": order_d.index(c) + 1}
            for c in present],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for row in (pres_row, full_row):
        print(f"{row['roster']:11s} n {row['n_cell_types']:2d}: Spearman {row['spearman']:+.4f} "
              f"CI [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}], p {row['p']:.4g}, "
              f"clears the {SAME_PHENOTYPE_FLOOR:+.4f} same-phenotype floor: "
              f"{row['clears_the_same_phenotype_floor']}")
    print("\nPRESENT ROSTER is the reading; all_31 is inflated by 15 median-zero cell types.")
    print(f"\n{'cell type':44s} {'level':>9s} {'decline':>9s} {'lvl rk':>7s} {'dec rk':>7s}")
    for r in sorted(report["per_cell_type_present_roster"], key=lambda r: r["decline_rank"]):
        print(f"{r['cell_type']:44s} {r['level_delta']:9.5f} {r['decline_delta']:9.5f} "
              f"{r['level_rank']:7d} {r['decline_rank']:7d}")
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
