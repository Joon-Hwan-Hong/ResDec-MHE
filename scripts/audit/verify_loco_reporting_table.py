"""Reconstruct the orphaned five-seed removal table from the per-seed deltas and check it.

WHY. `outputs/canonical/interpretability/loco_reporting_table.json` is read by ten scripts and
written by none: a sweep over every cited artifact found no write site anywhere in `scripts/` or
`src/`, and the file carries no provenance stamp. It is not a minor artifact. Its
`loco_mean_5seeds` is the five-model removal ordering behind Figure 3A, Supplementary Table 2, the
Results' ranks 1, 1, 2, 1, 2, and the VGF comparison that was corrected onto it this session.

Writing a replacement producer would be the wrong move: I did not make this file, and a
reconstruction that returned DIFFERENT numbers would leave the manuscript quoting one and the
repository computing another, which is worse than a missing producer. What removes the risk is
showing that the values still follow from artifacts that DO have producers.

WHAT THIS CHECKS. `loco_ordering_by_cohort_component.json` stores
`strata.all_donors.delta_r2_canonical_minus_occluded` as a per-seed map over five independently
trained models. `loco_mean_5seeds` should be the mean of those five per cell type. This recomputes
it and compares, and it also re-derives `n_seeds_top3` and `n_seeds_rank1` from the same source, so
the standing claim of top three in five of five and first in three is checked rather than trusted.

A pass does not conjure a producer. It does mean the table is a function of artifacts that have
one, so a reader can get from a named producer to every number the table backs.

RUN: .venv/bin/python scripts/audit/verify_loco_reporting_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "outputs/canonical/interpretability/loco_reporting_table.json"
SOURCE = ROOT / "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_reporting_table_reconstruction.json"
TOL = 5e-6


def main() -> None:
    table = json.loads(TABLE.read_text())
    rows = {r["cell_type"]: r for r in table["per_cell_type"]}
    per_seed = json.loads(SOURCE.read_text())["strata"]["all_donors"][
        "delta_r2_canonical_minus_occluded"]
    seeds = sorted(per_seed)
    if len(seeds) != table["n_seeds"]:
        raise RuntimeError(f"{len(seeds)} seeds in the source against {table['n_seeds']} claimed")

    present = sorted(rows)
    checked, bad = 0, []
    for ct in present:
        vals = [per_seed[s][ct] for s in seeds if ct in per_seed[s]]
        if len(vals) != len(seeds):
            bad.append((ct, "missing from some seed", None, None))
            continue
        got, want = sum(vals) / len(vals), rows[ct]["loco_mean_5seeds"]
        checked += 1
        if abs(got - want) > TOL:
            bad.append((ct, "mean", round(want, 8), round(got, 8)))
        if abs(min(vals) - rows[ct]["loco_min"]) > TOL:
            bad.append((ct, "min", rows[ct]["loco_min"], min(vals)))
        if abs(max(vals) - rows[ct]["loco_max"]) > TOL:
            bad.append((ct, "max", rows[ct]["loco_max"], max(vals)))

    # The standing count claim, re-derived rather than trusted.
    ranks = {}
    for s in seeds:
        order = sorted((c for c in present if c in per_seed[s]), key=lambda c: -per_seed[s][c])
        for i, c in enumerate(order, 1):
            ranks.setdefault(c, []).append(i)
    for ct in present:
        r = ranks.get(ct, [])
        for field, want in (("n_seeds_top3", sum(1 for x in r if x <= 3)),
                            ("n_seeds_rank1", sum(1 for x in r if x == 1))):
            if rows[ct][field] != want:
                bad.append((ct, field, rows[ct][field], want))

    lead = max(present, key=lambda c: rows[c]["loco_mean_5seeds"])
    payload = {
        "estimand": "Whether loco_reporting_table.json, which has no producer in the repository, "
                    "is reproducible from artifacts that do.",
        "source": str(SOURCE.relative_to(ROOT)),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "n_cell_types_checked": checked,
        "tolerance": TOL,
        "mismatches": [{"cell_type": c, "field": f, "stored": w, "recomputed": g}
                       for c, f, w, g in bad],
        "leading_cell_type": lead,
        "leading_ranks_per_seed": ranks[lead],
        "verdict": ("every value follows from the per-seed deltas, so the missing producer does not "
                    "leave any reported number unreachable" if not bad else
                    "the table does NOT follow from the per-seed deltas; see mismatches"),
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    print(f"  {checked} cell types over {len(seeds)} seeds, tolerance {TOL}")
    print(f"  mismatches: {len(bad)}")
    for c, f, w, g in bad[:8]:
        print(f"    {c:36s} {f:14s} stored {w} recomputed {g}")
    print(f"  leader {lead}, ranks per seed {ranks[lead]}")
    if bad:
        raise RuntimeError(f"{len(bad)} mismatches; the table does not follow from its source")


if __name__ == "__main__":
    main()
