"""Whether serum and plasma actually separate in the cognitively normal stratum.

WHY THIS EXISTS. The Results said "The two blood compartments did separate on the stratum that
matters clinically, since serum carried signal in donors who were still cognitively normal while
plasma carried nothing". That is a difference claim built from one arm reaching significance and
the other not, which is the shape this project's own rule forbids: the null has to be built for the
DIFFERENCE, and two quantities on different baselines are never subtracted.

WHAT THE TWO ARMS ACTUALLY ARE. `metabolome_by_diagnosis.json` scores serum inside the modelling
cohort, 93 cognitively normal donors at r 0.2267. `plasma_by_diagnosis.json` scores plasma over a
wider ROSMAP set, 394 cognitively normal donors at r 0.0429. Different sizes and different, partly
overlapping rosters, and the donor lists are not in either artifact, so a paired or
overlapping-samples test cannot be assembled from what is on disk.

WHAT CAN BE SAID. Treat the two as independent, which they are not, and Fisher's z on the
difference is the most favourable test that can be constructed. If it does not separate under that
assumption, it does not separate. It does not: z 1.61, p 0.108.

So the honest sentence reports both measurements with their donor bases and drops the verdict. This
records the arithmetic behind that decision rather than leaving it in a commit message.

RUN: .venv/bin/python scripts/audit/serum_vs_plasma_stratum_difference.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "outputs/canonical/modalities_snapshot"
OUT = ROOT / "outputs/canonical/cogn_residual/serum_vs_plasma_stratum_difference.json"
STRATUM = "cognitively NORMAL (dcfdx 1)"


def main() -> None:
    serum = json.loads((SNAP / "metabolome_by_diagnosis.json").read_text())[STRATUM]
    plasma = json.loads((SNAP / "plasma_by_diagnosis.json").read_text())[STRATUM]

    z1, z2 = math.atanh(serum["r"]), math.atanh(plasma["r"])
    se = math.sqrt(1 / (serum["n"] - 3) + 1 / (plasma["n"] - 3))
    z = (z1 - z2) / se
    # 1 - Phi(|z|), doubled. math.erf gives Phi without pulling scipy in for one number.
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

    payload = {
        "estimand": "Whether the serum metabolome and the plasma proteome differ in how well they "
                    "reach cognitive resilience among donors who were still cognitively normal.",
        "stratum": STRATUM,
        "serum_metabolome": {"n": serum["n"], "r": serum["r"], "p": serum["p"],
                             "roster": "the modelling cohort's serum donors"},
        "plasma_proteome": {"n": plasma["n"], "r": plasma["r"], "p": plasma["p"],
                            "roster": "a wider ROSMAP plasma set than this cohort's 173"},
        "fisher_z_treating_the_two_as_independent": {
            "z": round(z, 4), "p_two_sided": round(p, 4),
            "assumption": "independent samples, which is FALSE here: both draw on ROSMAP and the "
                          "donor lists are not in either artifact, so the overlap cannot be "
                          "measured from what is on disk",
            "why_report_it": "it is the most favourable test constructible, so a null under it is "
                             "a null under any correct treatment of the overlap",
        },
        "verdict": "The difference does not separate even under the assumption most favourable to "
                   "testing it, so neither compartment can be claimed to beat the other in this "
                   "stratum. Both measurements stand on their own.",
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    print(f"  serum  n {serum['n']:3d}  r {serum['r']:+.4f}")
    print(f"  plasma n {plasma['n']:3d}  r {plasma['r']:+.4f}")
    print(f"  Fisher z {z:+.4f}  p {p:.4f}  (independence assumed, and it does not hold)")


if __name__ == "__main__":
    main()
