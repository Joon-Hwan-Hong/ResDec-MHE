"""Is the moderation substrate MORE concordant than a negative-control pair set?

EXP-073 registered "substrate beats the non-substrate control CTs in every region
(delta 0.09-0.23) -> concordance is substrate-SPECIFIC". That delta is a difference of
two RAW concordances. Each sits on its own composition-matched null floor, and the two
floors differ because the two pair sets have different compositions, so the raw
difference is not the specificity margin. Null-calibrating it changes MTG from +0.169 to
+0.061 and flips MEC from +0.093 to -0.012.

But a difference of two summary gaps is still only a DESCRIPTION: two point estimates
over pair sets with different denominators, no uncertainty attached. This script runs the
TEST.

The test is paired, and it is paired for a concrete reason. Inside
``composition_matched_null`` the permutation draws come from
``np.random.default_rng(seed)`` applied to the cognition vector within pathology strata,
and depend only on (cogn, path, n_strata, seed). They do NOT depend on frozen_df. So a
substrate run and a control run over the SAME donors with the SAME seed see the identical
1000 shuffles, and permutation i gives a legitimate paired draw of the difference:

    d_obs    = obs_concordance(substrate) - obs_concordance(control)
    d_null_i = null_count_sub[i]/n_valid_sub - null_count_ctl[i]/n_valid_ctl
    p        = add-one upper empirical p of d_obs against {d_null_i}

Calibrating against the null of the DIFFERENCE subsumes the baseline problem: both floors
are inside the null distribution, so d_obs minus the null's centre recovers the gap delta
while p supplies what the gap delta never had.

Two consistency requirements are asserted, not assumed: the recomputed marginal p_interp
must equal the value committed in the on-disk JSON (proving this reproduces the drivers'
estimand rather than a lookalike), and the substrate and control must include the same
donors (or the pairing is invalid).

Reuses the deployed estimand; reimplements nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.cohort_inference.composition_matched_null import (
    composition_matched_null,
)
from src.data.cohorts.seaad import SeaadCohort

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ["DFC", "MTG", "MEC"]
PATHOLOGY = "neuropath_gpath_mirror"
N_PERM, N_STRATA, SEED = 1000, 4, 42

ARMS = {
    "uncorrected": (ROOT / "outputs/replication/seaad", "harmonized_composite"),
    "CORRECTED": (
        ROOT / "outputs/replication/seaad_copath",
        "harmonized_composite_copath",
    ),
}
SUBSTRATES = {
    "substrate": (ROOT / "outputs/replication/frozen_substrate.csv", ""),
    "control_ct": (
        ROOT / "outputs/replication/control_substrate_control_ct.csv",
        "negctrl_control_ct",
    ),
    "housekeeping": (
        ROOT / "outputs/replication/control_substrate_housekeeping.csv",
        "negctrl_housekeeping",
    ),
}
CONFIG = ROOT / "configs" / "cohorts" / "seaad.yaml"


def add_one_upper_p(null: np.ndarray, obs: float) -> float:
    return float((1 + np.sum(null >= obs)) / (1 + null.shape[0]))


def committed_p(base: Path, sub: str, region: str, outcome: str) -> float | None:
    path = (base / sub if sub else base) / f"replication_null_{region}.json"
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    return d["cells"][f"{outcome}__{PATHOLOGY}"]["p_interp"]


rows: list[dict] = []
for region in REGIONS:
    cohort = SeaadCohort.from_config(CONFIG, region=region)
    pseudobulk, subject_ids, cell_types, genes = cohort.pseudobulk()
    path_vec = cohort.pathology(PATHOLOGY).reindex(subject_ids).to_numpy(dtype=float)

    for arm, (base, outcome) in ARMS.items():
        cogn = cohort.outcome(outcome).reindex(subject_ids).to_numpy(dtype=float)

        res: dict[str, dict] = {}
        for name, (csv, sub) in SUBSTRATES.items():
            frozen_df = pd.read_csv(csv)
            r = composition_matched_null(
                pseudobulk, cell_types, genes, cogn, path_vec, frozen_df,
                n_perm=N_PERM, n_strata=N_STRATA, seed=SEED,
                return_null_counts=True,
            )
            res[name] = r

            # This recomputation must BE the drivers' estimand, not merely resemble it.
            ref = committed_p(base, sub, region, outcome)
            if ref is not None:
                assert abs(r["p_interp"] - ref) < 1e-12, (
                    f"{arm} {region} {name}: recomputed p_interp {r['p_interp']} != "
                    f"committed {ref}; this script is not reproducing the driver"
                )

        s = res["substrate"]
        for ctl_name in ("control_ct", "housekeeping"):
            c = res[ctl_name]
            assert s["n_donors_included"] == c["n_donors_included"], (
                f"{arm} {region}: substrate and {ctl_name} include different donors "
                f"({s['n_donors_included']} vs {c['n_donors_included']}), so the "
                "permutation draws are not paired and the difference has no null"
            )
            d_obs = s["obs_concordance_interp"] - c["obs_concordance_interp"]
            d_null = (
                s["null_count_interp"] / s["n_valid_interp"]
                - c["null_count_interp"] / c["n_valid_interp"]
            )
            rows.append(
                {
                    "arm": arm,
                    "region": region,
                    "control": ctl_name,
                    "n_donors": s["n_donors_included"],
                    "n_valid_sub": s["n_valid_interp"],
                    "n_valid_ctl": c["n_valid_interp"],
                    "obs_sub": s["obs_concordance_interp"],
                    "obs_ctl": c["obs_concordance_interp"],
                    "d_obs": d_obs,
                    "d_null_mean": float(d_null.mean()),
                    "d_null_q50": float(np.quantile(d_null, 0.5)),
                    "d_null_q95": float(np.quantile(d_null, 0.95)),
                    "excess": d_obs - float(np.quantile(d_null, 0.5)),
                    "p_diff": add_one_upper_p(d_null, d_obs),
                    "p_sub_marginal": s["p_interp"],
                    "p_ctl_marginal": c["p_interp"],
                }
            )

out = ROOT / "outputs/replication/seaad_copath/paired_specificity.json"
out.write_text(json.dumps(rows, indent=2) + "\n")

print(
    f"{'arm':<12}{'region':<6}{'control':<14}{'n':<5}{'nval s/c':<12}"
    f"{'obs s':>7}{'obs c':>7}{'d_obs':>8}{'null q50':>10}{'excess':>9}{'p_diff':>9}"
)
print("-" * 108)
for r in rows:
    print(
        f"{r['arm']:<12}{r['region']:<6}{r['control']:<14}{r['n_donors']:<5}"
        f"{str(r['n_valid_sub']) + '/' + str(r['n_valid_ctl']):<12}"
        f"{r['obs_sub']:>7.3f}{r['obs_ctl']:>7.3f}{r['d_obs']:>+8.3f}"
        f"{r['d_null_q50']:>+10.3f}{r['excess']:>+9.4f}{r['p_diff']:>9.4f}"
    )
print()
print(
    "p_diff is the add-one upper p of the observed concordance DIFFERENCE against the\n"
    "null of that difference under the shared permutations. excess = d_obs minus the\n"
    "null median, and is the null-calibrated specificity margin.\n"
    "The housekeeping rows carry n_valid of order 10 pairs and cannot support a\n"
    "comparison; they are printed for completeness, not for reading."
)
print()
print("The bound each arm supports, over the control_ct rows alone:")
for arm in ARMS:
    ps = [r["p_diff"] for r in rows if r["arm"] == arm and r["control"] == "control_ct"]
    print(f"  {arm:<12} min p_diff {min(ps):.4f} over {len(ps)} regions")
print(
    "The moderation replication these rows qualify is fitted on the CORRECTED outcome,\n"
    "so the uncorrected arm's minimum is a bound on a different quantity."
)
print(f"\nWrote {out}")
