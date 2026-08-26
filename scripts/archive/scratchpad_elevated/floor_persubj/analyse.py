"""#431: does the PER-SUBJECT residual occlusion ranking survive its own structural floor?

Why this arm exists. The batch-wide protocol zeroes a cell type for EVERY row of the
batch, and the residual head is an NPT attending across the batch axis, so it is least
sensitive to a shift applied uniformly to its whole set. EXP-106 measured that: the
batch-wide protocol suppressed the residual arm by 1.963x and the residual argmax
CHANGED from Splatter to Fibroblast under the per-subject protocol. "Splatter tops the
residual" is therefore a protocol artifact.

Why "Fibroblast tops the residual" still could not be written. The per-subject arm had
no structural floor, and a floor computed under the BATCH-WIDE protocol would be
invalid: it would differ from the arm it bounds in the PROTOCOL as well as the
structure, which is the recurring wrong-floor error. This run supplies both floors
computed under --residual-per-subject, so floor and arm differ in the shuffle variable
ALONE.

Prior: 10 of 11 ROSMAP methods and 94 of 100 SEA-AD combinations have had their per-CT
ranking reproduced by structureless input. Reproduction is the EXPECTED outcome.

Schema (verified against the deployed artifact, not assumed):
  cell_types                              -> list[str], the axis for every vector
  observed.per_ct_importance[target]      -> list[float] aligned to cell_types
  input_driven[floor][target]             -> list[float], ALREADY observed - floor
  so floor == observed - input_driven
Instrument: GPU forward passes, so RANK agreement is the instrument, not equality.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
WM = ROOT / "outputs/canonical/interpretability/whole_model"
PS = WM / "structural_floor_residual_per_subject/structural_floor.json"
DEPLOYED = WM / "structural_floor/structural_floor.json"
TARGETS = ("base", "residual", "composite")


def report(path: pathlib.Path, label: str) -> dict:
    d = json.loads(path.read_text())
    cts = np.asarray(d["cell_types"])
    print(f"\n{'='*78}\n{label}\n  {path.relative_to(ROOT)}")
    for k in ("cohort", "n_subjects", "n_folds"):
        if k in d:
            print(f"  {k}: {d[k]}")
    prov = d.get("provenance", {})
    if isinstance(prov, dict):
        for k in ("residual_per_subject", "git_sha", "git_dirty"):
            if k in prov:
                print(f"  provenance.{k}: {prov[k]}")

    out = {}
    for tgt in TARGETS:
        obs = np.asarray(d["observed"]["per_ct_importance"][tgt], float)
        top_obs = cts[int(obs.argmax())]
        print(f"\n  --- target {tgt}: observed argmax = {top_obs}  (max {obs.max():.4f})")
        per_floor = {}
        for fl in d["input_driven"]:
            drv = np.asarray(d["input_driven"][fl][tgt], float)
            # Read the RAW floor rather than reconstructing it as observed - driven.
            # The identity holds exactly on the deployed artifact (max|diff| 0.0e+00
            # over all six target x floor combinations), but reading the primary value
            # removes the assumption and turns it into a check.
            floor = np.asarray(d["structural_floor"][fl]["per_ct_importance"][tgt], float)
            resid = float(np.abs(obs - floor - drv).max())
            if resid > 1e-12:
                print(f"      !! input_driven != observed - floor for {fl}/{tgt}: "
                      f"max|diff|={resid:.3e}")
            rho = spearmanr(obs, floor).statistic
            top_floor = cts[int(floor.argmax())]
            top_drv = cts[int(drv.argmax())]
            reproduced = top_floor == top_obs
            per_floor[fl] = dict(top_floor=top_floor, rho=float(rho),
                                 top_driven=top_drv, reproduced=bool(reproduced))
            print(f"      {fl:<18} floor argmax={top_floor:<34} rho(obs,floor)={rho:+.4f}")
            print(f"      {'':<18} argmax(obs-floor)={top_drv:<30} "
                  f"{'FLOOR-REPRODUCED' if reproduced else 'not reproduced by this floor'}")
        fls = list(per_floor)
        if len(fls) == 2:
            a, b = per_floor[fls[0]], per_floor[fls[1]]
            print(f"      -> floors agree on their own argmax: {a['top_floor'] == b['top_floor']}")
            print(f"      -> observed-minus-floor agrees:      {a['top_driven'] == b['top_driven']}"
                  + ("" if a["top_driven"] == b["top_driven"]
                     else "   (subtraction is not a repair, matching EXP-097)"))
        out[tgt] = dict(observed_argmax=str(top_obs), floors=per_floor)
    return out


def main() -> int:
    if not PS.exists():
        print(f"per-subject floor not written yet: {PS}")
        return 1
    ps = report(PS, "PER-SUBJECT protocol (#431, the arm whose ranking is in question)")
    dep = report(DEPLOYED, "BATCH-WIDE protocol (deployed, the CONTROL)")

    print(f"\n{'='*78}\nWHAT CHANGED BETWEEN PROTOCOLS")
    for tgt in TARGETS:
        p, q = ps[tgt]["observed_argmax"], dep[tgt]["observed_argmax"]
        flag = "SAME" if p == q else "CHANGED"
        print(f"  {tgt:<10} per-subject={p:<34} batch-wide={q:<34} {flag}")
    print("\n  The BASE arm is the matched control: it is untouched by --residual-per-subject")
    print("  and must read SAME. A CHANGED base would mean the flag leaked past the residual arm.")

    print(f"\n{'='*78}\nTHE QUESTION #431 WAS OPENED TO ANSWER")
    rt = ps["residual"]
    print(f"  per-subject residual argmax: {rt['observed_argmax']}")
    for fl, v in rt["floors"].items():
        print(f"    under {fl}: floor's own argmax = {v['top_floor']}"
              f"  -> {'REPRODUCED, so it is not writeable' if v['reproduced'] else 'NOT reproduced'}")
    any_rep = any(v["reproduced"] for v in rt["floors"].values())
    print(f"\n  VERDICT: {'at least one floor reproduces it; the claim stays write-blocked' if any_rep else 'no floor reproduces it; this is the first per-CT ranking in the project to survive'}")
    (pathlib.Path(__file__).parent / "result.json").write_text(
        json.dumps({"per_subject": ps, "batch_wide": dep}, indent=2))
    print("\n  wrote result.json beside this script")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
