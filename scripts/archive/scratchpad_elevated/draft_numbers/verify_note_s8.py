"""Re-derive every number in the results draft's Note S8 from primary artifacts.

Note S8 ("Two method choices that were tested and did not yield a usable result") was added
to the draft on 2026-08-10. Its numbers were checked against the REGISTRY entries EXP-127 and
EXP-122 when written, and a registry entry is not an artifact: this project's standing rule is
that MASTER-INFO can be behind the disk, which is why `verify.py` segregates registry-sourced
numbers as explicitly NOT verified. This script closes that gap by parsing the producers' own
logs.

WHY IT EXISTS AS A SEPARATE FILE. `verify.py` states its scope as "every number added to the
results draft on 2026-08-06" and reports 81 of 81 against that scope. Widening it silently
would make that count describe something other than what its docstring says. The project
already has one verifier per prose block (`verify_base_vs_residual.py` for the D417
paragraph), so this follows that convention.

IT CAUGHT A REAL DEFECT ON ITS FIRST RUN, which is the point of writing it. Note S8 originally
glossed the three matched-degradation gaps as being "between each arm and its own target".
They are not: 86.4 / 24.2 / 24.2 per cent is |base - residual| / undegraded, the gap BETWEEN
THE TWO ARMS. The arm-versus-target quantities are entirely different numbers (base 20.2 /
20.0 / 2.1, residual 66.3 / 44.2 / 22.1), so the sentence named the wrong estimand while
carrying numerically correct-looking values. The draft is corrected; this script now pins the
distinction so it cannot drift back.

READ ONLY. Parses two logs, computes arithmetic, writes nothing.
"""
from __future__ import annotations

import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MADGATE = ROOT / ".scratchpad/cf_estimand/madgate.log"
MATCHED = ROOT / ".scratchpad/matched_deg/run.log"

OK: list[str] = []
BAD: list[str] = []


def check(label: str, got, want, tol: float = 5e-3, fmt: str = "{:.4f}") -> None:
    same = abs(float(got) - float(want)) <= tol
    (OK if same else BAD).append(label)
    print(f"  [{'ok ' if same else 'FAIL'}] {label:<56} draft {fmt.format(want)}   artifact {fmt.format(got)}")


def main() -> None:
    for p in (MADGATE, MATCHED):
        if not p.is_file():
            sys.exit(f"missing primary artifact: {p}")

    print("=== Note S8, part 1: MAD-weighted L1 is a provable no-op (EXP-127) ===")
    gate = MADGATE.read_text()

    # Per-subject activating lambdas, parsed from the producer's own per-subject lines rather
    # than from its summary line, so the summary is CHECKED rather than trusted.
    per_subj = [float(m) for m in re.findall(
        r"mad_l1 activation: subject \S+ moves its first coordinate at lambda ([0-9.]+)", gate)]
    check("subjects with an activation lambda", len(per_subj), 20, tol=0, fmt="{:.0f}")
    check("min activating lambda", min(per_subj), 1129.36, tol=0.01, fmt="{:.2f}")
    check("median activating lambda", statistics.median(per_subj), 6349.72, tol=0.01, fmt="{:.2f}")
    check("max activating lambda", max(per_subj), 66844.9, tol=0.1, fmt="{:.1f}")

    # The claim is "no subject departs from x_init at the deployed ceiling", which is the
    # COUNT of subjects whose activation exceeds --lambda-max, not merely that the min does.
    ceiling = 1000.0
    n_above = sum(1 for v in per_subj if v > ceiling)
    check("subjects whose activation exceeds --lambda-max 1000", n_above, 20, tol=0, fmt="{:.0f}")

    # And the gate must actually have REFUSED, otherwise "caught by a pre-flight gate" is false.
    refused = "provable no-op for all 20 subjects" in gate and "rc=1" in gate
    (OK if refused else BAD).append("gate refused the run (ValueError, rc=1)")
    print(f"  [{'ok ' if refused else 'FAIL'}] gate refused the run (ValueError, rc=1)")

    print("\n=== Note S8, part 2: matched degradation is unrunnable at its grid (EXP-122) ===")
    log = MATCHED.read_text()

    und = float(re.search(r"undegraded composite R2 = ([-0-9.]+)", log).group(1))
    check("undegraded composite R2", und, 0.4824, fmt="{:.4f}")

    resid = [float(v) for v in re.findall(r"residual knob: \S+ -> R2 ([-0-9.]+)", log)]
    check("residual curve length", len(resid), 6, tol=0, fmt="{:.0f}")
    # The draft says the residual arm is "flat near 0.482" then falls to -0.616.
    check("residual curve max (the flat plateau)", max(resid), 0.4844, fmt="{:.4f}")
    check("residual curve min (the collapse)", min(resid), -0.6157, fmt="{:.4f}")
    flat = max(abs(v - und) for v in resid[:-1])
    (OK if flat < 0.005 else BAD).append("first five residual points are within 0.005 of undegraded")
    print(f"  [{'ok ' if flat < 0.005 else 'FAIL'}] first five residual points within 0.005 of undegraded"
          f"{'':<9} max deviation {flat:.4f}")

    # THE GAP IS BETWEEN THE TWO ARMS, not between an arm and its target. Both are computed so
    # the distinction is visible in the output and a future edit cannot quietly swap them.
    rows = re.findall(
        r"matched at R2=([-0-9.]+): base \S+ \(R2 ([-0-9.]+)\), residual \S+ \(R2 ([-0-9.]+)\)", log)
    check("nominal matched levels", len(rows), 3, tol=0, fmt="{:.0f}")
    arm_gaps = [abs(float(b) - float(r)) / und * 100 for _, b, r in rows]
    for got, want in zip(arm_gaps, (86.4, 24.2, 24.2)):
        check("|base - residual| / undegraded, per cent", got, want, tol=0.1, fmt="{:.1f}")
    base_vs_target = [abs(float(b) - float(t)) / und * 100 for t, b, _ in rows]
    resid_vs_target = [abs(float(r) - float(t)) / und * 100 for t, _, r in rows]
    print(f"  [note] the arm-vs-TARGET gaps are different quantities and are NOT what the draft quotes: "
          f"base {[round(v, 1) for v in base_vs_target]}, residual {[round(v, 1) for v in resid_vs_target]}")

    # The substantive claim: at every level the residual arm was left essentially undegraded.
    all_undegraded = all(abs(float(r) - und) < 1e-9 for _, _, r in rows)
    (OK if all_undegraded else BAD).append("residual arm undegraded at every matched level")
    print(f"  [{'ok ' if all_undegraded else 'FAIL'}] residual arm undegraded at every nominal matched level")

    print(f"\nVERIFIED FROM ARTIFACTS: {len(OK)} of {len(OK) + len(BAD)}")
    if BAD:
        print("FAILED:")
        for b in BAD:
            print(f"  - {b}")
        sys.exit(1)


if __name__ == "__main__":
    main()
