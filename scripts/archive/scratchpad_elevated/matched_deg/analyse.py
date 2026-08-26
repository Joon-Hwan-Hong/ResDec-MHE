"""#428: does the base-vs-residual dissociation survive MATCHED predictive degradation?

Confound 3 of the base-versus-residual write-block. `random_model_control` is two
different controls under one key (D213): the base arm gets permuted CONTEXT LABELS,
the residual arm an UNTRAINED ENCODER. So rho(observed, control) = +0.9586 base
against +0.1923 residual compares two manipulations across two targets, which is
the wrong-floor error applied ACROSS targets.

This run degrades each arm with its OWN knob until both cost the SAME composite R2,
then compares their per-cell-type rankings at that matched cost.

Three outcomes, and the second is a RESULT rather than a failure:

  1. The dissociation SURVIVES at matched degradation -> confound 3 discharged in
     the claim's favour, and the write-block loses one of its three blockers.
  2. `no_overlap` is true -> the two knobs cannot reach a common R2, so the control
     is UNRUNNABLE as designed. That is pre-registered in the producer
     (`common_degradation_targets` returns EMPTY rather than widening a range until
     something matches) and must be reported, not worked around.
  3. The dissociation DISSOLVES at matched cost -> confound 3 discharged AGAINST
     the claim, which is where #431 already landed for confound 1.

Instrument: per-cell-type RANKINGS from a stochastic GPU forward, so rank agreement
and argmax identity, never equality. Report argmax and rank correlation separately
(section-7 rule 9), because this programme has counterexamples in both directions.

A CAVEAT THAT MUST TRAVEL WITH ANY RESULT FROM THIS RUN. The two knobs are cleanly
SEPARATED but not the same KIND of degradation. `partial_label_shuffle` destroys
label INFORMATION in the TabPFN context, so it only moves `base_unocc`.
`_perturb_weights` adds N(0, scale * per-tensor std) to the deep pathway's parameters,
making f_hat_1's output progressively ARBITRARY, so it only moves `f1_unocc`. The
separation is exactly right for the control, and it is verified: neither knob touches
the other arm's term.

But matching on composite R2 equates the two arms' COST, not the MECHANISM. Degrading
information and corrupting a function are different failure modes that can plausibly
have different per-cell-type signatures for reasons unrelated to the dissociation under
test. This is INHERENT rather than a defect: there is no label to shuffle for a trained
head, and no weight to perturb in a frozen in-context learner, so no common knob exists.
It is the reason the producer matches on an OUTCOME rather than on a setting. Say it
once beside the result; do not write "the two arms were degraded the same way".

SCHEMA, read off the producer rather than guessed (run_matched_degradation.py:214-248):

    matched: [ {"target_r2": float,
                "base":     {"setting", "achieved_r2", "abs_error", "per_ct": [31]},
                "residual": {"setting", "achieved_r2", "abs_error", "per_ct": [31]}} ]

An earlier revision of this file looked for "base_per_ct"/"residual_per_ct" at the
top level of each entry. Those keys do not exist, and the guard around them would
have `continue`d, so the script would have printed NO comparison at all while
exiting 0. Checked against the producer before the run landed.

NAMES: the payload carries the 31-vector with NO cell-type labels, so names come from
`src.data.constants.CELL_TYPE_ORDER`, verified in-turn to equal the deployed ROSMAP
occlusion artifact's `cell_types` element for element. The producer should emit them
itself; that is an engineering task, not a property of the run.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

OUT = ROOT / "outputs/canonical/interpretability/whole_model/matched_degradation"


def _named(vec) -> tuple[np.ndarray, list[str]]:
    v = np.asarray(vec, float)
    if v.size != len(CELL_TYPE_ORDER):
        raise ValueError(
            f"per_ct has {v.size} entries against {len(CELL_TYPE_ORDER)} canonical cell "
            "types; the naming would be misaligned"
        )
    return v, list(CELL_TYPE_ORDER)


def main() -> int:
    files = sorted(OUT.glob("matched_degradation_fold*.json"))
    if not files:
        print(f"not written yet: {OUT}/matched_degradation_fold*.json")
        return 1

    for f in files:
        d = json.loads(f.read_text())
        print(f"\n{'='*78}\n{f.name}   fold {d.get('fold')}   "
              f"undegraded R2 {d.get('undegraded_r2'):.4f}   {d.get('elapsed_min')} min")
        print(f"  base knob     : {d['knobs'].get('base')}")
        print(f"  residual knob : {d['knobs'].get('residual')}")
        print(f"  currency      : {d['knobs'].get('currency')}")

        # Curve SHAPE, not just range. The producer chose a grid over a bisection
        # precisely because a fixed-seed perturbation is monotone only in expectation,
        # and its own docstring notes that whether a matched point sits on a plateau or
        # a cliff changes how much the matched comparison is worth. So report both.
        for name in ("base_curve", "residual_curve"):
            c = d.get(name) or []
            if not c:
                continue
            r2s = [r for _, r in c]
            steps = np.diff(np.asarray(r2s, float))
            mono = bool((steps <= 0).all() or (steps >= 0).all())
            worst = float(np.max(np.abs(steps))) if steps.size else float("nan")
            print(f"  {name:<14}: R2 {min(r2s):+.4f} .. {max(r2s):+.4f} over {len(c)} points"
                  f"   monotone={mono}   largest single step {worst:.4f}")
            if not mono:
                rises = [(c[i][0], r2s[i], r2s[i + 1]) for i in range(len(steps)) if steps[i] > 0]
                print(f"      NON-MONOTONE at {len(rises)} step(s): "
                      + "; ".join(f"setting {s:.3g} R2 {a:+.4f} -> {b:+.4f}" for s, a, b in rises))
                print("      A target R2 is therefore reachable at more than one setting. The")
                print("      calibrator takes the CLOSEST achieved R2, which is well defined, but")
                print("      the matched point is not the unique degradation of that magnitude.")

        if d.get("no_overlap"):
            print("\n  *** no_overlap = TRUE ***")
            print("  The two knobs' achievable R2 ranges do NOT intersect, so no common")
            print("  degradation target exists and the matched control cannot be run as")
            print("  designed. This is the producer's pre-registered non-result, not a")
            print("  failure: `common_degradation_targets` returns EMPTY rather than")
            print("  widening a range until something matches.")
            bmin = min(r for _, r in (d.get("base_curve") or [(0, float("nan"))]))
            rmin = min(r for _, r in (d.get("residual_curve") or [(0, float("nan"))]))
            print(f"\n  REPORT THE ASYMMETRY, because it IS the result. base reaches "
                  f"{bmin:+.4f};")
            print(f"  residual bottoms out at {rmin:+.4f}. Scrambling every encoder weight")
            print("  cannot cost the composite what shuffling the TabPFN context labels costs")
            print("  it, because the deep pathway contributes only a small share of composite")
            print("  R2 while the base carries the accuracy. So the arms have fundamentally")
            print("  different DYNAMIC RANGE, and that asymmetry is a quantitative restatement")
            print("  of the base-vs-residual split rather than a failed control.")
            print("\n  What it does NOT license: any claim about the two arms' per-cell-type")
            print("  rankings, which is what the control was built to compare. Confound 3")
            print("  stays OPEN, and a denser grid cannot fix it: the ranges do not overlap")
            print("  at any resolution. Report the non-result and the asymmetry, both.")
            continue

        matched = d.get("matched") or []
        if not matched:
            print("\n  matched list is EMPTY while no_overlap is false; the producer wrote")
            print("  neither a comparison nor its declared non-result. Investigate before")
            print("  reading anything into this artifact.")
            continue

        undeg = float(d.get("undegraded_r2") or 0.0)
        unmatched: list[float] = []
        print(f"\n  {len(matched)} matched R2 level(s):")
        for e in matched:
            b, r = e["base"], e["residual"]
            bv, names = _named(b["per_ct"])
            rv, _ = _named(r["per_ct"])
            rho = spearmanr(bv, rv).statistic
            b_arg, r_arg = names[int(bv.argmax())], names[int(rv.argmax())]
            print(f"\n   target R2 {e['target_r2']:+.4f}")
            print(f"     base     setting {b['setting']:.4g}  achieved {b['achieved_r2']:+.4f}"
                  f"  |err| {b['abs_error']:.4f}")
            print(f"     residual setting {r['setting']:.4g}  achieved {r['achieved_r2']:+.4f}"
                  f"  |err| {r['abs_error']:.4f}")
            # THE QUANTITY THAT DECIDES WHETHER THIS POINT IS MATCHED AT ALL.
            # `common_degradation_targets` spaces targets evenly inside the two arms'
            # R2 RANGES without checking the discrete grid can reach them, and a grid
            # can have gaps: this run's base curve jumps 0.3656 -> 0.0562 with nothing
            # between. A target landing in a gap yields a large abs_error on that arm,
            # so the two arms end at DIFFERENT costs while being labelled matched.
            # Each arm's error against a nominal target is not the point; the gap
            # BETWEEN the arms is, because "equal predictive cost" is the whole claim.
            gap = abs(float(b["achieved_r2"]) - float(r["achieved_r2"]))
            frac = gap / abs(undeg) if undeg else float("nan")
            print(f"     ACHIEVED-R2 GAP BETWEEN ARMS = {gap:.4f} "
                  f"({frac:.1%} of the undegraded {undeg:.4f})")
            if frac > 0.10:
                print("       *** NOT MATCHED. The two arms sit at materially different")
                print("       predictive cost, so any ranking difference here is confounded")
                print("       by the cost difference, which is exactly what this control")
                print("       exists to remove. Report this point as unmatched, or report")
                print("       the whole control as unrunnable at this grid resolution. ***")
                unmatched.append(e["target_r2"])
            # Argmax identity and rank correlation are reported SEPARATELY and neither
            # is allowed to stand in for the other.
            print(f"     base argmax      : {b_arg}")
            print(f"     residual argmax  : {r_arg}")
            print(f"     rho(base, residual) = {rho:+.4f}")
            print(f"     -> at this matched cost the argmax "
                  f"{'DIFFERS (dissociation survives)' if b_arg != r_arg else 'AGREES (dissociation dissolves)'}")

        # The verdict is read across every GENUINELY matched level, and only those.
        # Pooling a level whose arms sit at different predictive cost would answer the
        # confounded question this control exists to remove, which is what the warning
        # above says and what an earlier revision of this code then did anyway.
        unmatched_targets = set(unmatched)
        verdicts = []
        for e in matched:
            if e["target_r2"] in unmatched_targets:
                continue
            bv, names = _named(e["base"]["per_ct"])
            rv, _ = _named(e["residual"]["per_ct"])
            verdicts.append(names[int(bv.argmax())] != names[int(rv.argmax())])
        if not verdicts:
            print("\n  NO level is genuinely matched, so there is NO dissociation verdict to")
            print("  report. The reportable outcome is that the control is unrunnable at this")
            print("  grid resolution: the two knobs' reachable R2 values do not coincide")
            print("  closely enough, even though their RANGES overlap. Raise --n-grid and")
            print("  re-run rather than quoting a comparison across unequal cost.")
            continue
        n_diff = sum(verdicts)
        if unmatched:
            print(f"\n  *** {len(unmatched)} of {len(matched)} level(s) are NOT actually matched "
                  f"(arms differ by >10% of the undegraded R2): {[round(t, 4) for t in unmatched]}")
            print("  Those levels answer a different question than the one asked and must not")
            print("  be pooled with the matched ones. If NONE is matched, the control is")
            print("  unrunnable at this grid resolution and that is the reportable outcome,")
            print("  not a dissociation verdict.")
        print(f"\n  ACROSS {len(verdicts)} MATCHED LEVELS: argmax differs at {n_diff} of {len(verdicts)}.")
        if n_diff == len(verdicts):
            print("  Confound 3 discharges IN THE CLAIM'S FAVOUR: the dissociation is not an")
            print("  artefact of the two arms having been degraded by different amounts.")
        elif n_diff == 0:
            print("  Confound 3 discharges AGAINST the claim: at equal predictive cost the two")
            print("  arms prefer the SAME cell type, so the dissociation tracked the cost gap.")
        else:
            print("  SPLIT across levels, so the dissociation is level-dependent and must be")
            print("  reported as such rather than summarised by whichever level is quoted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
