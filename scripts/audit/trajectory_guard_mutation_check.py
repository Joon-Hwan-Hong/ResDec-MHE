"""Inject each defect the trajectory guards exist for, and confirm the matching test FAILS.

RUN IT WHEN NOTHING ELSE IS READING THE TREE. It edits source files in place and restores them, so a
test suite running concurrently can import a mutated module and fail for a reason that has nothing to
do with itself. That happened once while a full suite was in flight and cost a re-run.

WHEN AN ANCHOR STOPS MATCHING, THAT IS THE SCRIPT WORKING. It refuses rather than silently skipping a
defect, so an implementation change that moves a line makes this fail loudly instead of quietly
testing nothing.

A GUARD IS UNVERIFIED UNTIL IT HAS FAILED ON ITS OWN DEFECT, which is why this exists as a
runnable producer rather than as a claim in a report. Every entry names a wrong implementation
that would pass a naive smoke test. Each entry patches one wrong
implementation into the source, runs only the tests that are supposed to catch it, restores the
file, and reports whether the guard fired.
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LOSS = ROOT/"src/training/trajectory_loss.py"
PROD = ROOT/"scripts/resdec_mhe/cogn_residual/compute_trajectory_target.py"
T_LOSS = "tests/unit/training/test_trajectory_loss.py::"
T_PROD = "tests/unit/scripts/test_compute_trajectory_target.py::"
MUT = [
 ("1 the mask is ignored", LOSS,
  "    sq = (pred - visit_target).pow(2) * m\n    if reduction == \"pooled\":\n        return sq.sum() / m.sum()\n    return (sq.sum(dim=1) / counts.to(sq.dtype)).mean()",
  "    sq = (pred - visit_target).pow(2)\n    if reduction == \"pooled\":\n        return sq.mean()\n    return sq.mean(dim=1).mean()",
  [T_LOSS+"test_padding_width_cannot_change_the_loss",
   T_LOSS+"test_a_nonzero_padding_value_cannot_change_the_loss"]),
 ("2 pooled where donor-balanced was specified", LOSS,
  "    return (sq.sum(dim=1) / counts.to(sq.dtype)).mean()",
  "    return sq.sum() / m.sum()",
  [T_LOSS+"test_donor_balanced_is_not_the_pooled_mean_and_matches_the_hand_computation"]),
 ("3 the lag never multiplies the rate", LOSS,
  "    return level.unsqueeze(1) - rate.unsqueeze(1) * (visit_lag - anchor_lag_years)",
  "    return level.unsqueeze(1) - rate.unsqueeze(1) * 0.0 * (visit_lag - anchor_lag_years)",
  [T_LOSS+"test_the_rate_output_receives_gradient_and_it_scales_with_the_lag"]),
 ("4 the sign of the lag is inverted", LOSS,
  "    return level.unsqueeze(1) - rate.unsqueeze(1) * (visit_lag - anchor_lag_years)",
  "    return level.unsqueeze(1) + rate.unsqueeze(1) * (visit_lag - anchor_lag_years)",
  [T_LOSS+"test_an_oracle_donor_makes_the_loss_exactly_zero_only_under_the_stated_sign",
   T_LOSS+"test_a_declining_donor_is_predicted_higher_further_back"]),
 ("5 the metric demeans the target but not the prediction", LOSS,
  "    t_c, p_c = _demean(visit_target), _demean(pred)",
  "    t_c, p_c = _demean(visit_target), pred * m",
  [T_LOSS+"test_the_within_donor_metric_does_not_move_when_the_level_changes"]),
 ("6 the floor permutes BEFORE the pathology subtraction", PROD,
  "            target = comp - (e_level[sid] - e_rate[sid] * lag)\n            if args.permute_lags_within_donor:\n                # AFTER the subtraction, deliberately. See the module docstring.\n                lag = lag[rng.permutation(len(lag))]",
  "            if args.permute_lags_within_donor:\n                comp = comp[rng.permutation(len(lag))]\n            target = comp - (e_level[sid] - e_rate[sid] * lag)",
  [T_PROD+"test_the_floor_permutes_the_lags_and_leaves_every_target_value_untouched"]),
]
silent = []
for name, path, old, new, tests in MUT:
    src = path.read_text()
    if src.count(old) != 1:
        raise SystemExit(f"cannot inject {name!r}: anchor matched {src.count(old)} times")
    path.write_text(src.replace(old, new))
    try:
        r = subprocess.run([str(ROOT/"py"), "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"],
                           cwd=ROOT, capture_output=True, text=True, timeout=900)
        fired = r.returncode != 0
        print(f"{'GUARD FIRED  ' if fired else 'GUARD SILENT '} defect {name}")
        if not fired:
            silent.append(name)
            print(r.stdout[-800:])
    finally:
        path.write_text(src)
print("\nEVERY GUARD FIRED ON ITS OWN DEFECT" if not silent else f"\nSILENT GUARDS: {silent}")
sys.exit(1 if silent else 0)
