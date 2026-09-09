"""What the two extra context sizes would mean, written before either was run.

One context size is reporting its own setting until a second one says otherwise, which is the same
lesson as one fold reporting its own sampling. This fixes the readings in advance, and in
particular fixes WHICH FOLDS carry the k=206 observation, so that a repeat of the same fold
structure at another k is recognisable as the same observation rather than as a replication of it.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_context_k_control_preregistration.json"
if OUT.exists():
    raise SystemExit(f"{OUT} exists; a pre-registration is written once, before its run.")

OUT.write_text(json.dumps({
    "what": "the reading of the ante-mortem arm and its random control at two further context "
            "sizes, written before either was run",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=False).stdout.strip(),
    "key": {"path": "outputs/canonical/antemortem_stacked_key_per_fold.npz",
            "sha256_prefix": "1cfb7c1a8f52189a", "construction": "inner-single"},
    "arms": "retrieval_am and retrieval_random only, at each size, against the shared full-context "
            "reference, on one paired bootstrap per size",

    "sizes_and_why_these": {
        "k138": {
            "rule": "floor(412 / 3), one third of the smaller fold's training split, the same "
                    "family of rule as k=206 = floor(412/2)",
            "expected_jaccard_between_two_independent_contexts": 0.2012,
            "forced_minimum_shared_donors": 0,
            "measured_context_size_cost_from_am_context_size_curve": "between the k=100 knot at "
                "-0.1154 R2 and the k=150 knot at -0.0752, so roughly -0.085",
        },
        "k275": {
            "rule": "a measured knot on the context-size curve, chosen because it is where the "
                    "size cost has fallen to -0.0255, about half of k=206's",
            "expected_jaccard_between_two_independent_contexts": 0.5009,
            "forced_minimum_shared_donors": 138,
            "forced_overlap_stated": "2k exceeds the 412 training donors, so ANY two contexts of "
                "275 must share at least 138 donors, half of each context. The arm and its random "
                "control therefore CANNOT be disjoint at this size and the contrast is capped by "
                "construction. A smaller effect at k=275 than at k=206 is what that cap predicts "
                "and is not evidence about the key.",
            "measured_context_size_cost": -0.0255,
        },
    },

    "which_folds_carry_the_k206_observation": {
        "am_minus_random_dz_per_fold": [0.0254, 0.0023, 0.0158, 0.1202, 0.0509],
        "am_minus_random_dR2_per_fold": [-0.0109, -0.0256, -0.0130, 0.0492, 0.0404],
        "reading": "folds 3 and 4 carry it on both scales, fold 0 weakly on the rank scale only, "
                   "and folds 1 and 2 do not carry it at all: their dz values of +0.0023 and "
                   "+0.0158 are within noise of zero and their R2 deltas are negative. So the "
                   "k=206 result is two folds of five, with fold 3 at +0.1202 more than twice the "
                   "next largest.",
        "why_it_is_written_down_now": "if another k reproduces the SAME fold structure, folds 3 "
                                      "and 4 carrying it and folds 1 and 2 flat, that is the same "
                                      "observation seen again through a shared training split and "
                                      "NOT an independent replication. The folds share training "
                                      "donors, so five folds are not five draws.",
    },

    "readings_committed_in_advance": {
        "sign_and_rough_magnitude_hold_at_all_three_sizes_with_the_load_SPREAD_across_folds": (
            "the k=206 reading is not the setting, and the arm has a result worth escalating "
            "properly. This requires the per-fold load to move, not just the mean: the same two "
            "folds carrying it at every size is the failure mode below, not this one."
        ),
        "sign_and_magnitude_hold_but_folds_3_and_4_carry_it_at_every_size": (
            "one observation seen three times through a shared training split. NOT a replication. "
            "The arm is a bounded null and the ladder ends. Report the fold structure beside the "
            "mean every time the mean is quoted."
        ),
        "the_effect_is_specific_to_k206": (
            "the arm was reporting its own setting. Bounded null, ladder ends."
        ),
        "the_effect_grows_as_k_falls": (
            "consistent with retrieval mattering more where the context is more selective, which "
            "would be the first mechanistic signal in this arc. Escalate; do not write it without "
            "a further size below 138 and the fold structure checked."
        ),
        "k275_shows_less_than_k206": (
            "expected and uninformative on its own: any two contexts of 275 share at least half "
            "their donors, so the contrast is capped by construction. Read k138 against k206 for "
            "the size question and treat k275 as the ceiling check."
        ),
    },
    "reporting_rules": [
        "the per-fold values beside every mean, since the fold structure is the question",
        "no interval excluding zero is claimed unless it does",
        "an interval admitting a five percent relative gain against 0.4550 is a bounded null",
        "the forced overlap at k=275 stated wherever its contrast is quoted",
    ],
}, indent=1) + "\n")
print(f"[WROTE] {OUT}")
