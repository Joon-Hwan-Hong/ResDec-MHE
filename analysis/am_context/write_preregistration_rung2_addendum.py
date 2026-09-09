"""Two numbers re-measured on the real rung-2 key, recorded BEFORE any rung-2 arm was built.

WHY AN ADDENDUM AND NOT AN EDIT. The rung-2 pre-registration was written at 15:15 against the
rung-1 key, because the stacked key did not exist yet, and two of its numbers were labelled
provisional at the time. Both have now been re-measured on the real key and both change what a
contrast will mean, so they have to be on record before the run. Editing the original file in place
would destroy the timestamp that makes it a pre-registration at all, so this is a separate file with
its own timestamp, and the original stays exactly as written.

Writes `outputs/canonical/am_context_preregistration_rung2_addendum.json`. Refuses to overwrite.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_context_preregistration_rung2_addendum.json"

if OUT.exists():
    raise SystemExit(f"{OUT} already exists; an addendum recorded before a run is written once.")

PAYLOAD = {
    "what": "two properties of the rung-2 design, re-measured on the real stacked key and recorded "
            "before any rung-2 arm was built",
    "amends": "am_context_preregistration_rung2_k206.json",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip(),
    "no_arm_has_been_built": "no rung-2 npz exists under any am_context_*_stacked_* tree at the "
                             "time of writing; the only rung-2 artifacts are the key itself and "
                             "the two preflight measurements recorded here",

    "one_the_arm_versus_matched_contrast_is_power_limited": {
        "measured": {
            "mean_jaccard_between_the_arm_and_the_matched_control": 0.6277,
            "expected_if_the_two_keys_were_independent": 0.3323,
            "source": "outputs/canonical/am_context_preflight_k206_stacked.json",
            "on_the_rung1_key_it_was": 0.7413,
        },
        "why": "both keys hold the same per-donor coverage pattern by design, because that is what "
               "makes them differ in carrying blood and in nothing else, and that shared masking "
               "dominates the geometry",
        "committed_reading": (
            "the two arms share about 63 per cent of their context donors, so `retrieval_am minus "
            "retrieval_matched` cannot resolve a small difference. A null on that contrast is a "
            "statement about the DESIGN'S RESOLUTION and never a demonstration that the two keys "
            "retrieve alike. Report the overlap beside the contrast every time the contrast is "
            "quoted. This is an analysis property to state, not a reason to drop the arm: it is "
            "still the only control that separates 'blood is a good retrieval key' from 'a key "
            "that sorts donors by outcome is'."
        ),
    },

    "two_a_quarter_of_the_arms_context_is_decided_by_a_tie": {
        "measured": {
            "context_slots_decided_by_a_tie_break": 17954,
            "context_slots_total": 71276,
            "fraction": 0.2519,
            "per_fold": [4585, 2645, 3786, 2824, 4114],
            "tissue_key_for_comparison": 0,
            "source": "outputs/canonical/am_context_tie_exposure_k206_stacked.json",
            "on_the_rung1_key_it_was": 0,
        },
        "why": "170 of 516 donors carry no assay, so their key is identical: every component at the "
               "training mean and every missingness bit set, a tied group of about 135 in each "
               "fold's training pool. The rung-1 key had 45 dimensions and put that group outside "
               "the k=206 cut for every query; the stacked key has 5 components, distances compress, "
               "and the group now straddles the cut",
        "committed_reading": (
            "about a quarter of each retrieved context is filled with donors THE KEY CANNOT "
            "DISTINGUISH, drawn at random from the tied group by a seeded tie-break. The arm is "
            "therefore weakened by construction relative to a key that resolves its whole context, "
            "and a null must be read with that stated. It is not a defect in the key and not a "
            "reason to change k: k=206 is set by the disjointness rule, and shrinking it to dodge "
            "the tie group would break the rule that makes the random control readable."
        ),
        "why_the_tie_break_rule_matters_here": (
            "under the position tie-break this producer used until today, a quarter of every "
            "rung-2 context would have been chosen by the donor roster's ordering rather than by "
            "the key. The seeded tie-break makes it a random draw from the donors the key genuinely "
            "cannot separate, which is the correct behaviour. On rung 1 that fix was prophylactic "
            "and provably inert at 692 of 692 contexts; on rung 2 it is load-bearing."
        ),
    },

    "three_the_stacked_key_partitions_where_the_rung1_key_concentrated": {
        "measured": {
            "sd_of_context_means_over_random_expectation": {
                "stacked_key": 1.1919, "rung1_45dim_signature": 0.5497,
                "random": 0.9512, "tissue": 1.1160, "matched_control": 1.0762,
            },
            "spearman_context_mean_y_vs_query_y": {
                "stacked_key": 0.2151, "rung1_45dim_signature": 0.2178,
                "random": 0.0354, "tissue": 0.4378, "matched_control": 0.1857,
                "stacked_scrambled": -0.0392,
            },
            "outcome_variance_ratio_inside_context": {"stacked_key": 0.9678},
        },
        "committed_reading": (
            "this is the pre-run evidence that rung 2 tests a genuinely different key rather than a "
            "relabelled one. The two keys sort training donors by outcome almost identically, "
            "+0.2151 against +0.2178, but they do it in opposite geometries: the rung-1 key spread "
            "its context means at 0.55 of the random expectation, concentrating on a central hub, "
            "while the stacked key spreads them at 1.19, partitioning the training split. If rung 2 "
            "also lands at rung 1's level, that null is the stronger one, because it would hold "
            "across two keys that retrieve in opposite ways."
        ),
        "and_the_matched_control_is_well_matched": (
            "query-side sorting +0.1857 against the arm's +0.2151, where on the rung-1 key the same "
            "construction reached +0.1471 against +0.2178. The calibration is training-side and the "
            "query side is an outcome, so this is a report and not a target that was hit."
        ),
    },
}

OUT.write_text(json.dumps(PAYLOAD, indent=1) + "\n")
print(f"[WROTE] {OUT}")
