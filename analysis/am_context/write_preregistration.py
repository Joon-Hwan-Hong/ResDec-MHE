"""Write down what this arm is expected to show, before the numbers exist.

WHY THIS FILE EXISTS. Everything in it is already measured and already in the preflight artifacts;
what is not yet fixed is what each possible outcome would MEAN. Deciding that after seeing the
result is how a weak number becomes a disappointment instead of a measurement, and how a strong one
becomes a story. So the readings are committed here first, keyed to the diagnostics that are already
on disk.

Writes `outputs/canonical/am_context_preregistration_k206.json`. Refuses to overwrite, because a
pre-registration rewritten after the run is not one.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_context_preregistration_k206.json"

if OUT.exists():
    raise SystemExit(
        f"{OUT} already exists. A pre-registration is written once, before the run; rewriting it "
        "afterwards is not one. Delete it deliberately if the run it describes never happened."
    )

PAYLOAD = {
    "what": "the expected outcome of rung 1 of the ante-mortem-as-context arm, written before the "
            "five-fold run and against diagnostics already on disk",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip(),
    "arm": "each query donor's TabPFN context is the 206 training donors nearest it in the 45-dim "
           "five-platform ante-mortem signature space; a donor carrying no assay keeps the full "
           "training context, so the design is strictly nested over all 516 donors",
    "context_k": 206,
    "k_rule": "floor(412 / 2), where 412 is the smaller of the folds' training splits. Above 206 a "
              "retrieved context and its matched random control of the same size are forced to "
              "share 2k - n donors, so the contrast between them is capped by construction. No "
              "held-out outcome enters the choice.",
    "measured_before_the_run": {
        "context_size_cost_r2": {
            "source": "outputs/canonical/am_context_size_curve.json",
            "full_context_fold_mean_r2": 0.4190,
            "k200_fold_mean_r2": 0.3722,
            "note": "every retrieval arm pays about -0.047 R2 for having a context of 206 instead "
                    "of 412, which is why retrieval_am minus retrieval_random is the readable "
                    "contrast and retrieval_am minus full_context is not",
        },
        "key_sorting_at_k206": {
            "source": "outputs/canonical/am_context_preflight_k206.json",
            "spearman_context_mean_y_vs_query_y": {
                "antemortem": 0.2178, "random": 0.0354, "tissue": 0.4378,
                "antemortem_scrambled": 0.0547,
            },
            "folds_positive_of_5": {
                "antemortem": 5, "random": 3, "tissue": 5, "antemortem_scrambled": 4,
            },
            "outcome_variance_ratio_inside_context": {
                "antemortem": 0.9578, "random": 1.0046, "tissue": 1.0370,
                "antemortem_scrambled": 0.9975,
            },
            "sd_of_context_means_over_random_expectation": {
                "antemortem": 0.5497, "random": 0.9512, "tissue": 1.1160,
                "antemortem_scrambled": 0.4272,
            },
            "distinct_training_donors_ever_a_neighbour_of_412": {
                "antemortem": 382.4, "random": 412.8, "tissue": 364.0,
                "antemortem_scrambled": 382.4,
            },
        },
    },
    "expectation": (
        "The tissue key sorts training donors by outcome about twice as strongly as the "
        "ante-mortem key, at Spearman +0.4378 against +0.2178 with 5 of 5 folds positive for both, "
        "and it spreads its context means ABOVE what a random draw gives (1.12x) where the "
        "ante-mortem key spreads them BELOW (0.55x) while touching only 382 of 412 training donors. "
        "So the ante-mortem key narrows the comparison group weakly and CENTRALLY: it concentrates "
        "on a common subset rather than partitioning the training split by outcome. On that basis "
        "the ante-mortem arm is EXPECTED to beat its random control by little or nothing, and is "
        "NOT expected to beat the tissue control. Ante-mortem beating tissue would be the "
        "interesting outcome and it is not the expected one."
    ),
    "readings_committed_in_advance": {
        "retrieval_am_minus_retrieval_random_clearly_positive": (
            "the ante-mortem key chooses a better comparison group than chance at the same context "
            "size, which is the seam working; it would stand even though the same signature carries "
            "no linear readout of the target, and would say retrieval uses similarity structure "
            "that a linear readout does not"
        ),
        "retrieval_am_minus_retrieval_random_bounded_near_zero": (
            "a bounded null on a WEAK, CENTRAL key, never a demonstration that retrieval does not "
            "help. The pre-run diagnostics fix which of the two it is: a key whose context means "
            "spread at 0.55 of random and whose contexts hold 4.2 percent less outcome variance "
            "than the training split has narrowed the comparison group only slightly, so a null "
            "here is a statement about a mean-filled Euclidean key over 45 dimensions and the next "
            "move is a better key, not abandoning the seam. Report the interval with its relative "
            "size against the arm's own R2; an interval admitting a five percent relative gain is a "
            "bounded null"
        ),
        "retrieval_am_minus_retrieval_tissue_positive": (
            "the interesting outcome, and the one the pre-run diagnostics do not predict. Ante-"
            "mortem similarity would be choosing a comparison group the model cannot compute for "
            "itself from the tissue it is already fitted on. Escalate before writing it: check the "
            "device price and the per-fold consistency first"
        ),
        "retrieval_am_minus_retrieval_tissue_negative": (
            "expected. The model's own tissue similarity is the better retrieval key, which is a "
            "result about where donor similarity lives and not a failure of the ante-mortem data"
        ),
        "retrieval_am_minus_retrieval_scrambled_key_near_zero": (
            "whatever the ante-mortem key achieves is achieved by WHO WAS ASSAYED rather than by "
            "the blood; SomaScan coverage alone splits the cohort by 0.53 sd of cognition, so this "
            "is the live alternative and not a formality"
        ),
        "any_arm_minus_full_context_negative": (
            "expected for every retrieval arm and not a finding: the measured cost of a 206-donor "
            "context is about -0.047 R2 and every arm pays it. Only the arm-minus-control "
            "contrasts, where both sides pay it, are readable"
        ),
        "device_price_larger_than_any_retrieval_contrast": (
            "nothing in the report is readable; the retrieval family would have to be rebuilt on "
            "one processor before any contrast means anything"
        ),
    },
    "reporting_rules_fixed_in_advance": [
        "every contrast reported over all 516 donors AND over the 346 who carry an assay, because "
        "the design is nested and the two answer different questions",
        "the 346 covered donors are the sample, never a shortfall",
        "no null affirmed: 'no detectable change' with the detectable effect size beside it",
        "the n beside every number and the effect size beside every p",
        "one common paired bootstrap for every arm, so each contrast is differenced inside a draw",
    ],
}

OUT.write_text(json.dumps(PAYLOAD, indent=1) + "\n")
print(f"[WROTE] {OUT}")
