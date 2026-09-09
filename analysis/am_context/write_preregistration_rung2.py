"""Write down what this arm is expected to show, before the numbers exist.

WHY THIS FILE EXISTS. Everything in it is already measured and already in the preflight artifacts;
what is not yet fixed is what each possible outcome would MEAN. Deciding that after seeing the
result is how a weak number becomes a disappointment instead of a measurement, and how a strong one
becomes a story. So the readings are committed here first, keyed to the diagnostics that are already
on disk.

Writes `outputs/canonical/am_context_preregistration_rung2_k206.json`. Refuses to overwrite, because a
pre-registration rewritten after the run is not one.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_context_preregistration_rung2_k206.json"

if OUT.exists():
    raise SystemExit(
        f"{OUT} already exists. A pre-registration is written once, before the run; rewriting it "
        "afterwards is not one. Delete it deliberately if the run it describes never happened."
    )

PAYLOAD = {
    "what": "the expected outcome of rung 2 of the ante-mortem-as-context arm, written before the "
            "five-fold run",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip(),
    "arm": "each query donor's TabPFN context is the 206 training donors nearest it under the "
           "STACKED FULL-ANALYTE-PANEL key: one supervised projection per platform of that "
           "platform's whole analyte panel onto the co-pathology resilience residual, fitted "
           "per fold on training donors only, inner out-of-fold for training carriers and "
           "out-of-sample for held-out donors. A donor carrying no assay keeps the full training "
           "context, so the design is strictly nested over all 516 donors.",
    "context_k": 206,
    "why_a_second_rung": (
        "rung 1 cannot separate two explanations of its null: retrieval on ante-mortem similarity "
        "does not help this model, or the 45-dim signature is too weak a key to test it with. "
        "Three independent readings say that block is weak. It does not reach the target as a "
        "ridge, at fold-wise Pearson +0.0372 against a detectable 0.1501 where the stacked panels "
        "reach +0.1841. It sorts training donors by outcome at Spearman +0.2178 where the tissue "
        "key reaches +0.4378. And it bought nothing over a random context of the same size. The "
        "stacked representation reaches the target, so keying on it separates the key from the "
        "concept."
    ),
    "arms": {
        "retrieval_am": "the stacked full-analyte-panel key",
        "retrieval_random": "k drawn at random, the same context-size change with no retrieval",
        "retrieval_tissue": "k nearest in the fold's top-2000 tissue columns, standardised on "
                            "training donors; the similarity the model can already compute",
        "retrieval_scrambled_key": "the stacked key permuted across donors, so coverage lands on "
                                   "different people",
        "retrieval_matched": "REQUIRED, NOT OPTIONAL. A tissue-derived supervised key carrying no "
                             "blood, matched to the arm's key on how well it sorts TRAINING donors "
                             "by outcome, with the same dimensionality, geometry and per-donor "
                             "coverage pattern. Without it a positive result cannot be read: the "
                             "arm's key is a supervised projection onto the target, and a key that "
                             "sorts donors by outcome retrieves outcome-homogeneous contexts "
                             "whatever it is built from.",
    },
    "matched_control_construction": (
        "one ridge per coordinate on a DISJOINT strided block of the fold's top-2000 tissue "
        "columns predicting the same target, training donors only, inner out-of-fold for training "
        "donors and out-of-sample for held-out donors, then degraded by seeded noise until its "
        "TRAINING-side sorting rho matches the arm's. The calibration is training-side because "
        "tuning it until the query-side sorting matched would choose a hyperparameter using the "
        "outcomes the arm is scored against. The achieved query-side "
        "spearman_context_mean_y_vs_query_y is reported as an outcome beside its target, never "
        "tuned to hit it."
    ),
    "matched_control_direction_of_conservatism": (
        "a tissue-derived key is not an arbitrary key: it is built from the information the fit "
        "already has, so the arm must beat a control drawn from the model's own material and the "
        "comparison is conservative in that direction. The unsupervised tissue key sits beside it, "
        "which is what makes the pair readable."
    ),
    "the_bar_this_has_to_clear": {
        "source": "outputs/canonical/am_context_arms_scores_k206_cuda.json, rung 1",
        "tissue_minus_random_all_516_donors": {"d_r2": 0.0189, "ci95": [-0.0119, 0.0490]},
        "tissue_minus_random_covered_346_donors": {"d_r2": 0.0338, "ci95": [-0.0081, 0.0775]},
        "rung1_am_minus_random_all_516": {"d_r2": -0.0099, "ci95": [-0.0424, 0.0261]},
    },
    "readings_committed_in_advance": {
        "stacked_beats_random_AND_the_matched_control_beats_random_equally": (
            "a key that sorts donors by outcome retrieves better, and blood is one way to build "
            "such a key rather than a special one. This is a result about supervised retrieval and "
            "NOT about blood, and it must not be written as an ante-mortem finding."
        ),
        "stacked_beats_random_AND_beats_the_matched_control": (
            "THE ONLY OUTCOME THAT SAYS BLOOD SIMILARITY IS DOING THE WORK. Two keys sorting "
            "training donors by outcome equally well, one built from blood and one from the "
            "tissue the model already has, and the blood one choosing better comparison groups. "
            "Escalate before writing it: check the device price, the achieved matching, and the "
            "per-fold consistency first."
        ),
        "stacked_lands_at_rung_1s_level": (
            "the 45-dim signature was not the limitation. Two keys of very different strength, one "
            "reaching the target and one not, both buying nothing over a random context of the "
            "same size, is evidence about RETRIEVAL on this model rather than about either key, "
            "and it is the reading rung 1 alone could not support."
        ),
        "stacked_beats_random_but_not_tissue": (
            "consistent with rung 1: donor similarity for this target lives in the tissue the "
            "model is already fitted on, and blood is a weaker route to the same thing."
        ),
        "the_matched_control_missed_its_target_rho": (
            "the control is not the control that was designed and no contrast against it is "
            "readable; report the achieved and target rho and rebuild before reading anything."
        ),
    },
    "reporting_rules_fixed_in_advance": [
        "every contrast over all 516 donors AND over the donors the key populates",
        "no null affirmed: 'no detectable change' with the detectable effect size beside it",
        "the bounded null quoted at 5.7 percent relative against the 0.4550 whole-model labelled "
        "ceiling for comparability with this programme's other entries, with the base-relative "
        "figure against the 0.4189 tabular base stated once beside it and each denominator named",
        "the device price re-measured on this family's own reference, its own bootstrap, no CPU "
        "arms pooled in",
        "the new key's sorting diagnostics printed beside rung 1's so the two keys are readable "
        "against each other",
    ],
}

OUT.write_text(json.dumps(PAYLOAD, indent=1) + "\n")
print(f"[WROTE] {OUT}")
