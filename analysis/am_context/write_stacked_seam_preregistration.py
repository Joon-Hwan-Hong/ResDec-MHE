"""What a gain on the stacked block would have to look like to be attributable, written first.

The record says what to expect: the last time a five-platform block gained +0.020 at this seam, the
controls took all of it. Naming that outcome in advance is what stops it being re-read afterwards as
a surprise.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_stacked_seam_preregistration.json"
if OUT.exists():
    raise SystemExit(f"{OUT} exists; a pre-registration is written once, before its run.")

OUT.write_text(json.dumps({
    "what": "the reading of the tabular-base seam on the stacked full-analyte-panel representation, "
            "written before the run",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=False).stdout.strip(),
    "key": {"path": "outputs/canonical/antemortem_stacked_key_per_fold.npz",
            "sha256_prefix": "1cfb7c1a8f52189a", "construction": "inner-single",
            "block_width_columns": 10, "coverage": "346 of 516 donors in every fold"},
    "seam": "the ante-mortem block is appended to the fold's top-2000 tissue columns INSIDE the "
            "deployed TabPFN base, which is the EXP-367 and EXP-375 seam, not the retrieval seam "
            "that the closed arc tested",
    "arms": ["deployed tissue-only base", "fused", "content-shuffled control",
             "coverage-scrambled control"],
    "why_this_run_exists": (
        "EXP-367, EXP-368, EXP-371 and EXP-379 all fed the model the 8-component-per-platform "
        "signature block, which is now measured not to reach the target at fold-wise +0.0372, "
        "pooled -0.0012, z -0.11 over 200 permutations against a detectable 0.1501, where the "
        "stacked full panels reach +0.1841, pooled +0.1572, z +3.17 on the same 346 donors and "
        "folds. So those bounded nulls bound what THAT BLOCK does at those seams and were never a "
        "test of blood inside the model."
    ),

    "comparators_on_record_and_not_to_be_moved": {
        "EXP-367 metabolome-only, 8 columns": {
            "fused_minus_deployed": [0.0014, [-0.0163, 0.0194]],
            "shuffled_minus_deployed": 0.0023,
        },
        "EXP-375 five-platform signature, 45 columns": {
            "fused_minus_deployed": [0.0203, [0.0002, 0.0412]],
            "shuffled_minus_deployed": [0.0222, [0.0015, 0.0438]],
            "scrambled_minus_deployed": [0.0144, [-0.0020, 0.0322]],
            "content_effect_fused_minus_shuffled": [-0.0019, [-0.0068, 0.0028]],
        },
    },

    "what_a_gain_would_have_to_look_like_to_be_attributable": (
        "the fused arm gaining over deployed is NOT the claim and never was: EXP-375's +0.0203 "
        "cleared its interval and was still unattributable. The claim requires "
        "fused_minus_shuffled, the content effect, to be positive with an interval excluding zero, "
        "because the shuffle holds the column count, every donor's coverage pattern and every "
        "column's marginal and destroys only which donor each row belongs to. A gain whose content "
        "effect covers zero is the design getting wider, whatever the columns contain."
    ),
    "the_outcome_the_record_says_to_expect": (
        "a fused gain over deployed with a content shuffle that matches or exceeds it, giving a "
        "content effect at or below zero. THE CONCLUSION FROM THAT IS FIXED NOW: the stacked "
        "representation reaching the target as a ridge does not make it readable inside the base, "
        "and the seam is bounded by the design's width rather than by what the block knows. It "
        "would NOT be evidence that blood carries nothing, because the same block predicts the "
        "target at z +3.17 outside the model; it would be evidence about this seam."
    ),

    "design_width_is_measured_here_and_not_inherited": {
        "why": "EXP-367 diagnosed dilution as why 8 columns among 2,008 do nothing, so width is an "
               "axis and EXP-375's reading was taken at 45 columns. The stacked block is 10.",
        "the_instrument": "the SHUFFLED arm's gain over deployed is the width contribution with the "
                          "content pairing destroyed, and it is now measured at three widths on the "
                          "same folds, donors and bootstrap structure: +0.0023 at 8 columns "
                          "(EXP-367), this run at 10, and +0.0222 at 45 columns (EXP-375). The "
                          "coverage-scrambled arm at +0.0144 on 45 columns is the same quantity "
                          "with coverage moved as well.",
        "committed_reading": "if this run's shuffled arm lands near EXP-367's +0.0023 rather than "
                             "near EXP-375's +0.0222, width rather than platform count is what "
                             "drove EXP-375's movement, and the 45-column reading must not be "
                             "carried onto a 10-column block.",
    },

    "controls_and_their_treatment_took_checks": {
        "content_shuffle": "each platform's components permuted among the donors THAT platform "
                           "covers, separately for context and query; check the fraction of rows "
                           "moved per platform, fold and block",
        "coverage_scramble": "whole donor rows permuted across every donor; check the fraction "
                             "moved AND the per-platform coverage-to-target gap in sd before and "
                             "after, since SomaScan coverage alone splits the cohort by 0.53 sd",
        "why_both": "without them a gain on the stacked block is the same unattributable +0.020 "
                    "that EXP-373 could not place",
    },
    "reporting_rules": [
        "lead with the effect size and the per-fold structure, not a folds-up count",
        "an interval admitting a five percent relative gain against 0.4550 is a bounded null and "
        "never an absence",
        "partial coverage across 346 of 516 donors is the sample",
        "every arm on one paired bootstrap with the deployed base as reference",
        "the key's sha256 in every report",
    ],
}, indent=1) + "\n")
print(f"[WROTE] {OUT}")
