"""Mutation-probe every guard: inject its named defect, watch the test fail, revert."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DRIVER = ROOT / "src/analysis/whole_model/transport_driver.py"
CONC = ROOT / "src/analysis/whole_model/transport_concordance.py"
ATTN = ROOT / "scripts/resdec_mhe/whole_model/run_attention_family_transport.py"

ATTN_TESTS = "tests/unit/analysis/whole_model/test_attention_family_transport.py"
TRIO_TESTS = "tests/unit/analysis/whole_model/test_gradient_trio_transport.py"

PROBES = [
    (
        "arm identity (a floor dir holding the observed summary)",
        DRIVER,
        "    observed = payload.get(\"input_shuffle\")\n    if observed != expected_shuffle:",
        "    observed = payload.get(\"input_shuffle\")\n    if False and observed != expected_shuffle:",
        [ATTN_TESTS + "::test_an_observed_summary_copied_into_a_floor_directory_raises",
         ATTN_TESTS + "::test_a_summary_with_no_arm_stamp_is_rejected_not_read_leniently",
         ATTN_TESTS + "::test_a_gene_axis_summary_copied_into_the_marginal_matched_directory_raises"],
    ),
    (
        "cohort identity (a summary in the other cohort's tree)",
        DRIVER,
        "    stamped = \"fold_ensembled\" in payload\n    if stamped != (expected_cohort == \"seaad\"):",
        "    stamped = \"fold_ensembled\" in payload\n    if False and stamped != (expected_cohort == \"seaad\"):",
        [ATTN_TESTS + "::test_a_rosmap_summary_copied_into_a_seaad_directory_raises",
         ATTN_TESTS + "::test_a_seaad_summary_copied_into_a_rosmap_directory_raises",
         TRIO_TESTS + "::test_a_rosmap_summary_copied_into_a_seaad_floor_directory_raises",
         TRIO_TESTS + "::test_a_seaad_summary_copied_into_a_rosmap_floor_directory_raises"],
    ),
    (
        "fold roster (a one-fold smoke or a resumed run that lost a fold)",
        DRIVER,
        "    if observed != tuple(int(f) for f in expected_folds):",
        "    if False and observed != tuple(int(f) for f in expected_folds):",
        [ATTN_TESTS + "::test_a_partial_fold_roster_is_rejected"],
    ),
    (
        "fill=None (a cell-type-set asymmetry unioned instead of raised)",
        DRIVER,
        "_FILL = None",
        "_FILL = 0.0",
        [ATTN_TESTS + "::test_a_cell_type_asymmetry_raises_under_the_fill_none_pin"],
    ),
    (
        "block selection (five readouts collapsing onto one)",
        DRIVER,
        "    block = spec.methods[method].block\n    if block is None:\n        return spec.scorer",
        "    block = spec.methods[method].block\n    if True:\n        return spec.scorer",
        [ATTN_TESTS + "::test_each_readout_is_scored_from_its_own_block",
         ATTN_TESTS + "::test_a_summary_missing_a_readout_block_fails_loudly_naming_the_path"],
    ),
    (
        "the per-CT statistic (the truncated rank list instead of mean_importance)",
        CONC,
        "    ranked = _require(method_block, \"rank_by_mean_importance\")\n    return {\n        str(item[\"cell_type\"]): float(item[\"mean_importance\"]) for item in ranked\n    }",
        "    _require(method_block, \"rank_by_mean_importance\")\n    return {\n        str(ct): float(-i)\n        for i, ct in enumerate(method_block[\"top_k_cell_types\"])\n    }",
        [ATTN_TESTS + "::test_attention_per_ct_scores_does_not_read_the_truncated_rank_lists",
         ATTN_TESTS + "::test_attention_per_ct_scores_matches_the_consensus_reference",
         ATTN_TESTS + "::test_attention_per_ct_scores_reads_the_readout_block"],
    ),
    (
        "the output stem (this family folded into the trio's file)",
        ATTN,
        "    name=\"attention_family_transport\",",
        "    name=\"gradient_trio_transport\",",
        [ATTN_TESTS + "::test_this_family_does_not_share_the_gradient_trio_file_or_bh_family",
         ATTN_TESTS + "::test_end_to_end_on_the_deployed_directory_layout"],
    ),
    (
        "the BH family name (this family adjusted inside the trio's)",
        ATTN,
        "BH_FAMILY = \"attention_family_observed_rosmap_vs_region\"",
        "BH_FAMILY = \"gradient_trio_observed_rosmap_vs_region\"",
        [ATTN_TESTS + "::test_this_family_does_not_share_the_gradient_trio_file_or_bh_family",
         ATTN_TESTS + "::test_end_to_end_on_the_deployed_directory_layout"],
    ),
    (
        "degeneracy (a NaN concordance reaching the output file)",
        DRIVER,
        "    if bad:\n        raise DegenerateResultError(",
        "    if False and bad:\n        raise DegenerateResultError(",
        [ATTN_TESTS + "::test_an_all_degenerate_comparison_raises_instead_of_reporting_nan",
         ATTN_TESTS + "::test_an_empty_family_raises_rather_than_writing_a_complete_looking_file"],
    ),
    (
        "the unit-count support check (a truncated summary scored on the wrong support)",
        DRIVER,
        "            elif int(value) != expected_n_units:",
        "            elif False:",
        [TRIO_TESTS + "::test_a_truncated_summary_raises_on_the_expected_unit_count"],
    ),
    (
        "n_perm >= 1000",
        DRIVER,
        "    if int(n_perm) < _MIN_PERM:",
        "    if False and int(n_perm) < _MIN_PERM:",
        [ATTN_TESTS + "::test_n_perm_below_1000_is_rejected"],
    ),
    (
        "region identity (one region's vector scored under another's name)",
        DRIVER,
        "    observed = payload[\"region\"]\n    if observed != expected_region:",
        "    observed = payload[\"region\"]\n    if False and observed != expected_region:",
        [ATTN_TESTS + "::test_a_summary_from_another_region_raises",
         ATTN_TESTS + "::test_a_floor_arm_from_another_region_raises",
         ATTN_TESTS + "::test_a_rosmap_summary_carrying_a_region_raises",
         TRIO_TESTS + "::test_a_summary_from_another_region_raises"],
    ),
    (
        "region stamp presence (a payload whose region cannot be established)",
        DRIVER,
        "    if \"region\" not in payload:",
        "    if False and \"region\" not in payload:",
        [ATTN_TESTS + "::test_a_summary_with_no_region_stamp_is_rejected_not_read_leniently"],
    ),
    (
        "FLOOR-vs-FLOOR (the ROSMAP OBSERVED vector paired with a region floor)",
        DRIVER,
        "                ros_floor_vec, reg_floor_vec = align_named(\n                    ros_floors[kind],",
        "                ros_floor_vec, reg_floor_vec = align_named(\n                    ros_observed,",
        [ATTN_TESTS + "::test_end_to_end_on_the_deployed_directory_layout",
         TRIO_TESTS + "::test_input_driven_is_floor_versus_floor_not_observed_versus_floor"],
    ),
]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run(selectors: list[str]) -> int:
    return subprocess.run(
        [".venv/bin/python", "-m", "pytest", *selectors, "-q", "-n0", "--no-header"],
        cwd=ROOT, capture_output=True, text=True,
    ).returncode


def main() -> int:
    failures = []
    for label, path, old, new, selectors in PROBES:
        before_md5, text = md5(path), path.read_text()
        assert text.count(old) == 1, f"{label}: anchor not unique in {path}"
        # baseline: the tests must PASS unmutated, so a green probe cannot be a
        # test that was already failing for some other reason
        if run(selectors) != 0:
            failures.append(f"{label}: BASELINE ALREADY RED")
            continue
        path.write_text(text.replace(old, new))
        rc = run(selectors)
        path.write_text(text)
        assert md5(path) == before_md5, f"{label}: revert did not restore {path}"
        # and the tests must be green again once reverted, so the probe left nothing
        reverted_rc = run(selectors)
        status = "FAILED-AS-REQUIRED" if rc != 0 else "!!! STILL PASSED !!!"
        if rc == 0:
            failures.append(label)
        if reverted_rc != 0:
            failures.append(f"{label}: RED AFTER REVERT")
        print(f"{status:22s} | reverted={'green' if reverted_rc == 0 else 'RED'} | {label}")
    print()
    print("all probes failed on their own defect" if not failures else f"PROBLEMS: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
