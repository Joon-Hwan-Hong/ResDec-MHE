"""Mutation-probe every guard added for the label-based transport family.

Each probe: apply an exact string replacement to a production file, run the ONE test
that names the defect, require it to FAIL, revert, and require the file to be restored
byte-for-byte. A probe whose test still passes means the guard is unverified or is
masked by an upstream one.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DRIVER = ROOT / "src/analysis/whole_model/transport_driver.py"
SCORERS = ROOT / "src/analysis/whole_model/transport_concordance.py"
TESTS = "tests/unit/analysis/whole_model/test_label_based_transport.py"

PROBES = [
    (
        "explicit cohort stamp must EQUAL the path's cohort",
        DRIVER,
        '    observed = block["cohort"]\n    if observed != expected_cohort:',
        '    observed = block["cohort"]\n    if False:',
        f"{TESTS}::test_a_rosmap_summary_read_from_a_region_directory_raises "
        f"{TESTS}::test_a_region_summary_read_from_the_rosmap_directory_raises",
    ),
    (
        "the seaad-only branch refuses a cohort/region stamp on the ROSMAP path",
        DRIVER,
        "        present = sorted(key for key in (\"cohort\", \"region\") if key in block)\n"
        "        if present:",
        "        present = sorted(key for key in (\"cohort\", \"region\") if key in block)\n"
        "        if False:",
        f"{TESTS}::test_the_loco_rosmap_branch_is_refused_by_the_stamps_it_must_not_carry "
        f"{TESTS}::test_a_region_summary_read_from_the_rosmap_directory_raises",
    ),
    (
        "the explicit cohort stamp is REQUIRED, not lenient when absent",
        DRIVER,
        '    if "cohort" not in block:\n        raise CorruptInputError(',
        '    if False:\n        raise CorruptInputError(',
        f"{TESTS}::test_a_rosmap_summary_read_from_a_region_directory_raises",
    ),
    (
        "the region check reads the PROVENANCE-scoped stamps for a provenance producer",
        DRIVER,
        "    payload = _stamp_block(payload, stamps)\n"
        '    if "region" not in payload:',
        "    payload = payload\n"
        '    if "region" not in payload:',
        f"{TESTS}::test_one_region_summary_read_under_another_region_name_raises",
    ),
    (
        "the arm check runs for every producer that stamps an arm",
        DRIVER,
        "    if not stamps.arm:\n        return\n    observed = payload.get",
        "    if True:\n        return\n    observed = payload.get",
        f"{TESTS}::test_a_shuffle_arm_summary_in_the_observed_directory_raises "
        f"{TESTS}::test_an_unstamped_arm_raises_for_a_producer_that_stamps_one",
    ),
    (
        "an unrecognised stamp policy raises rather than falling through",
        DRIVER,
        "    if stamps.cohort not in COHORT_STAMPS:",
        "    if False:",
        f"{TESTS}::test_an_unrecognised_stamp_policy_raises_rather_than_falling_through",
    ),
    (
        "a floorless family reads NO floor arm",
        DRIVER,
        "    floors = tuple(spec.floors)",
        "    floors = tuple(SHUFFLE_KINDS)",
        f"{TESTS}::test_no_shuffle_arm_directory_is_read "
        f"{TESTS}::test_the_output_carries_no_input_driven_and_no_floor_concordance",
    ),
    (
        "a floorless family writes NO floor block",
        DRIVER,
        '            per_region[region] = {"observed": observed}\n            if floors:',
        '            per_region[region] = {"observed": observed, "floor": {}}\n            if floors:',
        f"{TESTS}::test_the_output_carries_no_input_driven_and_no_floor_concordance",
    ),
    (
        "a method with no scorer anywhere raises",
        DRIVER,
        "    if scorer is None:\n        raise ValueError(",
        "    if False:\n        raise ValueError(",
        f"{TESTS}::test_a_method_with_no_scorer_anywhere_raises",
    ),
    (
        "the SEA-AD relpath is the method's own, not the mirrored default",
        DRIVER,
        "        template = entry.seaad_relpath\n        if template is None:",
        "        template = None\n        if template is None:",
        f"{TESTS}::test_summary_path_resolves_each_cohort_under_its_own_root "
        f"{TESTS}::test_loco_places_the_region_at_a_different_depth_than_the_other_two",
    ),
    (
        "a missing pseudobulk root is fatal",
        DRIVER,
        '    if not root.is_dir():\n        raise FileNotFoundError(f"required pseudobulk root not found: {root}")',
        "    if not root.is_dir():\n        return []",
        f"{TESTS}::test_a_missing_pseudobulk_root_is_fatal_and_names_the_root",
    ),
    (
        "donor overlap is the INTERSECTION, not the union",
        DRIVER,
        "        [len(sets[a] & sets[b]) for b in regions] for a in regions",
        "        [len(sets[a] | sets[b]) for b in regions] for a in regions",
        f"{TESTS}::test_the_donor_overlap_is_reported_beside_the_region_matrix",
    ),
    (
        "CMI scores the CONDITIONAL MI, not the delta",
        SCORERS,
        'return _per_cell_type_field(summary, "conditional_mi_given_pathology")',
        'return _per_cell_type_field(summary, "delta")',
        f"{TESTS}::test_cmi_scorer_reads_the_conditional_mi_not_the_unconditional_and_not_the_delta",
    ),
    (
        "CMI scores the CONDITIONAL MI, not the unconditional",
        SCORERS,
        'return _per_cell_type_field(summary, "conditional_mi_given_pathology")',
        'return _per_cell_type_field(summary, "unconditional_mi")',
        f"{TESTS}::test_cmi_scorer_reads_the_conditional_mi_not_the_unconditional_and_not_the_delta",
    ),
    (
        "Wasserstein scores the per-gene MEAN, not the top10",
        SCORERS,
        'return _per_cell_type_field(summary, "wasserstein_per_gene_mean")',
        'return _per_cell_type_field(summary, "wasserstein_per_gene_top10")',
        f"{TESTS}::test_wasserstein_scorer_reads_the_per_gene_mean_not_the_top10",
    ),
    (
        "LOCO NEGATES the residual delta-R2",
        SCORERS,
        'return _per_cell_type_field(summary, "delta_r2_vs_canonical", sign=-1.0)',
        'return _per_cell_type_field(summary, "delta_r2_vs_canonical", sign=1.0)',
        f"{TESTS}::test_loco_scorer_negates_the_residual_delta_r2",
    ),
    (
        "LOCO scores the RESIDUAL target, not the base one",
        SCORERS,
        'return _per_cell_type_field(summary, "delta_r2_vs_canonical", sign=-1.0)',
        'return _per_cell_type_field(summary, "base_delta_r2", sign=-1.0)',
        f"{TESTS}::test_loco_scorer_negates_the_residual_delta_r2",
    ),
    (
        "a duplicated cell type raises",
        SCORERS,
        "        if cell_type in scores:\n            raise ValueError(",
        "        if False:\n            raise ValueError(",
        f"{TESTS}::test_a_duplicated_cell_type_raises_rather_than_keeping_the_last_record",
    ),
]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run(selection: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [
            str(ROOT / ".venv/bin/python"), "-m", "pytest", "-q", "-n0",
            "--no-header", "-p", "no:cacheprovider", *selection.split(),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "SCIPY_ARRAY_API": "1",
            "PYTHONPATH": str(ROOT),
            "OMP_NUM_THREADS": "1",
            "HOME": "/home/bic/joonh",
        },
    )
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1:]
    return proc.returncode == 0, (tail[0] if tail else "<no output>")


def main() -> int:
    failures = 0
    for name, path, old, new, selection in PROBES:
        before = path.read_text()
        digest = md5(path)
        if before.count(old) != 1:
            print(f"[SKIP-ERROR] {name}: anchor matched {before.count(old)} times")
            failures += 1
            continue
        path.write_text(before.replace(old, new))
        passed, line = run(selection)
        path.write_text(before)
        assert md5(path) == digest, f"{path} not restored after probe {name!r}"
        verdict = "MASKED / UNVERIFIED" if passed else "fails as required"
        print(f"[{'FAIL' if passed else 'OK'}] {name}\n      -> {line}  ({verdict})")
        failures += int(passed)
    print(f"\n{len(PROBES) - failures}/{len(PROBES)} probes fail on their own defect")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
