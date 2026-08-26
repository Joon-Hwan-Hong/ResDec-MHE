"""Mutation-probe harness: apply one exact-string mutation, run pytest, revert."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "scripts/resdec_mhe/interpretability/run_resilience_analyses.py"

PROBES = {
    "G1_seaad_interp_root": (
        '_SEAAD_INTERP_ROOT = "outputs/replication/seaad/interpretability"',
        '_SEAAD_INTERP_ROOT = "outputs/replication/seaad/interp_TYPO"',
    ),
    "G2_concrete_outdir_default": (
        'p.add_argument("--out-dir", default=None)',
        'p.add_argument("--out-dir", default="outputs/canonical/interpretability")',
    ),
    "G3_subcommand_guard": (
        "        if args.cmd not in _SEAAD_SUBCOMMANDS:",
        "        if False:",
    ),
    "G4_source_guard": (
        "    if args.cohort == \"seaad\" and source not in _SEAAD_SOURCES:",
        "    if False:",
    ),
    "G5_zero_padded_z": (
        '_SEAAD_Z_COLS = ("neuropath_gpath_mirror",)',
        '_SEAAD_Z_COLS = ("neuropath_gpath_mirror", "neuropath_gpath_mirror")',
    ),
    "G6_y_is_prediction": (
        '    Y = res["prediction"].reindex(subj_ids).to_numpy(dtype=float)',
        '    Y = res["residual"].reindex(subj_ids).to_numpy(dtype=float)',
    ),
    "G7_roster_coverage": (
        "    missing = [sid for sid in subj_ids if sid not in res.index]",
        "    missing = []",
    ),
    "G8_no_stamp": (
        "    stamp_provenance(\n        out,",
        "    dict(\n        out,",
    ),
    "G9_rosmap_z_cols": (
        '_ROSMAP_Z_COLS = ("gpath", "amylsqrt", "tangsqrt")',
        '_ROSMAP_Z_COLS = ("gpath",)',
    ),
}

TEST = "tests/unit/interpretability/test_resilience_analyses_cohort_seam.py"


def run_pytest():
    return subprocess.run(
        [".venv/bin/python", "-m", "pytest", TEST, "-n0", "-q", "--no-header",
         "--tb=no", "-rf"],
        cwd=ROOT, capture_output=True, text=True,
        env={"SCIPY_ARRAY_API": "1", "PYTHONPATH": str(ROOT),
             "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
    )


def main():
    original = SRC.read_text()
    h0 = hashlib.sha256(original.encode()).hexdigest()
    for name in (sys.argv[1:] or PROBES):
        old, new = PROBES[name]
        assert original.count(old) == 1, f"{name}: anchor count {original.count(old)}"
        SRC.write_text(original.replace(old, new))
        try:
            r = run_pytest()
        finally:
            SRC.write_text(original)
        assert hashlib.sha256(SRC.read_text().encode()).hexdigest() == h0, "revert failed"
        tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-40:]
        print(f"\n===== {name}: rc={r.returncode} =====")
        print("\n".join(tail))


main()
