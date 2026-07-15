"""Driver smoke tests for ``run_liana_10region.sh`` (whole-model Task 0.4).

Static-text checks only; the driver is NEVER executed here (the real per-region
LIANA run is multi-hour). Verifies the driver: covers ALL 10 SEA-AD regions (LIANA
was never built for any), is fail-fast + venv + serial, runs the per-region
two-step flow (build the LIANA-input h5ad via ``seaad_liana_input``, then
``run_liana.py`` with the PINNED CellChatDB recipe keyed by ``donor_id``), deletes
the temp input, and drops per-region + final sentinels.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_DRIVER = ROOT / "scripts" / "resdec_mhe" / "whole_model" / "run_liana_10region.sh"
_VENV_PY = "/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"
# LIANA was never built for ANY SEA-AD region, so the driver covers all 10.
_ALL_REGIONS = ["DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]


def _text() -> str:
    return _DRIVER.read_text()


def test_driver_exists():
    assert _DRIVER.is_file()


def test_fail_fast_venv_serial():
    text = _text()
    assert "set -euo pipefail" in text
    assert _VENV_PY in text
    for line in text.splitlines():
        # No backgrounded commands (serial by design). Guard against a bare
        # trailing '&' without tripping on '&&' rc-chains.
        stripped = line.strip()
        if stripped.endswith("&") and not stripped.endswith("&&"):
            raise AssertionError(f"driver backgrounds a command: {line!r}")


def test_env_flags_present():
    text = _text()
    assert "SCIPY_ARRAY_API=1" in text
    assert "PYTHONPATH=" in text


def test_covers_all_ten_regions():
    regions_line = next(
        l for l in _text().splitlines() if l.strip().startswith("REGIONS=(")
    )
    for r in _ALL_REGIONS:
        assert r in regions_line, f"REGIONS missing {r}"


def test_builds_liana_input_then_runs_liana():
    text = _text()
    # Step 1: build the per-region LIANA-input h5ad (raw counts in .raw).
    assert "seaad_liana_input" in text
    assert "--region" in text
    assert "--out" in text
    # Step 2: the LIANA run over that temp input.
    assert "run_liana.py" in text
    assert "--adata" in text
    assert "--config configs/default.yaml" in text


def test_pinned_recipe_flags():
    text = _text()
    assert "--subject-column donor_id" in text
    assert "--resource CellChatDB" in text
    assert "--min-cells 10" in text
    assert "--n-perms 100" in text
    assert "--seed 42" in text


def test_donor_parallel_flags():
    text = _text()
    # Parallelism lives at the subject/donor level; per-subject LIANA stays serial.
    assert "--n-jobs 1" in text
    assert "--n-jobs-subjects 24" in text


def test_omp_threads_split_avoids_oversubscription():
    text = _text()
    # Build step keeps 16 threads; the LIANA step drops to 1 so donor-parallelism
    # owns the cores (no thread x worker oversubscription). Trailing space on the
    # step-2 check so it does not match the step-1 "OMP_NUM_THREADS=16".
    assert "OMP_NUM_THREADS=16" in text   # step 1 (build LIANA input)
    assert "OMP_NUM_THREADS=1 " in text   # step 2 (run LIANA, donor-parallel)
    # (n_jobs is empirically OUTPUT-INVARIANT, verified byte-identical; the driver
    # uses --n-jobs 1 with donor-parallelism -- asserted in test_donor_parallel_flags.)


def test_output_dir_per_region():
    assert "data/liana_cache/seaad_" in _text()


def test_temp_input_deleted():
    # The (large) per-region LIANA-input h5ad is removed after the LIANA run.
    assert "rm -f" in _text()


def test_sentinels():
    text = _text()
    assert "liana_${R}.done" in text
    assert "LIANA_10REGION_DONE" in text
