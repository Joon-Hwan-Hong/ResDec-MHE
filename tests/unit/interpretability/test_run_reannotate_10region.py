"""Smoke test for the serial 7-region re-annotation driver (Task 0.1).

The driver ``run_reannotate_10region.sh`` re-annotates the 7 not-yet-built SEA-AD
regions (AnG, FI, HIP, ITG, LEC, STG, V1C) to the Siletti-31 taxonomy and runs
the advisory QC gate, ONE region at a time. These are static text assertions
(the driver is never executed here -- the real run is multi-hour): the driver is
fail-fast, uses the pinned venv interpreter, invokes the 1.6.1 re-annotation +
QC harnesses with the right flags for all 7 new regions, and never touches the
three Phase-2 regions (DFC/MTG/MEC).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT / "scripts" / "resdec_mhe" / "whole_model" / "run_reannotate_10region.sh"

_NEW_REGIONS = ["AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]
_PHASE2_REGIONS = ["DFC", "MTG", "MEC"]
_VENV_PY = "/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"


def _driver_text() -> str:
    return DRIVER.read_text()


def test_driver_exists():
    assert DRIVER.is_file(), f"driver not found: {DRIVER}"


def test_driver_is_fail_fast():
    assert "set -euo pipefail" in _driver_text()


def test_driver_uses_venv_python():
    assert _VENV_PY in _driver_text()


def test_driver_covers_all_seven_new_regions():
    text = _driver_text()
    for r in _NEW_REGIONS:
        assert r in text, f"driver does not reference new region {r}"


def test_driver_excludes_phase2_regions():
    # DFC/MTG/MEC were built in Phase 2; the driver must not re-annotate them.
    text = _driver_text()
    for r in _PHASE2_REGIONS:
        assert r not in text, f"driver must not reference Phase-2 region {r}"


def test_driver_invokes_reannotate_and_qc_with_flags():
    text = _driver_text()
    assert "reannotate_seaad.py --region" in text
    assert "qc_reannotation.py --regions" in text


def test_driver_does_not_override_qc_defaults():
    # P7 requires the QC defaults (coherence 0.70, min_cells [5,10,20,50]); the
    # driver must not pass override flags for them.
    text = _driver_text()
    assert "--coherence-threshold" not in text
    assert "--min-cells-thresholds" not in text


def test_driver_uses_default_output_path():
    # reannotate_seaad.py defaults its output to
    # outputs/replication/seaad/annotation/<region>; the driver must rely on that
    # default rather than misroute with a custom --output-dir.
    assert "--output-dir" not in _driver_text()


def test_driver_writes_per_region_and_final_sentinels():
    text = _driver_text()
    assert "reannot_" in text and ".done" in text
    assert "REANNOT_10REGION_DONE" in text


def test_driver_is_serial_not_backgrounded():
    # No parallelism: a single for-loop over the regions, no '&' backgrounding of
    # the python calls (which would launch overlapping multi-hour GPU jobs).
    text = _driver_text()
    assert "for " in text
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.endswith("&"):  # trailing '&' backgrounds a command
            raise AssertionError(f"driver backgrounds a command: {line!r}")


def test_driver_runs_qc_once_over_all_regions():
    # qc_reannotation.py writes a single consolidated qc_report.json keyed only by
    # the regions passed, so a per-region call inside the loop would overwrite it
    # (leaving only the last region's verdict). The QC gate must run ONCE with the
    # full region list.
    assert 'qc_reannotation.py --regions "${REGIONS[@]}"' in _driver_text()
