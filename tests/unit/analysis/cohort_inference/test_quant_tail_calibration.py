"""Tests for the pure ``_calibration_row`` helper of the tau=0.9 tail-
calibration script (``scripts/resdec_mhe/resilience_ops/quant_tail_calibration.py``).

Only the data-free pure helper is unit-tested here; the full data load +
B=2000 studentized/percentile bootstrap over ~350 cells is a reviewed compute
step run separately (not exercised by the test suite).
"""
from __future__ import annotations


def test_calibration_metrics_significance_agreement():
    from scripts.resdec_mhe.resilience_ops.quant_tail_calibration import _calibration_row
    row = _calibration_row(delta=0.5, se_analytic=0.2,
                           ci_an=(0.108, 0.892), ci_pct=(0.15, 0.83), ci_stud=(-0.01, 1.01))
    assert row["analytic_excludes_zero"] is True
    assert row["pct_excludes_zero"] is True
    assert row["stud_excludes_zero"] is False
    assert row["ci_width_ratio_analytic_over_pct"] > 0
