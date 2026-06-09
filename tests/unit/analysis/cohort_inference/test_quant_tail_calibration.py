"""Tests for the pure ``_calibration_row`` helper of the tau=0.9 tail-
calibration script (``scripts/resdec_mhe/resilience_ops/quant_tail_calibration.py``).

Only the data-free pure helper is unit-tested here; the full data load +
B=2000 studentized/percentile bootstrap over ~350 cells is a reviewed compute
step run separately (not exercised by the test suite).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def test_calibration_metrics_significance_agreement():
    from scripts.resdec_mhe.resilience_ops.quant_tail_calibration import _calibration_row
    row = _calibration_row(delta=0.5, se_analytic=0.2,
                           ci_an=(0.108, 0.892), ci_pct=(0.15, 0.83), ci_stud=(-0.01, 1.01))
    assert row["analytic_excludes_zero"] is True
    assert row["pct_excludes_zero"] is True
    assert row["stud_excludes_zero"] is False
    assert row["ci_width_ratio_analytic_over_pct"] > 0


def test_evaluate_group_parallel_matches_serial():
    """The loky-parallel per-cell evaluation must be byte-identical to serial.

    Per-cell seeds are deterministic in (ct_idx, g_idx), so n_jobs must not
    change any value — this is the safety contract that lets the slow serial
    loop be parallelized over loky without altering the calibration result.
    """
    from scripts.resdec_mhe.resilience_ops.quant_tail_calibration import _evaluate_group
    rng = np.random.default_rng(7)
    n = 80
    pb = rng.normal(size=(n, 2, 3))
    cogn = rng.normal(size=n)
    path = rng.normal(size=n)
    ct_index = {"A": 0, "B": 1}
    gene_index = {"g0": 0, "g1": 1, "g2": 2}
    df_sel = pd.DataFrame({"cell_type": ["A", "B", "A"], "gene": ["g0", "g2", "g1"]})
    kw = dict(pseudobulk=pb, cogn=cogn, path=path, ct_index=ct_index,
              gene_index=gene_index, n_bootstrap=60, seed=42,
              group_name="significant", max_iter=2000)
    rows1, labels1 = _evaluate_group(df_sel, n_jobs=1, **kw)
    rows2, labels2 = _evaluate_group(df_sel, n_jobs=2, **kw)
    assert labels1 == labels2
    assert len(rows1) == len(rows2) > 0          # at least one cell is fittable
    for a, b in zip(rows1, rows2):
        assert a["cell_type"] == b["cell_type"] and a["gene"] == b["gene"]
        for k in ("delta", "ci_pct_lo", "ci_pct_hi", "ci_stud_lo",
                  "ci_stud_hi", "t_star_lo", "t_star_hi"):
            av, bv = a[k], b[k]
            assert av == bv or (np.isnan(av) and np.isnan(bv)), f"mismatch on {k}"
