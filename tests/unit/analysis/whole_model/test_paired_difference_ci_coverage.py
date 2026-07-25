"""Coverage harness for the donor-paired bootstrap (Task B1b).

``paired_difference_ci`` reports an interval for a DIFFERENCE of two rank correlations,
which is not well behaved by construction, so its coverage is measured rather than
assumed. Its docstring records the result of the full run; this file is that run, so the
five-number claim in durable text stays re-checkable by anyone after the fact rather than
resting on a session transcript.

The design: 4-variate Gaussian units from a shared-factor model, so the implied
correlation matrix is positive definite by construction, and the true Spearman of each
pair is known in closed form as ``rho_S = (6/pi) arcsin(r/2)``. Cells span n (the
smallest SEA-AD roster and the ROSMAP context-donor pool) x cross-pair coupling
(independent pairs, and pairs sharing a unit effect as the observed and floor vectors
do).

SKIPPED BY DEFAULT: the full grid is ~20 CPU-minutes, far past a unit test's budget. Run
it with ``RUN_COVERAGE_SIM=1``, which uses the reduced replicate count below; the
docstring's numbers come from ``_FULL_N_REP`` replicates.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from src.analysis.whole_model.donor_attention_transport import paired_difference_ci

# The reduced grid this file runs under the env guard, and the replicate count behind the
# numbers recorded in paired_difference_ci's docstring.
_N_REP = 150
_FULL_N_REP = 500
_N_BOOT = 2000

_R1, _R2 = 0.6, 0.4
_NOMINAL = 0.95

# Coverage this far below nominal is a real defect rather than Monte-Carlo noise. At 150
# replicates the MC standard error is ~0.018, so 4 SE is ~0.07.
_TOLERANCE = 0.07


def _spearman_of(pearson_r: float) -> float:
    """Spearman of a bivariate normal with Pearson r, in closed form."""
    return float((6.0 / np.pi) * np.arcsin(pearson_r / 2.0))


TRUE_DIFFERENCE = _spearman_of(_R1) - _spearman_of(_R2)


def draw_units(rng: np.random.Generator, n: int, coupling: float):
    """``(x, y, u, v)``: pair 1 at ``_R1``, pair 2 at ``_R2``, cross-pair ``coupling``.

    Shared-factor construction: every variable loads ``sqrt(coupling)`` on one common unit
    factor and the residuals carry the within-pair correlation ``(r - coupling)/(1 -
    coupling)``. Building it this way rather than writing the 4x4 matrix down directly is
    what keeps it a valid correlation matrix: naming the pair and cross-pair entries
    independently does not, and an earlier version of this design was not positive
    definite.
    """
    common = rng.standard_normal(n)
    columns = []
    for within in (_R1, _R2):
        residual_r = (within - coupling) / (1.0 - coupling)
        residual = rng.multivariate_normal(
            [0.0, 0.0], [[1.0, residual_r], [residual_r, 1.0]], size=n
        )
        for j in (0, 1):
            columns.append(
                np.sqrt(coupling) * common + np.sqrt(1.0 - coupling) * residual[:, j]
            )
    return columns


def measure_coverage(n: int, coupling: float, *, n_rep: int, n_boot: int) -> float:
    """Fraction of replicates whose interval covers the known true difference."""
    rng = np.random.default_rng(20260725 + n + int(coupling * 10))
    covered = 0
    for _ in range(n_rep):
        x, y, u, v = draw_units(rng, n, coupling)
        low, high = paired_difference_ci(
            (x, y), (u, v), n_boot=n_boot, seed=int(rng.integers(0, 2**31))
        )
        covered += int(low <= TRUE_DIFFERENCE <= high)
    return covered / n_rep


def test_the_closed_form_truth_matches_the_design():
    """The whole harness is only meaningful if the target really is what it claims."""
    assert TRUE_DIFFERENCE == pytest.approx(0.197355, abs=1e-6)


def test_the_shared_factor_construction_is_positive_definite():
    x, y, u, v = draw_units(np.random.default_rng(0), 20000, 0.3)
    empirical = np.corrcoef(np.vstack([x, y, u, v]))
    assert np.all(np.linalg.eigvalsh(empirical) > 0)
    assert empirical[0, 1] == pytest.approx(_R1, abs=0.02)
    assert empirical[2, 3] == pytest.approx(_R2, abs=0.02)
    assert empirical[0, 2] == pytest.approx(0.3, abs=0.02)


@pytest.mark.skipif(
    os.environ.get("RUN_COVERAGE_SIM") != "1",
    reason="~20 CPU-minutes; set RUN_COVERAGE_SIM=1 to re-check the docstring's numbers",
)
@pytest.mark.parametrize("n", [84, 516])
@pytest.mark.parametrize("coupling", [0.0, 0.3])
def test_coverage_is_at_nominal(n, coupling):
    coverage = measure_coverage(n, coupling, n_rep=_N_REP, n_boot=_N_BOOT)
    assert coverage == pytest.approx(_NOMINAL, abs=_TOLERANCE), (
        f"n={n} coupling={coupling}: coverage {coverage:.4f} against nominal "
        f"{_NOMINAL} over {_N_REP} replicates"
    )
