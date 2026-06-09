"""Tests for src/analysis/cohort_inference/_design.py.

The shared ``is_ill_conditioned`` guard is exercised here directly so the
condition-number-OR-variance-floor logic is tested once; the two helpers that
import it (interaction_term_de, quantile_regression) test only that they wire
the guard into their NaN-row path.
"""
from __future__ import annotations

import numpy as np

from src.analysis.cohort_inference._design import (
    COND_THRESHOLD,
    VAR_FLOOR,
    is_ill_conditioned,
)


def _design(gpath: np.ndarray, gene: np.ndarray) -> np.ndarray:
    """Build the [1, gpath, gene, gpath*gene] design used by both helpers."""
    return np.column_stack(
        [np.ones(gpath.size), gpath, gene, gpath * gene]
    )


def test_well_conditioned_independent_design_is_not_flagged():
    """An independent standard-normal gene with real variance is well-
    conditioned (cond ~ 1.2) and must NOT be flagged."""
    rng = np.random.default_rng(0)
    n = 200
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    X = _design(gpath, gene)
    # Sanity: this is the regime the existing passing tests rely on.
    assert np.linalg.cond(X) < 10.0
    assert is_ill_conditioned(X) is False


def test_near_constant_gene_is_flagged_by_condition_number():
    """A gene that is *nearly* (not exactly) constant within a CT is full-rank
    but ill-conditioned ⇒ flagged. This is the dominant real-data artifact: the
    rank check passes (matrix_rank == 4) yet the design is near-singular."""
    rng = np.random.default_rng(1)
    n = 516
    gpath = rng.standard_normal(n)
    # Gene ~ constant with a tiny ripple: variance ~1e-12, far below any real
    # within-CT gene variance, mimics the diverged-coefficient cells.
    gene = 3.0 + 1e-6 * rng.standard_normal(n)
    X = _design(gpath, gene)
    # Technically full-rank (the existing rank guard would let this through)...
    assert np.linalg.matrix_rank(X) == 4
    # ...but ill-conditioned, so our guard catches it.
    assert is_ill_conditioned(X) is True


def test_collinear_gene_proportional_to_gpath_is_flagged():
    """gene = scalar * gpath ⇒ the gene column is collinear with gpath and the
    gpath*gene column is collinear with gpath^2; the design is (near-)singular
    and must be flagged. This is the explicit collinearity case (distinct from
    the near-constant-gene case) — caught by the condition-number arm, not the
    variance floor (the gene has full variance here)."""
    rng = np.random.default_rng(2)
    n = 300
    gpath = rng.standard_normal(n)
    gene = 2.0 * gpath  # exact collinearity with gpath
    X = _design(gpath, gene)
    assert is_ill_conditioned(X) is True
    # The gene column itself has real variance, so the variance floor alone
    # would MISS this — confirm it is the condition number doing the work.
    assert gene.var() > VAR_FLOOR


def test_exactly_constant_gene_is_flagged():
    """A gene that is identically constant ⇒ the gene + gpath*gene columns are
    constant/zero ⇒ singular design (cond == inf). Flagged by both arms; here we
    confirm the function is total (does not raise) and returns True."""
    n = 50
    rng = np.random.default_rng(3)
    gpath = rng.standard_normal(n)
    gene = np.full(n, 4.0)  # identically constant
    X = _design(gpath, gene)
    assert is_ill_conditioned(X) is True


def test_variance_floor_arm_flags_constant_predictor_below_cond_cutoff():
    """The variance-floor arm fires independently of the condition number.

    Construct a design whose condition number is *below* the cutoff but which
    has a non-intercept column with variance below ``VAR_FLOOR`` (a predictor
    constant to machine precision). With ``cond_threshold=inf`` the
    condition-number arm is disabled, so a True result proves the variance arm
    fires on its own."""
    rng = np.random.default_rng(4)
    n = 100
    gpath = rng.standard_normal(n)
    gene = rng.standard_normal(n)
    X = _design(gpath, gene)
    # Force a degenerate (constant) gene column with the cond arm disabled.
    X[:, 2] = 7.0
    assert is_ill_conditioned(X, cond_threshold=float("inf")) is True


def test_threshold_constants_have_expected_values():
    """Regression guard on the documented, validated constants. Changing either
    silently would change which cells are NaN'd — a methodology change that must
    be deliberate."""
    assert COND_THRESHOLD == 1e3
    assert VAR_FLOOR == 1e-10


def test_custom_cond_threshold_is_honored():
    """A near-constant-gene design at cond in (1e3, 1e6) is flagged at the
    default 1e3 but NOT at a permissive 1e10 cutoff — proving the threshold
    parameter actually gates the decision (and documenting why the generic
    1e10 rule would let the real artifacts through)."""
    rng = np.random.default_rng(5)
    n = 516
    gpath = rng.standard_normal(n)
    gene = 3.0 + 1e-3 * rng.standard_normal(n)
    X = _design(gpath, gene)
    cond = np.linalg.cond(X)
    # This design sits in the moderate-ill-conditioning band that 1e10 misses.
    assert 1e3 < cond < 1e10, f"test design cond {cond} outside intended band"
    # Variance here (~1e-6) is above VAR_FLOOR, so only the cond arm can fire;
    # that isolates the threshold effect.
    assert gene.var() > VAR_FLOOR
    assert is_ill_conditioned(X, cond_threshold=1e3) is True
    assert is_ill_conditioned(X, cond_threshold=1e10) is False
