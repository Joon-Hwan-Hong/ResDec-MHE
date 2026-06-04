"""Shared design-matrix conditioning guard for the interaction-design helpers.

``interaction_term_de`` and ``quantile_regression`` both fit a model on the
SAME four-column design

    X = [1, gpath, gene, gpath * gene]                                   (D)

per (CT, gene). On near-degenerate designs both produce numerically meaningless
coefficients: the existing ``np.linalg.matrix_rank(X) < 4`` guard only catches
designs that are *exactly* rank-deficient (gene identically constant, or gene an
exact scalar multiple of gpath). It does NOT catch designs that are technically
full-rank but ILL-CONDITIONED, which is the dominant failure mode on real
pseudobulk: a gene that is *nearly* (but not exactly) constant within a cell
type makes the ``gene`` column nearly parallel to the intercept column, so the
fitted interaction slope diverges (observed up to ``|beta| = 580,158`` on the
production cohort, versus O(1) for real biological effects).

This module centralises the conditioning check so the two helpers stay DRY and
the threshold rationale lives in exactly one place. The guard combines two
independent pre-fit diagnostics — both computed from the design BEFORE any fit,
so neither is a circular post-hoc cap on the coefficient it is meant to police:

1. **Condition number** ``cond(X) > COND_THRESHOLD``. ``np.linalg.cond`` (ratio
   of largest to smallest singular value) is the standard scalar measure of how
   close a design is to singular. It is computed on the RAW design (D), NOT a
   column-standardised copy, deliberately: standardising each column to unit
   variance HIDES the exact pathology we are policing. A near-constant gene
   column has a tiny scale relative to the all-ones intercept column; that
   scale disparity is precisely what makes the design ill-conditioned and the
   slope blow up, and z-scoring the columns erases it. (Empirically the
   column-standardised condition number does NOT separate the diverged cells
   from the well-behaved ones — the diverged cells actually have a *lower*
   standardised condition number — whereas the raw condition number does.)

2. **Per-column variance floor** ``min_j Var(X[:, j]) < VAR_FLOOR`` over the
   non-intercept columns ``j in {1, 2, 3}``. This is an interpretable,
   independent catch for the exactly/near-constant-predictor case (a gene that
   barely varies within a cell type ⇒ the ``gene`` and ``gpath*gene`` columns
   carry almost no information ⇒ the interaction term is not estimable in any
   meaningful sense). It is redundant with the condition-number check on the
   production data (a constant gene also blows up ``cond``), but it is cheap,
   reads directly as "a predictor is effectively constant," and guarantees the
   constant-gene case is flagged regardless of the condition-number scale.

A design failing EITHER check is treated as ill-conditioned and the caller
returns its NaN row — identical handling to the existing rank guard, so the
cell becomes "uninformative"/not-emitted, which the cross-method consensus audit
already absorbs (NaN effect ⇒ p set to 0.5 in the consensus aggregation).

Threshold rationale (``COND_THRESHOLD = 1e3``)
----------------------------------------------
The generic double-precision ill-conditioning rule of thumb is
``cond ~ 1e10`` (with ~16 significant decimal digits, ``cond = 10^k`` loses
~``k`` of them; Golub & Van Loan, *Matrix Computations* 4th ed. §2.6.2;
Higham, *Accuracy and Stability of Numerical Algorithms* 2nd ed. §1.6). That
generic value is, however, **the wrong cutoff for THIS design**, and the choice
of ``1e3`` is grounded in the production data rather than the generic rule:

- The diverged coefficients on the real cohort arise from genes that are
  *nearly* constant, whose designs have condition numbers in the ~``1e3``-to-
  ``1e6`` range — NOT ``> 1e10``. (Designs with ``cond > 1e10`` are the
  *exactly*-constant genes, which statsmodels collapses to a ~0 coefficient
  and which the pre-existing rank/NaN guards already remove; they are NOT the
  ``|beta| > 50`` artifacts.) A ``1e10`` cutoff therefore catches almost none
  of the actual artifact population.
- Empirically, on the real ``interaction_term_de`` / ``quantile_regression``
  outputs (n_subj=516), binning cells by ``cond(X)`` and measuring the fraction
  with ``|coefficient| > 50`` (an O(50) coefficient is ~50x any plausible
  biological interaction slope): the fraction is ~0% for ``cond < 1e3``, ~1%
  for ``cond`` in ``[3e2, 1e3)``, then jumps to ~30% at ``[1e3, 3e3)``, ~74%
  at ``[3e3, 1e4)``, and ~85-100% above ``1e4``. The well-determined synthetic
  designs in the unit tests (independent standard-normal gene) sit at
  ``cond ~ 1.1-1.9``, four+ orders of magnitude below the cutoff.
- Validated confusion at ``cond > 1e3`` (full artifact coverage + 8k sampled
  sane cells): catches 97.8% (interaction) / 92.4% (quant) of the
  ``|effect| > 50`` artifacts, while false-flagging only 5.9% / 1.1% of the
  ``|effect| < 10`` well-behaved cells. Post-guard the maximum ``|effect|``
  drops from ~580,158 / ~398,006 to ~74 / ~94. The artifact and well-behaved
  populations do not separate *perfectly* (``|effect|`` is a continuum, not two
  disjoint clusters), so any single cutoff trades a small well-behaved-cell
  false-flag for artifact coverage; ``1e3`` is the knee that removes essentially
  all catastrophic blow-ups while discarding few sane cells.

``VAR_FLOOR = 1e-10`` is a deliberately tiny absolute floor: it fires only for a
predictor that is constant to ~5 significant digits, well below the smallest
within-CT gene variance observed among well-behaved cells (~``1e-6``), so it is
a pure exactly-constant safety net and never the binding constraint on a
genuinely-varying gene.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["COND_THRESHOLD", "VAR_FLOOR", "is_ill_conditioned"]

# Condition-number cutoff for the [1, gpath, gene, gpath*gene] design. Data-
# grounded at 1e3 (NOT the generic 1e10 digit-loss rule, which misses the
# real near-constant-gene artifacts that live at cond ~ 1e3-1e6). See the
# module docstring for the empirical confusion validating this value.
COND_THRESHOLD: float = 1e3

# Per-(non-intercept)-column variance floor. A predictor with variance below
# this is effectively constant (constant to ~5 significant digits), making the
# interaction term non-estimable. Tiny absolute floor: an order of magnitude
# below the smallest within-CT gene variance seen among well-behaved cells.
VAR_FLOOR: float = 1e-10


def is_ill_conditioned(
    X: NDArray,
    *,
    cond_threshold: float = COND_THRESHOLD,
    var_floor: float = VAR_FLOOR,
) -> bool:
    """Return ``True`` if the design ``X`` is ill-conditioned / near-degenerate.

    Flags the design when EITHER pre-fit diagnostic trips:

    1. ``np.linalg.cond(X) > cond_threshold`` — the design is near-singular
       (ratio of largest to smallest singular value exceeds the cutoff). A
       non-finite condition number (``inf``/``nan``, returned by ``np.linalg``
       for an exactly singular design) also counts as ill-conditioned.
    2. Any non-intercept column ``X[:, 1:]`` has population variance below
       ``var_floor`` — a predictor is effectively constant, so the
       interaction term it feeds is not estimable.

    ``X`` is the four-column ``[1, gpath, gene, gpath*gene]`` design; the first
    column is the intercept (constant by construction) and is excluded from the
    variance check. The function is total: it never raises on a degenerate ``X``
    (``np.linalg.cond`` returns ``inf`` rather than raising for a singular
    matrix), so the caller can rely on a plain boolean.

    Parameters
    ----------
    X
        Design matrix of shape ``(n, p)`` with the intercept in column 0.
    cond_threshold
        Condition-number cutoff. Defaults to the module-level
        :data:`COND_THRESHOLD`.
    var_floor
        Per-column variance floor for the non-intercept columns. Defaults to
        the module-level :data:`VAR_FLOOR`.

    Returns
    -------
    bool
        ``True`` if the design is ill-conditioned (caller should emit the NaN
        row, exactly as for the existing rank guard); ``False`` otherwise.
    """
    # Condition number. np.linalg.cond returns inf for an exactly singular
    # design (and can return nan for all-zero input); both are degenerate.
    cond = float(np.linalg.cond(X))
    if not np.isfinite(cond) or cond > cond_threshold:
        return True

    # Per-column variance floor over the non-intercept columns. A near-constant
    # predictor (e.g. a gene that barely varies within the cell type) makes the
    # interaction term non-estimable even when the overall condition number is
    # below the cutoff.
    if X.shape[1] > 1:
        col_vars = X[:, 1:].var(axis=0)
        if float(col_vars.min()) < var_floor:
            return True

    return False
