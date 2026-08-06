"""The optional gpath**2 confound arm, and the invariant it must not break.

The deployed CCC permutation null is non-uniform, which is what makes the SEA-AD
replication uninterpretable (EXP-092). The cause is curvature in the
cognition-pathology relationship that a design linear in `gpath` leaves in the
residual. `gpath_squared` absorbs it.

Two things have to hold. The column is APPENDED, so `_BETA_INT_COL` still addresses
`gpath*Xz` in the fit, the reduced model and both nulls. And the flag defaults OFF, so
the registered linear result is untouched.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.cohort_inference.ccc_moderation import (
    _BETA_INT_COL,
    _build_ccc_design,
    fit_ccc_channel,
    permutation_null_channel,
)


def _channel(n=300, seed=0, curvature=0.0, interaction=0.0, self_pair=False):
    """A synthetic channel. `curvature` puts gpath**2 into cogn; `interaction` puts in
    a true gpath*X moderation."""
    rng = np.random.default_rng(seed)
    gpath = rng.normal(size=n)
    X = rng.normal(size=n)
    comp_s = rng.normal(size=n)
    comp_t = comp_s if self_pair else rng.normal(size=n)
    size = rng.normal(size=n)
    cogn = (
        0.5 * gpath
        + 0.3 * X
        + curvature * (gpath**2)
        + interaction * gpath * X
        + rng.normal(scale=0.5, size=n)
    )
    return dict(cogn=cogn, gpath=gpath, X=X, comp_s=comp_s, comp_t=comp_t, size=size)


@pytest.mark.parametrize("self_pair", [False, True])
def test_flag_off_is_the_deployed_design_exactly(self_pair):
    """Default OFF must leave the registered specification untouched, bit for bit.

    Pure addition guarded by a default-False branch: no arithmetic is reordered, so
    exact equality is the right instrument, not a tolerance.
    """
    ch = _channel(self_pair=self_pair)
    a = fit_ccc_channel(**ch, min_n=50)
    b = fit_ccc_channel(**ch, min_n=50, gpath_squared=False)
    assert a == b
    _, D, _ = _build_ccc_design(**ch, min_n=50)
    _, D_off, _ = _build_ccc_design(**ch, min_n=50, gpath_squared=False)
    np.testing.assert_array_equal(D, D_off)


@pytest.mark.parametrize("self_pair", [False, True])
def test_the_column_is_APPENDED_so_beta_int_still_addresses_the_interaction(self_pair):
    """THE correctness invariant. Inserting instead of appending would silently
    re-point the reported coefficient, the reduced model and both nulls at another
    term, and every fixture would still return plausible numbers."""
    ch = _channel(self_pair=self_pair)
    _, D_lin, _ = _build_ccc_design(**ch, min_n=50)
    _, D_sq, _ = _build_ccc_design(**ch, min_n=50, gpath_squared=True)

    assert D_sq.shape[1] == D_lin.shape[1] + 1
    # Every original column keeps its position.
    np.testing.assert_array_equal(D_sq[:, : D_lin.shape[1]], D_lin)
    # The appended column is gpath**2 over the valid rows.
    np.testing.assert_allclose(D_sq[:, -1], ch["gpath"] ** 2)
    # And the tested column is still the gpath*Xz interaction.
    np.testing.assert_allclose(
        D_sq[:, _BETA_INT_COL], D_lin[:, _BETA_INT_COL]
    )


def test_curvature_makes_the_LINEAR_null_non_uniform_and_the_quadratic_arm_fixes_it():
    """The defect, reproduced, and the fix, measured.

    Data with strong gpath curvature and NO true interaction. Under the linear design
    the permutation null is miscalibrated, so p-values run small; adding gpath**2
    absorbs the curvature and moves them back toward uniform. This is the property the
    flag exists for, so it is asserted rather than the mere presence of a column.
    """
    lin, sq = [], []
    for seed in range(12):
        ch = _channel(n=260, seed=seed, curvature=1.5, interaction=0.0)
        p_lin, _ = permutation_null_channel(**ch, n_perm=150, seed=7, min_n=50)
        p_sq, _ = permutation_null_channel(
            **ch, n_perm=150, seed=7, min_n=50, gpath_squared=True
        )
        if np.isfinite(p_lin):
            lin.append(p_lin)
        if np.isfinite(p_sq):
            sq.append(p_sq)

    assert len(lin) >= 8 and len(sq) >= 8
    # With no true interaction, a calibrated null centres near 0.5.
    assert abs(np.mean(sq) - 0.5) < abs(np.mean(lin) - 0.5), (
        f"quadratic arm should be better calibrated: linear mean {np.mean(lin):.3f}, "
        f"quadratic mean {np.mean(sq):.3f}"
    )


def test_a_true_interaction_is_still_detected_with_the_quadratic_confound():
    """Absorbing curvature must not absorb the signal."""
    ch = _channel(n=300, seed=3, curvature=1.0, interaction=1.2)
    got = fit_ccc_channel(**ch, min_n=50, gpath_squared=True)
    assert np.isfinite(got["beta_int"])
    assert got["p_hc3"] < 0.01
    assert got["beta_int"] > 0


# --------------------------------------------------------------------------- #
# return_draws: p_perm is a lossy reduction, and the open question needs the draws
# --------------------------------------------------------------------------- #
def test_return_draws_is_off_by_default_and_changes_nothing_when_on():
    """The draws must be a pure addition: same p, same n, from the same seed."""
    from src.analysis.cohort_inference.ccc_moderation import permutation_null_channel

    ch = _channel(n=180, seed=9, curvature=0.4, interaction=0.6)
    two = permutation_null_channel(**ch, n_perm=120, seed=5, min_n=50)
    three = permutation_null_channel(**ch, n_perm=120, seed=5, min_n=50, return_draws=True)

    assert len(two) == 2 and len(three) == 3
    assert three[0] == two[0], "p_perm must not depend on whether draws are returned"
    assert three[1] == two[1]


def test_the_draws_RECONSTRUCT_the_reported_p_value():
    """The returned vector must be the one p_perm was computed from, not a re-draw.

    A plausible wrong implementation returns a freshly generated vector, which matches
    in shape and distribution and would pass any check that only looked at those.
    """
    from src.analysis.cohort_inference.ccc_moderation import (
        fit_ccc_channel,
        permutation_null_channel,
    )

    ch = _channel(n=200, seed=11, curvature=0.3, interaction=0.8)
    p, n_finite, draws = permutation_null_channel(
        **ch, n_perm=150, seed=3, min_n=50, return_draws=True
    )
    beta_obs = fit_ccc_channel(**ch, min_n=50)["beta_int"]

    assert draws.shape == (150,)
    finite = draws[np.isfinite(draws)]
    assert finite.size == n_finite
    rebuilt = (1 + int(np.sum(np.abs(finite) >= abs(beta_obs)))) / (n_finite + 1)
    assert rebuilt == pytest.approx(p), "the draws must be the ones p_perm was built from"


def test_draws_are_returned_even_when_the_null_could_not_be_formed():
    """A degenerate channel must still hand back its (all non-finite) draws.

    Returning early WITHOUT them is the natural way to write this, and it would hide
    exactly the channels a diagnostic most wants to see.
    """
    from src.analysis.cohort_inference.ccc_moderation import permutation_null_channel

    n = 60
    ch = dict(
        cogn=np.zeros(n), gpath=np.zeros(n), X=np.zeros(n),
        comp_s=np.zeros(n), comp_t=np.zeros(n), size=np.zeros(n),
    )
    got = permutation_null_channel(**ch, n_perm=25, seed=1, min_n=50, return_draws=True)
    assert len(got) == 3, "the degenerate path must still return three values"
