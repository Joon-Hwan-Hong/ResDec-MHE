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
