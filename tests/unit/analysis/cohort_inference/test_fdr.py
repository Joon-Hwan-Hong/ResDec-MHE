"""FDR helpers: the pi0 that decides whether a Storey count means anything."""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.cohort_inference.fdr import (
    bh_fdr,
    storey_q_value,
    storey_q_value_with_pi0,
)


def test_storey_and_bh_AGREE_when_pi0_is_1():
    """The anchor for everything below: with a calibrated p vector the two procedures
    coincide, so a divergence between them is a statement about pi0 and nothing else."""
    rng = np.random.default_rng(7)
    p = rng.uniform(0, 1, 3000)
    q_storey, pi0 = storey_q_value_with_pi0(p)
    assert pi0 == pytest.approx(1.0, abs=0.08)
    np.testing.assert_allclose(q_storey, bh_fdr(p) * pi0, rtol=1e-9)

# ─────────────────────────────────────────────────────────────────────────────
# pi0 reporting (EXP-092). A Storey "significant" count is uninterpretable without the
# pi0 that produced it: on a deployed artifact pi0 = 0.1747 turned ZERO plain-BH hits
# into 6893 Storey hits, and that count reached a manifest.
# ─────────────────────────────────────────────────────────────────────────────

def test_pi0_is_returned_and_matches_the_q_values_it_produced():
    """THE DEFECT THIS NAMES: reporting a Storey count with no way to see the multiplier
    that produced it. The q-values must be the SAME ones `storey_q_value` gives, so a
    caller can adopt the reporting variant without changing any number."""
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0, 0.01, 200), rng.uniform(0, 1, 50)])
    q_plain = storey_q_value(p)
    q, pi0 = storey_q_value_with_pi0(p)
    np.testing.assert_array_equal(q_plain, q)
    assert 0.0 < pi0 <= 1.0
    # This vector is heavily left-skewed, which is exactly the regime that collapses pi0.
    assert pi0 < 0.5


def test_pi0_is_1_for_a_UNIFORM_p_vector():
    """The calibrated case. pi0 near 1 is what says Storey and BH should agree, and it
    is the contrast that makes a collapsed pi0 legible."""
    rng = np.random.default_rng(1)
    _q, pi0 = storey_q_value_with_pi0(rng.uniform(0, 1, 4000))
    assert pi0 == pytest.approx(1.0, abs=0.08)


def test_a_COLLAPSED_pi0_is_reported_rather_than_hidden():
    """Reproduces the CCC failure shape: nearly every p below lambda. The function must
    hand back the small pi0 rather than silently scaling the q-values by it."""
    p = np.full(1000, 0.001)
    q, pi0 = storey_q_value_with_pi0(p)
    assert pi0 == pytest.approx(1.0 / 1000)
    assert np.isfinite(q).all()


def test_pi0_is_NaN_when_there_are_no_finite_p_values():
    q, pi0 = storey_q_value_with_pi0(np.full(5, np.nan))
    assert np.isnan(pi0)
    assert np.isnan(q).all()
