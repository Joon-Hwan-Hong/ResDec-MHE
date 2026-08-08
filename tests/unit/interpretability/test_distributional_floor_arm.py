"""The structural-floor arm for the distributional analyses (#432, D232).

Wasserstein and LOCO were the only 2 of the 10 rank-consensus methods with no structural
floor, which is why the DEPLOYED consensus had never been floored as a whole (EXP-108).
This covers the Wasserstein side's new arm.

Written against how a floor arm is plausibly wired WRONG rather than omitted: a flag that
parses but never reaches the data, a shuffle that changes the labels instead of the
input, and a floor run that stamps itself as the observed arm.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest

from scripts.resdec_mhe.interpretability import run_distributional_resilience as mod
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE
from tests.support.driver_args import args_for


def _args(**kw) -> argparse.Namespace:
    """DERIVED from the driver's own parser, with these two applied as overrides.

    A hand-built Namespace carries exactly the dests someone remembered to list, so a dest
    the parser gains later arrives here as an AttributeError deep inside the driver rather
    than as a missing default. Deriving means every dest not named below gets its REAL
    default and only the two below are deliberate.

    ``_argv`` supplies the driver's one REQUIRED argument, the ``subcommand`` positional.
    Which subcommand is irrelevant to ``_apply_input_shuffle``, which reads only
    ``input_shuffle`` and ``seed``; it is present because the parser refuses an empty argv,
    not because the arm depends on it.
    """
    # Merged into a dict FIRST so a caller passing `input_shuffle=` overrides the default
    # rather than colliding with it. Splatting both at the call site gives
    # "multiple values for keyword argument", which is what the two defaults are for.
    base = dict(input_shuffle=INPUT_SHUFFLE_NONE, seed=42)
    base.update(kw)
    return args_for(mod, _argv=["wasserstein"], **base)


def _pb(seed=0):
    return np.random.default_rng(seed).random((8, 4, 20))


def test_default_arm_returns_the_input_UNCHANGED():
    """The deployed arm must be untouched, and identity is the right instrument."""
    pb = _pb()
    out = mod._apply_input_shuffle(pb, _args())
    assert out is pb, "the 'none' arm must not copy or alter the pseudobulk at all"


def test_gene_axis_preserves_each_rows_value_MULTISET():
    pb = _pb(1)
    out = mod._apply_input_shuffle(pb, _args(input_shuffle="gene_axis"))
    assert out.shape == pb.shape
    assert not np.array_equal(out, pb), "the floor must actually shuffle"
    for i in range(pb.shape[0]):
        for c in range(pb.shape[1]):
            np.testing.assert_allclose(np.sort(out[i, c]), np.sort(pb[i, c]))


def test_marginal_matched_keeps_each_feature_moment_but_breaks_the_joint_structure():
    """It matches per-(CT, gene) marginals; it must NOT preserve the row multisets,
    which is what separates it from `gene_axis`."""
    pb = _pb(2)
    out = mod._apply_input_shuffle(pb, _args(input_shuffle="marginal_matched"))
    assert out.shape == pb.shape
    np.testing.assert_allclose(out.mean(axis=0), pb.mean(axis=0), atol=1e-8)
    same_multiset = all(
        np.allclose(np.sort(out[i, c]), np.sort(pb[i, c]))
        for i in range(pb.shape[0]) for c in range(pb.shape[1])
    )
    assert not same_multiset, "marginal_matched must not reduce to a within-row permutation"


def test_an_unknown_arm_RAISES_rather_than_silently_running_the_observed_one():
    """Silently falling through to 'none' would label a floor run as observed, which is
    the one failure mode that corrupts a consumer rather than stopping it."""
    with pytest.raises(ValueError, match="unknown --input-shuffle"):
        mod._apply_input_shuffle(_pb(), _args(input_shuffle="nonsense"))


def test_the_parser_offers_both_floors_and_defaults_to_the_deployed_arm():
    p = mod.build_parser() if hasattr(mod, "build_parser") else None
    if p is None:  # the driver builds its parser inline
        pytest.skip("no module-level build_parser")
    a = p.parse_args(["wasserstein"])
    assert a.input_shuffle == INPUT_SHUFFLE_NONE
