"""The two per-cell-type counterfactual reductions, and what separates them.

`per_ct_abs_delta` sums |x_cf - x_init| over every gene in a cell type's block, so it
inherits the magnitude of what it sums: measured Spearman -0.8396 against ROSMAP mean
expression and -0.8194 against SEA-AD cell count. `per_ct_topk_mean` averages a FIXED
count per cell type instead. These tests pin the property that difference exists for,
and are written against the ways the bounded reduction is plausibly built WRONG: a mean
over the whole block, a SUM of the top-K, or a pivot that takes the smallest K.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[3] / "scripts/resdec_mhe/interpretability/run_counterfactuals.py"


def _load_module():
    """Import the driver by path, as the other counterfactual tests do."""
    spec = importlib.util.spec_from_file_location("_cf_driver_reductions", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _cf(vec: np.ndarray) -> types.SimpleNamespace:
    """Minimal stand-in carrying the two fields both reductions read."""
    return types.SimpleNamespace(x_cf=np.asarray(vec, float), x_init=np.zeros(len(vec)))


def test_the_sum_is_unchanged_by_the_addition():
    """The existing field must be untouched: same reduction, exact equality.

    Additive change, no arithmetic reordered, so the instrument is `==` on the value.
    """
    rng = np.random.default_rng(0)
    n_ct, n_gene = 4, 25
    v = rng.random(n_ct * n_gene)
    got = MOD._per_ct_abs_delta(_cf(v), n_ct, n_gene)
    want = np.abs(v).reshape(n_ct, n_gene).sum(axis=1)
    np.testing.assert_array_equal(np.asarray(got), want)


def test_topk_mean_takes_the_LARGEST_k_and_averages_them():
    n_ct, n_gene, k = 2, 10, 3
    block = np.zeros((n_ct, n_gene))
    block[0, :] = np.arange(10)          # largest three are 9, 8, 7 -> mean 8
    block[1, :] = np.arange(10) * 2.0    # largest three are 18, 16, 14 -> mean 16
    got = MOD._per_ct_topk_mean(_cf(block.ravel()), n_ct, n_gene, k)
    assert got == pytest.approx([8.0, 16.0])


def test_topk_mean_does_NOT_inherit_block_magnitude_while_the_sum_DOES():
    """THE discriminating property, and the whole reason the field exists.

    Two cell types with an IDENTICAL top-K but different numbers of small nonzero
    genes. The sum must separate them (that is its confound); the bounded mean must
    not. A mean over the whole block fails this, and so does a sum of the top-K.
    """
    n_ct, n_gene, k = 2, 100, 5
    block = np.zeros((n_ct, n_gene))
    block[0, :k] = 10.0                 # identical top-5
    block[1, :k] = 10.0
    block[1, k:] = 0.01                 # ...but a dense tail of small values

    v = block.ravel()
    sums = np.asarray(MOD._per_ct_abs_delta(_cf(v), n_ct, n_gene))
    topk = np.asarray(MOD._per_ct_topk_mean(_cf(v), n_ct, n_gene, k))

    assert sums[1] > sums[0], "the unbounded sum must see the tail (its confound)"
    assert topk[0] == pytest.approx(topk[1]), "the bounded mean must not see the tail"
    assert topk[0] == pytest.approx(10.0)


def test_every_cell_type_contributes_the_same_number_of_terms():
    """k is uniform by construction; a per-CT k would reintroduce the dependence."""
    n_ct, n_gene, k = 3, 40, 7
    rng = np.random.default_rng(1)
    block = rng.random((n_ct, n_gene))
    block[2] *= 1000.0  # wildly different scale must not change the TERM COUNT
    got = MOD._per_ct_topk_mean(_cf(block.ravel()), n_ct, n_gene, k)
    for c in range(n_ct):
        want = np.sort(block[c])[::-1][:k].mean()
        assert got[c] == pytest.approx(want)


def test_k_equal_to_block_width_is_the_plain_mean():
    n_ct, n_gene = 3, 12
    rng = np.random.default_rng(2)
    block = rng.random((n_ct, n_gene))
    got = MOD._per_ct_topk_mean(_cf(block.ravel()), n_ct, n_gene, n_gene)
    np.testing.assert_allclose(got, block.mean(axis=1))


@pytest.mark.parametrize("k", [0, -1, 26])
def test_k_out_of_range_raises(k):
    with pytest.raises(ValueError, match=r"k must be in \[1, 25\]"):
        MOD._per_ct_topk_mean(_cf(np.zeros(100)), 4, 25, k)


def test_misaligned_perturbation_raises():
    with pytest.raises(ValueError, match="would be misaligned"):
        MOD._per_ct_topk_mean(_cf(np.zeros(99)), 4, 25, 3)
