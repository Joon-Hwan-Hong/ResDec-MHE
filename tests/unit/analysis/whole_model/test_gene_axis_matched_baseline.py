"""The matched floor reference must line up with the shuffle, not merely share its seed.

Each test names the wrong implementation it fails on.

WHY THIS EXISTS. Under a ZERO IG baseline the `gene_axis` floor needs no reference at all:
`x_shuffled - 0` is exactly the permuted `x_real - 0`. Once the baseline moves to a donor-mean, a
SHARED UNSHUFFLED reference makes the floor's input term `x_shuffled - mean_unshuffled`, and gene
identity re-enters through the reference even though the data carries none (EXP-249, measured:
the shuffled donor-mean arm stays abundance-coupled at +0.5398 against +0.3117 for the
zero-baseline shuffled arm). `gene_axis_order_for_roster` exists so a reference can be permuted
the SAME way, making the input term `pi(x - mean)`.

Bit-identity is the correct instrument here and is deliberately chosen: these compare the output
of one `np.take_along_axis` against another on the SAME float64 array, with no arithmetic
reordered, no device, and no separate RNG stream. That is the INERT class, where `==` is the right
bar. It is NOT the reassociation class, where a tolerance would be required.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.structural_floor import (
    gene_axis_order_for_roster,
    shuffle_chunk_batches,
)

N_CT, N_GENES = 4, 9


def _batches(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [{"pseudobulk": rng.random((n, N_CT, N_GENES))} for n in sizes]


def _concat(batches):
    return np.concatenate([b["pseudobulk"] for b in batches], axis=0)


@pytest.mark.parametrize("sizes", [[7], [4, 4, 3], [5, 1]])
def test_order_reproduces_the_shuffle_exactly(sizes):
    """DEFECT: a same-SEEDED order that is not the SAME order.

    Re-deriving the permutation from a different generator call, a different array shape, or a
    different sort would still be reproducible and still be wrong: the reference would be
    permuted one way and the data another, which is worse than not permuting it at all.
    """
    batches = _batches(sizes)
    full = _concat(batches)
    shuffled = _concat(shuffle_chunk_batches(batches, "gene_axis", seed=3))

    order = gene_axis_order_for_roster(full.shape, seed=3)

    assert order.shape == full.shape
    np.testing.assert_array_equal(np.take_along_axis(full, order, axis=2), shuffled)


def test_each_donor_and_cell_type_gets_its_own_permutation():
    """DEFECT: one permutation broadcast across the roster, which would make the floor a single
    draw replicated rather than an independent one per (donor, cell type)."""
    order = gene_axis_order_for_roster((6, N_CT, N_GENES), seed=1)
    rows = {tuple(order[i, c]) for i in range(6) for c in range(N_CT)}
    assert len(rows) == 6 * N_CT, "permutations repeat across (donor, cell type) rows"
    for i in range(6):
        for c in range(N_CT):
            assert sorted(order[i, c]) == list(range(N_GENES))


def test_per_batch_shape_gives_a_DIFFERENT_order_than_the_roster():
    """DEFECT: computing the order per batch instead of over the concatenated roster.

    `shuffle_chunk_batches` draws ONCE over the whole roster so the chunking cannot reach the
    floor. A per-batch draw consumes a different number of random values and produces a different
    permutation, so a reference built that way would be misaligned for every batch after the
    first. This test pins that the two genuinely differ, so the docstring's requirement is a real
    constraint and not decoration.
    """
    sizes = [4, 4]
    roster = gene_axis_order_for_roster((sum(sizes), N_CT, N_GENES), seed=2)
    per_batch = np.concatenate(
        [gene_axis_order_for_roster((n, N_CT, N_GENES), seed=2) for n in sizes], axis=0
    )
    assert not np.array_equal(roster, per_batch)


def test_matched_reference_makes_the_input_term_the_permuted_real_deviation():
    """DEFECT: permuting the reference with the INVERSE order (argsort of the order).

    The property that has to hold is the whole point of the change:
        x_shuffled - pi(mean) == pi(x - mean)
    An inverse permutation satisfies neither side and would still produce finite numbers.
    """
    batches = _batches([5], seed=11)
    full = _concat(batches)
    shuffled = _concat(shuffle_chunk_batches(batches, "gene_axis", seed=0))
    order = gene_axis_order_for_roster(full.shape, seed=0)

    mean = full.mean(axis=0, keepdims=True)                      # [1, n_ct, n_genes]
    matched = np.take_along_axis(np.broadcast_to(mean, full.shape), order, axis=2)

    np.testing.assert_array_equal(
        shuffled - matched, np.take_along_axis(full - mean, order, axis=2)
    )
    # and the mismatched reference does NOT have that property, which is the defect being fixed
    assert not np.array_equal(shuffled - mean, np.take_along_axis(full - mean, order, axis=2))


def test_roster_shape_must_be_three_dimensional():
    """DEFECT: accepting a 2-D shape and silently sorting along the wrong axis."""
    with pytest.raises(ValueError, match="3-D"):
        gene_axis_order_for_roster((31, 4785), seed=0)
