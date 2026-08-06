"""Guards for ``predict_chunk_size`` on ``base_per_gene_deltas``.

Same seam as the per-cell-type path, with one extra property that path does not have:
the ``permutation`` primitive draws a fresh donor permutation PER GENE from a shared
generator, so the chunked loop must consume the RNG in the same order as the unchunked
one. Drawing per block, or vectorising the draws, would still produce a valid-looking
null while silently re-seeding it, and the deltas would differ for a reason no reader
could trace back to batching.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.per_gene import base_per_gene_deltas

N_QUERY, N_CT, N_GENES = 4, 31, 4785
# A handful of reachable genes keeps the loop short; `_genes_reachable_by_topk` derives
# the reachable set from the top-k indices, and column j of the C-order flatten is
# (cell_type j // n_genes, gene j % n_genes).
GENES = (0, 1, 2, 3, 4, 5, 6)
TOP_K_INDICES = [g for g in GENES] + [N_GENES + g for g in GENES]


class _Reg:
    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.weights = np.random.default_rng(0).normal(size=X.shape[1])


def _make_predict(calls: list[int]):
    def predict(reg, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        calls.append(X.shape[0])
        return X @ reg.weights

    return predict


def _inputs():
    rng = np.random.default_rng(3)
    query = np.abs(rng.normal(size=(N_QUERY, N_CT, N_GENES)))
    ctx = rng.normal(size=(16, len(TOP_K_INDICES)))
    y = rng.normal(size=16)
    return query, ctx, y


def _run(chunk: int, primitive: str):
    query, ctx, y = _inputs()
    calls: list[int] = []
    deltas = base_per_gene_deltas(
        query, ctx, y, TOP_K_INDICES,
        primitive=primitive,
        perm_seed=11,
        regressor_factory=lambda **_: _Reg(),
        base_predict=_make_predict(calls),
        predict_chunk_size=chunk,
    )
    return deltas, calls


class TestChunkingIsInertOnOcclusion:
    """FAILS ON: a block slice that misassigns predictions to genes."""

    def test_every_chunk_size_reproduces_the_unchunked_result_exactly(self) -> None:
        one, _ = _run(1, "occlusion")
        for chunk in (2, 3, 7, 64):
            other, _ = _run(chunk, "occlusion")
            assert np.array_equal(one, other), f"chunk={chunk} disagreed"


class TestPermutationRngOrderIsPreserved:
    """FAILS ON: drawing the permutation per block instead of per gene, in gene order.

    This is the property the per-cell-type path does not have, and it is invisible in
    any check that only looks at shapes or call counts.
    """

    def test_chunking_does_not_reseed_the_permutation_null(self) -> None:
        one, _ = _run(1, "permutation")
        for chunk in (2, 3, 7):
            other, _ = _run(chunk, "permutation")
            assert np.array_equal(one, other), (
                f"chunk={chunk} changed the permutation deltas, so the RNG draw order "
                "was not preserved"
            )

    def test_the_permutation_primitive_is_actually_exercised(self) -> None:
        # Control: if the permutation branch silently produced the same thing as
        # occlusion, the test above would pass for the wrong reason.
        occ, _ = _run(1, "occlusion")
        perm, _ = _run(1, "permutation")
        assert not np.array_equal(occ, perm)


class TestChunkingActuallyBatches:
    """FAILS ON: accepting the parameter and ignoring it."""

    @pytest.mark.parametrize("chunk,expected_calls", [(1, 7), (2, 4), (3, 3), (7, 1)])
    def test_call_count_follows_the_chunk_size(self, chunk: int, expected_calls: int) -> None:
        _, calls = _run(chunk, "occlusion")
        perturbed = calls[1:]  # calls[0] is the unoccluded pass
        assert len(perturbed) == expected_calls
        assert sum(perturbed) == len(GENES) * N_QUERY

    def test_the_default_is_one_call_per_reachable_gene(self) -> None:
        query, ctx, y = _inputs()
        calls: list[int] = []
        base_per_gene_deltas(
            query, ctx, y, TOP_K_INDICES,
            primitive="occlusion",
            regressor_factory=lambda **_: _Reg(),
            base_predict=_make_predict(calls),
        )
        assert calls == [N_QUERY] * (len(GENES) + 1)


class TestUnreachableGenesStayExactlyZero:
    """FAILS ON: chunking that writes into columns outside the reachable set (P9)."""

    def test_only_reachable_genes_receive_a_delta(self) -> None:
        for chunk in (1, 3, 7):
            deltas, _ = _run(chunk, "occlusion")
            nonzero = set(np.flatnonzero(np.abs(deltas).sum(axis=0)).tolist())
            assert nonzero <= set(GENES), f"chunk={chunk} wrote outside the reachable set"


class TestValidation:
    def test_a_chunk_size_below_one_is_rejected(self) -> None:
        query, ctx, y = _inputs()
        with pytest.raises(ValueError, match="at least 1"):
            base_per_gene_deltas(
                query, ctx, y, TOP_K_INDICES,
                primitive="occlusion",
                regressor_factory=lambda **_: _Reg(),
                base_predict=_make_predict([]),
                predict_chunk_size=0,
            )
