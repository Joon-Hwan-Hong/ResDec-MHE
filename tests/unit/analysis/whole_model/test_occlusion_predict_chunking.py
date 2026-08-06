"""Guards for the ``predict_chunk_size`` seam on ``base_ct_deltas``.

The seam exists so that a 3x speedup is a one-flag caller decision instead of a rewrite,
and so that the flag's setting is recorded rather than inferred. Two properties have to
hold and they pull in opposite directions:

* at the default of 1 the refactor must be INERT, reproducing the unbatched result
  exactly, because every recorded occlusion number was produced that way;
* above 1 the calls must actually be batched, or the seam is decorative and a future
  reader would believe a speedup that is not happening.

A test that only checked the deltas would miss the second entirely, so the stub records
the SHAPES it was called with.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.occlusion import (
    base_ct_deltas,
    occlusion_batching_provenance,
)

# `flatten_to_feature_set_A` validates the checkpoint axes exactly, so the fixture uses
# the real 31-supercluster / 4785-gene shape rather than a miniature of it. Only the
# query count and the top-k width are shrunk, neither of which the validator constrains.
N_QUERY, N_CT, N_GENES, TOP_K = 4, 31, 4785, 64


class _RecordingRegressor:
    """Deterministic stand-in for a fitted TabPFN. No GPU, no pretrained weights."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(0)
        self.weights = rng.normal(size=X.shape[1])


def _make_predict(calls: list[int], *, batch_sensitive: bool):
    """Return a predict stub that logs the row count of every call it receives.

    ``batch_sensitive`` mimics TabPFN's per-query-set normalisation: the returned value
    depends on the composition of the batch, which is precisely why chunking is not a
    free optimisation. With it off, chunking must be numerically inert.
    """

    def predict(reg, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        calls.append(X.shape[0])
        raw = X @ reg.weights
        if batch_sensitive:
            raw = raw / (1.0 + np.abs(raw).mean())
        return raw

    return predict


def _inputs():
    rng = np.random.default_rng(7)
    query = np.abs(rng.normal(size=(N_QUERY, N_CT, N_GENES)))
    ctx = rng.normal(size=(20, TOP_K))
    y = rng.normal(size=20)
    idx = list(range(TOP_K))
    return query, ctx, y, idx


def _run(chunk: int, *, batch_sensitive: bool):
    query, ctx, y, idx = _inputs()
    calls: list[int] = []
    deltas = base_ct_deltas(
        query, ctx, y, idx,
        regressor_factory=lambda **_: _RecordingRegressor(),
        base_predict=_make_predict(calls, batch_sensitive=batch_sensitive),
        predict_chunk_size=chunk,
    )
    return deltas, calls


class TestDefaultIsInert:
    """FAILS ON: a refactor that changes the deployed numbers at chunk size 1."""

    def test_chunk_one_matches_the_unbatched_result_exactly(self) -> None:
        # Equality, not a tolerance. At chunk 1 no arithmetic is reordered and nothing
        # crosses a device, so this is an INERT change and the instrument is `==`.
        one, _ = _run(1, batch_sensitive=False)
        # A batch-insensitive predict makes any chunking numerically inert, which
        # isolates "did the refactor preserve the computation" from "does batching move
        # the numbers" (the next test).
        for chunk in (2, 8, N_CT):
            other, _ = _run(chunk, batch_sensitive=False)
            assert np.array_equal(one, other), f"chunk={chunk} disagreed at exact equality"

    def test_the_default_really_is_one(self) -> None:
        query, ctx, y, idx = _inputs()
        calls: list[int] = []
        base_ct_deltas(
            query, ctx, y, idx,
            regressor_factory=lambda **_: _RecordingRegressor(),
            base_predict=_make_predict(calls, batch_sensitive=False),
        )
        # One unoccluded call plus one call per cell type, each of n_query rows.
        assert calls == [N_QUERY] * (N_CT + 1)


class TestChunkingActuallyBatches:
    """FAILS ON: accepting the parameter and ignoring it (a decorative seam)."""

    @pytest.mark.parametrize(
        "chunk,expected_occluded_calls", [(1, 31), (2, 16), (8, 4), (31, 1)]
    )
    def test_call_count_and_row_counts_follow_the_chunk_size(
        self, chunk: int, expected_occluded_calls: int
    ) -> None:
        _, calls = _run(chunk, batch_sensitive=False)
        occluded = calls[1:]  # calls[0] is the unoccluded pass
        assert len(occluded) == expected_occluded_calls
        # Every occluded call carries chunk * n_query rows except a short final block.
        assert sum(occluded) == N_CT * N_QUERY
        assert max(occluded) == min(chunk, N_CT) * N_QUERY


class TestBatchingMovesTheNumbers:
    """FAILS ON: a stub or an implementation that hides the estimand change."""

    def test_a_batch_sensitive_predict_gives_different_deltas_when_chunked(self) -> None:
        # This is the property that keeps the default at 1. If chunking were free, the
        # parameter would not need a default, a stamp, or sign-off.
        one, _ = _run(1, batch_sensitive=True)
        many, _ = _run(N_CT, batch_sensitive=True)
        assert not np.allclose(one, many)


class TestProvenanceStamp:
    def test_the_deployed_default_is_flagged_and_rank_safe(self) -> None:
        p = occlusion_batching_provenance(1)
        assert p["predict_chunk_size"] == 1
        assert p["is_deployed_default"] is True
        assert p["exact_ranks"] is True
        assert p["measured_delta_drift_pct"] == 0.0

    def test_the_recommended_operating_point_is_rank_safe_but_not_the_default(self) -> None:
        p = occlusion_batching_provenance(8)
        assert p["is_deployed_default"] is False
        assert p["exact_ranks"] is True
        # 0.005, not the 0.033 an earlier scratchpad REIMPLEMENTATION reported: that
        # version batched the unoccluded query with the occluded ones, and this function
        # does not. Measured by driving this function on real fold-0 data.
        assert p["measured_delta_drift_pct"] == pytest.approx(0.005)

    def test_beyond_the_measured_safe_bin_ranks_are_not_claimed_exact(self) -> None:
        # FAILS ON: a stamp that reports every setting as rank-safe.
        # On real fold-0 data ranks came back exact at EVERY chunk size, but the
        # magnitude drift jumps from 0.005% to 6.940% between 8 and 16, and one fold does
        # not license a wider rank claim. `exact_ranks` stays capped at 8 deliberately:
        # it is a conservative bound, not a transcription of the sweep.
        for chunk in (16, 31, 32):
            assert occlusion_batching_provenance(chunk)["exact_ranks"] is False

    def test_an_unmeasured_chunk_size_reports_no_drift_figure_rather_than_zero(self) -> None:
        # FAILS ON: defaulting the drift to 0.0, which would assert a measurement that
        # was never taken. 3, 5 and 64 are not on the swept grid (1, 2, 4, 8, 16, 31).
        for chunk in (3, 5, 64):
            assert occlusion_batching_provenance(chunk)["measured_delta_drift_pct"] is None

    def test_the_swept_grid_reports_its_measured_drift(self) -> None:
        # The inverse: a chunk size that WAS measured must report its figure, or the
        # stamp is uninformative exactly where it was supposed to be authoritative.
        measured = {1: 0.0, 2: 0.0, 4: 0.005, 8: 0.005, 16: 6.940, 31: 6.940}  # per_cell_type
        for chunk, want in measured.items():
            got = occlusion_batching_provenance(chunk)["measured_delta_drift_pct"]
            assert got == pytest.approx(want), f"chunk {chunk}: stamp says {got}, swept {want}"

    def test_a_chunk_size_below_one_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            occlusion_batching_provenance(0)
        query, ctx, y, idx = _inputs()
        with pytest.raises(ValueError, match="at least 1"):
            base_ct_deltas(
                query, ctx, y, idx,
                regressor_factory=lambda **_: _RecordingRegressor(),
                base_predict=_make_predict([], batch_sensitive=False),
                predict_chunk_size=0,
            )


class TestTheStampAndTheDocstringTellTheSameStory:
    """FAILS ON: updating one representation of the sweep and not the other.

    The production sweep is recorded twice: as a table in `base_ct_deltas`' docstring,
    which is what a reader consults, and as a dict inside
    `occlusion_batching_provenance`, which is what a consumer receives. Nothing else ties
    them together, and the only thing tying EITHER to reality is a manual GPU run
    (`.scratchpad/tabpfn_batch/verify_production_seam.py`). A future correction applied to
    one and not the other would leave the prose and the artifacts disagreeing, which is
    exactly the failure the stamp exists to prevent, one level up.
    """

    def test_every_docstring_row_matches_the_stamp(self) -> None:
        import re

        from src.analysis.whole_model.occlusion import base_ct_deltas

        doc = base_ct_deltas.__doc__ or ""
        # Rows look like:  "    8   17.1 s    2.74x        0.005%   1.000000     SAME"
        rows = re.findall(
            r"^\s+(\d+)\s+[\d.]+ s\s+[\d.]+x\s+([\d.]+)%", doc, flags=re.M
        )
        assert len(rows) >= 6, (
            f"expected the production sweep table in the docstring, found {len(rows)} rows"
        )
        for chunk_s, drift_s in rows:
            chunk, drift = int(chunk_s), float(drift_s)
            stamped = occlusion_batching_provenance(chunk)["measured_delta_drift_pct"]
            assert stamped is not None, (
                f"chunk {chunk} appears in the docstring sweep but the stamp reports no "
                "measured drift for it"
            )
            assert stamped == pytest.approx(drift), (
                f"chunk {chunk}: docstring says {drift}%, stamp says {stamped}%"
            )

    def test_the_docstring_does_not_still_advertise_the_reimplementation_figures(
        self,
    ) -> None:
        # 0.033 and 1.011 came from a scratchpad copy that batched the unoccluded query
        # WITH the occluded ones. They must survive only as the explicitly-labelled
        # superseded values, never as a live claim about this function.
        from src.analysis.whole_model.occlusion import base_ct_deltas

        doc = base_ct_deltas.__doc__ or ""
        for stale in ("0.033%", "1.011%"):
            if stale in doc:
                assert "SUPERSEDE" in doc.upper(), (
                    f"the docstring still quotes {stale} without marking it superseded"
                )

    def test_the_stamp_states_the_scope_of_its_own_drift_figure(self) -> None:
        """FAILS ON: a drift number with no stated scope.

        A consumer receives this dict, not the docstring. `measured_delta_drift_pct` is
        a single-fold, single-cohort, single-shape measurement, and the batching scheme
        it was measured under (occlusions batched, unoccluded reference predicted
        separately) is the very thing that made the earlier reimplementation figures
        wrong. Both facts have to travel with the number.
        """
        scope = occlusion_batching_provenance(8)["drift_measured_on"]
        assert "fold 0" in scope
        assert "unoccluded" in scope, (
            "the scope must name the batching scheme: measuring under a scheme that "
            "batches the unoccluded query WITH the occlusions gives different figures, "
            "which is how the previous stamp came to be wrong"
        )


class TestMeasuredIsDistinguishedFromInterpolated:
    """FAILS ON: a stamp that presents an inference as a measurement.

    `exact_ranks` is True through chunk 8, but the sweep only visited 1, 2, 4, 8, 16 and
    31. Sizes 3, 5, 6 and 7 sit inside a bracket whose endpoints both measured exact, so
    exactness there is INTERPOLATED. A consumer resting a rank claim on one of those
    sizes is resting it on an inference, and the stamp has to let them tell.
    """

    def test_the_swept_sizes_are_flagged_as_measured(self) -> None:
        for chunk in (1, 2, 4, 8, 16, 31):
            p = occlusion_batching_provenance(chunk)
            assert p["chunk_size_directly_measured"] is True, f"chunk {chunk}"
            assert p["measured_delta_drift_pct"] is not None, f"chunk {chunk}"

    def test_sizes_between_measured_points_are_flagged_as_not_measured(self) -> None:
        for chunk in (3, 5, 6, 7):
            p = occlusion_batching_provenance(chunk)
            assert p["chunk_size_directly_measured"] is False, f"chunk {chunk}"
            # exact_ranks is still True there, and that is the point: the flag is what
            # separates the inference from the observation.
            assert p["exact_ranks"] is True, f"chunk {chunk}"
            assert p["measured_delta_drift_pct"] is None, f"chunk {chunk}"

    def test_the_measured_set_matches_what_the_drift_table_carries(self) -> None:
        """The two must not drift apart: a size is 'measured' iff it has a drift figure."""
        for chunk in range(1, 40):
            p = occlusion_batching_provenance(chunk)
            has_drift = p["measured_delta_drift_pct"] is not None
            assert p["chunk_size_directly_measured"] == has_drift, (
                f"chunk {chunk}: measured={p['chunk_size_directly_measured']} but "
                f"drift figure {'present' if has_drift else 'absent'}"
            )



class TestTheStampIsPerPath:
    """FAILS ON: one drift table serving two estimands.

    `base_ct_deltas` zeroes a whole cell type; `base_per_gene_deltas` zeroes ONE gene of
    4785. The same absolute normalisation shift is therefore 0.005 per cent on one path
    and about 2858 per cent on the other, both measured on real fold-0 data. A single
    table would understate per-gene drift by five orders of magnitude, on the path that
    carries the compute and is the most likely to be chunked.
    """

    def test_the_two_paths_report_different_drift_at_the_same_chunk_size(self) -> None:
        ct = occlusion_batching_provenance(8, path="per_cell_type")
        pg = occlusion_batching_provenance(8, path="per_gene")
        assert ct["measured_delta_drift_pct"] == pytest.approx(0.005)
        assert pg["measured_delta_drift_pct"] == pytest.approx(2857.812)
        assert ct["path"] == "per_cell_type" and pg["path"] == "per_gene"

    def test_per_gene_magnitudes_are_flagged_as_not_surviving_chunking(self) -> None:
        # The distinction the per-gene sweep actually found: ranks survive everywhere
        # measured, magnitudes do not survive anywhere above 1. A consumer quoting a
        # per-gene magnitude from a chunked run has to be able to see that.
        assert occlusion_batching_provenance(1, path="per_gene")["magnitudes_survive_chunking"] is True
        for chunk in (2, 4, 8, 16, 32):
            p = occlusion_batching_provenance(chunk, path="per_gene")
            assert p["magnitudes_survive_chunking"] is False, f"chunk {chunk}"
            assert p["exact_ranks"] is True, f"chunk {chunk}: ranks were measured to survive"

    def test_per_cell_type_magnitudes_do_survive_in_its_safe_bin(self) -> None:
        for chunk in (1, 2, 4, 8):
            assert occlusion_batching_provenance(chunk)["magnitudes_survive_chunking"] is True

    def test_an_unknown_path_is_rejected_rather_than_defaulted(self) -> None:
        # FAILS ON: falling back to per_cell_type for an unrecognised path, which is how a
        # per-gene run would silently receive the wrong table.
        with pytest.raises(ValueError, match="path must be one of"):
            occlusion_batching_provenance(8, path="per_subject")

    def test_each_path_carries_its_own_measurement_scope(self) -> None:
        ct = occlusion_batching_provenance(8)["drift_measured_on"]
        pg = occlusion_batching_provenance(8, path="per_gene")["drift_measured_on"]
        assert ct != pg
        assert "reachable genes" in pg and "unperturbed" in pg
        assert "unoccluded" in ct


class TestTheProfileStatesItsScale:
    """FAILS ON: a drift figure whose measurement scale is not recoverable from the stamp.

    The per-gene sweep ran on 60 reachable genes; production reaches about 1624. The
    DRIFT transfers, because each predict call carries chunk x n_query rows whatever the
    total gene count, so batch composition is identical at both scales. The SPEEDUP does
    not, because fixed per-call overhead amortises over 27x more calls. A consumer must be
    able to tell which figure they are holding without reading the source.
    """

    def test_the_per_gene_scope_names_the_gene_count_it_was_measured_on(self) -> None:
        scope = occlusion_batching_provenance(4, path="per_gene")["drift_measured_on"]
        assert "60 reachable genes" in scope, (
            "the per-gene drift was measured on a bounded gene set and the stamp must say "
            f"so; got {scope!r}"
        )

    def test_the_per_cell_type_scope_names_its_own_shape(self) -> None:
        scope = occlusion_batching_provenance(4)["drift_measured_on"]
        assert "104 query" in scope and "412x2000 context" in scope

    def test_neither_scope_claims_the_other_paths_shape(self) -> None:
        ct = occlusion_batching_provenance(4)["drift_measured_on"]
        pg = occlusion_batching_provenance(4, path="per_gene")["drift_measured_on"]
        assert "reachable genes" not in ct, "the per-cell-type path has no gene loop"
        assert "occluded queries" not in pg, (
            "the per-gene path perturbs genes, not cell types; its scope must not "
            "describe the other path's perturbation"
        )
