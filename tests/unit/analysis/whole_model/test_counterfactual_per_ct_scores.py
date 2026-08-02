"""The counterfactual per-CT scorer and the dense aggregate it reads.

This scorer exists because the counterfactual artifacts' ``top_k_features`` cannot carry
a 31-way vector. On the deployed ROSMAP fold-0 run it retains 50 of 148335 positions
(0.034%), touching 20 of 31 cell types with 11 appearing for NO subject; on the
superseded run, 17 of 31 with 14 absent. A per-CT score built from it would hand a third
of the vector a structural zero reporting the truncation rather than the biology, and a
Spearman over that measures the truncation. So the producer emits a dense per-CT
aggregate and this reads that.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.interpretability import run_counterfactuals as cf
from src.analysis.whole_model.transport_concordance import (
    counterfactual_movement,
    counterfactual_per_ct_scores,
)

_CTS = ["A", "B", "C"]


def _summary(*per_subject, cell_types=_CTS) -> dict:
    return {
        "cell_types": list(cell_types),
        "results": [
            {"subject_id": f"S{i}", **entry} for i, entry in enumerate(per_subject)
        ],
    }


def test_the_score_is_the_mean_over_subjects_of_each_cell_types_total_movement():
    got = counterfactual_per_ct_scores(
        _summary({"per_ct_abs_delta": [1.0, 2.0, 3.0]},
                 {"per_ct_abs_delta": [3.0, 2.0, 1.0]})
    )
    assert got == {"A": 2.0, "B": 2.0, "C": 2.0}


def test_more_movement_is_a_LARGER_score_so_the_orientation_matches_its_neighbours():
    """Every scorer read beside this one is more-is-more-important. An inverted
    orientation would turn a transported pattern into an anti-transported one, which is
    the defect ``loco_per_ct_scores`` flips its sign to avoid."""
    got = counterfactual_per_ct_scores(_summary({"per_ct_abs_delta": [0.1, 5.0, 1.0]}))
    assert max(got, key=got.get) == "B"


def test_a_subject_with_no_aggregate_is_SKIPPED_not_counted_as_zero():
    """THE DEFECT THIS NAMES: treating a missing vector as zeros, which drags every cell
    type's mean toward the origin by an amount that depends only on how many subjects
    failed to emit one."""
    got = counterfactual_per_ct_scores(
        _summary({"per_ct_abs_delta": [2.0, 4.0, 6.0]}, {"top_k_features": []})
    )
    assert got == {"A": 2.0, "B": 4.0, "C": 6.0}


def test_a_NON_FINITE_subject_is_skipped_entirely_not_per_cell_type():
    """Dropping only the offending entries would score different cell types on different
    subject sets, so the 31 numbers would no longer be comparable to each other."""
    got = counterfactual_per_ct_scores(
        _summary({"per_ct_abs_delta": [2.0, 4.0, 6.0]},
                 {"per_ct_abs_delta": [1.0, float("nan"), 1.0]})
    )
    assert got == {"A": 2.0, "B": 4.0, "C": 6.0}


def test_the_success_flag_is_NOT_read():
    """The perturbation is defined whether or not the target tolerance was met, and the
    target magnitude is model-scale dependent (0.5 units is 34% of the superseded
    model's residual span and 101% of the deployed model's). Filtering on success would
    make the vector's donor support depend on that scale."""
    a = counterfactual_per_ct_scores(
        _summary({"per_ct_abs_delta": [1.0, 2.0, 3.0], "success": False})
    )
    b = counterfactual_per_ct_scores(
        _summary({"per_ct_abs_delta": [1.0, 2.0, 3.0], "success": True})
    )
    assert a == b


def test_a_cell_type_scored_by_NO_subject_is_absent_rather_than_zero():
    """Matches the gradient and attention scorers and the ``fill=None`` per-CT alignment
    contract, so a cohort-to-cohort asymmetry RAISES instead of being filled with a zero
    that reads as 'this cell type does not move'."""
    got = counterfactual_per_ct_scores(_summary({"top_k_features": []}))
    assert got == {}


def test_a_length_mismatch_RAISES_rather_than_aligning_by_position():
    got = _summary({"per_ct_abs_delta": [1.0, 2.0]})
    with pytest.raises(ValueError, match="per-CT deltas"):
        counterfactual_per_ct_scores(got)


def test_the_producer_blocks_the_flat_vector_by_cell_type_not_by_gene():
    """THE DEFECT THIS NAMES: reshaping ``(n_gene, n_ct)`` instead of ``(n_ct, n_gene)``,
    which transposes the blocking and silently attributes gene g's movement to cell type
    g. The fixture gives each cell type a distinct constant so a transpose is visible.
    """
    n_ct, n_gene = 3, 4
    x_init = np.zeros(n_ct * n_gene)
    x_cf = np.concatenate([np.full(n_gene, v) for v in (1.0, 2.0, 3.0)])
    result = cf._per_ct_abs_delta(
        type("CF", (), {"x_init": x_init, "x_cf": x_cf})(), n_ct, n_gene,
    )
    assert result == [4.0, 8.0, 12.0]


def test_the_producer_refuses_a_vector_that_does_not_fit_the_region_slice():
    with pytest.raises(ValueError, match="misaligned"):
        cf._per_ct_abs_delta(
            type("CF", (), {"x_init": np.zeros(11), "x_cf": np.zeros(11)})(), 3, 4,
        )


def test_the_producer_emits_the_aggregate_on_BOTH_result_paths():
    """THE DEFECT THIS NAMES: wiring the aggregate into the per-subject runner only, so
    the batched path (the deployed default, ``--per-subject`` is off) writes summaries
    the scorer cannot read at all. Two assembly sites is exactly how that happens.
    """
    tree = ast.parse(Path(cf.__file__).read_text())
    emitting = {
        fn.name for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        and any(
            isinstance(k, ast.Constant) and k.value == "per_ct_abs_delta"
            for d in ast.walk(fn) if isinstance(d, ast.Dict) for k in d.keys
            if k is not None
        )
    }
    assert {"_run_per_subject", "_run_batched"} <= emitting, (
        f"only {sorted(emitting)} emit per_ct_abs_delta; both result assemblers must"
    )


def test_the_summary_names_the_cell_types_so_alignment_is_by_NAME():
    """A positional vector with no names cannot be aligned against another cohort except
    by trusting that both used the same order, which is the assumption the per-CT
    ``fill=None`` contract exists to check."""
    tree = ast.parse(Path(cf.__file__).read_text())
    main_fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    keys = {
        k.value for d in ast.walk(main_fn) if isinstance(d, ast.Dict)
        for k in d.keys if isinstance(k, ast.Constant)
    }
    assert "cell_types" in keys


# --------------------------------------------------------------------------- #
# the continuous movement readout (D176)
# --------------------------------------------------------------------------- #
def _mv(*rows) -> dict:
    return {"results": [
        {"y_init": a, "y_cf": b, "l2_distance": c} for a, b, c in rows
    ]}


def test_movement_reports_raw_AND_both_normalizations_never_one():
    """THE DEFECT THIS NAMES: reporting a single yardstick. Span is a two-point
    statistic and sd uses every donor; on the two checkpoints that motivated this they
    agreed in direction and disagreed in ratio (2.99x against 2.39x), so either alone
    over- or under-states the compression."""
    got = counterfactual_movement(_mv((0.0, 0.5, 1.0), (1.0, 1.5, 2.0), (2.0, 2.5, 3.0)))
    assert got["n_donors"] == 3
    assert got["context"]["y_init_span"] == pytest.approx(2.0)
    assert got["context"]["y_init_sd"] == pytest.approx(1.0)
    assert got["residual_movement"]["raw"]["median"] == pytest.approx(0.5)
    assert got["residual_movement"]["per_span"]["median"] == pytest.approx(0.25)
    assert got["residual_movement"]["per_sd"]["median"] == pytest.approx(0.5)
    assert got["input_movement_l2"]["median"] == pytest.approx(2.0)


def test_movement_is_the_ABSOLUTE_shift_so_the_two_regimes_do_not_cancel():
    """Resilient donors are pushed DOWN and vulnerable ones UP. A signed mean over both
    would report near zero however far either moved."""
    got = counterfactual_movement(_mv((0.0, -0.4, 1.0), (0.0, 0.4, 1.0)))
    assert got["residual_movement"]["raw"]["mean"] == pytest.approx(0.4)


def test_the_success_flag_changes_nothing_in_the_movement_readout():
    a = counterfactual_movement(_mv((0.0, 0.5, 1.0), (1.0, 1.2, 2.0)))
    payload = _mv((0.0, 0.5, 1.0), (1.0, 1.2, 2.0))
    for r in payload["results"]:
        r["success"] = False
    assert counterfactual_movement(payload) == a


def test_a_DEGENERATE_context_gives_NaN_not_an_infinity_or_a_silent_zero():
    """THE DEFECT THIS NAMES: dividing by a zero spread. An infinity would propagate
    into a reported median and a zero would read as 'it did not move', when the honest
    answer is that 'what fraction of the reachable range' has no value when the reachable
    range is zero."""
    got = counterfactual_movement(_mv((1.0, 1.5, 2.0), (1.0, 1.9, 3.0)))
    assert got["context"]["y_init_span"] == 0.0
    assert math.isnan(got["residual_movement"]["per_span"]["median"])
    assert math.isnan(got["residual_movement"]["per_sd"]["median"])
    # the RAW readout is still perfectly well defined and must survive.
    assert got["residual_movement"]["raw"]["median"] == pytest.approx(0.7)


def test_an_empty_run_RAISES_rather_than_reporting_a_scale_of_zero():
    with pytest.raises(ValueError, match="no y_init"):
        counterfactual_movement({"results": []})
