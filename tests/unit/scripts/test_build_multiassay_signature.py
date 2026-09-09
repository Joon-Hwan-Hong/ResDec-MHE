"""Guards for the multi-platform ante-mortem signature producer.

THE LAZY WRONG VERSION of this producer is the one the project already shipped once. It writes a
donor who lacks a platform as ZEROS beside a bit, and zero is the training mean of a standardised
component, so a consumer that never reads the bit trains on a donor placed at the cohort centre and
nothing anywhere reports it. `test_an_absent_platform_is_nan_and_never_the_zero_that_reads_as_the_
cohort_centre` and `test_a_mask_blind_consumer_fails_loudly_instead_of_reading_a_fabricated_donor`
both fail on that version and pass on this one.

THE SECOND LAZY VERSION carries one shared missingness bit for the whole block, which cannot say
that a donor has a metabolome but no lipidome. `test_every_platform_carries_its_own_bit` fails on it.

THE THIRD lets held-out donors reach a constant. `test_the_training_rows_do_not_move_when_the_held_
out_donors_change` swaps the held-out block for one a hundred times larger and asserts the training
rows are unchanged, which no leaking version survives.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.connection.modalities.build_multiassay_signature import (
    PLATFORMS,
    assemble_fold,
    batch_restriction_diagnostic,
    build_parser,
    model_ready,
    platform_components,
    resolve_k,
    signature_columns,
)

TWO = ("metabolon", "baker")


def _rows(donors, k, start=0.0):
    return {d: np.arange(k, dtype=np.float32) + start + i for i, d in enumerate(donors)}


def _frame(n_donors=40, n_feat=25, seed=0, prefix="D"):
    """A positive, well-conditioned panel: every feature is detected and clears the variance QC."""
    rng = np.random.default_rng(seed)
    ids = [f"{prefix}{i}" for i in range(n_donors)]
    x = rng.normal(loc=10.0, scale=1.0, size=(n_donors, n_feat))
    feat = [f"f{j}" for j in range(n_feat)]
    return pd.DataFrame(x, index=ids, columns=feat), feat


# ---------------------------------------------------------------- how absence is stored


def test_an_absent_platform_is_nan_and_never_the_zero_that_reads_as_the_cohort_centre():
    donors = ["A", "B", "C"]
    k = {"metabolon": 3, "baker": 2}
    block, has = assemble_fold(
        donors, TWO, k,
        {"metabolon": _rows(["A", "B"], 3), "baker": _rows(["A"], 2)})

    lo, hi = signature_columns(TWO, k)["component_slices"]["baker"]
    # B and C lack the lipidome. Zero here would be a legitimate standardised value, so the guard is
    # on NaN specifically and not merely on "not equal to the stored row".
    assert np.isnan(block[1, lo:hi]).all()
    assert np.isnan(block[2, lo:hi]).all()
    assert not (block[1, lo:hi] == 0.0).any()
    assert has[:, TWO.index("baker")].tolist() == [True, False, False]


def test_a_mask_blind_consumer_fails_loudly_instead_of_reading_a_fabricated_donor():
    """The whole point of NaN: an unmasked reduction cannot return a plausible number."""
    donors = ["A", "B"]
    k = {"metabolon": 2, "baker": 2}
    block, _ = assemble_fold(donors, TWO, k,
                             {"metabolon": _rows(donors, 2), "baker": _rows(["A"], 2)})

    assert not np.isfinite(block.mean())
    assert np.isfinite(np.nanmean(block))


def test_a_donor_with_no_assay_at_all_has_every_bit_set_and_no_finite_component():
    donors = ["A", "NOTHING"]
    k = {"metabolon": 3, "baker": 2}
    block, has = assemble_fold(donors, TWO, k,
                               {"metabolon": _rows(["A"], 3), "baker": _rows(["A"], 2)})
    layout = signature_columns(TWO, k)

    assert not has[1].any()
    assert np.isnan(block[1, :5]).all()
    assert all(block[1, layout["bit_index"][n]] == 1.0 for n in TWO)


def test_the_bits_stay_finite_where_the_components_are_nan():
    """A consumer reading only the bits must never meet a NaN, or gating on them propagates one."""
    donors = ["A", "B"]
    k = {"metabolon": 2, "baker": 2}
    block, _ = assemble_fold(donors, TWO, k, {"metabolon": _rows(["A"], 2), "baker": {}})
    layout = signature_columns(TWO, k)

    bits = block[:, [layout["bit_index"][n] for n in TWO]]
    assert np.isfinite(bits).all()
    np.testing.assert_array_equal(bits, np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32))


# ---------------------------------------------------------------- one bit per platform


def test_every_platform_carries_its_own_bit():
    """One shared bit cannot express 'has a metabolome, has no lipidome', which is the common case."""
    donors = ["A", "B"]
    k = {"metabolon": 2, "baker": 2}
    block, has = assemble_fold(
        donors, TWO, k, {"metabolon": _rows(["A"], 2), "baker": _rows(["B"], 2)})
    layout = signature_columns(TWO, k)

    assert block[0, layout["bit_index"]["metabolon"]] == 0.0
    assert block[0, layout["bit_index"]["baker"]] == 1.0
    assert block[1, layout["bit_index"]["metabolon"]] == 1.0
    assert block[1, layout["bit_index"]["baker"]] == 0.0
    np.testing.assert_array_equal(has, np.array([[True, False], [False, True]]))


def test_the_missingness_bit_complements_the_presence_mask_on_every_platform():
    donors = [f"D{i}" for i in range(6)]
    k = {n: 2 for n in PLATFORMS}
    rows = {n: _rows(donors[: i + 1], 2) for i, n in enumerate(PLATFORMS)}
    block, has = assemble_fold(donors, PLATFORMS, k, rows)
    layout = signature_columns(PLATFORMS, k)

    for p, name in enumerate(PLATFORMS):
        bits = block[:, layout["bit_index"][name]]
        np.testing.assert_array_equal(bits, (~has[:, p]).astype(np.float32))
        lo, hi = layout["component_slices"][name]
        np.testing.assert_array_equal(np.isfinite(block[:, lo:hi]).all(1), has[:, p])


def test_has_any_counts_exactly_the_donors_carrying_at_least_one_platform():
    donors = ["A", "B", "C", "D"]
    k = {"metabolon": 2, "baker": 2}
    _, has = assemble_fold(donors, TWO, k,
                           {"metabolon": _rows(["A", "B"], 2), "baker": _rows(["B", "C"], 2)})

    assert has.any(1).tolist() == [True, True, True, False]
    assert int(has.any(1).sum()) == 3


# ---------------------------------------------------------------- the block's width and layout


def test_the_block_width_is_the_sum_of_the_ks_plus_one_bit_per_platform():
    k = {"metabolon": 8, "baker": 5, "leiden": 3, "somascan": 8, "monocyte": 2}
    layout = signature_columns(PLATFORMS, k)
    block, _ = assemble_fold(["A"], PLATFORMS, k, {})

    assert layout["width"] == sum(k.values()) + len(PLATFORMS) == 26 + 5
    assert block.shape == (1, sum(k.values()) + len(PLATFORMS))


def test_the_component_slices_are_contiguous_disjoint_and_stop_where_the_bits_begin():
    k = {"metabolon": 4, "baker": 2, "leiden": 3, "somascan": 1, "monocyte": 6}
    layout = signature_columns(PLATFORMS, k)
    covered = []
    for name in PLATFORMS:
        lo, hi = layout["component_slices"][name]
        assert hi - lo == k[name]
        covered.extend(range(lo, hi))

    assert covered == sorted(covered) == list(range(sum(k.values())))
    assert sorted(layout["bit_index"].values()) == list(
        range(sum(k.values()), layout["width"]))


def test_a_row_of_the_wrong_width_is_refused_rather_than_broadcast():
    with pytest.raises(ValueError, match="components against"):
        assemble_fold(["A"], TWO, {"metabolon": 3, "baker": 2},
                      {"metabolon": {"A": np.zeros(2, dtype=np.float32)}})


# ---------------------------------------------------------------- the fits are training-only


def test_the_training_rows_do_not_move_when_the_held_out_donors_change():
    """No constant may be a function of a held-out donor, so scaling them changes nothing on train.

    This is pure code motion on the training side: the same arithmetic in the same order, so the
    comparison is equality and not a tolerance.
    """
    frame, feat = _frame(n_donors=40)
    train = list(frame.index[:32])
    val = list(frame.index[32:])

    first = platform_components(frame, feat, False, train, val, k=4, name="p")
    moved = frame.copy()
    moved.loc[val] = moved.loc[val] * 100.0 + 500.0
    second = platform_components(moved, feat, False, train, val, k=4, name="p")

    for donor in train:
        np.testing.assert_array_equal(first["rows"][donor], second["rows"][donor])
    assert not np.array_equal(first["rows"][val[0]], second["rows"][val[0]])


def test_a_donor_lacking_the_platform_cannot_enter_its_fits():
    frame, feat = _frame(n_donors=20)
    train = list(frame.index[:16])

    with pytest.raises(KeyError, match="not in this platform's frame"):
        platform_components(frame, feat, False, train + ["NOT_A_DONOR"], [], k=3, name="p")
    with pytest.raises(KeyError, match="not in this platform's frame"):
        platform_components(frame, feat, False, train, ["NOT_A_DONOR"], k=3, name="p")


def test_the_component_scale_is_taken_from_the_training_projections_only():
    """Training components are centred and unit-scaled; held-out ones are only if they happen to be.

    A version that standardised over everybody would centre the pooled rows instead, so the training
    mean would drift off zero by the held-out donors' offset.
    """
    frame, feat = _frame(n_donors=60, seed=3)
    train, val = list(frame.index[:48]), list(frame.index[48:])
    shifted = frame.copy()
    shifted.loc[val] = shifted.loc[val] + 6.0

    out = platform_components(shifted, feat, False, train, val, k=4, name="p")
    tr = np.stack([out["rows"][d] for d in train])

    np.testing.assert_allclose(tr.mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(tr.std(0), 1.0, atol=1e-4)


def test_the_held_out_donors_are_projected_and_kept_rather_than_dropped():
    frame, feat = _frame(n_donors=40)
    train, val = list(frame.index[:32]), list(frame.index[32:])
    out = platform_components(frame, feat, False, train, val, k=4, name="p")

    assert set(out["rows"]) == set(train) | set(val)
    assert out["n_train"] == 32 and out["n_val"] == 8
    assert all(np.isfinite(out["rows"][d]).all() for d in val)


def test_a_platform_with_no_more_training_donors_than_components_is_refused():
    frame, feat = _frame(n_donors=10)
    with pytest.raises(RuntimeError, match="not estimable"):
        platform_components(frame, feat, False, list(frame.index[:4]), [], k=4, name="p")


def test_a_platform_narrower_than_k_after_the_training_qc_is_refused():
    """The QC runs on training donors, so the surviving width is only known after the fit begins."""
    frame, feat = _frame(n_donors=30, n_feat=3)
    with pytest.raises(RuntimeError, match="survive the training QC"):
        platform_components(frame, feat, False, list(frame.index[:24]), [], k=8, name="p")


def test_the_variance_explained_is_reported_per_component_and_summed():
    frame, feat = _frame(n_donors=40)
    out = platform_components(frame, feat, False, list(frame.index[:32]), [], k=4, name="p")

    assert len(out["variance_explained"]) == 4
    assert 0.0 < out["cumulative_variance_explained"] <= 1.0
    assert out["n_features_after_training_qc"] <= out["n_features_raw"]


# ---------------------------------------------------------------- the restriction diagnostic


def test_the_restriction_diagnostic_projects_the_excluded_donors_through_the_kept_components():
    """It has to reach the excluded donors, or it reports the kept spread twice and always passes."""
    frame, feat = _frame(n_donors=60, seed=5)
    kept = set(frame.index[:50])
    outside = list(frame.index[50:])
    # The excluded donors carry a large offset, standing in for a different sequencing chemistry.
    frame.loc[outside] = frame.loc[outside] + 40.0
    splits = {"folds": [{"train": list(frame.index[:45]) + outside[:3],
                         "val": list(frame.index[45:50]) + outside[3:]}]}

    out = batch_restriction_diagnostic(frame, feat, False, splits, kept, k=4)
    row = out["per_fold"][0]

    assert out["n_excluded_donors_inside_the_cohort"] == 10
    assert row["n_excluded_in_this_fold"] == 10
    assert row["n_excluded_above_the_kept_p95"] == 10
    assert min(row["excluded_donor_rms"]) > row["kept_training_rms_max"]


def test_the_restriction_diagnostic_compares_a_donor_to_a_distribution_not_a_max_to_a_max():
    """Excluded donors drawn from the kept population must not read as unremarkable by construction.

    A max-of-5 against a max-of-100 is biased toward "inside the spread" whatever the data does, so
    the summary has to be a count against a quantile.
    """
    frame, feat = _frame(n_donors=110, seed=7)
    kept = set(frame.index[:100])
    outside = list(frame.index[100:])
    splits = {"folds": [{"train": list(frame.index[:90]) + outside, "val": list(frame.index[90:100])}]}

    row = batch_restriction_diagnostic(frame, feat, False, splits, kept, k=4)["per_fold"][0]

    # Same population, so about 5 percent of them should clear the kept 95th percentile, not all.
    assert row["n_excluded_above_the_kept_p95"] <= 2
    assert row["kept_training_rms_median"] < row["kept_training_rms_p95"] <= row["kept_training_rms_max"]
    assert row["n_kept_training"] == 90


def test_the_restriction_diagnostic_counts_only_cohort_donors_and_reports_nothing_when_none_are_excluded():
    frame, feat = _frame(n_donors=40, seed=6)
    splits = {"folds": [{"train": list(frame.index[:32]), "val": list(frame.index[32:])}]}
    out = batch_restriction_diagnostic(frame, feat, False, splits, set(frame.index), k=4)

    assert out["n_excluded_donors_inside_the_cohort"] == 0
    assert out["per_fold"] == []


def test_donors_excluded_outside_the_cohort_are_counted_separately_and_never_diagnosed():
    """The restriction drops hundreds of donors the model cohort never contained; only 5 matter."""
    frame, feat = _frame(n_donors=60, seed=8)
    cohort = list(frame.index[:40])
    kept = set(cohort[:35])
    splits = {"folds": [{"train": cohort[:32], "val": cohort[32:]}]}
    out = batch_restriction_diagnostic(frame, feat, False, splits, kept, k=4)

    assert out["n_excluded_donors_inside_the_cohort"] == 5
    assert out["n_excluded_donors_on_disk"] == 25


# ---------------------------------------------------------------- consuming the artifact


def test_model_ready_fills_only_the_components_and_leaves_the_bits_alone():
    donors = ["A", "B"]
    k = {"metabolon": 2, "baker": 2}
    block, _ = assemble_fold(donors, TWO, k,
                             {"metabolon": _rows(donors, 2), "baker": _rows(["A"], 2)})
    dense = model_ready(block, TWO, k, fill=0.0)
    layout = signature_columns(TWO, k)

    assert np.isfinite(dense).all()
    lo, hi = layout["component_slices"]["baker"]
    np.testing.assert_array_equal(dense[1, lo:hi], np.zeros(2, dtype=np.float32))
    # The bit still says the row was filled, which is what makes the imputation recoverable.
    assert dense[1, layout["bit_index"]["baker"]] == 1.0
    np.testing.assert_array_equal(dense[0], block[0])


def test_model_ready_does_not_mutate_the_block_it_was_given():
    donors = ["A", "B"]
    k = {"metabolon": 2, "baker": 2}
    block, _ = assemble_fold(donors, TWO, k, {"metabolon": _rows(donors, 2), "baker": {}})
    before = block.copy()
    model_ready(block, TWO, k)

    np.testing.assert_array_equal(np.nan_to_num(block, nan=-7.0),
                                  np.nan_to_num(before, nan=-7.0))


# ---------------------------------------------------------------- the command line


def test_the_default_width_matches_the_deployed_serum_signature():
    """The metabolome slice is compared against the shipped serum file, which was built at k=8."""
    args = build_parser().parse_args([])
    assert args.k == 8
    assert resolve_k(args, PLATFORMS) == {n: 8 for n in PLATFORMS}


def test_the_default_keeps_the_deployed_monocyte_batch_restriction():
    assert build_parser().parse_args([]).monocyte_batches == "deployed"
    assert build_parser().parse_args(["--monocyte-batches", "all"]).monocyte_batches == "all"


def test_a_k_override_reaches_one_platform_and_leaves_the_others_at_the_default():
    args = build_parser().parse_args(["--k", "8", "--k-override", "leiden=3"])
    k = resolve_k(args, PLATFORMS)

    assert k["leiden"] == 3
    assert all(k[n] == 8 for n in PLATFORMS if n != "leiden")
    assert signature_columns(PLATFORMS, k)["width"] == 8 * 4 + 3 + len(PLATFORMS)


def test_a_k_override_naming_an_unknown_platform_is_refused():
    args = build_parser().parse_args(["--k-override", "plasma=4"])
    with pytest.raises(ValueError, match="not one of"):
        resolve_k(args, PLATFORMS)


def test_the_platform_order_is_fixed_and_the_metabolome_leads():
    """The column order is written into the artifact, so reordering silently invalidates a consumer."""
    assert PLATFORMS == ("metabolon", "baker", "leiden", "somascan", "monocyte")
    assert signature_columns(PLATFORMS, {n: 8 for n in PLATFORMS})["component_slices"][
        "metabolon"] == (0, 8)
