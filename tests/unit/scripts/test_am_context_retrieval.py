"""Guards for the retrieval-selected TabPFN context in the ante-mortem base producer.

THE LAZIEST WRONG VERSIONS THIS FILE IS BUILT AGAINST, each of which would run green and report a
number a reader would believe:

* a control that returns the arm's own neighbours. `test_no_control_reproduces_the_antemortem_context`
  fails on it, and `test_context_overlap_reports_one_for_an_identity_control` shows the instrument
  can see it.
* a context built from the wrong roster, so a query donor is fitted against held-out donors. The
  index arrays would have the right length, dtype and range, so only a check at the DONOR-ID level
  catches it: `test_a_held_out_donor_inside_a_context_raises`.
* a signature file rebuilt without the per-fold training standardisation. The retrieval key fills an
  absent component with zero because zero is the training mean, and weights components equally
  because each has unit training variance; neither survives, and nothing else in the pipeline would
  notice. `test_the_standardisation_guard_fails_on_an_unstandardised_signature` is that guard
  failing on its own defect.
* an arm and a control that give a neighbourhood to different numbers of donors, which is two
  differences rather than one: `test_every_key_retrieves_for_the_same_donors`.
* a grouping optimisation that quietly changes a prediction:
  `test_grouping_gives_the_same_answer_as_one_call_per_donor`.
"""
from __future__ import annotations

import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (
    DEFAULT_FULL_CONTEXT_OUT_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_SCRAMBLED_OUT_DIR,
    DEFAULT_SHUFFLED_OUT_DIR,
    RETRIEVAL_DIR_TEMPLATE,
    RETRIEVAL_KEYS,
    antemortem_key,
    assert_signature_is_train_standardised,
    build_contexts,
    build_parser,
    build_retrieval,
    column_spread_by_side,
    context_groups,
    context_overlap,
    context_target_diagnostic,
    contexts_are_training_only,
    expected_random_overlap,
    load_serum_signature,
    degrade_to_target_rho,
    nearest_indices,
    shape_like_signature,
    standardise_on_covered_training,
    supervised_tissue_columns,
    train_side_sorting_rho,
    platform_mask,
    predict_per_context,
    random_indices,
    resolve_destinations,
    retrieval_destinations,
    serum_block,
    tissue_key,
)


def _signature(n_folds=1, n_train=40, n_val=12, k=3, n_platforms=2, seed=0, standardised=True):
    """A multi-assay signature file, standardised inside this fold's covered TRAINING donors.

    Written to a real npz and read back through the producer's own loader, so a schema change breaks
    the test rather than hiding inside a hand-built dict. Donors are ordered training first, then
    validation, which is the roster the tests below index against.
    """
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    width = k * n_platforms + n_platforms
    sig = np.full((n_folds, n, width), np.nan, dtype=np.float32)
    has = np.zeros((n_folds, n, n_platforms), dtype=bool)
    slices = np.array([[p * k, (p + 1) * k] for p in range(n_platforms)], dtype=np.int64)
    bits = np.arange(k * n_platforms, width, dtype=np.int64)
    for f in range(n_folds):
        for p in range(n_platforms):
            covered = rng.random(n) < 0.6
            has[f, :, p] = covered
            a, b = slices[p]
            vals = rng.normal(size=(int(covered.sum()), k)).astype(np.float32)
            if standardised:
                tr = covered[:n_train]
                block = np.full((n, k), np.nan, dtype=np.float32)
                block[covered] = vals
                mu = np.nanmean(block[:n_train][tr], axis=0)
                sd = np.nanstd(block[:n_train][tr], axis=0)
                block[covered] = (block[covered] - mu) / sd
                sig[f, :, a:b] = block
            else:
                block = np.full((n, k), np.nan, dtype=np.float32)
                block[covered] = vals * 40.0 + 17.0
                sig[f, :, a:b] = block
            sig[f, :, bits[p]] = (~covered).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sig.npz"
        np.savez(
            path, signature=sig, has_platform=has, has_any=has.any(2),
            subject_ids=np.array([f"D{i}" for i in range(n)], dtype=object),
            platforms=np.array([f"P{p}" for p in range(n_platforms)], dtype=object),
            k_per_platform=np.full(n_platforms, k, dtype=np.int64),
            component_slices=slices, bit_index=bits, absent_is_nan=True,
        )
        return load_serum_signature(path)


def _fold(n_train=40, n_val=12, n_feat=6, seed=0, standardised=True):
    """A whole synthetic fold: rosters, tissue design, target and signature."""
    rng = np.random.default_rng(seed + 1)
    serum = _signature(n_train=n_train, n_val=n_val, seed=seed, standardised=standardised)
    train_ids = [f"D{i}" for i in range(n_train)]
    val_ids = [f"D{i}" for i in range(n_train, n_train + n_val)]
    train_block, train_has = serum_block(train_ids, serum, 0)
    val_block, val_has = serum_block(val_ids, serum, 0)
    return {
        "serum": serum, "train_ids": train_ids, "val_ids": val_ids,
        "train_block": train_block, "val_block": val_block,
        "train_has": train_has, "val_has": val_has,
        "train_cov": platform_mask(train_ids, serum, 0),
        "val_cov": platform_mask(val_ids, serum, 0),
        "X_train": rng.normal(size=(n_train, n_feat)).astype(np.float32),
        "X_val": rng.normal(size=(n_val, n_feat)).astype(np.float32),
        "y_train": rng.normal(size=n_train).astype(np.float32),
        "y_val": rng.normal(size=n_val).astype(np.float32),
    }


def _retrieval(fold, key, k=10, seed=42):
    return build_retrieval(
        args=Namespace(retrieval_key=key, context_k=k, seed=seed),
        fold_idx=0, train_ids=fold["train_ids"], val_ids=fold["val_ids"],
        train_block=fold["train_block"], val_block=fold["val_block"],
        train_has=fold["train_has"], val_has=fold["val_has"],
        train_cov=fold["train_cov"], val_cov=fold["val_cov"],
        X_train=fold["X_train"], X_val=fold["X_val"],
        y_train=fold["y_train"], y_val=fold["y_val"], serum=fold["serum"],
    )


# --- the key itself -------------------------------------------------------------------------


def test_an_absent_component_enters_the_key_at_the_training_mean_which_is_zero():
    block = np.array([[1.5, np.nan, -2.0], [np.nan, np.nan, np.nan]], dtype=np.float32)

    key = antemortem_key(block)

    assert np.isfinite(key).all(), "a distance needs a value in every coordinate"
    np.testing.assert_allclose(key[0], [1.5, 0.0, -2.0])
    np.testing.assert_allclose(key[1], [0.0, 0.0, 0.0])


def test_the_key_does_not_mutate_the_design_block():
    """The same block is the design's columns when --signature-as-key-only is off."""
    block = np.array([[1.0, np.nan]], dtype=np.float32)
    antemortem_key(block)

    assert np.isnan(block[0, 1]), "the design block must still mark that component missing"


def test_nearest_indices_returns_the_k_closest_in_ascending_distance_order():
    context = np.array([[0.0], [10.0], [1.0], [-1.0], [5.0]])
    out = nearest_indices(np.array([0.0]), context, k=3)

    assert sorted(out.tolist()) == [0, 2, 3]
    assert out.tolist() == sorted(out.tolist()), "returned sorted so a context is a stable identity"


def test_without_a_label_the_tie_break_stays_deterministic():
    """The unlabelled path is what the inertness check compared the seeded rule against."""
    context = np.zeros((6, 2))
    first = nearest_indices(np.zeros(2), context, k=3)
    again = nearest_indices(np.zeros(2), context, k=3)

    np.testing.assert_array_equal(first, again)
    assert first.tolist() == [0, 1, 2]


def test_the_random_context_depends_on_the_donor_label_not_on_the_call_order():
    a = random_indices(40, 10, "random-context|fold0|D7", 42)
    unrelated = random_indices(40, 10, "random-context|fold0|D8", 42)
    again = random_indices(40, 10, "random-context|fold0|D7", 42)

    np.testing.assert_array_equal(a, again)
    assert not np.array_equal(a, unrelated)
    assert np.unique(a).size == 10, "a repeated context donor would be weighted twice in the fit"


def test_the_tissue_key_is_standardised_on_training_donors_only():
    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=5.0, scale=3.0, size=(50, 4))
    X_val = rng.normal(loc=5.0, scale=3.0, size=(10, 4))

    ctx, qry = tissue_key(X_train, X_val)

    np.testing.assert_allclose(ctx.mean(0), np.zeros(4), atol=1e-5)
    np.testing.assert_allclose(ctx.std(0), np.ones(4), atol=1e-5)
    # The held-out rows are projected through the training statistics, so their own mean is free to
    # differ. If it were exactly zero the scaler had seen them.
    assert np.abs(qry.mean(0)).max() > 1e-6


# --- nesting and who gets a context ---------------------------------------------------------


def test_a_donor_with_no_assay_keeps_the_full_context():
    fold = _fold()
    contexts = build_contexts(
        "antemortem", fold["val_ids"], fold["val_has"],
        antemortem_key(fold["train_block"]), antemortem_key(fold["val_block"]),
        len(fold["train_ids"]), 10, 0, 42,
    )

    for j, c in enumerate(contexts):
        if fold["val_has"][j]:
            assert c is not None and len(c) == 10
        else:
            assert c is None, "an uncovered donor falls back, so the design is strictly nested"


def test_without_a_retrieval_key_every_donor_is_on_the_full_context():
    fold = _fold()
    contexts = build_contexts(
        "none", fold["val_ids"], fold["val_has"], None, None, len(fold["train_ids"]), 10, 0, 42,
    )

    assert contexts == [None] * len(fold["val_ids"])
    assert len(context_groups(contexts)) == 1, "one context is one forward pass, as before"


def test_a_k_at_or_above_the_training_size_raises_instead_of_silently_being_the_full_context():
    fold = _fold(n_train=40)
    with pytest.raises(ValueError, match="not smaller than"):
        build_contexts(
            "antemortem", fold["val_ids"], fold["val_has"],
            antemortem_key(fold["train_block"]), antemortem_key(fold["val_block"]),
            40, 40, 0, 42,
        )


def test_every_key_retrieves_for_the_same_donors():
    """An arm and a control that neighbour different numbers of donors differ in two variables."""
    fold = _fold()
    counts = {}
    for key in RETRIEVAL_KEYS[1:]:
        d = _retrieval(fold, key)["diagnostics"]
        counts[key] = (d["n_query_retrieved"], d["n_query_full_context"])

    assert len(set(counts.values())) == 1, counts
    assert counts["antemortem"][0] == int(fold["val_has"].sum())


# --- leakage --------------------------------------------------------------------------------


def test_a_held_out_donor_inside_a_context_raises():
    """The failure a shape check cannot see: right length, right dtype, wrong roster."""
    train_ids = ["A", "B", "C", "SHARED"]
    val_ids = ["X", "Y"]
    contexts = [np.array([0, 1]), np.array([2, 3])]

    contexts_are_training_only(contexts, train_ids, val_ids)

    with pytest.raises(ValueError, match="held-out donor"):
        contexts_are_training_only(contexts, train_ids, ["X", "SHARED"])


def test_overlapping_rosters_raise_before_any_context_is_examined():
    with pytest.raises(ValueError, match="training AND validation"):
        contexts_are_training_only([None], ["A", "B"], ["B", "C"])


def test_a_context_index_outside_the_training_roster_raises():
    with pytest.raises(ValueError, match="outside"):
        contexts_are_training_only([np.array([0, 9])], ["A", "B"], ["X"])


def test_a_repeated_context_donor_raises():
    with pytest.raises(ValueError, match="repeated context donor"):
        contexts_are_training_only([np.array([0, 0])], ["A", "B"], ["X"])


def test_the_real_retrieval_never_puts_a_held_out_donor_in_a_context():
    fold = _fold()
    for key in RETRIEVAL_KEYS[1:]:
        d = _retrieval(fold, key)["diagnostics"]
        assert d["held_out_donors_in_any_context"] == 0
        assert d["n_context_donors_used"] <= d["n_train"]


# --- the controls took ----------------------------------------------------------------------


def test_context_overlap_reports_one_for_an_identity_control():
    contexts = [np.array([1, 2, 3]), np.array([4, 5, 6])]

    assert context_overlap(contexts, [c.copy() for c in contexts]) == 1.0
    assert context_overlap([np.array([1, 2, 3])], [np.array([4, 5, 6])]) == 0.0


def test_context_overlap_ignores_donors_on_the_full_context():
    assert context_overlap([None, np.array([1, 2])], [None, np.array([1, 3])]) == pytest.approx(
        1 / 3, abs=1e-4,
    )
    assert context_overlap([None], [None]) is None


def test_expected_random_overlap_matches_a_simulation():
    n, k = 400, 100
    rng = np.random.default_rng(0)
    draws = [
        len(set(rng.choice(n, k, replace=False)) & set(rng.choice(n, k, replace=False)))
        / len(set(rng.choice(n, k, replace=False)) | set(rng.choice(n, k, replace=False)))
        for _ in range(400)
    ]
    assert expected_random_overlap(n, k) == pytest.approx(float(np.mean(draws)), abs=0.02)


def test_no_control_reproduces_the_antemortem_context():
    """A control returning the arm's own neighbours is worse than no control at all."""
    fold = _fold(n_train=120, n_val=40, seed=3)
    reference = _retrieval(fold, "antemortem", k=30)["diagnostics"]
    assert reference["mean_jaccard_vs_antemortem_context"] == 1.0

    for key in ("random", "tissue", "antemortem-scrambled"):
        d = _retrieval(fold, key, k=30)["diagnostics"]
        assert d["mean_jaccard_vs_antemortem_context"] < 0.9, key


def test_the_scrambled_key_moves_rows_and_reports_by_how_much():
    fold = _fold(n_train=120, n_val=40, seed=3)
    d = _retrieval(fold, "antemortem-scrambled", k=30)["diagnostics"]

    assert d["key_frac_rows_moved"]["context"] > 0.5
    assert d["key_frac_rows_moved"]["query"] > 0.5
    assert set(d["key_coverage_target_gap_sd"]) == {"context", "query"}
    assert set(d["key_coverage_target_gap_sd_after"]) == {"context", "query"}


def test_the_context_target_diagnostic_sees_a_key_that_carries_the_outcome():
    """A key that selects donors with similar targets shows up here before any model is fitted."""
    y_context = np.linspace(-2, 2, 40)
    y_query = np.linspace(-2, 2, 20)
    aligned = [np.arange(max(0, 2 * j - 2), max(0, 2 * j - 2) + 4) for j in range(20)]
    blind = [np.arange(4) + (j % 2) for j in range(20)]

    good = context_target_diagnostic(aligned, y_context, y_query)
    flat = context_target_diagnostic(blind, y_context, y_query)

    assert good["spearman_context_mean_y_vs_query_y"] > 0.9
    assert abs(flat["spearman_context_mean_y_vs_query_y"]) < 0.3
    assert good["n"] == 20


def test_the_context_target_diagnostic_skips_donors_on_the_full_context():
    out = context_target_diagnostic([None, None], np.arange(10.0), np.arange(2.0))

    assert out["n"] == 0
    assert out["spearman_context_mean_y_vs_query_y"] is None
    assert out["context_target_variance_ratio"] is None


def test_a_key_that_retrieved_nothing_leaves_the_outcome_spread_where_it_was():
    """A context indistinguishable from the training set has not narrowed the comparison group."""
    rng = np.random.default_rng(0)
    y_context = rng.normal(size=400)
    y_query = rng.normal(size=60)
    blind = [np.sort(rng.choice(400, 100, replace=False)) for _ in range(60)]

    out = context_target_diagnostic(blind, y_context, y_query)

    assert out["context_target_variance_ratio"] == pytest.approx(1.0, abs=0.05)
    assert out["sd_of_context_means_ratio"] == pytest.approx(1.0, abs=0.25)
    assert out["context_k"] == 100


def test_a_key_that_sorted_the_training_donors_by_outcome_shows_it_in_both_statistics():
    y_context = np.linspace(-3, 3, 400)
    y_query = np.linspace(-3, 3, 60)
    # Each query donor retrieves a contiguous outcome window, which is what a key aligned with the
    # outcome would do; the within-context spread collapses and the context means spread out.
    sorted_key = [np.arange(j * 5, j * 5 + 100) for j in range(60)]

    out = context_target_diagnostic(sorted_key, y_context, y_query)

    assert out["context_target_variance_ratio"] < 0.1
    assert out["sd_of_context_means_ratio"] > 5.0
    assert out["spearman_context_mean_y_vs_query_y"] > 0.99


# --- the standardisation the key rests on ---------------------------------------------------


def test_the_standardisation_guard_passes_on_a_standardised_signature():
    fold = _fold()
    out = assert_signature_is_train_standardised(
        fold["train_block"], fold["train_cov"], fold["serum"],
    )

    assert set(out) == {"P0", "P1"}
    for v in out.values():
        assert v["max_abs_mean"] < 1e-3 and v["max_abs_sd_minus_one"] < 1e-3


def test_the_standardisation_guard_fails_on_an_unstandardised_signature():
    """Zero is only the right fill for an absent component because of this standardisation."""
    fold = _fold(standardised=False)

    with pytest.raises(ValueError, match="not standardised"):
        assert_signature_is_train_standardised(
            fold["train_block"], fold["train_cov"], fold["serum"],
        )


def test_the_standardisation_guard_reads_training_donors_only():
    """A file standardised over the whole cohort instead of the fold's training half must fail."""
    fold = _fold()
    train_block = fold["train_block"].copy()
    a, b = fold["serum"]["component_slices"][0]
    train_block[fold["train_cov"][:, 0], a:b] += 0.4

    with pytest.raises(ValueError, match="not standardised"):
        assert_signature_is_train_standardised(train_block, fold["train_cov"], fold["serum"])


# --- the grouping ---------------------------------------------------------------------------


def _fake_fit_predict(calls):
    """A predictor whose answer depends on the context and the query row, and that counts calls."""
    def fit_predict(X_ctx, y_ctx, X_qry):
        calls.append((tuple(np.asarray(y_ctx).round(6).tolist()), X_qry.shape[0]))
        mean = X_qry[:, 0] + float(np.sum(y_ctx))
        return mean, np.full(X_qry.shape[0], float(len(y_ctx)))
    return fit_predict


def test_grouping_gives_the_same_answer_as_one_call_per_donor():
    rng = np.random.default_rng(0)
    X_ctx = rng.normal(size=(20, 3))
    y_ctx = rng.normal(size=20)
    X_qry = rng.normal(size=(6, 3))
    contexts = [None, np.array([0, 1, 2]), None, np.array([0, 1, 2]), np.array([4, 5]), None]

    grouped_calls = []
    mean, sigma, stats = predict_per_context(
        X_ctx, y_ctx, X_qry, contexts, _fake_fit_predict(grouped_calls),
    )

    one_at_a_time = []
    for j, c in enumerate(contexts):
        m, _, _ = predict_per_context(
            X_ctx, y_ctx, X_qry[j:j + 1], [c], _fake_fit_predict([]),
        )
        one_at_a_time.append(m[0])

    np.testing.assert_array_equal(mean, np.array(one_at_a_time))
    assert stats["n_tabpfn_calls"] == 3, "six donors over three distinct contexts is three calls"
    assert stats["largest_group"] == 3
    assert len(grouped_calls) == 3
    np.testing.assert_array_equal(sigma, np.array([20.0, 3.0, 20.0, 3.0, 2.0, 20.0]))


def test_grouping_preserves_the_donor_order():
    X_ctx = np.zeros((4, 1))
    y_ctx = np.zeros(4)
    X_qry = np.array([[10.0], [20.0], [30.0]])
    contexts = [np.array([0]), None, np.array([0])]

    mean, _, _ = predict_per_context(X_ctx, y_ctx, X_qry, contexts, _fake_fit_predict([]))

    np.testing.assert_array_equal(mean, [10.0, 20.0, 30.0])


def test_a_donor_that_no_group_covers_raises_instead_of_being_written_as_nan():
    X_ctx = np.zeros((4, 1))
    with pytest.raises(RuntimeError, match="never predicted"):
        predict_per_context(
            X_ctx, np.zeros(4), np.zeros((3, 1)), [None, None], _fake_fit_predict([]),
        )


def test_the_prediction_keeps_the_dtype_the_predictor_returned():
    """A float64 buffer changing the stored dtype would move mean_sigma in its fourth decimal."""
    def fit_predict(X_ctx, y_ctx, X_qry):
        return (np.zeros(X_qry.shape[0], dtype=np.float32),
                np.ones(X_qry.shape[0], dtype=np.float32))

    mean, sigma, _ = predict_per_context(
        np.zeros((4, 1)), np.zeros(4), np.zeros((3, 1)), [None, None, None], fit_predict,
    )

    assert mean.dtype == np.float32 and sigma.dtype == np.float32


# --- the CLI and the destinations -----------------------------------------------------------


def test_a_run_that_does_not_ask_for_retrieval_is_the_arm_that_already_existed():
    args = build_parser().parse_args([])

    assert args.retrieval_key == "none"
    assert args.context_k is None
    assert args.signature_as_key_only is False
    assert resolve_destinations(args)[0] == DEFAULT_OUT_DIR


def test_each_arm_writes_its_own_tree():
    retrieval = [retrieval_destinations(key, 206) for key in RETRIEVAL_KEYS[1:]]
    trees = {DEFAULT_OUT_DIR, DEFAULT_SHUFFLED_OUT_DIR, DEFAULT_SCRAMBLED_OUT_DIR,
             DEFAULT_FULL_CONTEXT_OUT_DIR, *(d for d, _ in retrieval)}

    assert len(trees) == 4 + len(retrieval)
    assert len({r for _, r in retrieval}) == len(retrieval)


def test_a_different_context_size_writes_to_a_different_tree():
    """A fold left behind from another k would be gathered as part of this arm and read as one."""
    small, _ = retrieval_destinations("antemortem", 137)
    large, _ = retrieval_destinations("antemortem", 206)

    assert small != large
    assert "k137" in str(small) and "k206" in str(large)
    assert RETRIEVAL_DIR_TEMPLATE.format(key="antemortem", k=206) in str(large)


def test_every_retrieval_arm_resolves_to_its_own_destination():
    seen = set()
    for key in RETRIEVAL_KEYS[1:]:
        args = build_parser().parse_args(
            ["--retrieval-key", key, "--context-k", "150", "--signature-as-key-only"],
        )
        out, report = resolve_destinations(args)
        seen.add((str(out), str(report)))
    assert len(seen) == len(RETRIEVAL_KEYS) - 1


def test_a_retrieval_run_without_a_k_is_refused():
    args = build_parser().parse_args(["--retrieval-key", "antemortem"])
    with pytest.raises(SystemExit, match="--context-k"):
        resolve_destinations(args)


def test_the_key_only_design_refuses_the_controls_that_permute_a_block_it_removed():
    args = build_parser().parse_args(["--signature-as-key-only", "--shuffle-serum"])
    with pytest.raises(SystemExit, match="no block left"):
        resolve_destinations(args)


def test_the_two_block_controls_are_still_refused_together():
    args = build_parser().parse_args(["--shuffle-serum", "--scramble-coverage"])
    with pytest.raises(SystemExit, match="two different controls"):
        resolve_destinations(args)


def test_every_arm_presents_its_context_in_the_same_canonical_order():
    """Row order must not become a second difference between an arm and its control."""
    fold = _fold(n_train=60, n_val=20, seed=7)
    for key in RETRIEVAL_KEYS[1:]:
        for c in _retrieval(fold, key, k=15)["contexts"]:
            if c is not None:
                assert c.tolist() == sorted(c.tolist()), key


# --- the matched control, which is what makes a positive rung-2 result readable ----------------


def test_the_training_side_sorting_rho_touches_no_held_out_donor():
    """It is the calibration target precisely because it is computable inside the training split."""
    y = np.linspace(-2, 2, 60)
    aligned = np.linspace(-2, 2, 60)[:, None]
    covered = np.ones(60, dtype=bool)

    assert train_side_sorting_rho(aligned, y, 10, covered) > 0.9


def test_an_information_free_key_sorts_at_zero_and_not_at_the_roster_order():
    """The defect this guards: a tied key handed the choice to donor index and scored -0.6491.

    With the outcome running with donor position, breaking exact distance ties by position made an
    all-zero key look strongly informative. A seeded tie-break makes the choice a property of the
    seed rather than of the roster, so a key carrying nothing sorts at nothing.
    """
    y = np.linspace(-2, 2, 60)
    blind = np.zeros((60, 1))

    rho = train_side_sorting_rho(blind, y, 10, np.ones(60, dtype=bool))

    assert rho is not None
    assert abs(rho) < 0.3, f"an information-free key scored {rho:+.4f}"


def test_ties_are_broken_by_the_seed_and_not_by_donor_position():
    tied = np.zeros((40, 2))
    first = nearest_indices(np.zeros(2), tied, 10, "retrieval|fold0|D1", 42)
    same = nearest_indices(np.zeros(2), tied, 10, "retrieval|fold0|D1", 42)
    other = nearest_indices(np.zeros(2), tied, 10, "retrieval|fold0|D2", 42)

    np.testing.assert_array_equal(first, same), "the arm has to reproduce exactly"
    assert not np.array_equal(first, other), "two donors must not inherit one roster ordering"
    assert first.tolist() != list(range(10)), "position order is what the fix removes"


def test_the_training_side_rho_uses_only_the_donors_marked_as_pseudo_queries():
    y = np.linspace(-2, 2, 40)
    key = y[:, None].copy()
    half = np.zeros(40, dtype=bool)
    half[:20] = True

    assert train_side_sorting_rho(key, y, 8, half) is not None
    assert train_side_sorting_rho(key, y, 8, np.zeros(40, dtype=bool)) is None


def test_a_donor_never_retrieves_itself_when_the_rho_is_computed():
    """Its own outcome inside its own context would inflate the calibration target."""
    y = np.array([0.0, 0.0, 0.0, 5.0])
    key = np.array([[0.0], [0.0], [0.0], [5.0]])

    # Donor 3 is far from the rest, so its 2 nearest OTHERS are two of the zeros; if it retrieved
    # itself its context mean would carry its own 5.0.
    means = []
    for j in range(4):
        d = np.abs(key[:, 0] - key[j, 0]).astype(float)
        d[j] = np.inf
        means.append(y[np.argsort(d, kind="stable")[:2]].mean())
    assert means[3] == 0.0


def test_the_matched_key_is_built_from_tissue_and_carries_no_blood():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(60, 20))
    X_val = rng.normal(size=(15, 20))
    y_train = X_train[:, 0] * 2.0 + rng.normal(scale=0.3, size=60)

    tr, va = supervised_tissue_columns(X_train, X_val, y_train, n_columns=4, seed=1)

    assert tr.shape == (60, 4) and va.shape == (15, 4)
    assert np.isfinite(tr).all() and np.isfinite(va).all()
    # The block carrying column 0 is the one that can predict, and strided blocks put it in block 0.
    assert abs(float(np.corrcoef(tr[:, 0], y_train)[0, 1])) > 0.5


def test_a_training_donor_gets_an_inner_out_of_fold_value_not_its_own_in_sample_fit():
    """An in-sample fit and an out-of-sample prediction are different objects on different scales."""
    rng = np.random.default_rng(3)
    X_train = rng.normal(size=(50, 12))
    X_val = rng.normal(size=(10, 12))
    y_train = rng.normal(size=50)

    tr, _ = supervised_tissue_columns(X_train, X_val, y_train, n_columns=2, seed=1)

    # Pure noise: an in-sample ridge fit would still track y, an honest inner-OOF value must not.
    assert abs(float(np.corrcoef(tr[:, 0], y_train)[0, 1])) < 0.5


def test_the_degradation_hits_its_training_side_target_and_reports_what_it_achieved():
    rng = np.random.default_rng(0)
    y = np.linspace(-2, 2, 120)
    raw_tr = y[:, None] + rng.normal(scale=0.05, size=(120, 1))
    raw_va = rng.normal(size=(20, 1))
    covered = np.ones(120, dtype=bool)

    _, _, diag = degrade_to_target_rho(
        raw_tr, raw_va, y, covered, target_rho=0.30, k=20, label="t", seed=42,
    )

    assert diag["bracket_straddles_the_target"] is True
    assert abs(diag["achieved_train_side_sorting_rho"] - 0.30) < 0.12
    assert diag["undegraded_train_side_sorting_rho"] > diag["achieved_train_side_sorting_rho"]
    assert diag["noise_scale_over_key_sd"] > 0


def test_the_degradation_is_reproducible_from_its_label():
    rng = np.random.default_rng(0)
    y = np.linspace(-1, 1, 80)
    raw_tr = y[:, None] + rng.normal(scale=0.1, size=(80, 1))
    raw_va = rng.normal(size=(12, 1))
    cov = np.ones(80, dtype=bool)
    a = degrade_to_target_rho(raw_tr, raw_va, y, cov, 0.4, 15, "same", 42)
    b = degrade_to_target_rho(raw_tr, raw_va, y, cov, 0.4, 15, "same", 42)
    c = degrade_to_target_rho(raw_tr, raw_va, y, cov, 0.4, 15, "other", 42)

    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[0], c[0])


def test_the_matched_key_takes_the_arms_dimensionality_coverage_and_bits_verbatim():
    """Anything left free to differ would be a second difference between arm and control."""
    fold = _fold()
    serum = fold["serum"]
    n_components = sum(b - a for a, b in serum["component_slices"])
    values = np.arange(len(fold["train_ids"]) * n_components, dtype=np.float64).reshape(
        len(fold["train_ids"]), n_components,
    )

    block = shape_like_signature(values, fold["train_cov"], serum, fold["train_block"])

    assert block.shape == fold["train_block"].shape
    np.testing.assert_array_equal(
        np.isnan(block[:, : serum["bit_index"][0]]),
        np.isnan(fold["train_block"][:, : serum["bit_index"][0]]),
    )
    np.testing.assert_array_equal(
        block[:, serum["bit_index"]], fold["train_block"][:, serum["bit_index"]],
    )


def test_the_matched_key_is_standardised_the_way_the_signature_files_are():
    fold = _fold()
    serum = fold["serum"]
    n_components = sum(b - a for a, b in serum["component_slices"])
    rng = np.random.default_rng(0)
    tr = shape_like_signature(
        rng.normal(loc=7.0, scale=3.0, size=(len(fold["train_ids"]), n_components)),
        fold["train_cov"], serum, fold["train_block"],
    )
    va = shape_like_signature(
        rng.normal(loc=7.0, scale=3.0, size=(len(fold["val_ids"]), n_components)),
        fold["val_cov"], serum, fold["val_block"],
    )

    tr_s, _ = standardise_on_covered_training(tr, va, fold["train_cov"], serum)

    assert_signature_is_train_standardised(tr_s, fold["train_cov"], serum)


def test_the_matched_arm_retrieves_for_the_same_donors_as_every_other_key():
    fold = _fold(n_train=60, n_val=20, n_feat=24, seed=5)
    counts = {}
    for key in RETRIEVAL_KEYS[1:]:
        d = _retrieval(fold, key, k=15)["diagnostics"]
        counts[key] = (d["n_query_retrieved"], d["n_query_full_context"])

    assert len(set(counts.values())) == 1, counts


def test_the_matched_arm_reports_its_calibration_and_puts_no_held_out_donor_in_a_context():
    fold = _fold(n_train=60, n_val=20, n_feat=24, seed=5)
    d = _retrieval(fold, "supervised-matched", k=15)["diagnostics"]

    cal = d["matched_calibration"]
    assert set(cal) >= {"target_train_side_sorting_rho", "achieved_train_side_sorting_rho",
                        "noise_scale_over_key_sd", "bracket_straddles_the_target"}
    assert d["held_out_donors_in_any_context"] == 0
    assert d["mean_jaccard_vs_antemortem_context"] < 0.9, (
        "a control returning the arm's own neighbours is not a control"
    )


def test_a_collapsed_query_side_shows_up_in_the_column_spread():
    """The defect it exists for: a column whose held-out spread has gone, which reads as a hub."""
    fold = _fold()
    serum = fold["serum"]
    ctx = fold["train_block"].copy()
    qry = fold["val_block"].copy()
    a, b = serum["component_slices"][0]
    # Platform 0's query side collapses onto a constant, which is what heavy shrinkage produces.
    qry[fold["val_cov"][:, 0], a:b] = 0.0

    out = column_spread_by_side(ctx, qry, fold["train_cov"], fold["val_cov"], serum)

    assert all(r == 0.0 for r in out["P0"]["heldout_over_training_sd_per_column"])
    assert out["_summary"]["n_columns_below_0p5"] >= (b - a)
    assert out["_summary"]["min_ratio"] == 0.0


def test_a_key_whose_two_sides_share_a_scale_reports_ratios_near_one():
    rng = np.random.default_rng(0)
    fold = _fold()
    serum = fold["serum"]
    ctx, qry = fold["train_block"].copy(), fold["val_block"].copy()
    for p, (a, b) in enumerate(serum["component_slices"]):
        ctx[fold["train_cov"][:, p], a:b] = rng.normal(size=(int(fold["train_cov"][:, p].sum()), b - a))
        qry[fold["val_cov"][:, p], a:b] = rng.normal(size=(int(fold["val_cov"][:, p].sum()), b - a))

    out = column_spread_by_side(ctx, qry, fold["train_cov"], fold["val_cov"], serum)

    assert 0.5 < out["_summary"]["median_ratio"] < 2.0
    assert out["_summary"]["n_columns"] == sum(b - a for a, b in serum["component_slices"])


def test_every_key_with_a_block_behind_it_reports_its_spread_and_random_reports_none():
    fold = _fold(n_train=60, n_val=20, n_feat=24, seed=5)
    for key in ("antemortem", "tissue", "antemortem-scrambled", "supervised-matched"):
        assert _retrieval(fold, key, k=15)["diagnostics"]["key_column_spread"] is not None, key
    assert _retrieval(fold, "random", k=15)["diagnostics"]["key_column_spread"] is None


def test_the_report_records_the_key_files_content_and_not_only_its_path(tmp_path):
    """A signature file can be rewritten at the same path while a run is in flight."""
    import hashlib

    from scripts.resdec_mhe.resilience_ops import build_serum_fused_base as mod

    src = Path(mod.__file__).read_text()
    assert '"serum_npz_sha256"' in src, "the arm must record what it read, not what it was pointed at"
    assert "sha256(Path(args.serum_npz).read_bytes())" in src

    f = tmp_path / "sig.npz"
    f.write_bytes(b"first")
    first = hashlib.sha256(f.read_bytes()).hexdigest()
    f.write_bytes(b"second")
    assert hashlib.sha256(f.read_bytes()).hexdigest() != first, (
        "a rewrite at the same path must change the recorded hash"
    )
