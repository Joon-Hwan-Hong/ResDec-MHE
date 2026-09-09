"""Guards for the serum-fused tabular base producer.

The laziest wrong version of this producer hstacks the signature file's stored rows unchanged. That
file writes donors with no blood draw as ZEROS with `has_serum` False, and zero is the training mean
of a standardised component, so the lazy version imputes every one of them at the cohort centre while
looking exactly like the correct one. `test_donors_without_serum_enter_as_nan_not_the_stored_zero`
fails on precisely that version.
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (
    DEFAULT_OUT_DIR,
    DEFAULT_REPORT,
    DEFAULT_SHUFFLED_OUT_DIR,
    DEFAULT_SHUFFLED_REPORT,
    build_parser,
    compare_to_deployed,
    donor_subsets,
    fuse,
    paired_difference,
    serum_block,
    shuffle_block,
)


def _serum(n_folds=2, n_donors=4, k=3):
    """A signature roster where donor 0 and 2 have a draw in fold 0 and donor 1 does not."""
    sig = np.arange(n_folds * n_donors * k, dtype=np.float32).reshape(n_folds, n_donors, k)
    has = np.zeros((n_folds, n_donors), dtype=bool)
    has[0, [0, 2]] = True
    has[1, [0, 1, 2]] = True
    # The producer's input stores missing donors as zeros, not as NaN.
    sig[~has] = 0.0
    return {"signature": sig, "has_serum": has,
            "pos": {f"D{i}": i for i in range(n_donors)}, "k": k}


def test_donors_without_serum_enter_as_nan_not_the_stored_zero():
    serum = _serum()
    block, has = serum_block(["D0", "D1", "D2"], serum, fold_idx=0)

    assert has.tolist() == [True, False, True]
    assert np.isnan(block[1]).all(), "a donor with no draw must be missing, not imputed at zero"
    assert not np.isnan(block[[0, 2]]).any()
    np.testing.assert_array_equal(block[0], serum["signature"][0][0])
    np.testing.assert_array_equal(block[2], serum["signature"][0][2])


def test_the_block_is_read_from_the_requested_fold():
    """Donor 1 has a draw in fold 1 and none in fold 0, so the fold index has to reach the lookup."""
    serum = _serum()
    assert np.isnan(serum_block(["D1"], serum, fold_idx=0)[0]).all()
    assert not np.isnan(serum_block(["D1"], serum, fold_idx=1)[0]).any()


def test_a_donor_outside_the_roster_raises_rather_than_being_marked_missing():
    with pytest.raises(KeyError, match="serum signature roster"):
        serum_block(["D0", "NOT_A_DONOR"], _serum(), fold_idx=0)


def test_fuse_appends_the_serum_columns_and_leaves_the_tissue_block_alone():
    tissue = np.arange(12, dtype=np.float32).reshape(3, 4)
    block = np.full((3, 2), 7.0, dtype=np.float32)
    out = fuse(tissue, block)

    assert out.shape == (3, 6)
    np.testing.assert_array_equal(out[:, :4], tissue)
    np.testing.assert_array_equal(out[:, 4:], block)


def test_fuse_refuses_blocks_gathered_from_different_donor_counts():
    with pytest.raises(ValueError, match="rows"):
        fuse(np.zeros((3, 4), dtype=np.float32), np.zeros((2, 2), dtype=np.float32))


def test_an_identical_arm_has_a_zero_paired_difference():
    """The difference is paired, so two identical predictions differ by exactly zero every draw."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=60)
    pred = y + rng.normal(scale=0.5, size=60)
    out = paired_difference(y, pred, pred.copy(), n_boot=50, seed=1)

    assert out["d_spearman"] == 0.0
    assert out["d_r2"] == 0.0
    assert out["d_spearman_ci95"] == [0.0, 0.0]
    assert out["n_boot_used"] > 0


def test_a_better_arm_has_a_positive_paired_difference():
    rng = np.random.default_rng(0)
    y = rng.normal(size=120)
    good = y + rng.normal(scale=0.3, size=120)
    poor = y + rng.normal(scale=3.0, size=120)
    out = paired_difference(y, good, poor, n_boot=200, seed=1)

    assert out["d_spearman"] > 0
    assert out["d_spearman_ci95"][0] > 0


def _write_deployed(path, ids, y_true, pred):
    np.savez(
        path / "tabpfn_outer_fold0.npz",
        val_subject_ids=np.array(ids, dtype=object),
        y_true=np.asarray(y_true, dtype=np.float32),
        y_tabpfn=np.asarray(pred, dtype=np.float32),
        sigma_tabpfn=np.ones(len(ids), dtype=np.float32),
        train_n=10,
    )


def test_the_comparison_gathers_the_deployed_arm_by_donor_id_not_by_position(tmp_path):
    args = build_parser().parse_args([])
    args.n_boot = 20
    ids = ["A", "B", "C", "D"]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    # Stored in a different order than the caller scores them in.
    _write_deployed(tmp_path, ["D", "C", "B", "A"], y[::-1], np.array([4.0, 3.0, 2.0, 1.0]))

    out = compare_to_deployed(
        fold_idx=0, compare_dir=tmp_path, val_ids=ids, y_val=y,
        pred_fused=y.copy(), val_has=np.array([True, True, False, False]), args=args,
    )

    assert out["deployed_all_donors"]["spearman"] == 1.0
    assert out["paired_all_donors"]["d_spearman"] == 0.0
    assert out["deployed_serum_donors"]["n"] == 2
    # Two donors cannot carry three distinct target values, so no resample survives and the
    # interval is reported as absent rather than crashing after the fit is already paid for.
    assert out["paired_serum_donors"]["n_boot_used"] == 0
    assert out["paired_serum_donors"]["d_spearman_ci95"] is None


def test_the_comparison_refuses_a_deployed_arm_stored_against_a_different_target(tmp_path):
    args = build_parser().parse_args([])
    args.n_boot = 20
    ids = ["A", "B", "C"]
    _write_deployed(tmp_path, ids, [1.0, 2.0, 9.0], [1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="different target"):
        compare_to_deployed(
            fold_idx=0, compare_dir=tmp_path, val_ids=ids,
            y_val=np.array([1.0, 2.0, 3.0]), pred_fused=np.array([1.0, 2.0, 3.0]),
            val_has=np.array([True, True, True]), args=args,
        )


def test_the_comparison_refuses_donors_the_deployed_arm_never_scored(tmp_path):
    args = build_parser().parse_args([])
    _write_deployed(tmp_path, ["A", "B"], [1.0, 2.0], [1.0, 2.0])

    with pytest.raises(KeyError, match="absent from the deployed base"):
        compare_to_deployed(
            fold_idx=0, compare_dir=tmp_path, val_ids=["A", "B", "C"],
            y_val=np.array([1.0, 2.0, 3.0]), pred_fused=np.array([1.0, 2.0, 3.0]),
            val_has=np.array([True, True, True]), args=args,
        )


def test_the_subsets_partition_the_scored_donors():
    """The donors with no draw are scored too: their design changed even though their columns did not."""
    has = np.array([True, False, True, False, False])
    sub = donor_subsets(has)

    assert set(sub) == {"all_donors", "serum_donors", "no_serum_donors"}
    assert sub["all_donors"].all()
    np.testing.assert_array_equal(sub["serum_donors"] | sub["no_serum_donors"], sub["all_donors"])
    assert not (sub["serum_donors"] & sub["no_serum_donors"]).any()


def test_an_unscorable_subset_reports_null_and_never_a_json_nan(tmp_path):
    """`json.dumps` writes NaN as the bare token `NaN`, which a strict reader rejects."""
    import json

    args = build_parser().parse_args([])
    args.n_boot = 20
    ids = ["A", "B", "C", "D"]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    _write_deployed(tmp_path, ids, y, y.copy())

    out = compare_to_deployed(
        fold_idx=0, compare_dir=tmp_path, val_ids=ids, y_val=y, pred_fused=y.copy(),
        val_has=np.ones(4, dtype=bool), args=args,
    )

    assert out["deployed_no_serum_donors"] == {"n": 0, "spearman": None, "r2": None}
    assert out["paired_no_serum_donors"]["d_spearman"] is None
    assert "NaN" not in json.dumps(out)


def test_the_shuffle_holds_the_missingness_pattern_and_every_column_marginal():
    """The control must differ from the arm in ONE variable: which donor a serum row belongs to."""
    rng = np.random.default_rng(0)
    block = rng.normal(size=(20, 4)).astype(np.float32)
    has = np.zeros(20, dtype=bool)
    has[rng.choice(20, 12, replace=False)] = True
    block[~has] = np.nan

    out, moved = shuffle_block(block, has, "shuffle-serum|fold0|context", seed=42)

    np.testing.assert_array_equal(np.isnan(out).all(1), ~has)
    for col in range(4):
        np.testing.assert_allclose(
            np.sort(out[has, col]), np.sort(block[has, col]), rtol=0, atol=0,
        )
    assert moved > 0.5, "an identity permutation would reproduce the real arm while calling itself a control"


def test_the_shuffle_actually_moves_rows_off_their_own_donors():
    block = np.arange(24, dtype=np.float32).reshape(8, 3)
    has = np.ones(8, dtype=bool)
    out, moved = shuffle_block(block, has, "shuffle-serum|fold0|query", seed=42)

    assert not np.array_equal(out, block)
    assert 0.0 < moved <= 1.0


def test_the_shuffle_is_reproducible_and_depends_on_the_label_not_the_call_order():
    block = np.arange(24, dtype=np.float32).reshape(8, 3)
    has = np.ones(8, dtype=bool)
    first = shuffle_block(block, has, "shuffle-serum|fold0|context", seed=42)[0]
    other_labels = [shuffle_block(block, has, lab, seed=42)[0]
                    for lab in ("shuffle-serum|fold1|context", "shuffle-serum|fold0|query")]
    again = shuffle_block(block, has, "shuffle-serum|fold0|context", seed=42)[0]

    np.testing.assert_array_equal(first, again)
    for other in other_labels:
        assert not np.array_equal(first, other)


def test_a_block_with_fewer_than_two_serum_donors_is_left_alone():
    block = np.array([[1.0, 2.0], [np.nan, np.nan]], dtype=np.float32)
    out, moved = shuffle_block(block, np.array([True, False]), "label", seed=42)

    np.testing.assert_array_equal(np.nan_to_num(out, nan=-1), np.nan_to_num(block, nan=-1))
    assert moved == 0.0


def test_the_control_writes_to_its_own_tree():
    """A control run that overwrote the arm it is compared against would erase the comparison."""
    real = build_parser().parse_args([])
    control = build_parser().parse_args(["--shuffle-serum"])

    assert real.shuffle_serum is False and control.shuffle_serum is True
    # Both resolve their destination in main() from the arm, so neither carries a literal default
    # that the other could inherit.
    assert real.out_dir is None and control.out_dir is None
    assert DEFAULT_OUT_DIR != DEFAULT_SHUFFLED_OUT_DIR
    assert DEFAULT_REPORT != DEFAULT_SHUFFLED_REPORT


def test_the_producer_defaults_to_the_deployed_base_settings():
    """Anything that drifts from the deployed base becomes a second difference in the comparison."""
    args = build_parser().parse_args([])

    assert args.top_k == 2000
    assert args.feature_set == "A"
    assert args.seed == 42
    assert args.model_version == "V2_6"
    assert args.zscore is False
    # 2000 tissue plus 8 serum columns is wider than TabPFN-2.6's 2000-feature check, so the fit
    # cannot run with the check on.
    assert args.ignore_pretraining_limits is True
