"""Regression checks for SRM outer-fold imputation; no scientific fits or inputs."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts.connection.modalities import srm_adds_to_brain_model as m


def test_missing_donor_is_imputed_again_from_each_folds_raw_training_rows():
    # The old shared-matrix loop would leave donor 0 at the first fold's mean 10,
    # then use that value when the donor joins the next training block (mean 4).
    raw = np.array([[np.nan, 1], [0, 2], [2, 3], [8, 5], [10, 5], [12, 5.]])
    original = raw.copy()
    first = m.prepare_fold(raw, np.array([3, 4, 5]), np.array([0, 1, 2]))
    second = m.prepare_fold(raw, np.array([0, 1, 2]), np.array([3, 4, 5]))
    assert first[1][0, 0] == 10
    assert second[0][0, 0] == 1
    assert second[3][0] == 1
    np.testing.assert_array_equal(raw, original)


def test_scoring_values_cannot_change_training_means_or_feature_eligibility():
    raw = np.array([[np.nan, 0, 1], [2, 0, 2], [4, 0, 3],
                    [5, 8, 4], [7, 9, 5.]])
    train, score = np.array([0, 1, 2]), np.array([3, 4])
    a, _, keep, mu = m.prepare_fold(raw, train, score)
    changed = raw.copy()
    changed[score] = [[1e9, -1e9, np.nan], [np.nan, 1e9, 1e9]]
    b, heldout, keep_changed, mu_changed = m.prepare_fold(changed, train, score)
    np.testing.assert_array_equal(keep, [True, False, True])
    np.testing.assert_array_equal(keep_changed, keep)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mu_changed, mu)
    assert heldout[0, 1] == mu[2]
    assert heldout[1, 0] == mu[0]


def test_heldout_observations_do_not_rescue_all_missing_training_feature():
    raw = np.array([[np.nan, 1], [np.nan, 2], [np.nan, 3], [7, 4], [9, 5.]])
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        a, b, keep, mu = m.prepare_fold(raw, np.array([0, 1, 2]), np.array([3, 4]))
    np.testing.assert_array_equal(keep, [False, True])
    assert np.isnan(mu[0])
    assert a.shape == (3, 1) and b.shape == (2, 1)


def test_centered_log_values_use_arithmetic_mean_without_raw_assay_transform():
    raw = np.array([[-4.], [0.], [np.nan], [2.], [np.nan]])
    a, b, keep, mu = m.prepare_fold(raw, np.array([0, 1, 2]), np.array([3, 4]))
    np.testing.assert_array_equal(keep, [True])
    np.testing.assert_array_equal(a[:, 0], [-4, 0, -2])
    np.testing.assert_array_equal(b[:, 0], [2, -2])
    np.testing.assert_array_equal(mu, [-2])


def test_oof_calls_existing_ridge_separately_with_original_targets_and_rosters(monkeypatch):
    raw = np.array([[np.nan, 1], [0, 2], [2, 3], [8, 5], [10, 5], [12, 5.]])
    original = raw.copy()
    y = np.arange(6.)
    folds = [(np.array([3, 4, 5]), np.array([0, 1, 2])),
             (np.array([0, 1, 2]), np.array([3, 4, 5]))]
    calls = []

    def fake_fitpred(xtr, ytr, xte):
        calls.append((xtr.copy(), ytr.copy(), xte.copy()))
        return xte[:, 0] + xtr[:, 0].mean() + ytr.mean()

    monkeypatch.setattr(m, "fitpred", fake_fitpred)
    predictions, metadata = m.predict_oof(raw, y, folds)
    np.testing.assert_array_equal(predictions, [24, 14, 16, 10, 12, 14])
    np.testing.assert_array_equal(calls[0][1], y[folds[0][0]])
    np.testing.assert_array_equal(calls[1][1], y[folds[1][0]])
    assert calls[0][0].shape == (3, 1)
    assert calls[1][0].shape == (3, 2)
    assert [f["n_feat"] for f in metadata] == [1, 2]
    assert [f["retained_feature_indices"] for f in metadata] == [[0], [0, 1]]
    assert metadata[0]["training_indices"] == [3, 4, 5]
    assert metadata[0]["scoring_indices"] == [0, 1, 2]
    assert metadata[0]["training_column_means"] == [10]
    assert metadata[1]["training_column_means"] == [1, 2]
    assert metadata[0]["imputed_scoring_cells_retained_features"] == 1
    assert metadata[1]["imputed_training_cells_retained_features"] == 1
    reversed_predictions, _ = m.predict_oof(raw, y, folds[::-1])
    np.testing.assert_array_equal(reversed_predictions, predictions)
    np.testing.assert_array_equal(raw, original)


def test_ridge_wrapper_keeps_shared_helper_and_prediction_return(monkeypatch):
    train, target, score = np.ones((3, 2)), np.arange(3.), np.ones((2, 2))
    expected = np.array([2., 3.])
    calls = []

    def shared(xtr, ytr, xte):
        calls.append((xtr, ytr, xte))
        return expected, 100.

    monkeypatch.setattr(m, "_fitpred", shared)
    assert m.fitpred(train, target, score) is expected
    assert calls[0][0] is train and calls[0][1] is target and calls[0][2] is score


def test_output_parser_defaults_canonical_but_accepts_candidate(tmp_path):
    parser = m.build_parser()
    assert parser.parse_args([]).output == (
        m.ROOT/"outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json")
    candidate = tmp_path/"candidate.json"
    assert parser.parse_args(["--output", str(candidate)]).output == candidate


def test_atomic_output_writes_requested_candidate_and_preserves_another_result(tmp_path):
    canonical = tmp_path/"canonical.json"
    canonical.write_text('{"old": 1}')
    candidate = tmp_path/"candidate.json"
    payload = {"SRM_round1_67prot": {"n": 487, "n_feat": None,
                                    "n_feat_per_fold": [66, 67, 67, 67, 67]}}
    m.write_result(candidate, payload)
    assert json.loads(candidate.read_text()) == payload
    assert canonical.read_text() == '{"old": 1}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["candidate.json", "canonical.json"]


def test_file_provenance_hashes_the_exact_input_bytes(tmp_path):
    path = tmp_path/"input.bin"
    path.write_bytes(b"input\x00fixture\xff")
    assert m.file_provenance(path) == {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_main_preserves_cached_targets_folds_panel_order_and_sequential_null_stream(
    tmp_path, monkeypatch,
):
    """Exercise the output contract with all numerical fits replaced by recording stubs."""
    ids = [f"donor{i}" for i in range(10)]
    (tmp_path/"outputs").mkdir()
    splits = {"folds": [{"val": ids[2*f:2*f+2]} for f in range(5)]}
    (tmp_path/"outputs/splits.json").write_text(json.dumps(splits))
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "CACHE", tmp_path/"target")
    monkeypatch.setattr(m, "PRED", tmp_path/"model")

    def fake_load(path, **kwargs):
        if path.name.startswith("residual_target_fold"):
            f = int(path.stem[-1])
            return {"subject_ids": ids, "target": 100*f + np.arange(10.)}
        f = int(path.parent.name[-1])
        return {"subject_ids": ids[2*f:2*f+2],
                "predictions": np.arange(2*f, 2*f+2.) + .5}

    def fake_read_csv(path, **kwargs):
        if path.name == "ROSMAP_clinical.csv":
            return pd.DataFrame({"projid": np.arange(10), "individualID": ids})
        n_features = 2 if path.name == "srm_data_1226.txt" else 3
        frame = pd.DataFrame({f"protein{j}": np.arange(10.) + j
                              for j in range(n_features)})
        frame["subject.id"] = np.arange(10)
        frame["isControl"] = False
        return frame

    calls = []

    def fake_predict_oof(raw, y, folds):
        calls.append((raw.copy(), y.copy(), folds))
        counts = [1, 2, 2, 2, 2] if raw.shape[1] == 2 else [3]*5
        metadata = [{"fold": f, "n_feat": count} for f, count in enumerate(counts)]
        return np.arange(10.) + raw.shape[1], metadata

    partial_calls = []

    def fake_partial(x, y, control):
        partial_calls.append((x.copy(), y.copy(), control.copy()))
        return float(np.dot(y, np.arange(10.)) / 10000)

    monkeypatch.setattr(m.np, "load", fake_load)
    monkeypatch.setattr(m.pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(m, "predict_oof", fake_predict_oof)
    monkeypatch.setattr(m, "partial_r", fake_partial)
    monkeypatch.setattr(m.stats, "pearsonr", lambda *args: (.2, .5))
    monkeypatch.setattr(m, "file_provenance", lambda path: {"path": str(path), "sha256": "fixture"})
    output = tmp_path/"candidate.json"
    m.main(["--output", str(output)])
    result = json.loads(output.read_text())
    assert list(result) == ["SRM_round1_67prot", "SRM_round2_119pep"]
    assert result["SRM_round1_67prot"]["n_feat"] is None
    assert result["SRM_round1_67prot"]["n_feat_per_fold"] == [1, 2, 2, 2, 2]
    assert result["SRM_round2_119pep"]["n_feat"] == 3
    assert result["SRM_round2_119pep"]["n_feat_per_fold"] == [3]*5
    expected_y = 100*np.repeat(np.arange(5), 2) + np.arange(10.)
    expected_model = np.arange(10.) + .5
    assert len(calls) == 2
    assert [c[0].shape[1] for c in calls] == [2, 3]
    rng = np.random.default_rng(42)
    assert len(partial_calls) == 2*(2 + 2*m.N_NULL)
    for panel, (_, y, folds) in enumerate(calls):
        np.testing.assert_array_equal(y, expected_y)
        for f, (train, score) in enumerate(folds):
            np.testing.assert_array_equal(score, np.array([2*f, 2*f+1]))
            np.testing.assert_array_equal(train, np.setdiff1d(np.arange(10), score))
        start = panel*(2 + 2*m.N_NULL)
        srm_prediction = np.arange(10.) + 2 + panel
        np.testing.assert_array_equal(partial_calls[start][0], srm_prediction)
        np.testing.assert_array_equal(partial_calls[start][2][:, 0], expected_model)
        np.testing.assert_array_equal(partial_calls[start+1][0], expected_model)
        for direction in range(2):
            for draw in range(m.N_NULL):
                actual = partial_calls[start+2+direction*m.N_NULL+draw]
                np.testing.assert_array_equal(actual[1], rng.permutation(expected_y))
                np.testing.assert_array_equal(
                    actual[0], srm_prediction if direction == 0 else expected_model)
    assert not (tmp_path/"outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json").exists()
