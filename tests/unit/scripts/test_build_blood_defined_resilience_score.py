"""Guards for the feature-block seam in `build_blood_defined_resilience_score.py`.

THE LAZY VERSION of the multi-platform score is the one that reaches for the eight-component
per-platform signature because it is already built and already out of fold. Measured on the same
253 donors, the metabolome's FULL panel reaches the residual at fold-wise +0.1979 and its first
eight unsupervised components reach +0.0342 against a detectable 0.1754, so a score built on the
components measures the compression rather than blood. `stacked_design` therefore runs a ridge per
platform on its full panel. The tests below fix the properties that make that score legitimate.

THE SECOND LAZY VERSION restricts to donors carrying every platform, which is 27 of 346 here and a
different question. `test_a_donor_missing_a_platform_keeps_their_row_at_the_training_mean` fails on
any version that drops them, and `test_an_absent_platform_is_flagged_not_silently_averaged` fails
on one that fills without setting the bit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.connection.modalities.build_blood_defined_resilience_score import (
    MIN_TRAIN_CARRIERS, PLATFORMS, antemortem_key, assert_key_is_blind_to_heldout_targets,
    build_parser, stacked_design,
)

P = len(PLATFORMS)


def _fake_platforms(carriers: dict[str, list[str]], n_feat: int = 12) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for name in PLATFORMS:
        ids = carriers[name]
        frame = pd.DataFrame(np.abs(rng.normal(5.0, 1.0, size=(len(ids), n_feat))) + 0.5,
                             index=pd.Index(ids, dtype=object),
                             columns=[f"{name}_f{j}" for j in range(n_feat)])
        out[name] = {"frame": frame, "feat": list(frame.columns), "log": False,
                     "donors": set(ids)}
    return out


def _world(n_tr: int = 120, n_te: int = 40):
    tr = [f"T{i:03d}" for i in range(n_tr)]
    te = [f"V{i:03d}" for i in range(n_te)]
    rng = np.random.default_rng(1)
    # every platform covers a different, overlapping slice, and nobody carries all five
    carriers = {}
    for j, name in enumerate(PLATFORMS):
        keep_tr = tr[(j + 1) * 5:] if j < 4 else tr[:90]
        keep_te = te[(j + 1) * 2:] if j < 4 else te[:30]
        carriers[name] = keep_tr + keep_te
    return tr, te, carriers, rng.normal(size=n_tr)


def test_the_design_is_one_prediction_column_and_one_bit_per_platform():
    tr, te, carriers, y = _world()
    Str, Ste, diag, _raw = stacked_design(_fake_platforms(carriers), tr, te, y)
    assert Str.shape == (len(tr), 2 * P)
    assert Ste.shape == (len(te), 2 * P)
    assert set(np.unique(Str[:, P:])) <= {0.0, 1.0}
    assert set(np.unique(Ste[:, P:])) <= {0.0, 1.0}


def test_a_donor_missing_a_platform_keeps_their_row_at_the_training_mean():
    """Restricting to complete cases would be 27 of 346 donors and a different question."""
    tr, te, carriers, y = _world()
    plats = _fake_platforms(carriers)
    Str, Ste, diag, _raw = stacked_design(plats, tr, te, y)
    for j, name in enumerate(PLATFORMS):
        absent_tr = [i for i, d in enumerate(tr) if d not in plats[name]["donors"]]
        assert absent_tr, "the fixture must contain donors missing this platform"
        assert np.allclose(Str[absent_tr, j], 0.0)
        assert np.allclose(Str[absent_tr, P + j], 1.0)
    # and nobody was dropped
    assert Str.shape[0] == len(tr) and Ste.shape[0] == len(te)


def test_an_absent_platform_is_flagged_not_silently_averaged():
    tr, te, carriers, y = _world()
    plats = _fake_platforms(carriers)
    Str, _Ste, _d, _r = stacked_design(plats, tr, te, y)
    for j, name in enumerate(PLATFORMS):
        present = np.array([d in plats[name]["donors"] for d in tr])
        assert np.array_equal(Str[:, P + j] == 1.0, ~present), (
            f"{name}'s missingness bit does not name the donors who lack it, so a consumer cannot "
            f"tell an absent platform from an average one")


def test_a_platform_too_thin_in_a_fold_is_left_out_and_says_so():
    tr, te, carriers, y = _world()
    carriers = dict(carriers)
    carriers["monocyte"] = tr[:MIN_TRAIN_CARRIERS - 1] + te[:5]
    Str, Ste, diag, _raw = stacked_design(_fake_platforms(carriers), tr, te, y)
    j = PLATFORMS.index("monocyte")
    assert diag["monocyte"]["used"] is False
    assert np.allclose(Str[:, j], 0.0) and np.allclose(Str[:, P + j], 1.0)
    for name in PLATFORMS:
        if name != "monocyte":
            assert diag[name]["used"] is True


def test_the_first_stage_is_out_of_fold_on_the_training_rows():
    """A second stage fitted on in-sample first-stage predictions weights the worst overfitter."""
    tr, te, carriers, y = _world()
    _s, _t, diag, _r2 = stacked_design(_fake_platforms(carriers), tr, te, y)
    for name, d in diag.items():
        if d["used"]:
            assert "first_stage_oof_on_training_carriers" in d
            assert set(d["first_stage_oof_on_training_carriers"]) >= {
                "pooled_r", "fold_r", "fold_mean_r_fisher_z"}


def test_the_parser_offers_all_three_feature_blocks_and_defaults_to_the_metabolome():
    p = build_parser()
    assert p.parse_args([]).features == "metabolome"
    for f in ("metabolome", "multiassay", "stacked"):
        assert p.parse_args(["--features", f]).features == f


# ---------------------------------------------------------------- the per-fold ante-mortem key

def _key_world(n: int = 75, n_folds: int = 3, n_feat: int = 6):
    donors = [f"D{i:03d}" for i in range(n)]
    per = n // n_folds
    folds = [{"val": donors[f * per:(f + 1) * per],
              "train": donors[:f * per] + donors[(f + 1) * per:]} for f in range(n_folds)]
    rng = np.random.default_rng(5)
    carriers = {}
    for j, name in enumerate(PLATFORMS):
        # every platform misses somebody and nobody carries all five
        keep = [d for i, d in enumerate(donors) if (i + j) % 5 != 0]
        carriers[name] = keep[: n - 5 * j]
    plats = _fake_platforms(carriers, n_feat=n_feat)
    ids = sorted({d for c in carriers.values() for d in c})
    pos = {d: i for i, d in enumerate(ids)}
    y = rng.normal(size=len(ids))
    return plats, {"folds": folds}, donors, ids, y, pos


def test_the_key_is_written_in_the_schema_the_consumer_already_reads(tmp_path):
    """Read back through `load_serum_signature`, the consumer's own reader, not a copy of it."""
    from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import load_serum_signature
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, meta = antemortem_key(plats, splits, cohort, y, pos)
    out = tmp_path / "key.npz"
    np.savez_compressed(out, **payload)
    s = load_serum_signature(out)
    assert s["signature"].shape == (len(splits["folds"]), len(cohort), 2 * P)
    assert s["platforms"] == list(PLATFORMS)
    assert s["component_slices"] == [(j, j + 1) for j in range(P)]
    assert s["bit_index"] == list(range(P, 2 * P))
    assert s["absent_is_nan"] is True
    assert set(s["pos"]) == set(cohort)


def test_an_absent_platform_is_nan_with_its_bit_set(tmp_path):
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, _ = antemortem_key(plats, splits, cohort, y, pos)
    sig = payload["signature"]
    for f in range(sig.shape[0]):
        for j in range(P):
            assert np.array_equal(np.isnan(sig[f, :, j]), sig[f, :, P + j] == 1.0), (
                "the bit must name exactly the donors whose component is absent, or a mask-blind "
                "consumer reads a fabricated donor")
    assert np.isnan(sig[:, :, :P]).any(), "the fixture must contain absent platforms"


def test_the_training_side_of_every_column_is_standardised_on_itself():
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, _ = antemortem_key(plats, splits, cohort, y, pos)
    sig = payload["signature"]
    cpos = {d: i for i, d in enumerate(cohort)}
    for f, fold in enumerate(splits["folds"]):
        for j in range(P):
            tr = [cpos[d] for d in fold["train"]
                  if d in pos and np.isfinite(sig[f, cpos[d], j])]
            if len(tr) < 10:
                continue
            assert abs(float(sig[f, tr, j].mean())) < 1e-4
            assert abs(float(sig[f, tr, j].std()) - 1.0) < 1e-3


def test_no_value_in_a_folds_slab_has_seen_that_folds_heldout_targets():
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, _ = antemortem_key(plats, splits, cohort, y, pos)
    report = assert_key_is_blind_to_heldout_targets(plats, splits, cohort, y, pos, payload)
    assert report["passed"] is True
    assert len(report["per_fold"]) == len(splits["folds"])
    assert all(r["n_heldout_targets_corrupted"] > 0 for r in report["per_fold"])


def test_the_leak_assertion_fails_on_a_builder_that_saw_the_heldout_targets(monkeypatch):
    """A guard is unverified until it fails on its own defect.

    The defect is a first stage fitted on the held-out donors as well as the training ones, which
    is what keying retrieval on the per-donor score csv amounts to: that csv gives a donor one
    value, from the fold that held them out, so a query donor's own target shaped the reference
    donors' key. It is built here rather than described, by handing the real builder a split whose
    training side already contains the held-out donors.

    A FIRST VERSION OF THIS TEST DID NOT RAISE, and the reason was in the test. Its leaky closure
    read the held-out targets from the enclosing scope rather than from the vector the assertion
    corrupts, so the injected leak could not respond to the corruption. The defect has to be
    injected where the full target vector actually reaches the method.
    """
    import scripts.connection.modalities.build_blood_defined_resilience_score as mod
    plats, splits, cohort, ids, y, pos = _key_world()
    real_key = mod.antemortem_key

    def leaky(plats_, splits_, cohort_, y_, pos_, heldout_="refit"):
        bad = {"folds": [{"train": list(f["train"]) + list(f["val"]), "val": list(f["val"])}
                         for f in splits_["folds"]]}
        return real_key(plats_, bad, cohort_, y_, pos_, heldout_)

    monkeypatch.setattr(mod, "antemortem_key", leaky)
    leaked, _ = mod.antemortem_key(plats, splits, cohort, y, pos)
    with pytest.raises(RuntimeError, match="not blind to the outcomes"):
        mod.assert_key_is_blind_to_heldout_targets(plats, splits, cohort, y, pos, leaked)

    # and the guard is not simply always-raising: the real builder passes the same check
    monkeypatch.setattr(mod, "antemortem_key", real_key)
    clean, _ = real_key(plats, splits, cohort, y, pos)
    assert mod.assert_key_is_blind_to_heldout_targets(
        plats, splits, cohort, y, pos, clean)["passed"] is True


def test_the_key_records_the_spread_of_both_sides_of_every_column():
    """A retrieval key is a distance, so the two sides' scales are a property the consumer needs."""
    plats, splits, cohort, ids, y, pos = _key_world()
    _payload, meta = antemortem_key(plats, splits, cohort, y, pos)
    rows = meta["column_spread_by_side"]
    assert rows, "the spread table is empty"
    for r in rows:
        assert abs(r["sd_train"] - 1.0) < 1e-3
        assert r["sd_heldout"] >= 0.0 and r["ratio_heldout_over_train"] is not None
    assert "read_the_spread_table_before_using_this_as_a_distance" in meta
    assert "leak_guarantee" in meta


# ---------------------------------------------------------------- the held-out construction

def test_the_default_heldout_construction_is_the_symmetric_one():
    """The default moved to `inner-single` once the three spread tables were measured.

    It is the construction whose two sides share both the estimator and its variance, which is what
    the retrieval family's matched control already is. Running the arm on an asymmetric key would
    make the arm and its control differ in two things at once.
    """
    p = build_parser()
    assert p.parse_args([]).key_heldout == "inner-single"
    assert p.parse_args(["--key-heldout", "refit"]).key_heldout == "refit"
    assert p.parse_args(["--key-heldout", "inner-mean"]).key_heldout == "inner-mean"
    with pytest.raises(SystemExit):
        p.parse_args(["--key-heldout", "whatever"])


def test_the_two_constructions_agree_on_the_training_side_and_differ_on_the_heldout_side():
    """One inner split, not two: only the held-out column may move between the constructions."""
    tr, te, carriers, y = _world()
    plats = _fake_platforms(carriers)
    a_tr, a_te, _da, ra = stacked_design(plats, tr, te, y, heldout="refit")
    b_tr, b_te, _db, rb = stacked_design(plats, tr, te, y, heldout="inner-mean")
    assert np.array_equal(a_tr, b_tr), (
        "the training side moved between constructions, so the inner split is not shared")
    assert not np.array_equal(a_te, b_te), "the held-out side did not move; the flag did nothing"
    for name in PLATFORMS:
        if ra[name]["used"]:
            assert ra[name]["train"] == rb[name]["train"]
            assert ra[name]["mu"] == rb[name]["mu"] and ra[name]["sd"] == rb[name]["sd"]
            assert rb[name]["inner_mean_vs_oof_predictions_max_drift"] is not None
            assert rb[name]["inner_mean_vs_oof_predictions_max_drift"] <= 1e-8
            assert ra[name]["inner_mean_vs_oof_predictions_max_drift"] is None


def test_the_inner_mean_key_is_still_blind_to_the_heldout_targets():
    """A candidate default has to carry the same guarantee, not inherit it by association."""
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, meta = antemortem_key(plats, splits, cohort, y, pos, "inner-mean")
    assert meta["heldout_construction"] == "inner-mean"
    report = assert_key_is_blind_to_heldout_targets(
        plats, splits, cohort, y, pos, payload, "inner-mean")
    assert report["passed"] is True


def test_both_constructions_are_measured_on_one_input():
    """Two readings taken at different times are not a comparison; these come from one call each
    over one fixture, and the spread tables line up row for row."""
    plats, splits, cohort, ids, y, pos = _key_world()
    _pa, ma = antemortem_key(plats, splits, cohort, y, pos, "refit")
    _pb, mb = antemortem_key(plats, splits, cohort, y, pos, "inner-mean")
    ka = [(r["fold"], r["platform"]) for r in ma["column_spread_by_side"]]
    kb = [(r["fold"], r["platform"]) for r in mb["column_spread_by_side"]]
    assert ka == kb, "the two spread tables do not cover the same (fold, platform) pairs"
    for ra_, rb_ in zip(ma["column_spread_by_side"], mb["column_spread_by_side"]):
        assert ra_["n_train"] == rb_["n_train"] and ra_["n_heldout"] == rb_["n_heldout"]
        assert abs(ra_["sd_train"] - rb_["sd_train"]) < 1e-6


# ---------------------------------------------------------------- the variance-matched construction

def test_inner_single_gives_a_heldout_donor_one_model_not_a_mean():
    """`inner-mean` shares the estimator but not the variance; `inner-single` shares both.

    A training donor's value is ONE prediction from ONE model fitted on four fifths of the training
    carriers. `inner-mean` answers with an average over five such models, which has the lower
    variance by construction and shrinks the held-out side. `inner-single` answers with one of
    them, which is the same object the training side is.
    """
    tr, te, carriers, y = _world()
    plats = _fake_platforms(carriers)
    _a, mean_te, _d, rm = stacked_design(plats, tr, te, y, heldout="inner-mean")
    _b, single_te, _e, rs = stacked_design(plats, tr, te, y, heldout="inner-single")
    assert not np.array_equal(mean_te, single_te), "the two reductions gave the same block"
    # the training side is one inner split under both, so it must not move
    assert np.array_equal(_a, _b)
    for name in PLATFORMS:
        if rm[name]["used"]:
            assert rm[name]["train"] == rs[name]["train"]
            assert rs[name]["inner_mean_vs_oof_predictions_max_drift"] <= 1e-8


def test_inner_single_is_more_dispersed_than_inner_mean_on_the_heldout_side():
    """The averaging is what shrinks, so removing it must widen. Asserted, not argued."""
    tr, te, carriers, y = _world()
    plats = _fake_platforms(carriers)
    _a, mean_te, _d, _rm = stacked_design(plats, tr, te, y, heldout="inner-mean")
    _b, single_te, _e, _rs = stacked_design(plats, tr, te, y, heldout="inner-single")
    P_ = len(PLATFORMS)
    wider = 0
    for j in range(P_):
        m = mean_te[:, P_ + j] == 0.0   # donors who carry this platform
        if m.sum() < 5:
            continue
        if single_te[m, j].std() > mean_te[m, j].std():
            wider += 1
    assert wider >= 3, f"only {wider} platform columns widened; the averaging was not the shrinkage"


def test_inner_single_uses_nothing_about_the_donor_to_pick_its_model():
    """The assignment cycles over held-out POSITION, so it cannot depend on an outcome."""
    plats, splits, cohort, ids, y, pos = _key_world()
    payload, meta = antemortem_key(plats, splits, cohort, y, pos, "inner-single")
    assert meta["heldout_construction"] == "inner-single"
    report = assert_key_is_blind_to_heldout_targets(
        plats, splits, cohort, y, pos, payload, "inner-single")
    assert report["passed"] is True


def test_the_criterion_is_fixed_and_every_construction_is_scored_against_it():
    """The band and the floor are read from the criterion, never retyped at the call site."""
    from scripts.connection.modalities.build_blood_defined_resilience_score import (
        KEY_SPREAD_CRITERION, _spread_verdict,
    )
    assert KEY_SPREAD_CRITERION["pass_band"] == [0.75, 1.25]
    assert KEY_SPREAD_CRITERION["pass_requires_no_column_below"] == 0.5
    perfect = [{"ratio_heldout_over_train": 1.0} for _ in range(25)]
    assert _spread_verdict(perfect)["passes"] is True
    one_bad = perfect[:-1] + [{"ratio_heldout_over_train": 0.3}]
    v = _spread_verdict(one_bad)
    assert v["passes"] is False and v["n_below_floor"] == 1
    edge = [{"ratio_heldout_over_train": 0.74} for _ in range(25)]
    assert _spread_verdict(edge)["passes"] is False, "the band's lower edge is not enforced"


def test_every_construction_carries_the_criterion_and_a_verdict():
    plats, splits, cohort, ids, y, pos = _key_world()
    for mode in ("refit", "inner-mean", "inner-single"):
        _p, meta = antemortem_key(plats, splits, cohort, y, pos, mode)
        assert meta["spread_criterion"]["pass_band"] == [0.75, 1.25]
        v = meta["verdict_against_the_criterion"]
        assert v["n_columns"] == len(meta["column_spread_by_side"])
        assert isinstance(v["passes"], bool) and v["verdict"]


def test_the_parser_offers_all_three_heldout_constructions():
    p = build_parser()
    assert p.parse_args([]).key_heldout == "inner-single"
    for m in ("refit", "inner-mean", "inner-single"):
        assert p.parse_args(["--key-heldout", m]).key_heldout == m


def test_the_pre_registered_criterion_was_not_overwritten_by_the_decision():
    """A criterion that is quietly rewritten after a result is worse than no criterion.

    The decision is a separate object recording that the default was taken despite
    `passes: false`, and why the criterion's letter was the wrong bar for a 25-column key. This
    fails if anyone edits the band or the floor to make the chosen construction pass.
    """
    from scripts.connection.modalities.build_blood_defined_resilience_score import (
        KEY_CONSTRUCTION_DECISION, KEY_SPREAD_CRITERION,
    )
    assert KEY_SPREAD_CRITERION["pass_band"] == [0.75, 1.25]
    assert KEY_SPREAD_CRITERION["pass_requires_no_column_below"] == 0.5
    assert KEY_SPREAD_CRITERION["reference_range_observed"] == [0.7684, 1.2181]
    assert KEY_CONSTRUCTION_DECISION["default_construction"] == "inner-single"
    assert KEY_CONSTRUCTION_DECISION["passes_the_literal_criterion"] is False
    assert KEY_CONSTRUCTION_DECISION["why_it_was_taken_anyway"]
    assert KEY_CONSTRUCTION_DECISION["where_the_criterion_was_badly_specified"]


def test_every_key_ships_the_criterion_the_decision_and_all_three_tables():
    plats, splits, cohort, ids, y, pos = _key_world()
    _p, meta = antemortem_key(plats, splits, cohort, y, pos, "inner-single")
    assert meta["spread_criterion"]["pass_band"] == [0.75, 1.25]
    assert meta["construction_decision"]["default_construction"] == "inner-single"
    assert meta["verdict_against_the_criterion"]["passes"] in (True, False)
