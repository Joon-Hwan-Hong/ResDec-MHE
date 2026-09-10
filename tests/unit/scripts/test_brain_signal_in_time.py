"""Guards for the score-source seam in `brain_signal_in_time.py`.

The file used to run one score. It now runs any donor-level score, and each test below fails on a
specific lazier version of that generalisation.

THE FIRST LAZY VERSION reads the wrong column. The blood score's producer writes SIX csvs into one
directory with IDENTICAL headers, one per arm, and in five of them the `residual` column is NOT the
blood score: it is the deployed model's residual, or the observed resilience residual, or a
yield-adjusted variant. Reading `residual` instead of `blood_score` would score a different arm
entirely and every number downstream would still look plausible.
`test_the_score_comes_from_the_blood_score_column_and_not_the_residual_column` fails on it.

THE SECOND LAZY VERSION builds the restricted brain curve by subsetting the full-cohort curve's
rows instead of recomputing it. The pathology design behind the residual estimand, the demographic
adjustment and the permutation null are all fitted on the donors of the arm, so a subset of the
full arm's rows carries 516 donors' constants under a 253-donor label.
`test_restricting_an_arm_is_the_same_as_running_it_on_that_sub_cohort_alone` fails on it, because
it asserts the restricted arm equals the arm run in a world that contains only those donors.

THE THIRD LAZY VERSION shares one generator across the arms, so an arm's permutation null depends
on how many arms ran before it and the brain arm inside a three-arm run stops reproducing the brain
arm's own artifact. `test_an_arms_numbers_do_not_depend_on_how_many_arms_ran_first` fails on it.

THE FOURTH LAZY VERSION scores two arms whose out-of-fold partitions disagree. Scoring is within
fold, so the curves would then differ by the partition as well as by the measurement.
`test_two_scores_on_disagreeing_partitions_are_refused` fails on it.

THE FIFTH is prose drift: editing the brain arm's sentences changes the canonical artifact without
any number moving. `test_the_brain_arms_prose_is_the_prose_the_stored_artifact_carries` fails on it.

THE SIXTH, and it is the one the contrast turns on, is an UNPAIRED bootstrap: resampling the two
arms separately, which looks identical in the code and gives a gap interval far too wide because
the target's own sampling variation stops cancelling. `test_the_contrast_bootstrap_is_paired`
builds the unpaired version explicitly and asserts it fails the same check the real one passes.

THE SEVENTH lets a partial correlation be computed on a fold that cannot carry its design. On one
residual degree of freedom a correlation is plus or minus one by construction, and the deepest bin
of the 253-donor arms reported exactly that before the guard was widened to `len(cols) + 5`.
`test_a_fold_too_small_for_its_design_is_refused_not_reported` fails on the fixed-six version.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts.connection.monocyte.run_resilience_arm import CONT, SPARSE
from scripts.connection.temporal import brain_signal_in_time as m

N_DONORS = 100
LAGS = (0.5, 2.5, 6.0, 12.0)
BIN_KEYS = (
    "n_donors",
    "median_lag",
    "r_prediction_vs_composite_at_this_lag",
    "cognition_autocorrelation_death_vs_this_lag",
    "r_a_pure_pass_through_would_give",
    "partial_r_holding_the_death_composite_fixed",
    "same_also_holding_education_age_and_sex_fixed",
    "detectable_r_80pct",
    "no_information_null",
)


def _world(n: int = N_DONORS):
    """A synthetic cohort: donor metadata, a score, a fold and a visit table over `LAGS`."""
    rng = np.random.default_rng(0)
    ids = [f"D{i:03d}" for i in range(n)]
    md = pd.DataFrame(index=pd.Index(ids, dtype=object))
    for c in CONT:
        md[c] = rng.normal(size=n)
    for c in SPARSE:
        md[c] = (rng.random(n) > 0.7).astype(float)
    md["educ"] = rng.integers(8, 22, size=n).astype(float)
    md["age_death"] = rng.normal(88.0, 6.0, size=n)
    md["msex"] = (rng.random(n) > 0.5).astype(float)
    md["cogn_global"] = rng.normal(size=n)
    death_cog = md["cogn_global"]
    score = {d: float(v) for d, v in zip(ids, 0.6 * md["cogn_global"].to_numpy() + rng.normal(0, 0.8, n))}
    fold = {d: i % 5 for i, d in enumerate(ids)}
    rows = []
    for j, d in enumerate(ids):
        for lag in LAGS:
            rows.append({"ID": d, "fu_year": lag, "lag": lag,
                         "composite": float(death_cog.iloc[j] + rng.normal(0, 0.3))})
    vis = pd.DataFrame(rows)
    return ids, md, death_cog, score, fold, vis


def _patch_visits(monkeypatch, vis: pd.DataFrame) -> None:
    monkeypatch.setattr(m, "visits", lambda donors: vis[vis["ID"].isin(donors)].copy())


META = {"question": "q", "why_it_matters": "w", "companion": "c", "prediction_source": "p"}


# ---------------------------------------------------------------- the blood score reader

def _blood_csv(tmp_path, ids, blood, other):
    p = tmp_path / "blood_defined_residual_per_subject.csv"
    pd.DataFrame({
        "ROSMAP_IndividualID": ids,
        "fold": [i % 5 for i in range(len(ids))],
        # `residual` is the column that changes meaning between the producer's six csvs; here it
        # deliberately holds something OTHER than the blood score.
        "residual": other,
        "blood_score": blood,
        "observed_resilience_residual": other,
        "model_residual": other,
    }).to_csv(p, index=False)
    return p


def test_the_score_comes_from_the_blood_score_column_and_not_the_residual_column(tmp_path, monkeypatch):
    ids = [f"D{i:03d}" for i in range(10)]
    blood = [float(i) for i in range(10)]
    other = [float(-i) for i in range(10)]
    monkeypatch.setattr(m, "BLOOD", _blood_csv(tmp_path, ids, blood, other))
    score, fold = m.blood_scores()
    assert [score[d] for d in ids] == blood
    assert [score[d] for d in ids] != other
    assert [fold[d] for d in ids] == [i % 5 for i in range(10)]


def test_a_donor_carrying_two_rows_is_refused(tmp_path, monkeypatch):
    ids = [f"D{i:03d}" for i in range(10)]
    ids[3] = ids[2]
    monkeypatch.setattr(m, "BLOOD", _blood_csv(tmp_path, ids, [0.0] * 10, [0.0] * 10))
    with pytest.raises(RuntimeError, match="one value per donor"):
        m.blood_scores()


def test_a_non_finite_score_is_refused(tmp_path, monkeypatch):
    ids = [f"D{i:03d}" for i in range(10)]
    blood = [float(i) for i in range(10)]
    blood[4] = float("nan")
    monkeypatch.setattr(m, "BLOOD", _blood_csv(tmp_path, ids, blood, [0.0] * 10))
    with pytest.raises(RuntimeError, match="non-finite"):
        m.blood_scores()


# ---------------------------------------------------------------- the composition control

def test_restricting_an_arm_is_the_same_as_running_it_on_that_sub_cohort_alone(monkeypatch):
    ids, md, death_cog, score, fold, vis = _world()
    keep = set(ids[:50])
    _patch_visits(monkeypatch, vis)

    restricted = m.arm_report(META, score, fold, keep, md, death_cog, n_null=20)
    small = m.arm_report(META, {d: score[d] for d in keep}, {d: fold[d] for d in keep}, keep,
                         md.loc[sorted(keep)], death_cog.loc[sorted(keep)], n_null=20)

    assert restricted["n_donors_with_a_prediction"] == 50
    assert restricted == small


def test_a_restricted_arm_is_not_the_full_arm(monkeypatch):
    """The two must actually be able to differ, or the test above proves nothing."""
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    full = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=20)
    restricted = m.arm_report(META, score, fold, set(ids[:50]), md, death_cog, n_null=20)
    assert full["n_donors_with_a_prediction"] == 100
    assert restricted["n_donors_with_a_prediction"] == 50
    assert full["bins"][0]["detectable_r_80pct"] != restricted["bins"][0]["detectable_r_80pct"]
    assert (full["bins"][0]["r_prediction_vs_residual_at_this_lag"]
            != restricted["bins"][0]["r_prediction_vs_residual_at_this_lag"])


# ---------------------------------------------------------------- arm independence

def test_an_arms_numbers_do_not_depend_on_how_many_arms_ran_first(monkeypatch):
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    first = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=20)
    m.arm_report(META, score, fold, set(ids[:50]), md, death_cog, n_null=20)
    third = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=20)
    assert first == third
    assert any(b["no_information_null"]["sd"] > 0 for b in first["bins"])


# ---------------------------------------------------------------- the shared partition

def test_two_scores_on_disagreeing_partitions_are_refused():
    a = {"D0": 0, "D1": 1, "D2": 2}
    b = dict(a)
    m.assert_shared_folds(a, b, sorted(a))
    b["D1"] = 4
    with pytest.raises(RuntimeError, match="different groupings"):
        m.assert_shared_folds(a, b, sorted(a))


def test_the_shipped_serum_score_and_model_prediction_share_one_partition():
    if not (m.BLOOD.exists() and m.NESTED.exists()):
        pytest.skip("the shipped score artifacts are not present in this checkout")
    blood, bfold = m.blood_scores()
    _, fold = m.oof_predictions()
    shared = sorted(set(blood) & set(fold))
    assert shared, "the serum score and the model prediction share no donor"
    m.assert_shared_folds(bfold, fold, shared)


# ---------------------------------------------------------------- the reported row

def test_every_bin_reports_the_row_the_reading_needs(monkeypatch):
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    rep = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=20)
    assert rep["bins"], "no lag bin was populated"
    for b in rep["bins"]:
        for k in BIN_KEYS:
            assert k in b, f"{k} is missing from a lag bin"
        assert b["no_information_null"]["n_draws"] == 20
    for b in rep["fixed_donor_curve"]["bins"]:
        assert {"n_donors", "r", "detectable_r_80pct"} <= set(b)
    w = rep["what_the_partial_means"]
    assert "detectable_r_80pct" in w["prediction_vs_the_donors_earliest_composite"]
    assert "detectable_r_80pct" in w["prediction_vs_the_donors_own_decline_slope"]


def test_the_composition_control_states_what_it_can_resolve_at_every_depth(monkeypatch):
    """The fixed-donor curve is the control on composition, so its own power has to be readable.

    The intersection over every bin is set by the DEEPEST bin, which is the thinnest, so a single
    number can be a control that could not see the partials it is aimed at. Reporting the cost curve
    with each depth's detectable correlation is what lets a reader decide whether composition was
    bounded or merely left open.
    """
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    rep = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=5)
    depths = rep["fixed_donor_curve"]["by_depth"]
    assert depths, "the composition control reports no cost curve"
    for row in depths:
        assert {"deepest_bin_included", "n_bins", "n_donors", "detectable_r_80pct"} <= set(row)
        assert row["detectable_r_80pct"] > 0
    # dropping the deepest bin can only add donors, so the curve runs deepest-first and upward
    assert [r["n_bins"] for r in depths] == sorted((r["n_bins"] for r in depths), reverse=True)
    counts = [r["n_donors"] for r in depths]
    assert counts == sorted(counts), "dropping the deepest bin lost donors, which is impossible"


def test_the_pass_through_column_is_the_product_it_claims_to_be(monkeypatch):
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    rep = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=5)
    for b in rep["bins"]:
        expected = round(b["composition_control_r_vs_death_composite_same_donors"]
                         * b["cognition_autocorrelation_death_vs_this_lag"], 4)
        assert abs(b["r_a_pure_pass_through_would_give"] - expected) <= 1e-4


# ---------------------------------------------------------------- the command line and the prose

def test_the_parser_offers_both_score_sources_and_defaults_to_brain():
    p = m.build_parser()
    assert p.parse_args([]).score == "brain"
    assert p.parse_args(["--score", "blood"]).score == "blood"
    with pytest.raises(SystemExit):
        p.parse_args(["--score", "plasma"])
    assert p.parse_args([]).out is None
    assert p.parse_args([]).n_null == m.N_NULL


def test_every_arm_meta_carries_the_four_fields_the_report_reads():
    """Including the one only a serum donor outside the model cohort would reach.

    That branch does not fire on today's donors, so a missing name in it would sit undetected
    until the day it does. Naming all four here fails at import instead.
    """
    for meta in (m.BRAIN_META, m.BLOOD_META, m.BLOOD_ALL_META, m.BRAIN_RESTRICTED_META,
                 m.BLOOD_STACKED_META):
        assert {"question", "why_it_matters", "companion", "prediction_source"} == set(meta)
        assert all(isinstance(v, str) and v for v in meta.values())


def test_the_brain_arms_prose_is_the_prose_the_stored_artifact_carries():
    if not m.OUT.exists():
        pytest.skip("the stored brain artifact is not present in this checkout")
    stored = json.loads(m.OUT.read_text())
    assert stored["question"] == m.BRAIN_META["question"]
    assert stored["why_it_matters"] == m.BRAIN_META["why_it_matters"]
    assert stored["companion"] == m.BRAIN_META["companion"]
    assert stored["prediction_source"] == m.BRAIN_META["prediction_source"]
    assert stored["the_trap"] == m.THE_TRAP
    assert stored["scoring"] == m.SCORING


def test_each_blood_artifact_carries_ITS_OWN_arms_prose():
    """THE DEFECT: the stacked artifact described itself as the 253-donor metabolome score.

    `main` built the paired `arms` dict correctly and then rebuilt a second, differently-argued copy
    inline in `report`, passing `BLOOD_META` where the first passed `meta_blood`. The guard checked
    the first and the artifact carried the second, so all four prose fields of the stacked arm named
    the wrong score and the wrong CSV while its numbers were the stacked ones. A reproducer following
    `prediction_source` landed on the metabolome arm's +0.2424 at n 155 instead of +0.2807 at n 187.

    The brain arm had this test and the blood arms did not, which is why it survived.
    """
    for out, meta, source_must_contain in (
        (m.OUT_BLOOD, m.BLOOD_META, "blood_defined_resilience/"),
        (m.OUT_BLOOD_STACKED, m.BLOOD_STACKED_META, "blood_defined_resilience_stacked/"),
    ):
        if not out.exists():
            pytest.skip(f"{out.name} is not present in this checkout")
        stored = json.loads(out.read_text())["arms"]["blood"]
        for field in ("question", "why_it_matters", "companion", "prediction_source"):
            assert stored[field] == meta[field], (
                f"{out.name} arms.blood.{field} is not this arm's own prose")
        assert source_must_contain in stored["prediction_source"], (
            f"{out.name} names a prediction source that is not its own")


def test_the_two_paired_arms_are_built_from_one_donor_set():
    """The guard only means something if both sides can actually diverge in the shipped object.

    It compares the blood arm's donor count against the brain-restricted arm's. Both are built from
    `shared`, so it passes today by construction; it fires the moment an edit hands one side a
    different set, which is the edit that already happened once and shipped.
    """
    src = pathlib.Path(m.__file__).read_text()
    body = src.split("def main(")[1]
    assert body.count("arm_report(") == 5, (
        "main should build each arm exactly once: the brain-only branch's one, the three paired "
        "arms, and the conditional arm for serum donors with no model prediction. A sixth is how "
        "the guard and the artifact came apart, because the extra copy took different arguments.")
    assert '"arms": arms,' in body, "the report must ship the dict the guard checked"


# ---------------------------------------------------------------- the partial's own guard

def test_a_fold_too_small_for_its_design_is_refused_not_reported():
    """The lazy version is `if m.sum() < 6`, which admits 6 donors against a 5-column design.

    One residual degree of freedom makes a correlation plus or minus one whatever the data say, so
    the guard has to scale with the design's width rather than sit at a constant.
    """
    rng = np.random.default_rng(0)
    n = 6
    x, y, z = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    extra = rng.normal(size=(n, 3))
    folds = np.zeros(n, dtype=int)
    with_demo = m.partial_r_detail(x, y, z, folds, extra=extra)
    assert with_demo["folds_used"] == 0
    assert not np.isfinite(with_demo["r"])
    # the same fold DOES carry the one-covariate design, which is 2 columns and needs 7
    bigger = np.zeros(8, dtype=int)
    ok = m.partial_r_detail(rng.normal(size=8), rng.normal(size=8), rng.normal(size=8), bigger)
    assert ok["folds_used"] == 1 and np.isfinite(ok["r"])


def test_every_partial_carries_its_interval_and_the_df_behind_it(monkeypatch):
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    rep = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=20)
    for b in rep["bins"]:
        iv = b["partial_r_interval"]
        assert iv["n_controlled"] == 1
        assert iv["residual_df"] > 0 and iv["folds_used"] > 0
        lo, hi = iv["ci95"]
        assert lo < b["partial_r_holding_the_death_composite_fixed"] < hi
        assert iv["fisher_z_se"] > 0
        assert b["same_also_holding_education_age_and_sex_interval"]["n_controlled"] == 4


def test_the_partial_is_read_against_a_partial_null_not_a_raw_r_null(monkeypatch):
    """A permuted raw r and a permuted partial do not share a spread, so they are two nulls."""
    ids, md, death_cog, score, fold, vis = _world()
    _patch_visits(monkeypatch, vis)
    rep = m.arm_report(META, score, fold, set(ids), md, death_cog, n_null=100)
    for b in rep["bins"]:
        raw, part = b["no_information_null"], b["no_information_null_of_the_partial"]
        assert raw["n_draws"] == part["n_draws"] == 100
        assert part["sd"] != raw["sd"], "the two nulls collapsed to one; they are different statistics"
        assert part["z_of_the_partial_over_this_null"] is not None


# ---------------------------------------------------------------- the paired contrast

def _contrast_world(monkeypatch, n_boot=200):
    ids, md, death_cog, score, fold, vis = _world()
    rng = np.random.default_rng(3)
    other = {d: float(0.4 * score[d] + rng.normal(0, 1.0)) for d in ids}
    return ids, md, death_cog, score, other, fold, vis, n_boot


def test_the_contrast_bootstrap_is_paired(monkeypatch):
    """An arm against a copy of itself must give exactly zero with a zero-width interval.

    The unpaired implementation, built here rather than described, resamples each side on its own
    draw. It cannot return zero, and that is the whole difference between an interval that can
    settle a contrast and one that cannot.
    """
    ids, md, death_cog, score, other, fold, vis, n_boot = _contrast_world(monkeypatch)
    c = m.paired_contrast(vis, score, score, fold, set(ids), death_cog,
                          ("a", "a_again"), n_boot, 7)
    assert all(b["gap_partial"] == 0.0 for b in c["bins"])
    assert all(b["gap_raw_r"] == 0.0 for b in c["bins"])
    sds = [b["gap_partial_bootstrap"]["bootstrap_sd"] for b in c["bins"]
           if b["gap_partial_bootstrap"]["estimable"]]
    assert sds and all(v == 0.0 for v in sds)

    # THE UNPAIRED VERSION, explicitly. Two draws instead of one.
    rng = np.random.default_rng(7)
    lo, hi = next((a, b_) for a, b_ in m.BINS if not m.bin_pick(vis, a, b_).empty)
    pick = m.bin_pick(vis, lo, hi)
    idb = pick["ID"].tolist()
    p = np.array([score[i] for i in idb])
    y = np.array([float(v) for v in pick["composite"]])
    yd = death_cog.loc[idb].to_numpy(float)
    f = np.array([fold[i] for i in idb])
    gaps = []
    for _ in range(200):
        d1 = rng.integers(0, len(idb), len(idb))
        d2 = rng.integers(0, len(idb), len(idb))
        gaps.append(m.partial_r(p[d1], y[d1], yd[d1], f[d1])
                    - m.partial_r(p[d2], y[d2], yd[d2], f[d2]))
    assert np.nanstd(gaps) > 0.01, "the unpaired construction should be visibly wider than zero"


def test_the_contrast_reports_every_bin_and_flags_the_ones_that_do_not_resolve(monkeypatch):
    ids, md, death_cog, score, other, fold, vis, n_boot = _contrast_world(monkeypatch)
    c = m.paired_contrast(vis, score, other, fold, set(ids), death_cog,
                          ("brain", "blood"), n_boot, 7)
    assert len(c["bins"]) == len([1 for lo, hi in m.BINS if not m.bin_pick(vis, lo, hi).empty])
    for b in c["bins"]:
        assert "resolves_at_this_depth" in b and "detectable_r_80pct" in b
        assert "gap_partial_bootstrap" in b and "gap_raw_r_bootstrap" in b
        assert b["n_donors"] > 0
    for k in ("trend_in_the_raw_correlation", "trend_in_the_partial"):
        t = c[k]
        assert "difference_of_slopes" in t and "difference_of_slopes_bootstrap" in t
        assert "slope_brain_bootstrap" in t and "slope_blood_bootstrap" in t


def test_the_difference_of_slopes_is_the_slope_of_the_gap(monkeypatch):
    """Linearity, asserted rather than assumed: the trend OF the gap is the gap OF the trends."""
    ids, md, death_cog, score, other, fold, vis, n_boot = _contrast_world(monkeypatch)
    c = m.paired_contrast(vis, score, other, fold, set(ids), death_cog,
                          ("brain", "blood"), 100, 7)
    t = c["trend_in_the_partial"]
    if t["difference_of_slopes"] is not None:
        assert abs(t["difference_of_slopes"]
                   - (t["slope_brain"] - t["slope_blood"])) < 1e-9


def test_a_bin_is_never_dropped_for_being_thin(monkeypatch):
    """Thin bins are the sample. They come back marked, with their n and their detectable r."""
    ids, md, death_cog, score, other, fold, vis, n_boot = _contrast_world(monkeypatch)
    c = m.paired_contrast(vis, score, other, fold, set(ids), death_cog,
                          ("brain", "blood"), 100, 7)
    populated = [(lo, hi) for lo, hi in m.BINS if not m.bin_pick(vis, lo, hi).empty]
    assert [tuple(b["years_before_death"]) for b in c["bins"]] == populated


# ---------------------------------------------------------------- the score sources

def test_the_stacked_score_is_read_from_its_own_artifact(tmp_path, monkeypatch):
    ids = [f"D{i:03d}" for i in range(10)]
    blood = [float(i) for i in range(10)]
    path = _blood_csv(tmp_path, ids, blood, [float(-i) for i in range(10)])
    score, fold = m.blood_scores(path)
    assert [score[d] for d in ids] == blood
    assert m.BLOOD != m.BLOOD_STACKED
    assert m.OUT_BLOOD != m.OUT_BLOOD_STACKED


def test_the_parser_offers_the_stacked_source():
    p = m.build_parser()
    assert p.parse_args(["--score", "blood_stacked"]).score == "blood_stacked"
    assert p.parse_args([]).n_boot == m.N_BOOT
