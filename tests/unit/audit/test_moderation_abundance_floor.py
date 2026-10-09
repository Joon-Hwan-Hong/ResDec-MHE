"""The abundance floor for the moderation consensus, and the reader that scores it.

Each test names a specific wrong implementation and fails on it.

1. **A permutation that is not shared across cell types.** Permuting each cell type's donor
   axis independently destroys the dependence BETWEEN channels as well as the alignment with
   the outcome, which changes the global Storey calibration for a reason that has nothing to
   do with abundance. The floor's whole claim is that it varies one thing.
2. **A draw 0 that is not the identity.** Draw 0 exists to prove the re-run path reproduces
   the arm. A driver that seeds draw 0 like any other draw still produces a summary file, and
   the reproduction check then silently compares the arm to a shuffle.
3. **Returning 0.0 where Spearman is undefined.** A floor draw that yields no significant
   genes anywhere gives a constant vector. `scipy.stats.spearmanr` returns nan there, and
   coercing that to 0.0 turns "the floor could not be ranked" into "the floor ranks
   independently of the arm", which is a different and much stronger claim.
4. **An empirical p that can go below its floor.** With N draws the smallest attainable
   add-one p is 1/(N+1). A p computed as #{null >= obs}/N reports 0.0 and reads as certainty.
5. **A class map with a typo.** The neuron-versus-glia contrast is a mean over a named set. A
   misspelled cell type silently shrinks the set instead of raising, and the contrast then
   describes a roster nobody chose.
6. **Recalibrating the fixed-rule threshold on each draw.** The threshold exists to hold the
   decision rule constant while the data varies. Calibrated per draw it becomes each draw's
   own arm, and every draw reproduces the arm by construction.
7. **A strict `<` on that threshold.** Re-running the four methods moves RRA p by at most
   1.110e-16 over 148,335 rows, which is a reassociation and not a method change. Compared
   strictly, the one gene sitting exactly on the arm's own cut falls out and the identity
   draw reproduces 909 of 910, which reads as a defect rather than a float tie.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT / "scripts/audit/moderation_abundance_floor.py"
REPORT = ROOT / "scripts/audit/moderation_abundance_floor_report.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def driver():
    return _load(DRIVER, "moderation_abundance_floor")


@pytest.fixture(scope="module")
def report():
    return _load(REPORT, "moderation_abundance_floor_report")


# --- the floor's construction ----------------------------------------------------------


def test_draw_zero_is_exactly_the_identity(driver):
    """Fails on a driver that seeds draw 0 like any other draw."""
    perm = driver.donor_permutation(516, 0)
    assert np.array_equal(perm, np.arange(516))


def test_floor_draws_are_permutations_and_differ_from_each_other(driver):
    first = driver.donor_permutation(516, 1)
    second = driver.donor_permutation(516, 2)
    assert sorted(first.tolist()) == list(range(516))
    assert sorted(second.tolist()) == list(range(516))
    assert not np.array_equal(first, np.arange(516))
    assert not np.array_equal(first, second)


def test_a_draw_is_reproducible_from_its_index_alone(driver):
    assert np.array_equal(
        driver.donor_permutation(516, 7), driver.donor_permutation(516, 7)
    )


def test_the_permutation_moves_whole_donor_profiles_so_every_column_keeps_its_values(driver):
    """The abundance-preserving property, checked rather than asserted in prose.

    Fails on a per-cell-type independent shuffle only for the cross-channel pairing, so the
    stronger check is the one that matters here: every (CT, gene) column's multiset of donor
    values must be unchanged, and each donor's whole profile must stay together.
    """
    rng = np.random.default_rng(0)
    pb = rng.normal(size=(40, 6, 9))
    perm = driver.donor_permutation(40, 3)
    permuted = pb[perm]
    assert np.array_equal(np.sort(permuted, axis=0), np.sort(pb, axis=0))
    for new_row, old_row in enumerate(perm):
        assert np.array_equal(permuted[new_row], pb[old_row])


def test_draw_spec_expands_ranges_and_lists(driver):
    assert driver._parse_draws("0-3") == [0, 1, 2, 3]
    assert driver._parse_draws("0,5,2") == [0, 2, 5]
    assert driver._parse_draws("0-2,7") == [0, 1, 2, 7]


def test_the_canonical_run_settings_match_the_stored_provenance(driver):
    """A drift here makes the floor a different measurement from the arm it bounds."""
    import json

    base = (
        ROOT
        / "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
    )
    for method in driver.MODERATION_METHODS:
        prov = json.loads((base / method / "provenance.json").read_text())
        assert prov["config"]["seed"] == driver.CANONICAL_SEED, method
        assert prov["q_threshold_actual"] == driver.CANONICAL_Q_THRESHOLD, method
    quant = json.loads((base / "quantile_regression" / "provenance.json").read_text())
    assert quant["quant_se_method"] == driver.CANONICAL_QUANT_SE


# --- the reader -------------------------------------------------------------------------


def test_spearman_is_undefined_not_zero_on_a_degenerate_floor(report):
    """Fails on an implementation that coerces the nan to 0.0."""
    constant = np.zeros(16)
    varying = np.arange(16, dtype=float)
    assert np.isnan(report._spearman(constant, varying))
    assert np.isnan(report._spearman(varying, constant))
    assert report._spearman(varying, varying) == pytest.approx(1.0)


def test_add_one_p_cannot_report_below_one_over_n_plus_one(report):
    """Fails on #{null >= obs} / N, which returns 0.0 and reads as certainty."""
    null = np.zeros(20)
    p = report._add_one_p_ge(null, observed=99.0)
    assert p == pytest.approx(1.0 / 21.0)
    assert p > 0.0


def test_add_one_p_counts_ties_against_the_observation(report):
    null = np.array([5.0, 5.0, 1.0, 1.0])
    assert report._add_one_p_ge(null, observed=5.0) == pytest.approx(3.0 / 5.0)


def test_add_one_p_ignores_undefined_draws_rather_than_scoring_them(report):
    null = np.array([1.0, np.nan, 9.0])
    assert report._add_one_p_ge(null, observed=5.0) == pytest.approx(2.0 / 3.0)


def test_residual_is_zero_when_the_statistic_tracks_abundance_exactly(report):
    abundance = np.array([1.0, 2, 3, 4, 5, 6])
    values = np.array([10.0, 20, 30, 40, 50, 60])
    resid = report._residual_from_abundance_trend(values, abundance)
    assert np.allclose(resid, 0.0, atol=1e-9)


def test_residual_is_positive_for_a_cell_type_above_the_abundance_trend(report):
    """The sparse-but-strong shape the arm's residual structure rests on."""
    abundance = np.array([1.0, 2, 3, 4, 5, 6])
    values = np.array([10.0, 200, 30, 40, 50, 60])  # index 1 ranks far above its abundance
    resid = report._residual_from_abundance_trend(values, abundance)
    assert resid[1] > 0
    assert int(np.argmax(resid)) == 1


def test_residual_of_a_constant_statistic_is_all_zero(report):
    abundance = np.array([1.0, 2, 3, 4])
    resid = report._residual_from_abundance_trend(np.zeros(4), abundance)
    assert np.array_equal(resid, np.zeros(4))


def test_neglog10_direction_makes_a_smaller_p_a_larger_statistic(report):
    rows = {
        "A": {"n_sig_rra_q": 1, "n_sig_cct_q": 2, "min_rra_p": 1e-7},
        "B": {"n_sig_rra_q": 1, "n_sig_cct_q": 2, "min_rra_p": 1e-2},
    }
    stats_map = report.statistics_from_rows(rows, ["A", "B"])
    assert stats_map["neglog10_min_rra_p"][0] > stats_map["neglog10_min_rra_p"][1]
    assert stats_map["neglog10_min_rra_p"][0] == pytest.approx(7.0)


def test_every_class_map_key_is_a_real_cell_type(report):
    """Fails on a typo that would silently shrink the neuron or glia set."""
    from src.data.constants import CELL_TYPE_ORDER

    unknown = sorted(set(report.CLASS_OF) - set(CELL_TYPE_ORDER))
    assert unknown == []


def test_the_deep_projection_populations_named_are_real_cell_types(report):
    from src.data.constants import CELL_TYPE_ORDER

    assert set(report.DEEP_PROJECTION) <= set(CELL_TYPE_ORDER)


def test_splatter_is_not_assigned_a_biological_class(report):
    """Splatter is a taxonomy leftover row, so it must take no part in the contrast."""
    assert "Splatter" not in report.CLASS_OF
    assert "Miscellaneous" not in report.CLASS_OF


# --- the auxiliary, arm-calibrated statistic ---------------------------------------------


@pytest.fixture(scope="module")
def aux():
    return _load(ROOT / "scripts/audit/moderation_abundance_floor_aux.py", "aux_mod")


def test_the_threshold_is_calibrated_on_the_arm_and_never_on_a_draw(aux):
    """Fails on a version that recalibrates per draw, which would make every draw its own arm."""
    import inspect

    source = inspect.getsource(aux.arm_threshold_and_aux)
    assert "ARM_CONSENSUS_DIR" in source
    assert "draw_dir" not in inspect.signature(aux.arm_threshold_and_aux).parameters


def test_the_threshold_count_tolerates_the_boundary_gene(aux):
    """Fails on a strict `<`, which drops the gene sitting exactly on the arm's own cut.

    Re-running the four methods moves RRA p by at most 1.110e-16 absolute over the identity
    draw's 148,335 rows. Without the tolerance that one gene falls out and the identity
    reproduces 909 of the arm's 910, which reads as a defect rather than a float tie.
    """
    import pandas as pd

    threshold = 1e-3
    just_over = threshold * (1 + aux.THRESHOLD_RTOL / 10)
    frame = pd.DataFrame({
        "cell_type": ["A"] * 12,
        "rra_p": [just_over] + [threshold / (i + 2) for i in range(11)],
    })
    scored = aux.per_ct_aux(frame, threshold)
    assert scored["A"]["n_rra_p_below_arm_threshold"] == 12


def test_the_tolerance_is_far_below_anything_that_could_change_a_verdict(aux):
    """A tolerance wide enough to admit real rows would be a threshold change in disguise."""
    assert 0 < aux.THRESHOLD_RTOL <= 1e-8


def test_strength_summary_uses_the_tenth_smallest_not_the_minimum(aux):
    import pandas as pd

    frame = pd.DataFrame({"cell_type": ["A"] * 12, "rra_p": [float(i + 1) for i in range(12)]})
    scored = aux.per_ct_aux(frame, threshold=0.0)
    assert scored["A"]["rra_p_10th_smallest"] == pytest.approx(10.0)
    assert aux.STRENGTH_RANK == 10


def test_a_statistic_whose_field_is_absent_is_skipped_rather_than_faked(report):
    """A partial run must lose a statistic, never silently substitute a wrong one."""
    rows = {"A": {"n_sig_rra_q": 3, "n_sig_cct_q": 4, "min_rra_p": 1e-5}}
    scored = report.statistics_from_rows(rows, ["A"])
    assert set(scored) == {"n_sig_rra_q", "n_sig_cct_q", "neglog10_min_rra_p"}


def test_clearing_the_floor_means_no_draw_reached_it_not_a_median_comparison(report):
    """Fails on a criterion of "observed above the floor MEAN", which is far weaker.

    At N draws the add-one p bottoms out at 1/(N+1), and that value is exactly the statement
    "no floor draw reached the observed value". A cell type whose observed value sits above
    the floor's mean but below its maximum has been reached by at least one draw and has not
    cleared anything.
    """
    null = np.array([1.0, 2.0, 50.0, 3.0])
    p_floor = 1.0 / (null.size + 1)
    above_mean_below_max = 20.0  # null mean is 14.0, null max is 50.0
    assert above_mean_below_max > null.mean()
    assert report._add_one_p_ge(null, above_mean_below_max) > p_floor
    above_max = 51.0
    assert report._add_one_p_ge(null, above_max) == pytest.approx(p_floor)


# --- the covariate-adjusted floor ------------------------------------------------------


def test_adjusted_floor_moves_nucleus_count_with_expression_and_holds_donor_covariates(
    driver, tmp_path, monkeypatch,
):
    """Reassignment permutes the expression donor axis. The population nucleus count
    describes the expression row (how many nuclei were averaged into it), so it must
    travel with that row; age and the other donor-level covariates belong to the clinical
    row and must stay. A floor that held the count fixed would pair donor i's expression
    with donor j's sampling depth, and one that permuted the donor covariates would move
    the clinical table the floor is defined to hold."""
    import pandas as pd

    n = 12
    pb = np.arange(n * 2 * 1, dtype=float).reshape(n, 2, 1)
    df = pd.DataFrame({
        "cogn_global": np.linspace(-1, 1, n), "gpath": np.linspace(0, 2, n),
        "age": np.arange(n, dtype=float), "nuc_a": 100 + np.arange(n, dtype=float),
        "nuc_b": 200 + np.arange(n, dtype=float),
    })
    seen = {}

    def fake_run_one_method(*, method, pseudobulk, cohort_df, cell_type_names, gene_names,
                            covariate_cols, ct_covariate_cols, **_kw):
        seen[method] = (pseudobulk.copy(), cohort_df.copy(), list(covariate_cols),
                        dict(ct_covariate_cols))
        main = pd.DataFrame({"cell_type": ["A", "B"], "gene": ["g", "g"],
                             "p": [0.5, 0.5], "effect_sign": [1.0, 1.0]})
        return {"main": main}, None, 0.0

    monkeypatch.setattr(driver, "_run_one_method", fake_run_one_method)
    payload = driver.run_draw(
        draw=3, pseudobulk=pb, cohort_df=df, cell_type_names=["A", "B"], gene_names=["g"],
        out_dir=tmp_path, n_jobs=1, covariate_cols=["age"],
        ct_covariate_cols={"A": ["nuc_a"], "B": ["nuc_b"]},
    )
    perm = driver.donor_permutation(n, 3)
    assert not np.array_equal(perm, np.arange(n))
    for method, (pb_seen, df_seen, cov, ct_cov) in seen.items():
        assert np.array_equal(pb_seen, pb[perm]), method
        assert np.array_equal(df_seen["nuc_a"].to_numpy(), df["nuc_a"].to_numpy()[perm])
        assert np.array_equal(df_seen["nuc_b"].to_numpy(), df["nuc_b"].to_numpy()[perm])
        assert np.array_equal(df_seen["age"].to_numpy(), df["age"].to_numpy())
        assert np.array_equal(df_seen["cogn_global"].to_numpy(), df["cogn_global"].to_numpy())
        assert cov == ["age"] and ct_cov == {"A": ["nuc_a"], "B": ["nuc_b"]}
    assert len(seen) == 4
    assert payload["expression_bound_covariate_cols"] == ["nuc_a", "nuc_b"]
    # the caller's frame is untouched
    assert np.array_equal(df["nuc_a"].to_numpy(), 100 + np.arange(n, dtype=float))


def test_adjusted_floor_refuses_the_unadjusted_draws_directory(driver, monkeypatch):
    """Completed draws are skipped, so an adjusted run pointed at the unadjusted tree
    would return the unadjusted floor under an adjusted label."""
    import sys

    monkeypatch.setattr(sys, "argv", ["x", "--covariates", "meta_review_20261008"])
    with pytest.raises(SystemExit):
        driver.main()
