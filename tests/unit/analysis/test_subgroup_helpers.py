"""Unit tests for :mod:`src.analysis.subgroup_helpers`.

These helpers are shared between
``scripts/resdec_mhe/interpretability/variance_decomposition.py`` and
``scripts/resdec_mhe/interpretability/subgroup_r2.py``. The tests pin the
labeling contract (APOE ε4 count, sex string, rank-then-qcut quantiles with
NaN preserved as None) so future renames/refactors cannot silently change
subgroup membership.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.subgroup_helpers import (
    apoe_e4_count_label,
    bocancea_stratified_split,
    cem_match_pairs,
    msex_label,
    quantile_labels,
)


def test_cem_match_pairs_within_stratum_share_coarsened_bins():
    """CEM core invariant: every matched pair shares identical coarsened
    covariate bins. Construct subjects with known stratum membership and
    verify that pairs come from the same stratum."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:02d}" for i in range(16)],
        "treatment": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        # Two age strata: <70 (first 8) vs ≥70 (last 8)
        "age": [60, 62, 64, 66, 68, 60, 62, 64, 80, 82, 84, 86, 88, 80, 82, 84],
        "sex": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
    })
    pairs = cem_match_pairs(
        df,
        id_col="subject_id",
        treatment_col="treatment",
        covariate_specs={"age": 2, "sex": "exact"},
    )
    # Each pair: treated and control share age-bin and sex
    df_idx = df.set_index("subject_id")
    for treated_id, control_id in pairs:
        t_age = df_idx.loc[treated_id, "age"]
        c_age = df_idx.loc[control_id, "age"]
        # With 2 age bins (split at median ~73), both must be on same side
        assert (t_age < 73) == (c_age < 73), (
            f"pair {treated_id}/{control_id}: ages {t_age}/{c_age} cross stratum"
        )
        assert df_idx.loc[treated_id, "sex"] == df_idx.loc[control_id, "sex"], (
            f"pair {treated_id}/{control_id}: sex mismatch"
        )


def test_cem_match_pairs_unmatched_treated_dropped():
    """Treated subjects in strata with no controls must be dropped (not
    paired with a far-away control). 5 treated all in stratum A; 0 controls
    in A; 3 controls in stratum B → 0 pairs returned (no fake cross-stratum
    pairing)."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:02d}" for i in range(8)],
        "treatment": [1, 1, 1, 1, 1, 0, 0, 0],
        # 5 treated in age=60, 3 controls in age=80
        "age": [60, 60, 60, 60, 60, 80, 80, 80],
        "sex": [0, 0, 0, 0, 0, 0, 0, 0],
    })
    pairs = cem_match_pairs(
        df,
        id_col="subject_id",
        treatment_col="treatment",
        covariate_specs={"age": 2, "sex": "exact"},
    )
    assert len(pairs) == 0, f"expected 0 pairs (no within-stratum controls); got {len(pairs)}"


def test_cem_match_pairs_one_to_one_within_stratum():
    """Within a stratum with N treated and M controls, return min(N, M)
    pairs (each treated paired with a unique control)."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:02d}" for i in range(10)],
        "treatment": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # 3 treated, 7 controls
        "age": [60] * 10,
        "sex": [0] * 10,
    })
    pairs = cem_match_pairs(
        df,
        id_col="subject_id",
        treatment_col="treatment",
        covariate_specs={"age": 1, "sex": "exact"},
    )
    assert len(pairs) == 3, f"expected 3 pairs; got {len(pairs)}"
    # No control reused
    control_ids = [c for _, c in pairs]
    assert len(control_ids) == len(set(control_ids)), "control reused"


def test_bocancea_stratified_split_excludes_low_pathology_stratum():
    """Bocancea-style resilience operationalization (per Bocancea et al. 2021
    *Neurology*) restricts the resilient/vulnerable contrast to the subset of
    subjects who actually have meaningful AD pathology — high-pathology
    stratum (top fraction by gpath). Subjects in the low-pathology stratum
    should be excluded entirely from BOTH resilient and vulnerable groups.

    Construction: 100 subjects with gpath uniformly increasing from 0 to 1.
    With gpath_top_frac=0.5, only subjects with gpath ≥ median should be
    eligible for either group.
    """
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "subject_id": [f"S{i:03d}" for i in range(100)],
        "gpath": np.linspace(0, 1, 100),
        "cogn": rng.uniform(-1, 1, 100),
    })
    resilient, vulnerable = bocancea_stratified_split(
        df, id_col="subject_id", gpath_col="gpath", cogn_col="cogn",
        gpath_top_frac=0.5, cogn_quartile_frac=0.25,
    )
    chosen = set(resilient) | set(vulnerable)
    chosen_gpath = df[df["subject_id"].isin(chosen)]["gpath"]
    median_gpath = float(df["gpath"].median())
    assert chosen_gpath.min() >= median_gpath, (
        f"Bocancea splitter selected subjects below the gpath median "
        f"(min selected gpath {chosen_gpath.min()} < median {median_gpath})"
    )


def test_bocancea_stratified_split_resilient_have_higher_cogn_than_vulnerable():
    """Within the high-pathology stratum, the 'resilient' group is the top
    cogn quartile and 'vulnerable' is the bottom. Mean cogn of resilient
    must exceed mean cogn of vulnerable.
    """
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "subject_id": [f"S{i:03d}" for i in range(200)],
        "gpath": rng.uniform(0, 1, 200),
        "cogn": rng.uniform(-2, 2, 200),
    })
    resilient, vulnerable = bocancea_stratified_split(
        df, id_col="subject_id", gpath_col="gpath", cogn_col="cogn",
        gpath_top_frac=0.5, cogn_quartile_frac=0.25,
    )
    res_mean = df[df["subject_id"].isin(resilient)]["cogn"].mean()
    vul_mean = df[df["subject_id"].isin(vulnerable)]["cogn"].mean()
    assert res_mean > vul_mean, (
        f"Resilient cogn mean ({res_mean:.3f}) should exceed "
        f"vulnerable cogn mean ({vul_mean:.3f})"
    )


def test_bocancea_stratified_split_drops_nan_rows():
    """NaN gpath or cogn must drop the subject from BOTH groups (no implicit
    zero-fill or median-impute)."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:03d}" for i in range(20)],
        "gpath": [0.9, 0.8, 0.7, np.nan] + [0.5] * 16,
        "cogn": [1.0, 0.5, np.nan, 0.0] + [-0.5] * 16,
    })
    resilient, vulnerable = bocancea_stratified_split(
        df, id_col="subject_id", gpath_col="gpath", cogn_col="cogn",
        gpath_top_frac=0.5, cogn_quartile_frac=0.25,
    )
    chosen = set(resilient) | set(vulnerable)
    assert "S002" not in chosen, "subject with NaN cogn should be excluded"
    assert "S003" not in chosen, "subject with NaN gpath should be excluded"

def test_quantile_labels_basic():
    """8 equally-spaced points should map to Q1 Q1 Q2 Q2 Q3 Q3 Q4 Q4."""
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    out = quantile_labels(s, n_quantiles=4, prefix="Q")
    expected = ["Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4"]
    assert list(out) == expected

def test_quantile_labels_preserves_none_for_nan():
    """NaN entries must yield None (not a bucket label) so downstream drops them."""
    s = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0])
    out = quantile_labels(s, n_quantiles=4, prefix="Q")
    # Exactly one None at the NaN position.
    assert out.iloc[2] is None
    none_count = sum(1 for x in out if x is None)
    assert none_count == 1
    # The 7 non-NaN entries all get a Q1..Q4 label.
    labelled = [x for x in out if x is not None]
    assert len(labelled) == 7
    assert all(x in {"Q1", "Q2", "Q3", "Q4"} for x in labelled)

def test_quantile_labels_n_quantiles_3():
    """n_quantiles=3 should yield T1/T2/T3-style labels (with prefix='T')."""
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    out = quantile_labels(s, n_quantiles=3, prefix="T")
    # 6 points / 3 buckets → 2 per bucket.
    expected = ["T1", "T1", "T2", "T2", "T3", "T3"]
    assert list(out) == expected

def test_apoe_e4_count_label_codes():
    """APOE genotype two-digit codes → ε4 count as string; NaN → None."""
    assert apoe_e4_count_label(33) == "0"
    assert apoe_e4_count_label(34) == "1"
    assert apoe_e4_count_label(44) == "2"
    assert apoe_e4_count_label(23) == "0"
    assert apoe_e4_count_label(24) == "1"
    assert apoe_e4_count_label(float("nan")) is None
    assert apoe_e4_count_label(None) is None

def test_msex_label_codes():
    """msex 0/1 → '0'/'1' strings; NaN → None."""
    assert msex_label(0) == "0"
    assert msex_label(1) == "1"
    assert msex_label(0.0) == "0"
    assert msex_label(1.0) == "1"
    assert msex_label(float("nan")) is None


# CEM_LOOSE coarsening tests.
#
# CEM_LOOSE relaxes CEM_STRICT to recover power on the n=516 cohort. Strict
# CEM yields n=29/29 (well below the 30-subject threshold for many tests).
# Loose drops educ from the exact-match (educ has <2% out-of-sample variance
# contribution per EXP-038), and coarsens age (3 bins not 4), sex (2 bins
# not exact), gpath (3 bins not 5). Target: n>=50/50 paired contrast.

def test_cem_loose_target_n_at_least_50_on_real_cohort():
    """CEM_LOOSE coarsening yields >=50 pairs on the actual ROSMAP-DLPFC
    cohort. Reads cache/metadata_cohort_filtered.parquet (built at preflight)."""
    cache_path = Path("cache/metadata_cohort_filtered.parquet")
    if not cache_path.is_file():
        import pytest
        pytest.skip(f"cohort metadata cache not present at {cache_path}")
    metadata = pd.read_parquet(cache_path)
    metadata["apoe_e4_count"] = metadata["apoe_genotype"].apply(apoe_e4_count_label)
    cogn_hi = metadata["cogn_global"].quantile(0.75)
    cogn_lo = metadata["cogn_global"].quantile(0.25)
    metadata = metadata.assign(
        __t=np.where(metadata["cogn_global"] >= cogn_hi, 1,
                     np.where(metadata["cogn_global"] <= cogn_lo, 0, np.nan))
    ).dropna(subset=["__t", "age_death", "msex", "apoe_e4_count", "gpath"])
    pairs = cem_match_pairs(
        metadata, id_col="ROSMAP_IndividualID", treatment_col="__t",
        covariate_specs={
            "age_death": 3, "msex": 2, "apoe_e4_count": "exact", "gpath": 3,
        },
    )
    assert len(pairs) >= 50, f"CEM_LOOSE got only {len(pairs)} pairs; target >=50"


def test_cem_loose_pairs_within_same_age_stratum():
    """When age_death is the only covariate (3 bins) on a synthetic 12-subject
    cohort, every matched pair must share the same coarsened age bin (verified
    by recomputing the bin assignment via pd.qcut and asserting equality)."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:02d}" for i in range(12)],
        "treatment": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "age_death": [60, 62, 64, 66, 80, 82, 64, 62, 84, 86, 60, 88],
    })
    pairs = cem_match_pairs(
        df, id_col="subject_id", treatment_col="treatment",
        covariate_specs={"age_death": 3},
    )
    df["age_bin"] = pd.qcut(df["age_death"], q=3, labels=False, duplicates="drop")
    bin_by_id = dict(zip(df["subject_id"], df["age_bin"]))
    for treated, control in pairs:
        assert bin_by_id[treated] == bin_by_id[control], (
            f"cross-bin pair {(treated, control)}: bins "
            f"{bin_by_id[treated]} vs {bin_by_id[control]}"
        )


def test_cem_loose_drops_subjects_with_nan_covariate():
    """Subjects with NaN in any covariate column are excluded from matching."""
    df = pd.DataFrame({
        "subject_id": list("ABCD"),
        "treatment": [1, 0, 1, 0],
        "age_death": [70, 71, np.nan, 72],
    })
    pairs = cem_match_pairs(
        df, id_col="subject_id", treatment_col="treatment",
        covariate_specs={"age_death": 2},
    )
    paired_subjects = {sid for pair in pairs for sid in pair}
    assert "C" not in paired_subjects


def test_cem_loose_qcut_collapse_falls_back_to_linspace():
    """When qcut would collapse bins because of tied values, the helper falls
    back to equal-width (linspace) bins; the result still has at least 2 distinct
    strata so 60s and 80s never pair across the gap."""
    df = pd.DataFrame({
        "subject_id": [f"S{i:02d}" for i in range(8)],
        "treatment": [1, 0, 1, 0, 1, 0, 1, 0],
        "x": [60, 60, 60, 60, 60, 80, 80, 80],
    })
    pairs = cem_match_pairs(
        df, id_col="subject_id", treatment_col="treatment",
        covariate_specs={"x": 2},
    )
    for treated, control in pairs:
        x_t = df.loc[df["subject_id"] == treated, "x"].iloc[0]
        x_c = df.loc[df["subject_id"] == control, "x"].iloc[0]
        assert (x_t < 70) == (x_c < 70), \
            f"cross-stratum pair {(treated, control)}: x={x_t} vs {x_c}"
