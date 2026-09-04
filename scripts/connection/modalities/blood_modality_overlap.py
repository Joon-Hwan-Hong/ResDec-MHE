"""Measure the ROSMAP BLOOD modality against the 516-subject model cohort.

Answers, from files already on disk, the three questions that
`docs/plans/2026-08-12-blood-to-brain-correspondence-PARKED.md` listed as
"must be VERIFIED on access, not assumed":

  Q1  does ROSMAP blood transcriptomic data exist, at what scale, which fraction, which assay
  Q2  how many of OUR 516 individuals overlap it
  Q3  when the blood was drawn relative to death

The parked plan recorded "our ROSMAP metadata has no blood, plasma, or serum variable of any
kind", verified by enumerating the 82 columns of `data/metadata_ROSMAP/metadata.csv`. That is
true of THAT FILE. `ROSMAP_biospecimen_metadata.csv` in the __datasets tree carries an `organ`
column with 1603 blood rows, so the overlap was measurable locally the whole time. Only the
expression matrix itself (Synapse syn22024496) needs download privileges.

Interval censoring: ROSMAP top-codes both `samplingAge` and `age_death` at the literal string
"90+". An exact interval therefore exists only where BOTH endpoints are numeric. Where the draw
age is numeric and death is top-coded, death >= 90 gives a LOWER bound of (90 - samplingAge).
Where the draw age itself is top-coded, no bound is available. All three groups are counted
separately rather than dropped silently, because the uncensored subset is the younger-at-death
half and quoting its median alone would understate the interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
CACHE = Path(
    "/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual/copath_all/cache"
)
OUT = Path(__file__).resolve().parent / "blood_modality_overlap.json"


def as_float(x) -> float:
    """ROSMAP top-codes ages as the literal string '90+'; those become NaN here."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    cohort_npz = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    subjects = [str(s) for s in cohort_npz["subject_ids"]]
    target = np.asarray(cohort_npz["target"], dtype=float)
    coh = set(subjects)

    bio = pd.read_csv(META / "ROSMAP_biospecimen_metadata.csv", low_memory=False)
    clin = pd.read_csv(META / "ROSMAP_clinical.csv", low_memory=False)

    blood = bio[bio["organ"] == "blood"]
    mono = blood[(blood["cellType"] == "monocytes") & (blood["assay"] == "rnaSeq")]

    report: dict[str, object] = {
        "n_cohort": len(coh),
        "synapse_id_for_expression_matrix": "syn22024496 (Gene Expression, RNA seq - monocyte)",
        "q1_what_blood_data_exists": {},
        "q2_overlap": {},
        "q3_draw_to_death_interval_years": {},
        "selection_check_141_vs_516": {},
    }

    # ---- Q1: what exists -------------------------------------------------
    by_group = (
        blood.groupby(["assay", "tissue", "cellType"], dropna=False)
        .agg(n_specimen=("specimenID", "nunique"), n_individual=("individualID", "nunique"))
        .reset_index()
    )
    report["q1_what_blood_data_exists"] = {
        "n_blood_specimen_rows": int(len(blood)),
        "groups": [
            {
                "assay": str(r.assay),
                "tissue": str(r.tissue),
                "cellType": str(r.cellType),
                "n_specimen": int(r.n_specimen),
                "n_individual": int(r.n_individual),
            }
            for r in by_group.itertuples()
        ],
        "monocyte_rnaseq": {
            "n_specimen": int(mono["specimenID"].nunique()),
            "n_individual": int(mono["individualID"].nunique()),
            "nucleicAcidSource": sorted(set(mono["nucleicAcidSource"].dropna())),
            "isPostMortem": sorted({bool(v) for v in mono["isPostMortem"].dropna()}),
            "specimenIdSource": sorted(set(mono["specimenIdSource"].dropna())),
        },
    }

    # ---- Q2: overlap -----------------------------------------------------
    mono_coh = mono[mono["individualID"].isin(coh)]
    overlap_ids = sorted(set(mono_coh["individualID"]))
    report["q2_overlap"] = {
        "monocyte_rnaseq_overlap": len(overlap_ids),
        "overlap_fraction_of_516": round(len(overlap_ids) / len(coh), 4),
        "specimens_per_overlapping_individual": {
            str(k): int(v)
            for k, v in mono_coh.groupby("individualID")["specimenID"]
            .nunique()
            .value_counts()
            .items()
        },
        "any_blood_specimen_overlap": len(set(blood["individualID"]) & coh),
        "serum_metabolomics_overlap": len(
            set(blood[blood["tissue"] == "serum"]["individualID"]) & coh
        ),
    }

    # ---- Q3: interval ----------------------------------------------------
    draw = (
        mono_coh.assign(sa=mono_coh["samplingAge"].map(as_float))
        .groupby("individualID")
        .agg(sa=("sa", "min"))
        .reset_index()
    )
    death = clin[["individualID", "age_death"]].copy()
    death["ad"] = death["age_death"].map(as_float)
    j = draw.merge(death, on="individualID", how="left")

    exact = j["sa"].notna() & j["ad"].notna()
    bounded = j["sa"].notna() & j["ad"].isna()
    unbounded = j["sa"].isna()

    d_exact = (j.loc[exact, "ad"] - j.loc[exact, "sa"]).astype(float)
    d_bound = (90.0 - j.loc[bounded, "sa"]).clip(lower=0.0).astype(float)

    report["q3_draw_to_death_interval_years"] = {
        "n_exact": int(exact.sum()),
        "n_lower_bound_only_death_top_coded": int(bounded.sum()),
        "n_no_bound_draw_age_top_coded": int(unbounded.sum()),
        "exact": {
            "median": round(float(d_exact.median()), 3),
            "mean": round(float(d_exact.mean()), 3),
            "sd": round(float(d_exact.std()), 3),
            "q25": round(float(d_exact.quantile(0.25)), 3),
            "q75": round(float(d_exact.quantile(0.75)), 3),
            "min": round(float(d_exact.min()), 3),
            "max": round(float(d_exact.max()), 3),
            "n_within_1y": int((d_exact < 1).sum()),
            "n_within_3y": int((d_exact < 3).sum()),
            "n_over_10y": int((d_exact > 10).sum()),
        },
        "lower_bounds": {
            "median": round(float(d_bound.median()), 3),
            "min": round(float(d_bound.min()), 3),
            "max": round(float(d_bound.max()), 3),
            "n_bound_under_3y": int((d_bound < 3).sum()),
        },
        "combined_exact_plus_bounds": {
            "n": int(exact.sum() + bounded.sum()),
            "n_at_or_under_3y": int((d_exact < 3).sum() + (d_bound < 3).sum()),
        },
    }

    # ---- selection: are the 141 a biased draw from the 516? --------------
    tgt = pd.DataFrame({"individualID": subjects, "target": target})
    tgt["has_blood"] = tgt["individualID"].isin(overlap_ids)
    cl = clin[["individualID", "msex", "educ", "cogdx", "braaksc", "ceradsc", "age_death"]].copy()
    cl["age_death_num"] = cl["age_death"].map(as_float)
    tgt = tgt.merge(cl, on="individualID", how="left")

    checks: dict[str, object] = {}
    a = tgt.loc[tgt["has_blood"], "target"]
    b = tgt.loc[~tgt["has_blood"], "target"]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    checks["resilience_target"] = {
        "n_with_blood": int(len(a)),
        "n_without": int(len(b)),
        "mean_with": round(float(a.mean()), 4),
        "mean_without": round(float(b.mean()), 4),
        "sd_with": round(float(a.std()), 4),
        "sd_without": round(float(b.std()), 4),
        "cohens_d": round(
            float(
                (a.mean() - b.mean())
                / np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            ),
            4,
        ),
        "mannwhitney_p": round(float(p), 4),
    }
    for col in ["msex", "educ", "cogdx", "braaksc", "ceradsc", "age_death_num"]:
        a = tgt.loc[tgt["has_blood"], col].dropna()
        b = tgt.loc[~tgt["has_blood"], col].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt(
            ((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)
        )
        checks[col] = {
            "n_with": int(len(a)),
            "n_without": int(len(b)),
            "mean_with": round(float(a.mean()), 4),
            "mean_without": round(float(b.mean()), 4),
            "cohens_d": round(float((a.mean() - b.mean()) / pooled), 4) if pooled else None,
            "mannwhitney_p": round(float(p), 4),
        }
    checks["note"] = (
        "age_death_num drops every 90+ top-coded donor from BOTH arms, so its comparison is "
        "on the younger-at-death subset and is not a test of the full age distribution."
    )
    report["selection_check_141_vs_516"] = checks

    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
