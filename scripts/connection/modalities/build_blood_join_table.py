"""Build the donor join table for the blood-to-brain analysis, before the matrix exists.

The expression matrix (Synapse syn22024496) is not on disk and needs an auth token. Everything
between it and our cohort does NOT: the biospecimen table already names which `Sample_NNN`
specimen belongs to which ROSMAP `individualID`, and our cohort's `subject_ids` are individualIDs.
So the join is buildable now, and when the matrix lands the analysis is a merge rather than a
detective exercise.

Emits `blood_join_table.csv`, one row per overlapping donor:

    individualID        our cohort key
    specimenID          the monocyte RNA-seq column name to expect in the matrix
    samplingAge         age at blood draw, or the literal "90+" when top-coded
    age_death           age at death, or "90+"
    interval_years      age_death - samplingAge where both are numeric, else NaN
    interval_lower      90 - samplingAge where death is top-coded and draw is not, else NaN
    target_fold{0..4}   the co-pathology-corrected resilience residual, per fold

The target is written per fold rather than once because it IS per fold: residualisation runs
inside each fold against that fold's training subjects, so there is no single cohort-wide target
and quoting one would misrepresent the construct.

This script writes NO analysis and computes NO correspondence. It is plumbing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
CACHE = Path(
    "/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual/copath_all/cache"
)
OUT = Path(__file__).resolve().parent / "blood_join_table.csv"


def as_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    fold0 = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    subjects = [str(s) for s in fold0["subject_ids"]]
    coh = set(subjects)

    bio = pd.read_csv(META / "ROSMAP_biospecimen_metadata.csv", low_memory=False)
    clin = pd.read_csv(META / "ROSMAP_clinical.csv", low_memory=False)

    mono = bio[
        (bio["organ"] == "blood")
        & (bio["cellType"] == "monocytes")
        & (bio["assay"] == "rnaSeq")
        & (bio["individualID"].isin(coh))
    ][["individualID", "specimenID", "samplingAge"]].copy()

    tbl = mono.merge(
        clin[["individualID", "age_death", "cogdx", "msex", "educ"]],
        on="individualID",
        how="left",
    )
    sa = tbl["samplingAge"].map(as_float)
    ad = tbl["age_death"].map(as_float)
    tbl["interval_years"] = ad - sa
    tbl["interval_lower"] = np.where(sa.notna() & ad.isna(), (90.0 - sa).clip(lower=0.0), np.nan)

    # Per-fold target. Every fold npz carries the same 516 subject order, but the merge is done
    # by id rather than by position so a future reordering cannot silently misalign it.
    for f in range(5):
        z = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        s = pd.Series(
            np.asarray(z["target"], dtype=float),
            index=[str(x) for x in z["subject_ids"]],
            name=f"target_fold{f}",
        )
        tbl[f"target_fold{f}"] = tbl["individualID"].map(s)

    tbl = tbl.sort_values("individualID").reset_index(drop=True)
    tbl.to_csv(OUT, index=False)

    print(f"wrote {OUT}")
    print(f"rows: {len(tbl)}  distinct donors: {tbl['individualID'].nunique()}")
    print(f"specimen id pattern examples: {tbl['specimenID'].head(3).tolist()}")
    print(
        "targets present per fold: "
        + ", ".join(f"fold{f}={int(tbl[f'target_fold{f}'].notna().sum())}" for f in range(5))
    )
    neither = (tbl["interval_years"].isna() & tbl["interval_lower"].isna()).sum()
    print(
        f"interval exact: {int(tbl['interval_years'].notna().sum())}  "
        f"lower-bounded only: {int(tbl['interval_lower'].notna().sum())}  "
        f"neither: {int(neither)}"
    )


if __name__ == "__main__":
    main()
