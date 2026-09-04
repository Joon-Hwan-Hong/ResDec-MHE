"""Which ROSMAP modalities are ANTE-MORTEM, and how many of our 516 do they cover?

WHY THIS QUESTION AND NOT "WHICH MODALITY IS BIGGEST". The programme goal is to make the work
mean something beyond "post-mortem snRNA-seq predicts ante-mortem cognition". A second
post-mortem brain modality does not touch that; it adds molecular layers to the same tissue at
the same instant. A modality measured while the subject was ALIVE does touch it, because it can
in principle be measured in a living patient.

EXP-146 counted donor overlap per assay and found label-free mass-spectrometry proteomics is the
LARGEST modality we hold at 487 of 516, larger than the model's own snRNA-seq. It did not record
whether those specimens are brain or fluid, or whether they were taken before or after death.
That distinction is the whole question here, so this script reads it off the biospecimen table
rather than inferring it from the assay name.

WHAT IS ACTUALLY MEASURED, per (assay x organ x tissue x isPostMortem) cell:

  * specimen rows, and DISTINCT individuals, which are not the same number: ROSMAP stores
    replicate and fraction specimens per individual for several assays;
  * overlap with the 516-subject model cohort;
  * for ante-mortem cells, the interval from draw to death.

TWO TRAPS THIS SCRIPT AVOIDS, both of which I fell into earlier in this project.

  * `str()` on a possibly-missing join key turns NaN into the truthy string 'nan' and
    MANUFACTURES a donor. Individual ids are therefore filtered on `notna()` BEFORE conversion.
  * `isPostMortem` is not reliably a bool on disk. Its raw distinct values are printed rather
    than assumed, so a third value like an empty string cannot silently be read as False.

The count of individuals is reported beside every fraction, because a fraction without its
denominator is exactly the shape of error this project has recorded ten times.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
CACHE = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual/copath_all/cache")
OUT = Path(__file__).resolve().parent / "modality_antemortem_scope.json"


def as_float(x) -> float:
    """ROSMAP top-codes ages as the literal string '90+'; those become NaN here."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    cohort_npz = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    coh = {str(s) for s in cohort_npz["subject_ids"]}
    print(f"model cohort: {len(coh)} individuals", flush=True)

    bio = pd.read_csv(META / "ROSMAP_biospecimen_metadata.csv", low_memory=False)
    clin = pd.read_csv(META / "ROSMAP_clinical.csv", low_memory=False)
    print(f"biospecimen rows: {len(bio):,} | columns: {len(bio.columns)}", flush=True)

    # Do not assume the flag's dtype or its value set.
    print(f"isPostMortem distinct raw values: {sorted(bio['isPostMortem'].astype(str).unique())}",
          flush=True)
    print(f"organ distinct values: {sorted(bio['organ'].astype(str).unique())}", flush=True)

    death_age = {}
    for i, a in zip(clin["individualID"].astype(str), clin["age_death"]):
        death_age[i] = as_float(a)

    rows = []
    grp = bio.groupby(
        [bio["assay"].astype(str), bio["organ"].astype(str),
         bio["tissue"].astype(str), bio["isPostMortem"].astype(str)],
        dropna=False,
    )
    for (assay, organ, tissue, postmortem), sub in grp:
        ids = sub.loc[sub["individualID"].notna(), "individualID"].astype(str)
        distinct = set(ids)
        overlap = distinct & coh
        rec = {
            "assay": assay, "organ": organ, "tissue": tissue, "isPostMortem": postmortem,
            "specimen_rows": int(len(sub)),
            "distinct_individuals": int(len(distinct)),
            "overlap_with_cohort_516": int(len(overlap)),
        }
        # For ante-mortem cells, how long before death was the specimen taken?
        if postmortem.lower() in ("false", "0", "no") and "samplingAge" in sub.columns:
            gaps = []
            for i, sa in zip(sub["individualID"].astype(str), sub["samplingAge"]):
                if i not in overlap:
                    continue
                s, d = as_float(sa), death_age.get(i, np.nan)
                if np.isfinite(s) and np.isfinite(d):
                    gaps.append(d - s)
            if gaps:
                rec["antemortem_years_before_death_median"] = round(float(np.median(gaps)), 3)
                rec["antemortem_exact_n"] = int(len(gaps))
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values("overlap_with_cohort_516", ascending=False)
    df.to_csv(Path(__file__).resolve().parent / "modality_antemortem_scope.csv", index=False)

    ante = df[df["isPostMortem"].str.lower().isin(["false", "0", "no"])]
    post = df[~df["isPostMortem"].str.lower().isin(["false", "0", "no"])]

    print("\n=== ANTE-MORTEM cells (measured while the subject was alive) ===", flush=True)
    print(ante.head(25).to_string(index=False), flush=True)
    print("\n=== POST-MORTEM / unflagged cells, top 25 by cohort overlap ===", flush=True)
    print(post.head(25).to_string(index=False), flush=True)

    summary = {
        "cohort_n": len(coh),
        "biospecimen_rows": int(len(bio)),
        "antemortem_total_distinct_individuals_in_cohort": int(
            len(set(bio.loc[
                bio["isPostMortem"].astype(str).str.lower().isin(["false", "0", "no"])
                & bio["individualID"].notna(), "individualID"].astype(str)) & coh)
        ),
        "cells": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
