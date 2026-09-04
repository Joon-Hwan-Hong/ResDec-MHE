"""Can PsychAD carry this project's resilience target, and is it independent of ROSMAP?

WHY. PsychAD is on disk already (`__datasets/PsychAD`, 113 GB of DLPFC snRNA over 1,494
individuals, Synapse syn68554477 under a DUC). The question is not whether it can be downloaded.
It is whether its donors carry a cognition measure and a pathology measure on the same person, so
that the residual this project predicts can be built at all, and whether those donors are the same
people ROSMAP already contributed, which would make any transfer result circular.

THREE SENTINELS THAT MAKE `notna()` LIE, and this is why the counts here are not the obvious ones.
`Braak`, `amyCerad` and `amyThal` are STRING columns whose level set INCLUDES the literal
"missing or unknown", so pandas reads those rows as present. Taken at face value Braak looks 89
percent complete and is 68; Thal looks 99 percent complete and is 8. `ageDeath` is a string too,
censored at "90+", so it is not numeric without a decision about the censored tail. And
`yearsEducation` exists as a column and is empty for every one of the 1,494 rows, which matters
because education enters this project's residual.

WHAT THE ANSWER TURNS ON. The usable donor set is the intersection of a CDR, a real Braak stage and
a real CERAD score. Its cohort composition is then read directly, because PsychAD pools several
brain banks and two of them are ROS and MAP.

RUN: .venv/bin/python scripts/audit/psychad_feasibility.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata")
H5AD = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
OUT = ROOT / "outputs/canonical/psychad_feasibility.json"

SENTINEL = "missing|unknown"


def scored(frame: pd.DataFrame, col: str) -> pd.Series:
    """True where ``col`` holds a real value, treating the string sentinel as absent."""
    return frame[col].notna() & ~frame[col].astype(str).str.contains(
        SENTINEL, case=False, na=False
    )


def _categories(group: h5py.Group | h5py.Dataset) -> list[str]:
    src = group["categories"] if isinstance(group, h5py.Group) else group
    return [c.decode() if isinstance(c, bytes) else str(c) for c in src[:]]


def assay_side() -> dict:
    """Donor and nucleus counts, and the NATIVE cell-type tiers, read from the h5ad's obs.

    Only ``obs`` is touched. The matrix is 113 GB and nothing here needs it.
    """
    with h5py.File(H5AD, "r") as f:
        g = f["obs"]["SubID_export_synapse"]
        cats, codes = _categories(g), g["codes"][:]
        per_donor = pd.Series(np.bincount(codes, minlength=len(cats)), index=cats)
        tiers = {k: _categories(f["obs"][k]) for k in ("class", "subclass", "subtype")}
    return {
        "nuclei": int(codes.size),
        "donors": int(len(cats)),
        "nuclei_per_donor": {
            "median": int(per_donor.median()),
            "min": int(per_donor.min()),
            "max": int(per_donor.max()),
        },
        "native_taxonomy_levels": {k: len(v) for k, v in tiers.items()},
        "native_class_levels": tiers["class"],
        "donor_ids": set(cats),
    }


def main() -> None:
    ind = pd.read_csv(META / "NPS-AD_individual_metadata.csv", low_memory=False)
    n = len(ind)

    naive = {c: int(ind[c].notna().sum()) for c in ("Braak", "amyCerad", "amyThal")}
    real = {c: int(scored(ind, c).sum()) for c in ("Braak", "amyCerad", "amyThal")}

    cdr = ind["CDR"].notna()
    usable = cdr & scored(ind, "Braak") & scored(ind, "amyCerad")

    assay = assay_side()
    seq_ids = assay.pop("donor_ids")
    id_col = next(
        (c for c in ("individualID", "diverseCohortsIndividualIDFormat")
         if len(set(ind[c].astype(str)) & seq_ids) > 0),
        None,
    )
    matched = (
        int(ind.loc[usable, id_col].astype(str).isin(seq_ids).sum())
        if id_col else 0
    )

    payload = {
        "question": "Whether PsychAD's donors carry a cognition measure and a pathology measure on "
                    "the same person, and whether they are the people ROSMAP already contributed.",
        "individuals_in_the_metadata": n,
        "on_disk": {
            "snrna_h5ad": str(H5AD),
            "snrna_bytes": H5AD.stat().st_size if H5AD.exists() else None,
            "region": "DLPFC only, so PsychAD carries no regional arm",
            **assay,
        },
        "usable_donors_that_also_have_nuclei": matched,
        "id_column_that_joins_to_the_h5ad": id_col,
        "the_sentinel": {
            "note": "Braak, amyCerad and amyThal carry the literal 'missing or unknown' as a "
                    "level, so notna() counts those rows as present.",
            "counted_by_notna": naive,
            "actually_scored": real,
        },
        "years_education_is_empty": int(ind["yearsEducation"].notna().sum()),
        # ageDeath is a string: HIPAA censors the top of the range to "90+", so it is not
        # numeric until the censored tail is given a value, and that choice is an analysis
        # decision rather than a parse.
        "age_death": {
            "dtype": str(ind["ageDeath"].dtype),
            "censored_at_90_plus": int((ind["ageDeath"].astype(str) == "90+").sum()),
            "non_numeric_levels": sorted(
                {str(v) for v in ind["ageDeath"]
                 if not str(v).replace(".", "", 1).isdigit()}
            ),
        },
        "cdr_present": int(cdr.sum()),
        "usable_donors": int(usable.sum()),
        "usable_definition": "a CDR, a real Braak stage and a real CERAD score on the same donor",
        "cdr_spread_among_usable": {
            str(k): int(v) for k, v in ind.loc[usable, "CDR"].value_counts().sort_index().items()
        },
        "cohorts_among_usable": {
            str(k): int(v) for k, v in ind.loc[usable, "cohort"].value_counts().items()
        },
        "rosmap_contributed_donors": {
            "in_the_full_metadata": {
                str(k): int(v)
                for k, v in ind.loc[ind["cohort"].isin(["ROS", "MAP", "MARS"]), "cohort"]
                .value_counts().items()
            },
            "among_the_usable": int((ind["cohort"].isin(["ROS", "MAP", "MARS"]) & usable).sum()),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"individuals {n}")
    for c in naive:
        print(f"  {c:9s} notna {naive[c]:5d}  actually scored {real[c]:5d}")
    print(f"  CDR present {payload['cdr_present']}")
    print(f"\nassay: {assay['nuclei']:,} nuclei over {assay['donors']} donors, "
          f"median {assay['nuclei_per_donor']['median']} per donor")
    print(f"  native tiers: {assay['native_taxonomy_levels']}")
    print(f"\nUSABLE (CDR + real Braak + real CERAD): {payload['usable_donors']}")
    print(f"  of which also have nuclei: {matched}  (joined on {id_col})")
    print(f"  cohorts: {payload['cohorts_among_usable']}")
    print(f"  ROS/MAP/MARS among them: {payload['rosmap_contributed_donors']['among_the_usable']}")
    print(f"  ROS/MAP/MARS in the full file: "
          f"{payload['rosmap_contributed_donors']['in_the_full_metadata']}")
    print(f"\n  yearsEducation present for {payload['years_education_is_empty']} of {n}")
    print(f"  ageDeath is {payload['age_death']['dtype']}, "
          f"{payload['age_death']['censored_at_90_plus']} donors censored at 90+")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
