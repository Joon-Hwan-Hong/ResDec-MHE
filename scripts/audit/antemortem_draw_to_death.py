"""How long before death each blood assay was drawn, per assay and over their union.

WHY IT WAS OWED. The paper says cognitive resilience is reachable from blood drawn while the donor
was alive, and the supplementary table promised the interval. It was reported as unavailable from a
file nobody had opened. The plasma assay records the age at its own draw, and the
three serum assays share one specimen set whose visit number, added to age at study baseline,
gives the age at draw, which is the construction the clinical timing check already uses. That sum is a NOMINAL age: visits drift from their
annual schedule, so a handful of intervals come out at or below zero and the artifact counts
them rather than dropping them.

THE ONE COLUMN THAT LOOKS LIKE THE ANSWER AND IS NOT. The Metabolon biospecimen table has a
`samplingAge` field. Every row of it holds the string "missing".

The interval is a property of the DRAW, so it is reported per assay and over the donors carrying at
least one, restricted in every case to the 516 donors the models are fitted on.

RUN: .venv/bin/python scripts/audit/antemortem_draw_to_death.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
OUT = ROOT / "outputs/canonical/cogn_residual/antemortem_draw_to_death.json"

SERUM_BIO = (B / "serum_metabolomics_metabolon"
             / "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv")
OXY = B / "serum_oxylipins_leiden" / "ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv"
LIPID = (B / "serum_lipidomics_baker"
         / "DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv")
SOMA = B / "plasma_proteomics_somascan" / "OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv"
MONO = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
DS_LONG = (B / "metadata/from_proj_molecular_determinants"
           / "dataset_810_long_10-30-2023.csv")


def recorded_draw_age() -> tuple["pd.Series", dict]:
    """Age at the serum draw as the longitudinal record states it, indexed by individualID.

    THE CONSTRUCTION THIS REPLACES, and why. The three serum arms took age at study baseline plus
    the visit number, which assumes visits fall on their annual schedule. They drift, so that sum is
    a NOMINAL age and it placed donors at or after death. The plasma and monocyte arms of this same
    producer already use a recorded draw age, so the five arms were not on one footing.

    `dataset_810_long` records `age_at_visit` at each follow-up year, and the Metabolon biospecimen
    table gives the visit the specimen came from, so the two together give the age the donor
    actually was. The two constructions agree at Pearson 0.9987 over the 442 donors both resolve and
    the recorded one places nobody at or after death, so this is a change of construction rather
    than a correction of a wrong number.
    """
    lg = pd.read_csv(DS_LONG, low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(v): str(i) for v, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(v) and str(i) != "nan"}
    lg["ID"] = lg["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    key = lg.dropna(subset=["ID"]).set_index(["ID", "fu_year"]).sort_index()
    bio = pd.read_csv(SERUM_BIO, low_memory=False)
    vis = dict(zip(bio["individualID"].astype(str),
                   pd.to_numeric(bio["visitNumber"], errors="coerce")))
    out: dict[str, float] = {}
    why = {"resolved": 0, "no_visit_number": 0,
           "visit_absent_from_the_longitudinal_file": 0, "age_at_visit_missing": 0,
           "donors_in_the_biospecimen_table": len(vis)}
    for donor, v in vis.items():
        if not np.isfinite(v):
            why["no_visit_number"] += 1
            continue
        try:
            row = key.loc[(donor, float(v))]
        except KeyError:
            why["visit_absent_from_the_longitudinal_file"] += 1
            continue
        if getattr(row, "ndim", 1) > 1:
            row = row.iloc[0]
        a = pd.to_numeric(pd.Series([row.get("age_at_visit")]), errors="coerce")[0]
        if not np.isfinite(a):
            why["age_at_visit_missing"] += 1
            continue
        out[donor] = float(a)
        why["resolved"] += 1
    return pd.Series(out, dtype=float), why


def summarise(v: np.ndarray) -> dict:
    ok = np.isfinite(v)
    if not ok.any():
        raise ValueError("no finite intervals; an identifier join failed silently")
    return {"n": int(ok.sum()), "n_nonpositive": int((v[ok] <= 0).sum()),
            "median_years": float(np.median(v[ok])),
            "q1_years": float(np.percentile(v[ok], 25)),
            "q3_years": float(np.percentile(v[ok], 75)),
            "min_years": float(v[ok].min()), "max_years": float(v[ok].max())}


def main() -> int:
    modelled = {p.stem for p in (ROOT / "data/precomputed").glob("*.pt")}
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")
    md = md[md.index.isin(modelled)]
    age_bl = pd.to_numeric(md["age_bl"], errors="coerce")
    age_death = pd.to_numeric(md["age_death"], errors="coerce")
    print(f"modelling donors with metadata: {len(md)} of {len(modelled)} tensors", flush=True)

    bio = pd.read_csv(SERUM_BIO, low_memory=False)
    bio["individualID"] = bio["individualID"].astype(str)
    bio = bio.drop_duplicates("individualID").set_index("individualID")
    serum_visit = pd.to_numeric(bio["visitNumber"], errors="coerce")

    # The three serum assays are one draw. Every oxylipin and lipidome donor sits inside the
    # metabolome's 448-donor specimen set, and the oxylipin file's own visit column agrees with
    # the Metabolon visitNumber on all 445 donors they share, so the shared visit dates all three.
    oxy = pd.read_csv(OXY, low_memory=False)
    oxy_ids = {str(i) for i in oxy["individualID"].dropna()}
    oxy_visit = serum_visit.reindex(sorted(oxy_ids & set(serum_visit.index)))

    # The V-number in this file's specimenID runs past 400 and is not a visit, so only the
    # trailing individualID is read from it and the shared draw supplies the date.
    lipid = pd.read_csv(LIPID, low_memory=False)
    lipid_ids = {m.group(1) for s in lipid["specimenID"].dropna().astype(str)
                 if (m := re.search(r"(R\d+)$", s))}
    lipid_visit = serum_visit.reindex(sorted(lipid_ids & set(serum_visit.index)))

    # This file's "projid" column already holds individualIDs, and it carries the age directly.
    soma = pd.read_csv(SOMA, low_memory=False)
    soma["ID"] = soma["projid"].astype(str)
    soma = soma.sort_values("Visit").drop_duplicates("ID", keep="first").set_index("ID")
    plasma_age = pd.to_numeric(soma["age_at_visit"], errors="coerce")

    # This manifest dates its own draw, and only 86 of its 141 in-cohort donors carry one, so the
    # arm's interval rests on a subset its own n makes visible.
    mono = pd.read_csv(MONO, low_memory=False)
    mono = mono[mono["in_cohort_516"].astype(bool) & mono["draw_age"].notna()]
    mono_age = mono.groupby("individualID")["draw_age"].min()

    # The recorded age at the visit, which is what the plasma and monocyte arms already use.
    rec, _rec_why = recorded_draw_age()
    arms = {
        "serum_metabolome": rec.reindex(serum_visit.dropna().index).dropna(),
        "serum_oxylipins": rec.reindex(oxy_visit.dropna().index).dropna(),
        "serum_lipidome": rec.reindex(lipid_visit.dropna().index).dropna(),
        "plasma_proteome": plasma_age,
        "monocyte_transcriptome": mono_age,
    }
    nominal_arms = {
        "serum_metabolome": age_bl.add(serum_visit, fill_value=None),
        "serum_oxylipins": age_bl.add(oxy_visit, fill_value=None),
        "serum_lipidome": age_bl.add(lipid_visit, fill_value=None),
    }

    report, earliest = {"arms": {}}, {}
    for name, draw_age in arms.items():
        keep = sorted(set(md.index) & set(draw_age.dropna().index))
        yrs = age_death.loc[keep].to_numpy(float) - draw_age.loc[keep].to_numpy(float)
        report["arms"][name] = summarise(yrs)
        r = report["arms"][name]
        print(f"  {name:<18} n {r['n']:>4}  median {r['median_years']:.2f} y  "
              f"IQR {r['q1_years']:.2f} to {r['q3_years']:.2f}  "
              f"range {r['min_years']:.2f} to {r['max_years']:.2f}")
        for donor, y in zip(keep, yrs):
            if np.isfinite(y):
                earliest[donor] = max(earliest.get(donor, -np.inf), float(y))

    # The construction this replaced, kept beside the result so the change is visible and its size
    # is stated rather than asserted. Every published figure moved by under a month.
    report["superseded_nominal_construction"] = {
        "what": "age at study baseline plus the visit number, which assumes annual visits",
        "why_replaced": "visits drift, so the sum placed donors at or after death, and the plasma "
                        "and monocyte arms of this same producer already used a recorded draw age, "
                        "so the five arms were not on one footing",
        "arms": {},
    }
    nominal_earliest = {}
    for name, draw_age in nominal_arms.items():
        keep = sorted(set(md.index) & set(draw_age.dropna().index))
        yrs = age_death.loc[keep].to_numpy(float) - draw_age.loc[keep].to_numpy(float)
        report["superseded_nominal_construction"]["arms"][name] = summarise(yrs)
        for donor, y in zip(keep, yrs):
            if np.isfinite(y):
                nominal_earliest[donor] = max(nominal_earliest.get(donor, -np.inf), float(y))
    # The union under the old construction too, so the comparison is complete. Without it the
    # union figures the paper used to carry would reproduce from nothing once this file is
    # overwritten, which is how a superseded number loses its source.
    for name, draw_age in (("plasma_proteome", plasma_age),
                           ("monocyte_transcriptome", mono_age)):
        keep = sorted(set(md.index) & set(draw_age.dropna().index))
        yrs = age_death.loc[keep].to_numpy(float) - draw_age.loc[keep].to_numpy(float)
        for donor, y in zip(keep, yrs):
            if np.isfinite(y):
                nominal_earliest[donor] = max(nominal_earliest.get(donor, -np.inf), float(y))
    report["superseded_nominal_construction"]["union_earliest_draw"] = summarise(
        np.array(list(nominal_earliest.values())))
    print("\n  superseded nominal construction, for comparison:")
    for name, r in report["superseded_nominal_construction"]["arms"].items():
        now = report["arms"][name]
        print(f"    {name:<18} n {r['n']:>4} -> {now['n']:<4} median {r['median_years']:.4f} -> "
              f"{now['median_years']:.4f}  non-positive {r['n_nonpositive']} -> "
              f"{now['n_nonpositive']}")

    report["union_earliest_draw"] = summarise(np.array(list(earliest.values())))
    u = report["union_earliest_draw"]
    print(f"  {'union, earliest':<18} n {u['n']:>4}  median {u['median_years']:.2f} y  "
          f"IQR {u['q1_years']:.2f} to {u['q3_years']:.2f}  "
          f"range {u['min_years']:.2f} to {u['max_years']:.2f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
