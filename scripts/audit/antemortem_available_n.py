"""Which ante-mortem modalities are UNUSED, and how many donors each could reach.

WHAT THIS CORRECTS, and the correction is the point. An earlier version of this script inferred each
arm's sample size from its intersection with the 516-donor snRNA cohort and reported that as "n as
run". That is not what the arms used. Every existing ante-mortem arm ALREADY reaches beyond the
snRNA cohort by design:

  * `serum_heldout_corrected.py` splits on cohort membership deliberately, training on the donors
    inside the 516 and testing on the donors outside it. Metabolon is 253 train / 194 held out, and
    SomaScan is 173 train / 710 held out. The held-out half IS the wider cohort.
  * `run_resilience_arm.py` (monocyte) uses 136 train / 107 test = 243 donors, and its bound is a
    SEQUENCING BATCH confound rather than an snRNA join: batch A holds 310 donors of whom 5 are in
    the 516 and batch B holds 249 of whom 136 are, confounded at Fisher p < 1e-16, so a mixed-batch
    split would train on 76 bp HiSeq and test on 50 bp NovaSeq. Its design note says so.

WHAT SURVIVES, and it is narrower. The resilience residual reads
`data/metadata_ROSMAP/metadata.csv` and nothing else: `compute_residual_target.py` residualizes
`cogn_global` on autopsy pathology axes, and no expression matrix, pseudobulk or cell type enters
it. That file holds 3,581 donors. So the question worth asking is not "was an arm throttled by a
join" but "which modalities have residual-computable donors and NO arm at all".

This script therefore reports, per assay: donors carrying it, donors carrying it AND the residual's
inputs, and the n an existing arm actually used, READ FROM THAT ARM'S OWN ARTIFACT rather than
inferred from a join. An assay with no arm has no such number and is the finding.

RUN: .venv/bin/python scripts/audit/antemortem_available_n.py
"""

from __future__ import annotations

import json
import sys
from math import sqrt, tanh
from pathlib import Path

import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BIO = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/from_proj_molecular_determinants"
           "/ROSMAP_biospecimen_metadata.csv")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/antemortem_available_n.json"

AXES = ["gpath", "amylsqrt", "tangsqrt"]
COPATH = AXES + ["tdp_st4", "dlbdx", "arteriol_scler", "caa_4gp", "cvda_4gp2"]

# Every arm's n is read from the arm's own artifact, never inferred. (path, train key, test key).
ARM_ARTIFACTS = {
    "monocyte transcriptome": (ROOT / "outputs/monocyte_quant/resilience_arm.json",
                               "n_train", "n_test"),
}
# The four serum and plasma arms share one artifact keyed by modality.
SERUM_ARTIFACT = ROOT / "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json"
SERUM_KEYS = {
    "serum metabolome (Metabolon)": "metabolon|corrected",
    "serum lipidome (Baker)": "baker|corrected",
    "serum oxylipins (Leiden)": "leiden|corrected",
    "plasma proteome (SomaScan)": "somascan|corrected",
}


def detectable_r(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest |r| a two-sided test at this n resolves at the given power, via Fisher z.

    Reproduces the monocyte arm's stored `detectable_r_80pct` of 0.2680 at n = 107, which is the
    n that arm SCORES on.
    """
    if n is None or n <= 3:
        return None
    z = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) / sqrt(n - 3)
    return round(float(tanh(z)), 4)


SRC = Path("/host/milan/tank/Joon/__datasets/ROSMAP")


def modality_donor_ids() -> dict:
    """Donor ids per serum and plasma modality, from each modality's OWN source file.

    None of the four appears in `ROSMAP_biospecimen_metadata.csv` under its assay name, so the
    counts come from the same files and the same id derivations `serum_heldout_corrected.py`
    uses. Baker and Leiden and Metabolon key on the R-number `ROSMAP_IndividualID`; SomaScan
    keys on `projid`, so the caller must join each against the matching metadata column.
    """
    out = {}
    d = pd.read_csv(SRC / "serum_lipidomics_baker"
                    / "DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",
                    usecols=["specimenID"], low_memory=False)
    out["serum lipidome (Baker)"] = (
        "rnum", set(d["specimenID"].astype(str).str.extract(r"(R\d+)")[0].dropna()))

    d = pd.read_csv(SRC / "serum_oxylipins_leiden"
                    / "ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",
                    usecols=["individualID"], low_memory=False)
    out["serum oxylipins (Leiden)"] = ("rnum", set(d["individualID"].astype(str)))

    mb = SRC / "serum_metabolomics_metabolon"
    d = pd.read_csv(mb / "SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
                    usecols=["PARENT_SAMPLE_NAME"], low_memory=False)
    bs = pd.read_csv(mb / "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     usecols=["specimenID", "individualID"], low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    out["serum metabolome (Metabolon)"] = (
        "rnum", {v for v in d["PARENT_SAMPLE_NAME"].astype(str).map(s2i) if isinstance(v, str)})

    # That file's column is NAMED projid and HOLDS R-numbers (R4014413, ...), so the key is the
    # same ROSMAP_IndividualID the other three use. Joining it on metadata.csv's real integer
    # projid returns zero overlap against an arm that scored 710 donors.
    sm = pd.read_csv(SRC / "plasma_proteomics_somascan"
                     / "OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",
                     usecols=["projid_visit", "projid"], low_memory=False)
    out["plasma proteome (SomaScan)"] = ("rnum", set(sm["projid"].astype(str)))
    return out


def arms_that_exist() -> dict:
    """The n each existing arm used, read from its artifact."""
    used = {}
    for name, (path, ktr, kte) in ARM_ARTIFACTS.items():
        if path.exists():
            j = json.load(open(path))
            used[name] = {"n_train": j.get(ktr), "n_scored": j.get(kte),
                          "source": str(path.relative_to(ROOT))}
    if SERUM_ARTIFACT.exists():
        j = json.load(open(SERUM_ARTIFACT))
        for name, key in SERUM_KEYS.items():
            if key in j:
                used[name] = {"n_train": j[key].get("n_train"),
                              "n_scored": j[key].get("n_heldout"),
                              "source": str(SERUM_ARTIFACT.relative_to(ROOT))}
    return used


def main() -> None:
    m = pd.read_csv(META, low_memory=False)
    bio = pd.read_csv(BIO, low_memory=False)
    id_col = "individualID" if "individualID" in m.columns else "ROSMAP_IndividualID"
    resid3 = set(m.loc[m["cogn_global"].notna() & m[AXES].notna().all(axis=1), id_col].astype(str))
    resid8 = set(m.loc[m["cogn_global"].notna() & m[COPATH].notna().all(axis=1), id_col].astype(str))

    inventoried = {
        "monocyte transcriptome": (bio["assay"].astype(str).eq("rnaSeq")
                                   & bio["cellType"].astype(str).eq("monocytes")),
        "Biocrates p180 serum": bio["assay"].astype(str).str.contains("iocrates", na=False),
        "whole genome sequencing": bio["assay"].astype(str).eq("wholeGenomeSeq"),
    }
    used = arms_that_exist()

    rows = []
    for name, mask in inventoried.items():
        ids = set(bio.loc[mask, "individualID"].astype(str))
        arm = used.get(name)
        rows.append({
            "assay": name,
            "donors_with_the_assay": len(ids),
            "donors_with_the_assay_and_the_residual": len(ids & resid3),
            "with_all_eight_copathology_axes": len(ids & resid8),
            "an_arm_exists": arm is not None,
            "n_that_arm_scored": arm["n_scored"] if arm else None,
            "n_that_arm_trained_on": arm["n_train"] if arm else None,
            "arm_artifact": arm["source"] if arm else None,
            "detectable_r_at_the_scored_n": detectable_r(arm["n_scored"]) if arm else None,
            "detectable_r_if_every_eligible_donor_were_scored": detectable_r(len(ids & resid3)),
            "n_that_arm_used_in_total": (
                (arm["n_train"] or 0) + (arm["n_scored"] or 0) if arm else None),
        })
    # The four serum and plasma modalities, counted from their own source files. Baker, Leiden and
    # Metabolon key on the R-number; SomaScan keys on projid, so each joins its own column.
    resid_by = {
        "rnum": set(m.loc[m["cogn_global"].notna() & m[AXES].notna().all(axis=1),
                          "ROSMAP_IndividualID"].astype(str)),
        "projid": set(m.loc[m["cogn_global"].notna() & m[AXES].notna().all(axis=1),
                            "projid"].astype(str)),
    }
    resid8_by = {
        "rnum": set(m.loc[m["cogn_global"].notna() & m[COPATH].notna().all(axis=1),
                          "ROSMAP_IndividualID"].astype(str)),
        "projid": set(m.loc[m["cogn_global"].notna() & m[COPATH].notna().all(axis=1),
                            "projid"].astype(str)),
    }
    for name, (key, ids) in modality_donor_ids().items():
        arm = used.get(name)
        eligible = len(ids & resid_by[key])
        rows.append({
            "assay": name,
            "id_key": key,
            "donors_with_the_assay": len(ids),
            "donors_with_the_assay_and_the_residual": eligible,
            "with_all_eight_copathology_axes": len(ids & resid8_by[key]),
            "an_arm_exists": arm is not None,
            "n_that_arm_scored": arm["n_scored"] if arm else None,
            "n_that_arm_trained_on": arm["n_train"] if arm else None,
            "arm_artifact": arm["source"] if arm else None,
            "detectable_r_at_the_scored_n": detectable_r(arm["n_scored"]) if arm else None,
            "detectable_r_if_every_eligible_donor_were_scored": detectable_r(eligible),
            # train + scored against eligible: the arms split on cohort membership, so an arm at
            # its ceiling scores half of what it USES, and headroom is total against eligible.
            "n_that_arm_used_in_total": (
                (arm["n_train"] or 0) + (arm["n_scored"] or 0) if arm else None),
        })

    payload = {
        "question": "Which ante-mortem modalities have residual-computable donors and no arm, and "
                    "how many donors could each reach.",
        "the_correction": "An earlier version reported each arm's snRNA intersection as its 'n as "
                          "run'. Every existing arm already reaches beyond the snRNA cohort: the "
                          "serum arms train inside the 516 and test outside it, and the monocyte "
                          "arm is bounded by a sequencing-batch confound (batch A 310 donors of "
                          "whom 5 are in the 516, batch B 249 of whom 136 are, Fisher p < 1e-16), "
                          "not by an snRNA join.",
        "why_the_residual_is_not_the_constraint": "compute_residual_target.py reads metadata.csv "
                                                  "alone and residualizes cogn_global on autopsy "
                                                  "pathology; no snRNA enters the target.",
        "donors_in_metadata_csv": len(m),
        "residual_computable_three_axes": len(resid3),
        "residual_computable_eight_axes": len(resid8),
        "detectable_r_note": "two-sided alpha 0.05 at 80 percent power via Fisher z; reproduces the "
                             "monocyte arm's stored detectable_r_80pct of 0.2680 at n 107",
        "assays": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"metadata.csv holds {len(m)} donors; the residual is computable on {len(resid3)} "
          f"(three axes) and {len(resid8)} (all eight)\n")
    for r in rows:
        arm = (f"arm used {r.get('n_that_arm_used_in_total')} of them, scoring "
               f"{r['n_that_arm_scored']} (det r {r['detectable_r_at_the_scored_n']})"
               ) if r["an_arm_exists"] else "NO ARM"
        elig = r.get("donors_with_the_assay_and_the_residual")
        print(f"  {r['assay']:30s} has {str(r['donors_with_the_assay']):>5s}  "
              f"eligible {str(elig):>5s}  {arm}")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
