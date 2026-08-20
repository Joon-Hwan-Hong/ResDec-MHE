"""Build the monocyte sample manifest: one row per Sample_NNN, with everything a run needs to be correct.

WHY A MANIFEST AND NOT A GLOB. Four separate facts about this dataset are invisible from the file
listing and each one silently breaks a naive pipeline. Encoding them once, in a checked table, is the
difference between a quantification that means something and one that has to be thrown away.

  1. ONE SAMPLE SPANS MULTIPLE FILE PAIRS. Complete fetch: 317 samples have 2 files, 71 have 4, 227
     have 6, across flowcells and lanes. Treating each R1/R2 pair as a sample BOTH inflates n AND
     splits one donor's reads across pseudo-samples. All pairs for a sample go to the quantifier
     together.
  2. TWO SEQUENCING BATCHES WITH DIFFERENT READ LENGTHS. `_L00N_001.R1/R2` is NovaSeq at 50 bp;
     `_END1/END2` is older HiSeq at 76 bp with a `/1` name suffix. Mutually exclusive per sample.
  3. BATCH IS CONFOUNDED WITH COHORT MEMBERSHIP (D579). Batch A holds 310 donors of which 5 are in
     the 516; batch B holds 249 of which 136 are. Fisher odds 0.014, p < 1e-16. So the project's
     standard held-out design would train on 76 bp and test on 50 bp. **The primary analysis is
     BATCH B ALONE**, and this manifest marks the split that makes that possible.
  4. Sample_615 (BC15_Control) IS A TECHNICAL CONTROL, not a donor, and must never reach a
     donor-level analysis.

WHAT THE `analysis_role` COLUMN MEANS, because this is the column the whole design rests on:
    primary_train    batch B, donor in the 516 cohort            -> fits the model
    primary_test     batch B, donor NOT in the cohort            -> leakage-free held-out score
    external_repl    batch A, donor NOT in the cohort            -> second-platform replication only
    excluded_*       a reason is given per row; never silently dropped

Nothing here reads expression data. This is metadata only, so it is cheap and can be built and checked
long before any quantifier finishes.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
FQ = B / "blood_monocyte_rnaseq/dejager_cd14_fastq"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / ".scratchpad/monocyte/sample_manifest.csv"
CONTROL_SAMPLES = {"Sample_615"}          # BC15_Control, per the Synapse wiki


def main() -> int:
    files = sorted(f.name for f in FQ.iterdir() if f.name.endswith("fastq.gz"))
    print(f"  fastq.gz files: {len(files)}")

    per: dict[str, dict] = {}
    for f in files:
        m = re.match(r"^(Sample_\d+)", f)
        if not m:
            print(f"  WARNING unparseable filename, skipped: {f}")
            continue
        s = m.group(1)
        d = per.setdefault(s, {"r1": [], "r2": [], "batch": None})
        if f.endswith("R1.fastq.gz"):
            d["r1"].append(f); d["batch"] = "A_novaseq_50bp"
        elif f.endswith("R2.fastq.gz"):
            d["r2"].append(f); d["batch"] = "A_novaseq_50bp"
        elif f.endswith("END1.fastq.gz"):
            d["r1"].append(f); d["batch"] = "B_hiseq_76bp"
        elif f.endswith("END2.fastq.gz"):
            d["r2"].append(f); d["batch"] = "B_hiseq_76bp"
    print(f"  distinct samples: {len(per)}")

    # donor map from the biospecimen table: specimenID IS the Sample_NNN prefix
    bio = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_biospecimen_metadata.csv", low_memory=False)
    mono = bio[bio["cellType"].astype(str).str.lower().str.contains("monocyt", na=False)]
    s2i = dict(zip(mono["specimenID"].astype(str), mono["individualID"].astype(str)))

    coh = {str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]}

    rows = []
    for s, d in sorted(per.items()):
        ind = s2i.get(s)
        ind = None if (ind is None or str(ind) == "nan") else str(ind)
        n_pairs = min(len(d["r1"]), len(d["r2"]))
        in_coh = ind in coh if ind else False

        if s in CONTROL_SAMPLES:
            role, why = "excluded_technical_control", "BC15_Control per the Synapse wiki, not a donor"
        elif ind is None:
            role, why = "excluded_no_donor", "specimenID does not resolve to an individualID"
        elif len(d["r1"]) != len(d["r2"]):
            role, why = "excluded_unpaired", f"R1 count {len(d['r1'])} != R2 count {len(d['r2'])}"
        elif d["batch"] == "B_hiseq_76bp":
            role = "primary_train" if in_coh else "primary_test"
            why = "batch B, the single-platform primary design"
        else:
            role = "external_repl" if not in_coh else "excluded_batchA_incohort"
            why = ("batch A, second platform, replication only" if not in_coh else
                   "batch A AND in-cohort: only 5 such donors exist; mixing them into the primary "
                   "would reintroduce the platform confound the design exists to avoid")
        rows.append({"sample": s, "individualID": ind, "batch": d["batch"], "n_file_pairs": n_pairs,
                     "in_cohort_516": in_coh, "analysis_role": role, "reason": why,
                     "r1_files": ";".join(sorted(d["r1"])), "r2_files": ";".join(sorted(d["r2"]))})

    df = pd.DataFrame(rows)
    # ---- guards. A manifest that lies is worse than no manifest. ----
    assert df["sample"].is_unique, "duplicate sample rows"
    assert (df["n_file_pairs"] > 0).all(), "a sample with zero usable pairs survived"
    prim = df[df.analysis_role.isin(["primary_train", "primary_test"])]
    assert (prim.batch == "B_hiseq_76bp").all(), "a non-batch-B sample reached the primary design"
    assert set(prim[prim.analysis_role == "primary_train"].individualID) & \
           set(prim[prim.analysis_role == "primary_test"].individualID) == set(), \
           "a donor appears in both primary train and primary test"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"\n  {'role':30s} {'samples':>8s} {'donors':>7s}")
    for role, g in df.groupby("analysis_role"):
        print(f"  {role:30s} {len(g):8d} {g.individualID.nunique():7d}")
    print(f"\n  file pairs per sample: {df.n_file_pairs.value_counts().sort_index().to_dict()}")
    print(f"  PRIMARY DESIGN (batch B only): "
          f"{(df.analysis_role=='primary_train').sum()} train / "
          f"{(df.analysis_role=='primary_test').sum()} test samples")
    print(f"  every guard passed; wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
