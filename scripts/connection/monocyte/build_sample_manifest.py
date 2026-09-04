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

TARGET AVAILABILITY IS A COLUMN, NOT A SUBTRACTION (D584). Counting donors and counting USABLE donors
are different numbers, and doing the second in your head is how 305 became the quoted size of a
replication set that is really 112. The resilience target needs POST-MORTEM pathology, and the monocyte
blood was drawn from LIVING participants: all 305 batch-A donors have cognition, only 37 percent have
autopsy pathology. So every row now carries `has_resilience_target` and `has_cognition`, and the summary
prints USABLE counts beside raw ones.

That split is also an opportunity rather than only a caveat. The 193 batch-A donors with cognition but
no autopsy cannot support a resilience arm and CAN support a raw-cognition arm, which is ante-mortem on
BOTH sides. No other arm in this project is.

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
OUT = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
CONTROL_SAMPLES = {"Sample_615"}          # BC15_Control, per the Synapse wiki
LONGITUDINAL = (B / "metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv")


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

    # ---- target availability, per donor. Cached out-of-fold target for in-cohort donors; for
    # out-of-cohort donors the target must be BUILT, so what is checked is whether its INPUTS exist.
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan)
    for f, spec in enumerate(splits["folds"]):
        tg = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = tg[pos[str(s)]]
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")

    def has_target(ind: str | None) -> bool:
        if ind is None:
            return False
        if ind in pos and np.isfinite(oof[pos[ind]]):
            return True                      # cached out-of-fold target
        if ind not in md.index:
            return False
        row = md.loc[ind]
        return bool(pd.notna(pd.to_numeric(pd.Series([row.get("cogn_global")]), errors="coerce")[0])
                    and pd.notna(pd.to_numeric(pd.Series([row.get("gpath")]), errors="coerce")[0]))

    def has_cog(ind: str | None) -> bool:
        """metadata.csv `cogn_global` is a CROSS-SECTIONAL SUMMARY, not the draw-visit value (D588).
        Kept only as a coarse availability flag; the arms use the longitudinal columns below."""
        if ind is None or ind not in md.index:
            return False
        return bool(pd.notna(pd.to_numeric(pd.Series([md.loc[ind].get("cogn_global")]), errors="coerce")[0]))

    def is_alive(ind: str | None) -> bool:
        if ind is None or ind not in md.index:
            return False
        return bool(pd.isna(pd.to_numeric(pd.Series([md.loc[ind].get("age_death")]), errors="coerce")[0]))

    # ---- LONGITUDINAL join, which is what the two cognition arms actually need (D588).
    # The RADC file is latin-1, not utf-8, and its first column carries a BOM.
    lg = pd.read_csv(LONGITUDINAL, low_memory=False, encoding="latin-1")
    lg = lg.rename(columns={lg.columns[0]: "projid"})
    lg["_age"] = pd.to_numeric(lg["age_at_visit"], errors="coerce")
    lg["_cog"] = pd.to_numeric(lg["cogn_global"], errors="coerce")
    lg = lg[lg["_age"].notna() & lg["_cog"].notna()]
    by_pj = {pj: g for pj, g in lg.groupby("projid")}
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    i2p = {str(i): int(pj) for pj, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(pj) and str(i) != "nan"}
    s2sampage = dict(zip(mono["specimenID"].astype(str), mono["samplingAge"].astype(str)))

    def draw_age(sample: str) -> float:
        """samplingAge, or NaN when top-coded ('90+'). 130 of 615 specimens are top-coded."""
        s = str(s2sampage.get(sample, "nan"))
        if s in ("nan", "", "None") or s.endswith("+"):
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    def longitudinal(ind: str | None, sample: str) -> dict:
        """Cognition AT the draw, and the follow-up available AFTER it."""
        out = {"draw_age": draw_age(sample), "cogn_at_draw": np.nan, "gap_draw_to_visit": np.nan,
               "followup_years_after_draw": np.nan, "n_visits_after_draw": 0,
               "cogn_slope_after_draw": np.nan}
        pj = i2p.get(str(ind)) if ind else None
        if pj is None or pj not in by_pj or not np.isfinite(out["draw_age"]):
            return out
        g = by_pj[pj]
        gaps = (g["_age"] - out["draw_age"]).abs()
        j = gaps.idxmin()
        out["cogn_at_draw"] = float(g.loc[j, "_cog"])
        out["gap_draw_to_visit"] = float(gaps.loc[j])
        after = g[g["_age"] > out["draw_age"]]
        out["n_visits_after_draw"] = int(len(after))
        if len(after):
            out["followup_years_after_draw"] = float(after["_age"].max() - out["draw_age"])
        # THE PROGNOSTIC TARGET, fitted on visits STRICTLY AFTER the draw. That strictness is what
        # makes it circularity-free: D530 recorded a slope target whose endpoint WAS the outcome's own
        # last point, inflating a correlation from +0.5319 to +0.3700. Here the exposure precedes the
        # entire window, so the trap cannot apply.
        if len(after) >= 3:
            out["cogn_slope_after_draw"] = float(
                np.polyfit(after["_age"].values, after["_cog"].values, 1)[0])
        return out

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
                     "has_resilience_target": has_target(ind), "has_cognition": has_cog(ind),
                     "is_alive": is_alive(ind), **longitudinal(ind, s),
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

    print(f"\n  {'role':30s} {'samples':>8s} {'donors':>7s} {'w/ resil':>9s} {'w/ cogn':>8s}")
    for role, g in df.groupby("analysis_role"):
        u = g.drop_duplicates("individualID")
        print(f"  {role:30s} {len(g):8d} {g.individualID.nunique():7d} "
              f"{int(u.has_resilience_target.sum()):9d} {int(u.has_cognition.sum()):8d}")
    print(f"\n  file pairs per sample: {df.n_file_pairs.value_counts().sort_index().to_dict()}")
    # USABLE donor counts, not sample counts. Printing samples here is what let "112 test" circulate
    # when only 109 of those donors have the target inputs (D584).
    u = df.drop_duplicates("individualID")
    tr = u[(u.analysis_role == "primary_train") & u.has_resilience_target]
    te = u[(u.analysis_role == "primary_test") & u.has_resilience_target]
    rp = u[(u.analysis_role == "external_repl") & u.has_resilience_target]
    cg = u[u.analysis_role.isin(["primary_train", "primary_test", "external_repl"]) & u.has_cognition]
    print(f"\n  PRIMARY RESILIENCE DESIGN (batch B, usable DONORS): {len(tr)} train / {len(te)} test")
    print(f"  batch-A resilience replication (usable donors)     : {len(rp)}")

    # The two ante-mortem arms (D588). Both need a cognition value AT the draw, which only the
    # longitudinal file supplies; metadata.csv's cogn_global is a cross-sectional summary.
    # ANTE-MORTEM IS A PROPERTY OF THE MEASUREMENTS, NOT OF THE DONOR (D589). For every batch-A donor
    # the draw AND the whole follow-up window precede death, so restricting to still-living donors was
    # the wrong cut: it dropped n from 270 to 143 and took the design from powered to underpowered.
    xs = u[u.cogn_at_draw.notna() & (u.batch == "A_novaseq_50bp")]
    prog = u[(u.batch == "A_novaseq_50bp") & u.cogn_slope_after_draw.notna()]
    alive_sub = prog[prog.is_alive]
    print(f"\n  CROSS-SECTIONAL arm (batch A, cognition AT the draw): {len(xs)} donors")
    if len(xs):
        print(f"    draw age median {xs.draw_age.median():.1f} | "
              f"|visit - draw| median {xs.gap_draw_to_visit.median():.2f} y")
    print(f"  PROGNOSTIC arm (batch A, >=3 visits AFTER the draw): {len(prog)} donors")
    if len(prog):
        s = prog.cogn_slope_after_draw
        print(f"    slope/yr mean {s.mean():+.4f} sd {s.std():.4f}, declining {int((s<0).sum())}/{len(s)}")
        print(f"    follow-up median {prog.followup_years_after_draw.median():.2f} y")
        print(f"    still-living subgroup (right-censored sensitivity): {len(alive_sub)}")
    print(f"  batch B prognostic-capable: "
          f"{int(((u.batch=='B_hiseq_76bp') & u.cogn_slope_after_draw.notna()).sum())} "
          f"(blood drawn near death; no follow-up window)")
    print(f"  every guard passed; wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
