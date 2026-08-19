"""What genotype data is actually usable for Build C, and on how many donors.

The brief pointed at a sibling WGS drive and told me to consume its output rather than rebuild it.
That drive has not published one: its newest stage is a 3 TB uncompressed `prenorm` VCF, which is an
intermediate, not a genotype matrix. So this script measures what IS consumable today, from the two
finished artifacts under `__datasets/ROSMAP/genotype/`, and reports the donor overlap each one
reaches against the serum metabolome and the SRM brain panel.

THE ID TRAP, closed here rather than assumed. The AMP-AD joint WGS VCF header carries THREE id
namespaces at once (`SM-` specimen ids, bare integers, and `MAP`-prefixed ids). A previous pass in
this project read the first six columns, called the file "bare integers", and was wrong. Every
namespace is counted separately below and resolved separately.
"""
from __future__ import annotations
import json, os, sys, re, gzip
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd

ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT/".worktrees/connection-instrument"))
from src.data.cohorts.rosmap_genotype_crosswalk import crosswalk, read_vcf_samples
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
GENO=B/"genotype"
OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
SRM_META={"subject.id","isControl","Batch","batch","sample.id","Sample.ID","projid"}
WGS_CHR22=GENO/"wgs_ampad_joint_b37/NIA_JG_1898_samples_GRM_WGS_b37_JointAnalysis01_2017-12-08_22.recalibrated_variants.vcf.gz"
ARRAY=GENO/"array_imputed_affy_grch37"

def main():
    res={}
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str))
         if pd.notna(p) and str(i)!="nan"}

    # ---- serum metabolome (raw peak areas; join through the Metabolon biospecimen table) ----
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    serum=set(mb.index); n_met=len([c for c in mb.select_dtypes(include=[np.number]).columns])
    res["serum_donors"]=len(serum); res["serum_metabolites"]=n_met

    # ---- SRM brain panel (already log scale; drop controls; key is NUMERIC projid) ----
    sr=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
    sr=sr[sr["isControl"]!=True].copy()
    sr["ID"]=sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr=sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    srm=set(sr.index); prot=[c for c in sr.columns if c not in SRM_META and c!="ID"]
    res["srm_donors"]=len(srm); res["srm_proteins"]=len(prot)

    # ---- WGS joint VCF ----
    wsamp=read_vcf_samples(WGS_CHR22)
    def kind(x): return "SM-" if x.startswith("SM-") else ("int" if re.fullmatch(r"\d+",x) else "other")
    res["wgs_vcf_samples"]=len(wsamp)
    res["wgs_vcf_id_namespaces"]={k:int(sum(kind(x)==k for x in wsamp)) for k in ("SM-","int","other")}
    cw=crosswalk(wsamp,"wholeGenomeSeq")
    cw["kind"]=[kind(x) for x in cw["sample_id"]]
    res["wgs_resolved_by_namespace"]={k:int(cw.loc[cw["kind"]==k,"resolved"].sum()) for k in ("SM-","int","other")}
    wgs=set(cw.loc[cw["resolved"],"individualID"])
    res["wgs_donors_resolved"]=len(wgs)

    # ---- imputed array: dosage columns are the .fam IID order (verified identical to the .csv) ----
    fam=pd.read_csv(ARRAY/"AMP-AD_ROSMAP_Rush-Broad_AffymetrixGenechip6_Imputed.fam",sep=r"\s+",header=None)
    aids=[str(x) for x in fam[1]]
    res["array_samples"]=len(aids)
    acw=crosswalk(aids,"snpArray")
    arr=set(acw.loc[acw["resolved"],"individualID"])
    res["array_donors_resolved"]=len(arr)

    # ---- the overlaps Build C actually needs ----
    res["overlap"]={
        "serum_and_wgs": len(serum&wgs),
        "serum_and_wgs_and_srm": len(serum&wgs&srm),
        "serum_and_array": len(serum&arr),
        "serum_and_array_and_srm": len(serum&arr&srm),
        "serum_and_srm": len(serum&srm),
        "wgs_and_array": len(wgs&arr),
        "serum_and_srm_and_(wgs_or_array)": len(serum&srm&(wgs|arr)),
    }
    # cohort split used by every other arm here: donors inside the model's training cohort
    if (CACHE/"residual_target_fold0.npz").is_file():
        coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
        both=serum&wgs&srm
        res["overlap"]["serum_wgs_srm_in_cohort"]=len(both&coh)
        res["overlap"]["serum_wgs_srm_held_out"]=len(both-coh)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"survey_genotype_inputs.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2))

if __name__=="__main__": main()
