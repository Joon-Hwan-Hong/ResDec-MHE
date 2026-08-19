"""Genetic ancestry principal components for the WGS donors, as MR covariates.

WHY THIS IS NOT OPTIONAL. Genotype being fixed at conception removes reverse causation, which is the
whole point of Build C, but it does NOT remove population stratification: ancestry moves allele
frequencies and metabolite and protein levels at the same time, which is confounding that looks
exactly like a causal effect. PCs are the standard adjustment and they are cheap here.

WHY A SLAB RATHER THAN A GENOME-WIDE PRUNE. The array `.bim` that would normally supply a common-SNP
backbone has chromosome and position zeroed out, so it cannot drive a region query. Instead one
contiguous window per autosome is read, restricted at the bcftools level to biallelic SNPs with
0.2 < AF < 0.8, then thinned on a fixed stride. That yields a common, roughly independent,
genome-spanning panel. It is adequate for the leading ancestry axes in a cohort that is close to
uniformly European, which is what the adjustment needs, and it is not a substitute for a full
LD-pruned PCA if a finer ancestry question is ever asked of these data.

bcftools does the parsing in C and emits only GT, which is what keeps this bounded: the same regions
pulled as raw VCF text would be well over a gigabyte because each record carries PL and AD for 1,894
samples.
"""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd

ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0,str(ROOT/".worktrees/connection-instrument"))
from src.data.cohorts.rosmap_genotype_crosswalk import crosswalk, read_vcf_samples
OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
WGS=Path("/host/milan/tank/Joon/__datasets/ROSMAP/genotype/wgs_ampad_joint_b37")
BCFTOOLS="/host/milan/tank/Joon/__external_programs/bcftools/bcftools"
STEM="NIA_JG_1898_samples_GRM_WGS_b37_JointAnalysis01_2017-12-08_{c}.recalibrated_variants.vcf.gz"
WIN=(40_000_000,40_500_000)   # a 500 kb window well inside every autosome, away from centromeres
STRIDE=8                      # thinning stride, a crude stand-in for LD pruning
NPC=5

def dose(g):
    g=g.replace("|","/")
    if "." in g: return np.nan
    return float(sum(1 for x in g.split("/") if x!="0"))

def main():
    samples=read_vcf_samples(WGS/STEM.format(c="22"))
    cw=crosswalk(samples,"wholeGenomeSeq")
    idx=[i for i,r in enumerate(cw["resolved"]) if r]
    donors=[cw["individualID"].iloc[i] for i in idx]
    cols=[]; names=[]
    for c in [str(x) for x in range(1,23)]:
        vcf=WGS/STEM.format(c=c)
        if not vcf.is_file(): continue
        cmd=[BCFTOOLS,"query","-r",f"{c}:{WIN[0]}-{WIN[1]}",
             "-i","N_ALT=1 && TYPE='snp' && AF>0.2 && AF<0.8",
             "-f","%CHROM:%POS[\t%GT]\n",str(vcf)]
        pr=subprocess.run(cmd,capture_output=True,text=True)
        if pr.returncode!=0:
            print(f"  chr{c}: bcftools rc={pr.returncode} {pr.stderr[:200]}",flush=True); continue
        lines=[l for l in pr.stdout.split("\n") if l.strip()][::STRIDE]
        for line in lines:
            f=line.split("\t")
            cols.append(np.array([dose(f[1+i]) for i in idx],dtype=float)); names.append(f[0])
        print(f"  chr{c}: {len(lines)} variants kept",flush=True)
    if not cols: raise SystemExit("no variants for PCA")
    G=np.column_stack(cols)
    keep=np.isfinite(G).mean(0)>=0.95
    G=G[:,keep]; names=[n for n,k in zip(names,keep) if k]
    mu=np.nanmean(G,0); ix=np.where(~np.isfinite(G)); G[ix]=np.take(mu,ix[1])
    sd=G.std(0); ok=sd>0; G=G[:,ok]; sd=sd[ok]
    Z=(G-G.mean(0))/sd
    U,S,_=np.linalg.svd(Z,full_matrices=False)
    pcs=U[:,:NPC]*S[:NPC]
    df=pd.DataFrame(pcs,columns=[f"PC{i+1}" for i in range(NPC)],index=donors)
    df=df.groupby(level=0).mean()
    df.to_parquet(OUT/"ancestry_pcs.parquet")
    ve=(S**2/np.sum(S**2))[:NPC]
    summ={"variants_used":int(Z.shape[1]),"donors":int(df.shape[0]),
          "var_explained_pc1_5":[round(float(x),4) for x in ve]}
    (OUT/"ancestry_pcs.json").write_text(json.dumps(summ,indent=2))
    print(json.dumps(summ,indent=2))

if __name__=="__main__": main()
