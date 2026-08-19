"""Pull the instrument variants out of the ROSMAP AMP-AD joint WGS VCF (b37) as a dosage matrix.

WHY TABIX AND NOT THE IMPUTED ARRAY. Both are on disk. The joint WGS is 684 GB across 24 bgzipped,
tabix-indexed per-chromosome files, so a targeted region query reads kilobytes rather than the file,
and it reaches 405 donors who also have serum and the SRM panel against the imputed array's 355.
The array would have to be streamed in full (37 GB of gzip with no index) to reach fewer donors.

ONE TABIX CALL PER CHROMOSOME, driven by a regions file, rather than one call per variant. 237
separate random seeks over NFS is the shape of run that this project has already paid for once.

ALLELE ORIENTATION IS DELIBERATELY NOT HARMONISED to the published effect allele, and that is not an
oversight. Both MR stages are estimated in ROSMAP from this same dosage coding, so the Wald ratio
beta_ZY / beta_ZX is invariant to flipping the coded allele: the flip changes the sign of numerator
and denominator together. Harmonising would add a failure mode and buy nothing. The published allele
is still recorded so the first-stage direction can be checked against the atlas.

THE SAMPLE SET. The VCF header carries three id namespaces at once. Only the 1,151 `SM-` ids are
ROSMAP whole-genome specimens; the 698 bare integers belong to other AMP-AD cohorts and resolve to no
ROSMAP donor, and 45 `MAP`-prefixed ids are filed in the biospecimen table under a non-WGS assay, so
the assay-restricted crosswalk correctly refuses them.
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
TABIX="/host/milan/tank/Joon/__external_programs/samtools/tabix"
STEM="NIA_JG_1898_samples_GRM_WGS_b37_JointAnalysis01_2017-12-08_{c}.recalibrated_variants.vcf.gz"

def gt_dosage(field:str)->float:
    """ALT-allele count from a VCF GT field. Missing or half-called becomes NaN, never 0."""
    g=field.split(":",1)[0].replace("|","/")
    if "." in g: return np.nan
    try: a=[int(x) for x in g.split("/")]
    except ValueError: return np.nan
    return float(sum(1 for x in a if x>0))

def main():
    inst=pd.read_csv(OUT/"instruments.tsv",sep="\t")
    inst["chrom"]=inst["chrom"].astype(str); inst["pos_b37"]=inst["pos_b37"].astype(int)
    want=inst[["SNPS","chrom","pos_b37","ens_alleles"]].drop_duplicates("SNPS")
    print(f"instrument variants to extract: {len(want)} across {want['chrom'].nunique()} chromosomes",flush=True)

    samples=read_vcf_samples(WGS/STEM.format(c="22"))
    cw=crosswalk(samples,"wholeGenomeSeq")
    idx=[i for i,r in enumerate(cw["resolved"]) if r]
    donors=[cw["individualID"].iloc[i] for i in idx]
    print(f"VCF columns {len(samples)}, resolved to {len(set(donors))} distinct ROSMAP donors",flush=True)

    rows={}; meta=[]
    for c,g in want.groupby("chrom"):
        reg=OUT/f"_regions_chr{c}.txt"
        reg.write_text("".join(f"{c}\t{p-1}\t{p}\n" for p in sorted(g['pos_b37'])))
        vcf=WGS/STEM.format(c=c)
        if not vcf.is_file():
            print(f"  chr{c}: VCF MISSING at {vcf}",flush=True); continue
        pr=subprocess.run([TABIX,"-R",str(reg),str(vcf)],capture_output=True,text=True)
        if pr.returncode!=0:
            raise RuntimeError(f"tabix failed on chr{c} rc={pr.returncode}: {pr.stderr[:400]}")
        lines=[l for l in pr.stdout.split("\n") if l.strip()]
        pos2rs={int(p):s for p,s in zip(g["pos_b37"],g["SNPS"])}
        pos2al={int(p):str(a) for p,a in zip(g["pos_b37"],g["ens_alleles"])}
        hit=0
        for line in lines:
            f=line.split("\t")
            p=int(f[1])
            if p not in pos2rs: continue
            ref,alts=f[3],f[4].split(",")
            if len(alts)>1: continue                    # multi-allelic: no single dosage is defined
            ens={x.upper() for x in pos2al[p].split("/")}
            if ens and not ({ref.upper(),alts[0].upper()} & ens): continue   # wrong variant at the site
            d=np.array([gt_dosage(f[9+i]) for i in idx],dtype=float)
            rs=pos2rs[p]
            if rs in rows: continue
            rows[rs]=d; hit+=1
            meta.append({"rsid":rs,"chrom":c,"pos_b37":p,"ref":ref,"alt":alts[0],
                         "ens_alleles":pos2al[p],
                         "call_rate":float(np.mean(np.isfinite(d))),
                         "alt_af":float(np.nanmean(d)/2.0)})
        print(f"  chr{c}: {len(g)} wanted, {len(lines)} records returned, {hit} matched",flush=True)
        reg.unlink()

    G=pd.DataFrame(rows,index=donors)
    G=G.groupby(level=0).mean()      # a donor with two WGS specimens contributes one row
    md=pd.DataFrame(meta)
    G.to_parquet(OUT/"instrument_dosages.parquet")
    md.to_csv(OUT/"instrument_variants.tsv",sep="\t",index=False)
    summ={"variants_requested":int(len(want)),"variants_extracted":int(G.shape[1]),
          "donors":int(G.shape[0]),
          "median_call_rate":float(md["call_rate"].median()) if len(md) else None,
          "variants_maf_ge_0.01":int(((md["alt_af"]>=0.01)&(md["alt_af"]<=0.99)).sum()) if len(md) else 0}
    (OUT/"extract_genotypes.json").write_text(json.dumps(summ,indent=2))
    print(json.dumps(summ,indent=2))

if __name__=="__main__": main()
