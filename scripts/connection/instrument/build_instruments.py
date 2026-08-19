"""Select MR instruments for serum metabolites from an EXTERNAL published mQTL atlas.

WHY EXTERNAL. Choosing the instrument in the same donors that estimate the effect is winner's curse:
the instrument-exposure coefficient is biased away from zero by exactly the selection that picked it,
which biases the Wald ratio toward zero and inflates the first-stage F. The brief names this as the
failure that would invalidate the whole build, so instrument SELECTION here touches no ROSMAP data at
all. Only the first-stage COEFFICIENT is re-estimated in ROSMAP, which is required for a one-sample
Wald ratio and is not a selection step.

THE ATLAS. Shin et al. 2014, "An atlas of genetic influences on human blood metabolites", Nat Genet,
PMID 24816252, GWAS Catalog accessions GCST002443 and siblings. It is the right atlas for one specific
reason: it is the **Metabolon** platform in **serum**, n=7,824 European, which is the same platform and
the same fluid as the ROSMAP Metabolon Serum450 assay, so its trait names are Metabolon chemical names
and match ROSMAP's CHEM_ID annotation directly rather than through a lossy chemical-identity guess.

THREE OTHER STUDIES WERE PULLED AND THREE WERE REJECTED, each for a stated reason, so the roster is
not a convenience sample:
  * Rhee et al. 2013, PMID 23823483, 2,148 associations. REJECTED: the GWAS Catalog collapses every
    one of them to the single trait string "Metabolite levels", so no association can be attached to a
    metabolite. The rows exist; the annotation needed to use them does not.
  * Schlosser et al. 2021, PMID 34239129, 831 associations. REJECTED: these are CSF PROTEIN levels,
    not metabolites. Wrong modality.
  * Lotta et al. 2021, PMID 33414548, 499 associations. KEPT ONLY WHERE THE NAME MATCHES: its trait
    strings are largely Biocrates-style lipid species names, which are a different nomenclature from
    Metabolon's. Any that match a Metabolon chemical name exactly are kept, the rest are dropped
    rather than force-mapped.

POSITIONS. The catalog's CHR_POS is GRCh38 in current releases and the ROSMAP joint WGS VCF is b37,
so positions are NOT taken from the catalog. Every rsid is resolved to a b37 coordinate through the
Ensembl GRCh37 REST endpoint, which is the assembly the VCF is on. Resolving through the wrong
assembly would silently extract a different variant, which is a failure that looks like a null.
"""
from __future__ import annotations
import json, os, re, sys, time, urllib.request
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd

OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DICT=B/"serum_metabolomics_metabolon/DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx"
# Metabolon serum atlas (primary) and the Fenland study kept only on exact-name agreement.
STUDIES={"24816252":"Shin2014_Metabolon_serum","33414548":"Lotta2021_Fenland"}
GRCH37="https://grch37.rest.ensembl.org"

def norm(s:str)->str:
    """Collapse a trait or chemical name to a comparison key.

    Only case, punctuation, whitespace and the trailing measurement words are removed. Nothing is
    stemmed and no synonym is invented, because a wrong metabolite match is indistinguishable from a
    real cross-tissue effect once it reaches the Wald ratio.
    """
    s=str(s).lower().strip()
    s=re.sub(r"\s*\((cs|csf|serum|plasma|blood)\)\s*$","",s)
    s=re.sub(r"\s+(levels?|measurement|concentration)$","",s)
    s=re.sub(r"[^a-z0-9]+","",s)
    return s

def ensembl_b37(rsids:list[str])->dict:
    """rsid -> (chrom, b37 position, alleles), via Ensembl GRCh37 POST, 200 ids per request."""
    out={}
    for i in range(0,len(rsids),200):
        chunk=rsids[i:i+200]
        req=urllib.request.Request(
            f"{GRCH37}/variation/homo_sapiens",
            data=json.dumps({"ids":chunk}).encode(),
            headers={"Content-Type":"application/json","Accept":"application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req,timeout=120) as fh:
                    d=json.load(fh)
                break
            except Exception as e:
                if attempt==3: raise
                time.sleep(3*(attempt+1))
        for rs,v in d.items():
            for m in v.get("mappings",[]):
                if m.get("assembly_name")!="GRCh37": continue
                c=str(m.get("seq_region_name"))
                if c not in [str(x) for x in range(1,23)]: continue   # autosomes only
                out[rs]=(c,int(m["start"]),m.get("allele_string"))
                break
        print(f"  ensembl GRCh37 resolved {len(out)}/{min(i+200,len(rsids))}",flush=True)
    return out

def main():
    raw=pd.read_csv(OUT/"mqtl_catalog_raw.tsv",sep="\t",dtype=str)
    raw=raw[raw["PUBMEDID"].isin(STUDIES)].copy()
    raw["study"]=raw["PUBMEDID"].map(STUDIES)
    raw["trait_key"]=raw["DISEASE/TRAIT"].map(norm)
    # single-SNP associations only: haplotype and interaction rows have no usable single instrument
    raw=raw[raw["SNPS"].astype(str).str.fullmatch(r"rs\d+")].copy()
    raw["p"]=pd.to_numeric(raw["P-VALUE"],errors="coerce")
    raw=raw[raw["p"]<5e-8]

    ann=pd.read_excel(DICT,sheet_name="Chemical Annotation")
    ann["k1"]=ann["CHEMICAL_NAME"].map(norm); ann["k2"]=ann["PLOT_NAME"].map(norm)
    key2chem={}
    for _,r in ann.iterrows():
        for k in (r["k1"],r["k2"]):
            if k: key2chem.setdefault(k,int(r["CHEM_ID"]))

    # the serum matrix decides which CHEM_IDs are actually measured here
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
                   low_memory=False,nrows=5)
    measured={int(c) for c in mb.columns if str(c).isdigit()}

    raw["CHEM_ID"]=raw["trait_key"].map(key2chem)
    stats={"assoc_gw_sig":len(raw),
           "assoc_by_study":raw.groupby("study").size().to_dict(),
           "traits_total":int(raw["trait_key"].nunique()),
           "traits_matched_to_metabolon":int(raw.loc[raw["CHEM_ID"].notna(),"trait_key"].nunique())}
    inst=raw[raw["CHEM_ID"].notna()].copy()
    inst["CHEM_ID"]=inst["CHEM_ID"].astype(int)
    inst=inst[inst["CHEM_ID"].isin(measured)]
    stats["assoc_matched_and_measured"]=len(inst)
    stats["metabolites_with_an_instrument"]=int(inst["CHEM_ID"].nunique())
    print(json.dumps(stats,indent=2),flush=True)
    if inst.empty: raise SystemExit("no instruments matched")

    rsids=sorted(inst["SNPS"].unique())
    print(f"resolving {len(rsids)} rsids to GRCh37 ...",flush=True)
    pos=ensembl_b37(rsids)
    inst["chrom"]=inst["SNPS"].map(lambda r: pos.get(r,(None,None,None))[0])
    inst["pos_b37"]=inst["SNPS"].map(lambda r: pos.get(r,(None,None,None))[1])
    inst["ens_alleles"]=inst["SNPS"].map(lambda r: pos.get(r,(None,None,None))[2])
    stats["rsids_requested"]=len(rsids); stats["rsids_resolved_b37"]=int(inst.loc[inst["pos_b37"].notna(),"SNPS"].nunique())
    inst=inst[inst["pos_b37"].notna()].copy(); inst["pos_b37"]=inst["pos_b37"].astype(int)
    stats["assoc_with_b37_position"]=len(inst)
    stats["metabolites_final"]=int(inst["CHEM_ID"].nunique())

    cols=["study","PUBMEDID","DISEASE/TRAIT","CHEM_ID","SNPS","chrom","pos_b37","ens_alleles",
          "STRONGEST SNP-RISK ALLELE","RISK ALLELE FREQUENCY","P-VALUE","p","OR or BETA","MAPPED_GENE"]
    inst[cols].sort_values(["CHEM_ID","p"]).to_csv(OUT/"instruments.tsv",sep="\t",index=False)
    (OUT/"instruments_selection.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

if __name__=="__main__": main()
