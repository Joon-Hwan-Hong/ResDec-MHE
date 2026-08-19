"""Download the GWAS Catalog association release and cut it to the candidate mQTL studies.

This exists so the instrument roster is reproducible from a command rather than from an interactive
snippet. It writes `mqtl_catalog_raw.tsv`, which `build_instruments.py` consumes.

The per-publication download endpoint the catalog advertises was tried first and is not usable: with
no `facet` it returns HTTP 400, and with `facet=association` it returns HTTP 500 from a server-side
NullPointerException. Both responses are HTML error pages that a naive reader would parse as an empty
result set, so the failure is checked explicitly here rather than inferred from a row count. The
release archive on the FTP site is the stable route.

The five candidate publications are pulled together and the rejections are made in
`build_instruments.py`, where the reason for each is recorded, so that this step stays a pure fetch.
"""
from __future__ import annotations
import os, sys, zipfile, urllib.request
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import pandas as pd

OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
URL=("https://ftp.ebi.ac.uk/pub/databases/gwas/releases/latest/"
     "gwas-catalog-associations_ontology-annotated-full.zip")
PUBMEDS={"24816252":"Shin2014_Metabolon_serum","28263315":"Long2017_Metabolon_WGS",
         "36635386":"Chen2023_CLSA_Metabolon_plasma","33414548":"Lotta2021_Fenland",
         "23823483":"Rhee2013_Framingham","34239129":"Schlosser2021"}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    zp=OUT/"gwascat.zip"
    if not zp.is_file():
        print(f"downloading {URL}",flush=True)
        urllib.request.urlretrieve(URL,zp)
    with zipfile.ZipFile(zp) as z:
        name=[n for n in z.namelist() if n.endswith(".tsv")][0]
        tsv=OUT/Path(name).name
        if not tsv.is_file():
            with z.open(name) as fh, open(tsv,"wb") as out: out.write(fh.read())
    print(f"catalog file: {tsv} ({tsv.stat().st_size/1e6:.0f} MB)",flush=True)
    keep=[]
    for ch in pd.read_csv(tsv,sep="\t",dtype=str,chunksize=200000,low_memory=False,on_bad_lines="skip"):
        ch=ch[ch["PUBMEDID"].isin(PUBMEDS)]
        if len(ch): keep.append(ch)
    if not keep:
        raise SystemExit("no rows matched any candidate pubmed id: the catalog schema or the ids changed")
    d=pd.concat(keep)
    d.to_csv(OUT/"mqtl_catalog_raw.tsv",sep="\t",index=False)
    print("rows per study:", d.groupby("PUBMEDID").size().to_dict())
    print(f"wrote {OUT/'mqtl_catalog_raw.tsv'} with {len(d)} rows")

if __name__=="__main__": main()
