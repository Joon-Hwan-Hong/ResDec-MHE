"""Merge the per-stage artifacts into the single results JSON that Build C delivers."""
from __future__ import annotations
import json, os
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import pandas as pd

OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
def load(n): 
    p=OUT/n
    return json.loads(p.read_text()) if p.is_file() else None

def main():
    FS=pd.read_csv(OUT/"first_stage.tsv",sep="\t")
    R=pd.read_csv(OUT/"mr_pairs.tsv",sep="\t")
    doc={
      "build":"C - genotype as an instrument",
      "question":"does a genetic variant that shifts a serum metabolite also shift a post-mortem brain protein",
      "verdict":"NULL, and the detectable-effect floor shows the design could not have found the effect "
                "sizes actually present in these donors at this sample size, even with a perfect instrument",
      "genotype_inputs":load("survey_genotype_inputs.json"),
      "instrument_selection":load("instruments_selection.json"),
      "genotype_extraction":load("extract_genotypes.json"),
      "ancestry_pcs":load("ancestry_pcs.json"),
      "mr":load("mr_results.json"),
      "verification":load("verify_mr.json"),
      "first_stage_top15":FS.sort_values("first_stage_F",ascending=False).head(15).to_dict("records"),
      "strongest_pairs_top15":R.sort_values("p_MR").head(15).to_dict("records"),
      "artifacts":sorted(p.name for p in OUT.iterdir() if p.is_file()),
    }
    (OUT/"build_c_results.json").write_text(json.dumps(doc,indent=2,default=str))
    print(f"wrote {OUT/'build_c_results.json'}")

if __name__=="__main__": main()
