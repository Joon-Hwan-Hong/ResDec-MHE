"""The BULK BRAIN transcriptome on the SAME held-out design as the four blood arms.

WHY THIS IS THE COMPARATOR THAT MATTERS. Four ante-mortem blood assays now predict the resilience
residual on donors outside the 516 (metabolome r +0.3897, lipidome +0.2393, oxylipins +0.1916,
plasma +0.1242). The obvious question is how much of that a BRAIN measurement gets on the identical
design -- same target construction, same ridge, same training-only QC, same permuted null, same kind
of external donor set. Until now the brain figure (+0.16846 mean-per-fold R2) came from a different
design on different donors, so "blood recovers three quarters of brain" compared two things that
were never measured the same way.

THE SET. ROSMAP bulk DLPFC FPKM covers 636 donors: 438 inside the 516 and **198 outside**, of whom
**195 have a cogn_global** and can therefore carry the residual target. Train on the 438, predict
the 195. Those 195 are the "leakage-free external validation donors" the task list has carried for
days.

PIPELINE held identical to EXP-151/152: FPKM is right-skewed and strictly positive, so zeros are
treated as below-detection (half the smallest positive of that gene, from TRAINING donors only),
then log, then QC on TRAINING donors only (detected in >= 50 percent, log-sd >= 0.10), applied
unchanged to the held-out donors. Ridge, alpha by inner 5-fold CV on the training donors alone.

TWO THINGS THIS ARM CANNOT ESCAPE AND THEY ARE STATED, NOT DISCOVERED LATER.
  * Bulk DLPFC is POST-MORTEM brain, so a good result here does not restore an ante-mortem claim; it
    calibrates how much signal the blood arms are leaving on the table.
  * The file spans 9 library batches over 2012-2014 with documented per-batch detection shifts, and
    RIN differs between the in-cohort and out-of-cohort donors (7.210 vs 6.750, Welch p 8.0e-07,
    d 0.449). Batch is NOT corrected here; a train/test split that coincides with batch structure
    would depress this arm, so a WEAK result is not interpretable as "brain is worse than blood"
    without the batch arm. A STRONG result is interpretable.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_DETECT=0.50; MIN_SD=0.10

def num(x):
    try: return float(x)
    except Exception: return np.nan

def fitpred(Xtr,ytr,Xte,seed=SEED):
    mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1.0
    a_,b_=(Xtr-mu)/sd,(Xte-mu)/sd; ymu=ytr.mean()
    inner=list(KFold(5,shuffle=True,random_state=seed).split(a_))
    best_a,best=ALPHAS[0],np.inf
    for al in ALPHAS:
        s=0.0
        for itr,iva in inner:
            m=Ridge(alpha=al).fit(a_[itr],ytr[itr]-ytr[itr].mean())
            s+=float(((m.predict(a_[iva])+ytr[itr].mean()-ytr[iva])**2).sum())
        if s<best: best,best_a=s,al
    return Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu, best_a

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    bio=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_biospecimen_metadata.csv",low_memory=False)
    s2i={}
    for s,i in zip(bio["specimenID"].astype(str), bio["individualID"]):
        if pd.notna(i): s2i.setdefault(s,str(i))
    print("reading bulk FPKM (121 MB)...",flush=True)
    df=pd.read_csv(B/"bulk_rnaseq/dlpfc_fpkm_gene/ROSMAP_RNAseq_FPKM_gene.tsv",sep="\t",low_memory=False)
    cols=[c for c in df.columns if c not in ("tracking_id","gene_id")]
    by={}
    for c in cols:
        d=s2i.get(re.sub(r"_\d+$","",c))
        if d: by.setdefault(d,[]).append(c)
    donors=sorted(by)
    # technical replicates of one specimen are AVERAGED, not counted twice
    X=np.column_stack([df[by[d]].to_numpy(float).mean(axis=1) for d in donors]).T
    print(f"donors {len(donors)} x genes {X.shape[1]}",flush=True)
    inside=[d for d in donors if d in coh]; outside=[d for d in donors if d not in coh]
    keep=inside+outside
    md2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    md2=md2.loc[[d for d in keep if d in md2.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(md2,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    pos={d:i for i,d in enumerate(donors)}
    tr=[d for d in inside if d in tmap and np.isfinite(tmap[d])]
    te=[d for d in outside if d in tmap and np.isfinite(tmap[d])]
    R1=X[[pos[d] for d in tr]]; R2=X[[pos[d] for d in te]]
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def prep(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)
    Ltr,Lte=prep(R1),prep(R2)
    ok=np.isfinite(Ltr).all(0)&np.isfinite(Lte).all(0)&(det>=MIN_DETECT)&(Ltr.std(0)>=MIN_SD)
    ytr=np.array([tmap[d] for d in tr]); yte=np.array([tmap[d] for d in te])
    print(f"train {len(tr)} | HELD-OUT {len(te)} | genes passing training-only QC {int(ok.sum())} of {X.shape[1]}",flush=True)
    p,alpha=fitpred(Ltr[:,ok],ytr,Lte[:,ok])
    r=float(stats.pearsonr(yte,p)[0]); rho=float(stats.spearmanr(yte,p)[0])
    r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
    nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
    z=float((r-nr.mean())/nr.std(ddof=1))
    gp=np.array([num(M.at[d,"gpath"]) if d in M.index else np.nan for d in te]); og=np.isfinite(gp)
    cg=np.array([num(M.at[d,"cogn_global"]) if d in M.index else np.nan for d in te]); oc=np.isfinite(cg)
    print(f"\nBULK BRAIN held-out (alpha {alpha:.4g}): r {r:+.4f} rho {rho:+.4f} R2 {r2:+.4f} "
          f"| null {nr.mean():+.4f}+/-{nr.std(ddof=1):.4f} z {z:+.2f} "
          f"p {(int((nr>=r).sum())+1)/(N_NULL+1):.4f} | offset {p.mean()-yte.mean():+.3f}",flush=True)
    print(f"  predictor vs gpath        r {stats.pearsonr(p[og],gp[og])[0]:+.4f} p {stats.pearsonr(p[og],gp[og])[1]:.4g}",flush=True)
    print(f"  predictor vs cogn_global  r {stats.pearsonr(p[oc],cg[oc])[0]:+.4f} p {stats.pearsonr(p[oc],cg[oc])[1]:.4g}",flush=True)
    Path("outputs/canonical/modalities_snapshot/bulk_brain_heldout.json").write_text(json.dumps({
        "n_train":len(tr),"n_heldout":len(te),"n_genes":int(ok.sum()),"alpha":float(alpha),
        "r":round(r,4),"spearman":round(rho,4),"r2":round(r2,4),
        "null_mean":round(float(nr.mean()),4),"z":round(z,3),
        "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
        "offset":round(float(p.mean()-yte.mean()),4),
        "pred_vs_gpath_r":round(float(stats.pearsonr(p[og],gp[og])[0]),4),
        "pred_vs_cogn_r":round(float(stats.pearsonr(p[oc],cg[oc])[0]),4)},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/bulk_brain_heldout.json")


if __name__ == "__main__":
    main()
