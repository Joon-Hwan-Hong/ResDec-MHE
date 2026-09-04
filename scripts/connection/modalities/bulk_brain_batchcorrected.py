"""The bulk-brain held-out arm again, with BATCH and RIN removed. Closes bound 2 of EXP-153.

EXP-153 measured the post-mortem bulk DLPFC transcriptome on the blood arms' exact held-out design
and got r +0.3206, R2 +0.1013, z +4.35 on 195 donors outside the 516 -- nominally below the
ante-mortem serum metabolome's +0.3897. D525 refused to call that "blood beats brain" for three
stated reasons, and the SECOND was removable by writing code: the bulk file spans 9 library batches
over 2012-2014 with documented per-batch detection shifts, and RIN differs between the in-cohort and
out-of-cohort donors (7.210 vs 6.750, Welch p 8.0e-07, d 0.449). An uncorrected brain arm can only be
DEPRESSED by that, so the comparison was not interpretable in brain's favour.

THE CORRECTION, and it is leakage-free by the same construction as everywhere else in this series:
each gene is regressed on a design of batch indicators plus RIN, THE REGRESSION IS FIT ON THE
TRAINING DONORS ONLY, and the fitted coefficients are applied unchanged to the held-out donors.
Nothing about the held-out set enters the correction.

Batch is taken as `sequencingBatch` (3,176 of 3,196 specimens non-null) rather than `libraryBatch`
(1,253 non-null), because a covariate missing for half the samples corrects nothing and forces an
imputation that would itself be a batch effect. RIN is carried alongside, mean-filled from TRAINING
donors where absent, with an explicit missing-indicator so "no RIN" is its own level rather than
silently becoming the mean.

BOTH arms are reported. If the corrected figure RISES, the uncorrected one was depressed and the
metabolome's lead narrows or vanishes. If it does not move, batch was not the explanation and
EXP-153's ordering stands on this axis. Either way bound 2 is settled by measurement rather than
carried as a caveat.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
META=B/"metadata/synapse_canonical"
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
    bio=pd.read_csv(META/"ROSMAP_biospecimen_metadata.csv",low_memory=False)
    s2i={}
    for s,i in zip(bio["specimenID"].astype(str), bio["individualID"]):
        if pd.notna(i): s2i.setdefault(s,str(i))
    assay=pd.read_csv(META/"ROSMAP_assay_rnaSeq_metadata.csv",low_memory=False)
    sbatch=dict(zip(assay["specimenID"].astype(str),assay["sequencingBatch"].astype(str)))
    srin=dict(zip(assay["specimenID"].astype(str),assay["RIN"].map(num)))
    print("reading bulk FPKM...",flush=True)
    df=pd.read_csv(B/"bulk_rnaseq/dlpfc_fpkm_gene/ROSMAP_RNAseq_FPKM_gene.tsv",sep="\t",low_memory=False)
    cols=[c for c in df.columns if c not in ("tracking_id","gene_id")]
    by={}; spec_of={}
    for c in cols:
        sp=re.sub(r"_\d+$","",c); d=s2i.get(sp)
        if d: by.setdefault(d,[]).append(c); spec_of.setdefault(d,sp)
    donors=sorted(by)
    X=np.column_stack([df[by[d]].to_numpy(float).mean(axis=1) for d in donors]).T
    batch=np.array([sbatch.get(spec_of[d],"NA") for d in donors])
    rin=np.array([srin.get(spec_of[d],np.nan) for d in donors],dtype=float)
    print(f"donors {len(donors)} | distinct sequencingBatch {len(set(batch))} "
          f"| batch known for {int((batch!='NA').sum())} | RIN known for {int(np.isfinite(rin).sum())}",flush=True)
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
    itr=[pos[d] for d in tr]; ite=[pos[d] for d in te]
    R1,R2=X[itr],X[ite]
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
    Ltr,Lte=Ltr[:,ok],Lte[:,ok]
    ytr=np.array([tmap[d] for d in tr]); yte=np.array([tmap[d] for d in te])
    # batch + RIN design, LEVELS FIXED FROM TRAINING DONORS
    btr,bte=batch[itr],batch[ite]
    levels=sorted(set(btr))
    rin_tr,rin_te=rin[itr].copy(),rin[ite].copy()
    rin_mu=np.nanmean(rin_tr[np.isfinite(rin_tr)]) if np.isfinite(rin_tr).any() else 0.0
    def cov(bv,rv):
        oh=np.column_stack([(bv==L).astype(float) for L in levels[1:]]) if len(levels)>1 else np.empty((len(bv),0))
        miss=(~np.isfinite(rv)).astype(float).reshape(-1,1)
        rr=rv.copy(); rr[~np.isfinite(rr)]=rin_mu
        unseen=np.array([0.0 if b in set(levels) else 1.0 for b in bv]).reshape(-1,1)
        return np.hstack([oh,rr.reshape(-1,1),miss,unseen])
    Ctr,Cte=cov(btr,rin_tr),cov(bte,rin_te)
    print(f"train {len(tr)} | HELD-OUT {len(te)} | genes {Ltr.shape[1]} | batch levels (train) {len(levels)} "
          f"| held-out donors in an UNSEEN batch: {int((Cte[:,-1]>0).sum())}",flush=True)
    out={}
    for tag,(A,Bm) in (("uncorrected",(Ltr,Lte)),
                       ("batch_rin_corrected",(None,None))):
        if tag=="batch_rin_corrected":
            lr=LinearRegression().fit(Ctr,Ltr)
            A=Ltr-lr.predict(Ctr); Bm=Lte-lr.predict(Cte)
        p,alpha=fitpred(A,ytr,Bm)
        r=float(stats.pearsonr(yte,p)[0]); rho=float(stats.spearmanr(yte,p)[0])
        r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        gp=np.array([num(M.at[d,"gpath"]) if d in M.index else np.nan for d in te]); og=np.isfinite(gp)
        rg=float(stats.pearsonr(p[og],gp[og])[0]); pg=float(stats.pearsonr(p[og],gp[og])[1])
        print(f"  [{tag:20s}] alpha {alpha:9.4g} r {r:+.4f} rho {rho:+.4f} R2 {r2:+.4f} z {z:+.2f} "
              f"p {(int((nr>=r).sum())+1)/(N_NULL+1):.4f} | vs gpath r {rg:+.4f} p {pg:.4g}",flush=True)
        out[tag]={"r":round(r,4),"spearman":round(rho,4),"r2":round(r2,4),"z":round(z,3),
                  "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                  "pred_vs_gpath_r":round(rg,4),"pred_vs_gpath_p":pg,"alpha":float(alpha)}
    out["n_train"]=len(tr); out["n_heldout"]=len(te); out["n_genes"]=int(Ltr.shape[1])
    out["batch_levels_train"]=len(levels)
    Path("outputs/canonical/modalities_snapshot/bulk_brain_batchcorrected.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/bulk_brain_batchcorrected.json")


if __name__ == "__main__":
    main()
