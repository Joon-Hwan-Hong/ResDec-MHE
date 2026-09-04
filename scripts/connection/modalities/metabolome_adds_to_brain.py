"""Does the ante-mortem serum metabolome carry information the BRAIN MODEL does not already have?

This is the translational question. A blood panel that merely re-reads what the post-mortem brain
transcriptome already says is scientifically interesting and clinically redundant. A blood panel that
adds INDEPENDENT information is a different claim.

DONORS: the 253 Metabolon donors INSIDE the 516, where both readouts exist. The held-out 194 cannot
be used here because the brain model has no prediction for them, which is the whole reason they were
a valid held-out set for the metabolome.

BOTH READOUTS ARE OUT-OF-FOLD AND ON THE SAME PARTITION, so neither is advantaged:
  * brain      = the canonical stacked composite, `val_predictions_best.npz`, verified against
                 `best_vs_tabpfn_summary.json` to five decimals on all five folds. NOT
                 `val_predictions_final.npz`, which is the final-epoch encoder and is the file
                 behind the retracted T2 "+0.0757".
  * metabolome = ridge over 1,767 metabolites (LOD-aware half-minimum imputation), alpha by inner
                 5-fold CV on the training split only, scored out-of-fold on the SAME project folds.

THE QUESTION IS ASKED AS A PARTIAL CORRELATION, not a stacked model. Stacking two predictors and
reporting the gain invites optimism unless the stack itself is cross-validated, and at n = 253 that
nesting costs more than it buys. The partial correlation of the metabolome prediction with the target
GIVEN the brain prediction answers "is there independent information" directly, and its permuted null
uses the identical machinery as every other arm in EXP-148 to EXP-150.

Reported in both directions, because the reverse is equally informative: if the brain model's own
partial correlation given the metabolome collapses, the brain arm was the redundant one.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42

def ridge_oof(X,y,folds,seed=SEED):
    oof=np.full(len(y),np.nan)
    for tr,va in folds:
        Xtr,Xva,ytr=X[tr],X[va],y[tr]
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1.0
        a_,b_=(Xtr-mu)/sd,(Xva-mu)/sd; ymu=ytr.mean()
        inner=list(KFold(5,shuffle=True,random_state=seed).split(a_))
        best_a,best=ALPHAS[0],np.inf
        for al in ALPHAS:
            s=0.0
            for itr,iva in inner:
                m=Ridge(alpha=al).fit(a_[itr],ytr[itr]-ytr[itr].mean())
                s+=float(((m.predict(a_[iva])+ytr[itr].mean()-ytr[iva])**2).sum())
            if s<best: best,best_a=s,al
        oof[va]=Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu
    return oof

def partial_r(x,y,C):
    if C is None: return float(stats.pearsonr(x,y)[0])
    C=C.reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def main():
    rng=np.random.default_rng(SEED)
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof_t=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof_t[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    brain={}
    for f in range(5):
        z=np.load(PRED/f"fold{f}"/"val_predictions_best.npz",allow_pickle=True)
        for s,pr in zip(z["subject_ids"],z["predictions"]): brain[str(s)]=float(pr)

    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    donors=[i for i in mb.index if i in pos and i in brain and np.isfinite(oof_t[pos[i]])]
    idx=np.array([pos[i] for i in donors]); y=oof_t[idx]; fs=fold_of[idx]
    folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
    X=mb.loc[donors,feat].to_numpy(float)
    detect=np.isfinite(X).mean(0)          # detection rate, computed on THESE donors (all are train here)
    # LEAKAGE NOTE (2026-08-19): here EVERY donor is a training donor for the residual fit and the
    # predictions are OUT-OF-FOLD, so a half-min taken over all 253 mixes each fold's val donors into
    # the imputation of its own train donors. The fold-wise half-min is computed instead, so a
    # donor's imputed value never depends on the fold they are scored in.
    _folds=[(np.flatnonzero(fold_of[idx]!=f),np.flatnonzero(fold_of[idx]==f)) for f in range(5)]
    for _tr,_va in _folds:
        for j in range(X.shape[1]):
            g=X[_tr,j][np.isfinite(X[_tr,j])]
            fill=(g.min()/2.0) if g.size else 1.0
            for blk in (_tr,_va):
                bad=blk[~np.isfinite(X[blk,j])]
                if bad.size: X[bad,j]=fill
    X=np.log(np.clip(X,1.0,None))          # EXP-151: peak areas are RAW and must be logged
    keep=np.isfinite(X).all(0)&(detect>=0.50)&(X.std(0)>=0.10)   # EXP-151 QC
    X=X[:,keep]
    print(f"  EXP-151 pipeline: log + QC, {int(keep.sum())} of {len(feat)} metabolites retained",flush=True)
    pb=np.array([brain[i] for i in donors])
    pm=ridge_oof(X,y,folds)
    print(f"donors with BOTH readouts: {len(donors)} | metabolites {X.shape[1]}",flush=True)
    def sc(p):
        return float(stats.pearsonr(y,p)[0]), 1.0-float(((y-p)**2).sum())/float(((y-y.mean())**2).sum())
    rb,r2b=sc(pb); rm,r2m=sc(pm)
    print(f"  brain composite OOF : r {rb:+.4f}  R2 {r2b:+.4f}")
    print(f"  metabolome OOF      : r {rm:+.4f}  R2 {r2m:+.4f}")
    print(f"  brain vs metabolome : r {stats.pearsonr(pb,pm)[0]:+.4f}  (how redundant they are)")
    out={"n":len(donors),"n_metabolites":int(X.shape[1]),
         "brain_r":round(rb,4),"brain_r2":round(r2b,4),
         "metabolome_r":round(rm,4),"metabolome_r2":round(r2m,4),
         "brain_vs_metabolome_r":round(float(stats.pearsonr(pb,pm)[0]),4)}
    for name,x,C in (("metabolome_given_brain",pm,pb),("brain_given_metabolome",pb,pm)):
        r=partial_r(x,y,C)
        nr=np.array([partial_r(x,rng.permutation(y),C) for _ in range(N_NULL)])
        out[name]={"partial_r":round(r,4),"null_mean":round(float(nr.mean()),4),
                   "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                   "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
        o=out[name]
        print(f"  {name:24s} partial r {o['partial_r']:+.4f}  null {o['null_mean']:+.4f}  "
              f"z {o['z']:+.2f}  p {o['p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/metabolome_adds_to_brain.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/metabolome_adds_to_brain.json")


if __name__ == "__main__":
    main()
