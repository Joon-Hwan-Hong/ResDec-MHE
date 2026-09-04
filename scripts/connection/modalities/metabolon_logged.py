"""CORRECTION: Metabolon peak areas must be LOG-transformed. Re-run everything that used them raw.

WHAT I GOT WRONG. EXP-150 ran ridge over Metabolon peak areas as delivered. They are RAW peak areas:
median sd across metabolites 1.24e6, max 1.8e9, a 1458x spread, heavily right-skewed over orders of
magnitude. Standardising raw values divides by sd but does NOT fix skew, so a handful of extreme
samples dominate every fitted direction.

HOW IT SURFACED. The in-cohort out-of-fold R2 came out at -0.9190 while the held-out r was +0.3306.
Per-fold diagnosis showed fold1 producing predictions with sd 1.935 against a target sd of 0.988 --
predictions twice as variable as the thing being predicted, R2 -4.01. That is a broken fit, not a
weak one, and a single fold was carrying the whole pooled figure.

Log transformation is the field standard for peak-area metabolomics and it is what the comparable
releases already ship: the SomaScan plasma matrix is delivered as log10. I did not check that
Metabolon was not, which is the error.

THIS RERUN IS THE CORRECTION, and it reports BOTH transforms side by side so the effect of the fix
is visible rather than asserted. Half-minimum imputation happens BEFORE the log, on the raw scale,
because the limit of detection is a raw-scale quantity.

If the held-out result survives the log, it was never an artifact of the skew. If it collapses, the
+0.3306 is retracted. Either outcome is registered.
"""
from __future__ import annotations
import json, os, sys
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
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42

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

def ridge_oof(X,y,folds):
    oof=np.full(len(y),np.nan)
    for tr,va in folds:
        p,_=fitpred(X[tr],y[tr],X[va]); oof[va]=p
    return oof

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}; coh=set(ids0)
    oof_t=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof_t[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    inside=[i for i in mb.index if i in coh]; outside=[i for i in mb.index if i not in coh]
    keep=inside+outside
    df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df=df.loc[[d for d in keep if d in df.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    # LEAKAGE FIX (EXP-160/D542). The previous form computed each feature's half-minimum from the
    # ids it was given, so a held-out call imputed held-out NaNs with HELD-OUT minima -- test-set
    # information entering the features. The half-min is computed ONCE from the TRAINING donors and
    # applied unchanged to both, matching every other arm in EXP-152.
    _RAWtr=mb.loc[tr,feat].to_numpy(float)
    _hm=np.empty(_RAWtr.shape[1])
    for _j in range(_RAWtr.shape[1]):
        _g=_RAWtr[:,_j][np.isfinite(_RAWtr[:,_j])]
        _hm[_j]=(_g.min()/2.0) if _g.size else 0.0
    def build(ids, logged):
        X=mb.loc[ids,feat].to_numpy(float)
        for j in range(X.shape[1]):   # half-min imputation on the RAW scale, where the LOD lives
            bad=~np.isfinite(X[:,j])
            if bad.any(): X[bad,j]=_hm[j]
        if logged: X=np.log(np.clip(X,1.0,None))
        return X
    out={}
    for logged in (False,True):
        tag="log" if logged else "raw"
        Xtr=build(tr,logged); Xte=build(te,logged)
        g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(Xtr.std(0)>0)
        ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
        p,alpha=fitpred(Xtr[:,g],ytr,Xte[:,g])
        r=float(stats.pearsonr(yte,p)[0])
        r2=1.0-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        print(f"HELD-OUT [{tag}] n {len(te)} feats {int(g.sum())} alpha {alpha:.4g} | "
              f"r {r:+.4f} R2 {r2:+.4f} pred_sd {p.std():.3f} (target sd {yte.std():.3f}) "
              f"z {z:+.2f} p {(int((nr>=r).sum())+1)/(N_NULL+1):.4f}",flush=True)
        out[f"heldout_{tag}"]={"r":round(r,4),"r2":round(r2,4),"z":round(z,3),
                               "pred_sd":round(float(p.std()),3),"alpha":float(alpha)}
        # in-cohort OOF on the same transform
        idx=np.array([pos[i] for i in tr]); yy=oof_t[idx]; fs=fold_of[idx]
        folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
        Xi=build(tr,logged)[:,g]
        po=ridge_oof(Xi,yy,folds)
        rr=float(stats.pearsonr(yy,po)[0]); rr2=1.0-float(((yy-po)**2).sum())/float(((yy-yy.mean())**2).sum())
        perf=[1.0-float(((yy[v]-po[v])**2).sum())/float(((yy[v]-yy[v].mean())**2).sum()) for _,v in folds]
        print(f"  IN-COHORT OOF [{tag}] n {len(tr)}: r {rr:+.4f} R2_pooled {rr2:+.4f} "
              f"R2_meanfold {np.mean(perf):+.4f} worst fold {min(perf):+.4f}",flush=True)
        out[f"incohort_{tag}"]={"r":round(rr,4),"r2_pooled":round(rr2,4),
                                "r2_meanfold":round(float(np.mean(perf)),4),
                                "worst_fold_r2":round(float(min(perf)),4)}
    Path("outputs/canonical/modalities_snapshot/metabolon_logged.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/metabolon_logged.json")


if __name__ == "__main__":
    main()
