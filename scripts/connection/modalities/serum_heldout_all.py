"""Held-out tests for ALL THREE serum platforms, and Metabolon under LOD-aware imputation.

TWO THINGS THE FIRST SWEEP GOT WRONG AS AN INSTRUMENT, not as a result.

1. **Leiden and Metabolon were judged on in-cohort cross-validation while Baker was judged twice.**
   Both have donors OUTSIDE the 516 -- roughly 190 each -- so the stronger held-out test was
   available for them too and was simply not run. Judging one arm on a held-out set and its
   competitors on CV is not a comparison.

2. **Metabolon's arm is uninterpretable, not negative.** Its gpath positive control did not fire
   (z +1.15), and 16.7 percent of its cells were missing under COLUMN-MEAN imputation. In
   metabolomics, missing usually means BELOW THE LIMIT OF DETECTION, i.e. missing-not-at-random and
   LOW. Mean imputation pushes those to the centre and destroys exactly the signal a low value
   carries. The field standard is half-minimum imputation. That is a method choice with a defensible
   default, so it is taken and logged rather than asked about, and BOTH imputations are run so the
   choice is visible.

DESIGN, identical to the Baker held-out test so the four numbers are comparable: train on the
in-cohort donors, one prediction of the out-of-cohort donors, target rebuilt with the project's own
residualisation functions and fit on the training donors only, 200-draw permuted null of the
held-out target. gpath is carried as the positive control for every arm, because an arm whose
control does not fire has no demonstrated power and its null result means nothing.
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
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42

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
    return Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu

def impute(X, how):
    """mean = column mean (what the first sweep used). halfmin = LOD-aware, the field standard."""
    X=X.copy()
    if not np.isnan(X).any(): return X
    for j in range(X.shape[1]):
        col=X[:,j]; bad=~np.isfinite(col)
        if not bad.any(): continue
        good=col[np.isfinite(col)]
        if good.size==0: col[bad]=0.0; continue
        col[bad]= good.mean() if how=="mean" else good.min()/2.0
    return X

def load(name):
    if name=="baker":
        d=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
        d["ID"]=d["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    elif name=="leiden":
        d=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
        d["ID"]=d["individualID"].astype(str)
    else:
        d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
        bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
        s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
        d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    d=d[d["ID"].notna()].drop_duplicates("ID")
    feat=[c for c in d.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch")]
    return d.set_index(d["ID"].astype(str)), feat

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    out={}
    for name in ("baker","leiden","metabolon"):
        frame,feat=load(name)
        inside=[i for i in frame.index if i in coh]; outside=[i for i in frame.index if i not in coh]
        keep=inside+outside
        df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        df=df.loc[[d for d in keep if d in df.index]].reset_index()
        d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                        AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
        design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
        fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
        tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
        M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        Xtr0=frame.loc[tr,feat].to_numpy(float); Xte0=frame.loc[te,feat].to_numpy(float)
        miss=int(np.isnan(Xtr0).sum()+np.isnan(Xte0).sum())
        modes=["mean","halfmin"] if miss else ["mean"]
        for how in modes:
            Xtr,Xte=impute(Xtr0,how),impute(Xte0,how)
            g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(Xtr.std(0)>0)
            targets={"resid":(np.array([tmap[i] for i in tr]),np.array([tmap[i] for i in te])),
                     "gpath":(np.array([num(M.at[i,"gpath"]) for i in tr]),
                              np.array([num(M.at[i,"gpath"]) for i in te]))}
            for tn,(ytr,yte) in targets.items():
                ok_tr=np.isfinite(ytr); ok_te=np.isfinite(yte)
                if ok_tr.sum()<30 or ok_te.sum()<30: continue
                p=fitpred(Xtr[ok_tr][:,g],ytr[ok_tr],Xte[ok_te][:,g])
                yy=yte[ok_te]
                r=float(stats.pearsonr(yy,p)[0])
                r2=1.0-float(((yy-p)**2).sum())/float(((yy-yy.mean())**2).sum())
                nr=np.array([float(stats.pearsonr(rng.permutation(yy),p)[0]) for _ in range(N_NULL)])
                k=f"{name}|{how}|{tn}"
                out[k]={"n_train":int(ok_tr.sum()),"n_heldout":int(ok_te.sum()),"n_feat":int(g.sum()),
                        "r":round(r,4),"r2":round(r2,4),"null_mean":round(float(nr.mean()),4),
                        "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                        "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
                o=out[k]
                print(f"{k:26s} train {o['n_train']:3d} held-out {o['n_heldout']:3d} feats {o['n_feat']:4d} "
                      f"| r {o['r']:+.4f} R2 {o['r2']:+.4f} null {o['null_mean']:+.4f} z {o['z']:+.2f} p {o['p']:.4f}",flush=True)
        if miss: print(f"   ({name}: {miss} missing cells, both imputations run)",flush=True)
    Path("outputs/canonical/modalities_snapshot/serum_heldout_all.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_heldout_all.json")


if __name__ == "__main__":
    main()
