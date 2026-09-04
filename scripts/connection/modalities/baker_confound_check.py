"""Is the Baker serum-lipidome signal for resilience just demographics?

The lipidome arm cleared its permuted null on the resilience residual (r +0.1114, z +2.76,
p 0.0100 empirical, 2 of 200 draws) while its positive control also fired (gpath z +3.44). It is
the only one of four ante-mortem blood assays to do so. It is also SMALL, its R2 does not clear
(z +0.69, p 0.279), and 0.0100 over the six tests run is 0.06 by Bonferroni. So it is a lead.

Serum lipids track age, sex, statin use, APOE genotype and fasting state. The target is cognition
residualised on pathology, which is not adjusted for any of those. The cheapest way for this lead
to be nothing is for it to be demographics wearing a lipid coat.

THREE ARMS, same pipeline, same folds, same 200-draw nulls:

    demo_only        age at death, sex, education, APOE e4 count
    lipids_only      the 808 lipids                                  (reproduces the lead)
    lipids_plus_demo both
    lipids_resid     lipids AFTER each lipid is residualised on demographics WITHIN the training
                     split of each fold, so no test-fold information leaks into the adjustment

If lipids_resid keeps the signal, demographics are not the explanation. If it collapses to the
null, they are.
"""
from __future__ import annotations
import json, os
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold

ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; N_JOBS=8

def num(x):
    try: return float(x)
    except Exception: return np.nan

def ridge_oof(X,y,folds,resid_on=None,seed=SEED):
    oof=np.full(len(y),np.nan)
    for tr,va in folds:
        Xtr,Xva=X[tr].copy(),X[va].copy()
        if resid_on is not None:
            # residualise every feature on demographics, FIT ON TRAIN ONLY
            lr=LinearRegression().fit(resid_on[tr],Xtr)
            Xtr=Xtr-lr.predict(resid_on[tr]); Xva=Xva-lr.predict(resid_on[va])
        ytr=y[tr]
        mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1.0
        Xtr_s,Xva_s=(Xtr-mu)/sd,(Xva-mu)/sd
        ymu=ytr.mean()
        inner=list(KFold(n_splits=5,shuffle=True,random_state=seed).split(Xtr_s))
        best_a,best=ALPHAS[0],np.inf
        for a in ALPHAS:
            s=0.0
            for itr,iva in inner:
                m=Ridge(alpha=a).fit(Xtr_s[itr],ytr[itr]-ytr[itr].mean())
                s+=float(((m.predict(Xtr_s[iva])+ytr[itr].mean()-ytr[iva])**2).sum())
            if s<best: best,best_a=s,a
        m=Ridge(alpha=best_a).fit(Xtr_s,ytr-ymu); oof[va]=m.predict(Xva_s)+ymu
    return oof

def stats_of(y,p,folds):
    ok=np.isfinite(y)&np.isfinite(p); r=float(stats.pearsonr(y[ok],p[ok])[0]); per=[]
    for _,va in folds:
        m=va[np.isfinite(y[va])&np.isfinite(p[va])]
        if len(m)<3: continue
        yy,pp=y[m],p[m]; per.append(1.0-float(((yy-pp)**2).sum())/float(((yy-yy.mean())**2).sum()))
    return r,float(np.mean(per))

def _draw(X,yp,folds,resid_on): return stats_of(yp,ridge_oof(X,yp,folds,resid_on),folds)

def main():
    rng=np.random.default_rng(SEED)
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f

    bk=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
    bk["individualID"]=bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bk=bk[bk["individualID"].notna()].drop_duplicates("individualID",keep="first")
    feat=list(bk.select_dtypes(include=[np.number]).columns)
    bk=bk.set_index(bk["individualID"].astype(str))
    donors=[d for d in bk.index if d in pos]
    X=bk.loc[donors,feat].to_numpy(float)
    keep=np.isfinite(X).all(0)&(X.std(0)>0); X=X[:,keep]
    idx=np.array([pos[d] for d in donors]); fs=fold_of[idx]
    folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
    y=oof[idx]

    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str)
    md=md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    def col(c): return np.array([num(md.at[d,c]) if (d in md.index and c in md.columns) else np.nan for d in donors])
    e4=np.array([str(md.at[d,"apoe_genotype"]).count("4") if d in md.index and pd.notna(md.at[d,"apoe_genotype"]) else np.nan for d in donors])
    D=np.column_stack([col("age_death"),col("msex"),col("educ"),e4])
    for j in range(D.shape[1]):
        c=D[:,j]; c[~np.isfinite(c)]=np.nanmean(c)
    print(f"Baker lipidome confound check: {len(donors)} donors x {X.shape[1]} lipids, demo cols {D.shape[1]}",flush=True)

    out={}
    for name,XX,res_on in (("demo_only",D,None),("lipids_only",X,None),
                           ("lipids_plus_demo",np.hstack([X,D]),None),
                           ("lipids_residualised_on_demo",X,D)):
        r,r2=stats_of(y,ridge_oof(XX,y,folds,res_on),folds)
        perms=[rng.permutation(y) for _ in range(N_NULL)]
        res=Parallel(n_jobs=N_JOBS)(delayed(_draw)(XX,yp,folds,res_on) for yp in perms)
        nr=np.array([a for a,_ in res]); n2=np.array([b for _,b in res])
        rec={"n_features":int(XX.shape[1]),"r":round(r,4),"r_null_mean":round(float(nr.mean()),4),
             "r_null_sd":round(float(nr.std(ddof=1)),4),
             "r_z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
             "r_p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
             "r2":round(r2,4),"r2_z":round(float((r2-n2.mean())/n2.std(ddof=1)),3),
             "r2_p":round((int((n2>=r2).sum())+1)/(N_NULL+1),4)}
        out[name]=rec
        print(f"  {name:30s} feats {rec['n_features']:4d}  r {rec['r']:+.4f} vs null "
              f"{rec['r_null_mean']:+.4f}+/-{rec['r_null_sd']:.4f}  z {rec['r_z']:+.2f}  p {rec['r_p']:.4f}"
              f"   R2 {rec['r2']:+.4f} z {rec['r2_z']:+.2f} p {rec['r2_p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/baker_confound_check.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/baker_confound_check.json")


if __name__ == "__main__":
    main()
