"""Attack the Metabolon held-out result, the strongest ante-mortem arm this project has.

Held out on 194 donors never used here: r +0.3306, R2 +0.0429, z +4.59, p 0.0050, under LOD-aware
half-minimum imputation of 131,206 missing cells (16.7 percent). Mean imputation gives +0.2769,
so the missingness is informative and LOW, as below-detection missingness should be.

Same attack applied to the lipidome in D518/D519, because a stronger effect deserves the same
adversarial treatment and not less: pathology leakage (the target subtracts only a LINEAR pathology
fit), general health and frailty, and lipid-lowering medication (statins alter serum metabolites too,
and 31.6 percent of these donors were on one at the serum visit).

The decisive question in each case is not whether the partial correlation stays significant, but
whether the confound moves BOTH links: predictor-to-confound AND confound-to-target. A confound that
moves only the first cannot generate the association, which is how statins were excluded for the
lipidome (predictor-vs-statin r +0.2492 p 0.0020, but target-vs-statin r +0.0365 p 0.6554).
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
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MEDS=["statin_rx","lipid_lowering_nonstatin_rx"]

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

def partial_r(x,y,C):
    if C is None or C.shape[1]==0: return float(stats.pearsonr(x,y)[0])
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index(mb.loc[mb["ID"].notna(),"ID"].astype(str))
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
    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    def imp(X):
        X=X.copy()
        for j in range(X.shape[1]):
            c=X[:,j]; bad=~np.isfinite(c)
            if bad.any():
                g=c[np.isfinite(c)]; c[bad]= (g.min()/2.0) if g.size else 0.0
        return X
    Xtr=imp(mb.loc[tr,feat].to_numpy(float)); Xte=imp(mb.loc[te,feat].to_numpy(float))
    g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(Xtr.std(0)>0)
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    pred=fitpred(Xtr[:,g],ytr,Xte[:,g])
    print(f"metabolon held-out n {len(te)} feats {int(g.sum())} | raw r {stats.pearsonr(yte,pred)[0]:+.4f}",flush=True)

    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    medrec={}
    for i in te:
        v=vis.get(i)
        if v is None or not np.isfinite(num(v)): continue
        try: row=key.loc[(i,float(v))]
        except KeyError: continue
        if getattr(row,"ndim",1)>1: row=row.iloc[0]
        medrec[i]={m:num(row.get(m)) for m in MEDS}
    def cov(names_,med=False):
        out=[]
        for c in names_:
            if c not in M.columns: continue
            v=np.array([num(M.at[i,c]) if i in M.index else np.nan for i in te])
            if np.isfinite(v).sum()<len(v)*0.5: continue
            v[~np.isfinite(v)]=np.nanmean(v); out.append(v)
        if med:
            for m in MEDS:
                v=np.array([medrec[i][m] if i in medrec else np.nan for i in te])
                if np.isfinite(v).sum()<len(v)*0.5: continue
                v[~np.isfinite(v)]=np.nanmean(v); out.append(v)
        return np.column_stack(out) if out else np.empty((len(te),0))
    health=["med_con_sum_bl","smoking_bl","ldai_bl","r_stroke_lv","age_bl","pmi"]; demo=["age_death","msex","educ"]
    curved=design+["tangles","amyloid","braaksc"]
    SETS={"none":([],False),"pathology_curved":(curved,False),"health":(health,False),
          "medication":([],True),"everything":(curved+health+demo,True)}
    out={}
    for name,(cs,mflag) in SETS.items():
        C=cov(cs,mflag)
        if name in ("pathology_curved","everything"):
            gp=cov(["gpath"])
            if gp.shape[1]: C=np.hstack([C,gp**2])
        r=partial_r(pred,yte,C if C.shape[1] else None)
        nr=np.array([partial_r(pred,rng.permutation(yte),C if C.shape[1] else None) for _ in range(N_NULL)])
        out[name]={"n_cov":int(C.shape[1]),"partial_r":round(r,4),"null_mean":round(float(nr.mean()),4),
                   "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                   "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
        o=out[name]
        print(f"  {name:18s} cov {o['n_cov']:3d} partial r {o['partial_r']:+.4f} null {o['null_mean']:+.4f} "
              f"z {o['z']:+.2f} p {o['p']:.4f}",flush=True)
    for cn in ("gpath","cogn_global"):
        v=np.array([num(M.at[i,cn]) if i in M.index else np.nan for i in te]); ok=np.isfinite(v)
        print(f"  held-out prediction vs {cn:12s} r {stats.pearsonr(pred[ok],v[ok])[0]:+.4f} "
              f"p {stats.pearsonr(pred[ok],v[ok])[1]:.4f} n {int(ok.sum())}",flush=True)
        out[f"pred_vs_{cn}"]=round(float(stats.pearsonr(pred[ok],v[ok])[0]),4)
    sv=np.array([medrec[i]["statin_rx"] if i in medrec else np.nan for i in te]); ok=np.isfinite(sv)
    print(f"  held-out prediction vs statin_rx  r {stats.pearsonr(pred[ok],sv[ok])[0]:+.4f} p {stats.pearsonr(pred[ok],sv[ok])[1]:.4f}",flush=True)
    print(f"  target vs statin_rx               r {stats.pearsonr(yte[ok],sv[ok])[0]:+.4f} p {stats.pearsonr(yte[ok],sv[ok])[1]:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/metabolon_attack.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/metabolon_attack.json")


if __name__ == "__main__":
    main()
