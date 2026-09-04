"""Re-attack the two key arms on CORRECTED features: serum metabolome and plasma proteome.

D518 and D519 attacked the lipidome and D518's pathology test was run on RAW peak areas for the
metabolome. EXP-151/152 changed the features under all of them, so those attacks no longer bound the
numbers now being quoted. And the plasma arm is a NEW finding (EXP-152) that has never been attacked
at all: its previous status was "fails the resilience residual", so nobody stress-tested a positive.

Both arms, held-out donors only, each conditioning set with its own 200-draw permuted null:

    none                the raw held-out association
    pathology_curved    the full residualisation design PLUS gpath^2, tangles, amyloid, braaksc --
                        the terms a LINEAR residualisation on pathology cannot absorb. This is the
                        one that matters, because the target is cognition minus a linear pathology fit
    health              med_con_sum_bl, smoking, late-life activity, stroke, age at baseline, pmi
    demographics        age at death, sex, education, APOE e4 count
    everything          all of the above together

Plus the two direct checks that need no partialling and that settled statins for the lipidome:
does the predictor read gpath, and does it read raw cognition. A confound has to move BOTH the
predictor-to-confound link and the confound-to-target link; one alone cannot generate an association.

The plasma arm has 710 held-out donors, so unlike the lipidome at n=155 it can afford the
fully-saturated adjustment without the degrees of freedom collapsing.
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
    return Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu

def partial_r(x,y,C):
    if C is None or C.shape[1]==0: return float(stats.pearsonr(x,y)[0])
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def load(name):
    if name=="metabolon":
        d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
        bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
        s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
        d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i); log=True
    else:
        d=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",low_memory=False)
        sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
        d=d.merge(sm[["projid_visit","projid"]],on="projid_visit",how="inner"); d["ID"]=d["projid"].astype(str); log=False
    d=d[d["ID"].notna()].drop_duplicates("ID")
    feat=[c for c in d.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch","projid_visit")]
    return d.set_index(d["ID"].astype(str)), feat, log

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    out={}
    for name in ("metabolon","somascan"):
        frame,feat,dolog=load(name)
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
        RAWtr=frame.loc[tr,feat].to_numpy(float); RAWte=frame.loc[te,feat].to_numpy(float)
        detect=np.array([np.mean(np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)) for j in range(RAWtr.shape[1])])
        hm=np.empty(RAWtr.shape[1])
        for j in range(RAWtr.shape[1]):
            g=RAWtr[:,j][np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
        def prep(X):
            X=X.copy()
            for j in range(X.shape[1]):
                bad=(~np.isfinite(X[:,j]))|(X[:,j]<=0)
                if bad.any(): X[bad,j]=hm[j]
            return np.log(X) if dolog else X
        Ltr,Lte=prep(RAWtr),prep(RAWte)
        ok=np.isfinite(Ltr).all(0)&(detect>=MIN_DETECT)&(Ltr.std(0)>=MIN_SD)
        ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
        pred=fitpred(Ltr[:,ok],ytr,Lte[:,ok])
        print(f"\n=== {name}: held-out {len(te)}, feats {int(ok.sum())}, raw r "
              f"{stats.pearsonr(yte,pred)[0]:+.4f} ===",flush=True)
        def cov(cs):
            o=[]
            for c in cs:
                if c not in M.columns: continue
                v=np.array([num(M.at[i,c]) if i in M.index else np.nan for i in te])
                if np.isfinite(v).sum()<len(v)*0.5: continue
                v[~np.isfinite(v)]=np.nanmean(v); o.append(v)
            return np.column_stack(o) if o else np.empty((len(te),0))
        health=["med_con_sum_bl","smoking_bl","ldai_bl","r_stroke_lv","age_bl","pmi"]
        demo=["age_death","msex","educ"]
        e4=np.array([str(M.at[i,"apoe_genotype"]).count("4") if i in M.index and "apoe_genotype" in M.columns
                     and pd.notna(M.at[i,"apoe_genotype"]) else np.nan for i in te])
        curved=design+["tangles","amyloid","braaksc"]
        SETS={"none":[], "pathology_curved":curved, "health":health, "demographics":demo,
              "everything":curved+health+demo}
        rec={}
        for nm,cs in SETS.items():
            C=cov(cs)
            if nm in ("pathology_curved","everything"):
                gp=cov(["gpath"])
                if gp.shape[1]: C=np.hstack([C,gp**2])
            if nm in ("demographics","everything") and np.isfinite(e4).sum()>len(te)*0.5:
                ee=e4.copy(); ee[~np.isfinite(ee)]=np.nanmean(ee); C=np.hstack([C,ee.reshape(-1,1)])
            r=partial_r(pred,yte,C if C.shape[1] else None)
            nr=np.array([partial_r(pred,rng.permutation(yte),C if C.shape[1] else None) for _ in range(N_NULL)])
            rec[nm]={"n_cov":int(C.shape[1]),"partial_r":round(r,4),
                     "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                     "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
            print(f"  {nm:18s} cov {rec[nm]['n_cov']:3d}  partial r {rec[nm]['partial_r']:+.4f}  "
                  f"z {rec[nm]['z']:+.2f}  p {rec[nm]['p']:.4f}",flush=True)
        for cn in ("gpath","cogn_global"):
            v=np.array([num(M.at[i,cn]) if i in M.index else np.nan for i in te]); o=np.isfinite(v)
            rr,pp=stats.pearsonr(pred[o],v[o])
            print(f"  predictor vs {cn:12s} r {rr:+.4f}  p {pp:.4g}  n {int(o.sum())}",flush=True)
            rec[f"pred_vs_{cn}"]={"r":round(float(rr),4),"p":float(pp),"n":int(o.sum())}
        out[name]=rec
    Path("outputs/canonical/modalities_snapshot/attack_corrected.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/attack_corrected.json")


if __name__ == "__main__":
    main()
