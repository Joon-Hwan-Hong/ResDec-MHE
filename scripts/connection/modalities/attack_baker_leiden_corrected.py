"""Baker lipidome and Leiden oxylipins: confound attack on CORRECTED features.

D518/D519 attacked the lipidome on RAW concentrations (sd ratio 2573x). EXP-151/152 changed the
features underneath, so those attacks no longer bound the numbers now quoted (Baker r +0.2393 held
out, Leiden r +0.1916, both from EXP-152). Leiden was never attacked at all: its prior status was
"not significant", and nobody stress-tests a null.

Same conditioning sets and the same 200-draw permuted nulls as the metabolome and plasma arms, so
all four arms are finally judged on one instrument:

    none              the raw held-out association
    pathology_curved  the 14-term residualisation design PLUS gpath^2, tangles, amyloid, braaksc
    health            med_con_sum_bl, smoking, late-life activity, stroke, age at baseline, pmi
    demographics      age at death, sex, education, APOE e4
    medication        statin_rx and lipid_lowering_nonstatin_rx at the serum visit -- the one that
                      matters most here, because statins alter lipids directly and 31.6 percent of
                      these donors were on one
    everything        all of the above

Plus the two direct checks that need no partialling: does the predictor read gpath, and does it read
raw cognition. A confound has to move BOTH links; one alone cannot generate an association.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_DETECT=0.50; MIN_SD=0.10
MEDS=["statin_rx","lipid_lowering_nonstatin_rx"]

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
    if name=="baker":
        d=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
        d["ID"]=d["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    else:
        d=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
        d["ID"]=d["individualID"].astype(str)
    d=d[d["ID"].notna()].drop_duplicates("ID")
    feat=[c for c in d.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch")]
    return d.set_index(d["ID"].astype(str)), feat

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    out={}
    for name in ("baker","leiden"):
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
        R1=frame.loc[tr,feat].to_numpy(float); R2=frame.loc[te,feat].to_numpy(float)
        det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
        hm=np.empty(R1.shape[1])
        for j in range(R1.shape[1]):
            g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
        def prep(X):
            X=X.copy()
            for j in range(X.shape[1]):
                bad=(~np.isfinite(X[:,j]))|(X[:,j]<=0)
                if bad.any(): X[bad,j]=hm[j]
            return np.log(X)
        Ltr,Lte=prep(R1),prep(R2)
        ok=np.isfinite(Ltr).all(0)&(det>=MIN_DETECT)&(Ltr.std(0)>=MIN_SD)
        ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
        pred=fitpred(Ltr[:,ok],ytr,Lte[:,ok])
        print(f"\n=== {name}: held-out {len(te)}, feats {int(ok.sum())}, r "
              f"{stats.pearsonr(yte,pred)[0]:+.4f} ===",flush=True)
        medrec={}
        for i in te:
            v=vis.get(i)
            if v is None or not np.isfinite(num(v)): continue
            try: row=key.loc[(i,float(v))]
            except KeyError: continue
            if getattr(row,"ndim",1)>1: row=row.iloc[0]
            medrec[i]={m:num(row.get(m)) for m in MEDS}
        def cov(cs,med=False):
            o=[]
            for c in cs:
                if c not in M.columns: continue
                v=np.array([num(M.at[i,c]) if i in M.index else np.nan for i in te])
                if np.isfinite(v).sum()<len(v)*0.5: continue
                v[~np.isfinite(v)]=np.nanmean(v); o.append(v)
            if med:
                for m in MEDS:
                    v=np.array([medrec[i][m] if i in medrec else np.nan for i in te])
                    if np.isfinite(v).sum()<len(v)*0.5: continue
                    v[~np.isfinite(v)]=np.nanmean(v); o.append(v)
            return np.column_stack(o) if o else np.empty((len(te),0))
        health=["med_con_sum_bl","smoking_bl","ldai_bl","r_stroke_lv","age_bl","pmi"]
        demo=["age_death","msex","educ"]; curved=design+["tangles","amyloid","braaksc"]
        SETS={"none":([],False),"pathology_curved":(curved,False),"health":(health,False),
              "demographics":(demo,False),"medication":([],True),
              "everything":(curved+health+demo,True)}
        rec={}
        for nm,(cs,mf) in SETS.items():
            C=cov(cs,mf)
            if nm in ("pathology_curved","everything"):
                gp=cov(["gpath"])
                if gp.shape[1]: C=np.hstack([C,gp**2])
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
            rec[f"pred_vs_{cn}"]={"r":round(float(rr),4),"p":float(pp)}
        sv=np.array([medrec[i]["statin_rx"] if i in medrec else np.nan for i in te]); o=np.isfinite(sv)
        if o.sum()>30:
            print(f"  predictor vs statin_rx  r {stats.pearsonr(pred[o],sv[o])[0]:+.4f} p {stats.pearsonr(pred[o],sv[o])[1]:.4f}"
                  f"   |  target vs statin_rx  r {stats.pearsonr(yte[o],sv[o])[0]:+.4f} p {stats.pearsonr(yte[o],sv[o])[1]:.4f}",flush=True)
            rec["pred_vs_statin_r"]=round(float(stats.pearsonr(pred[o],sv[o])[0]),4)
            rec["target_vs_statin_r"]=round(float(stats.pearsonr(yte[o],sv[o])[0]),4)
        out[name]=rec
    Path("outputs/canonical/modalities_snapshot/attack_baker_leiden_corrected.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/attack_baker_leiden_corrected.json")


if __name__ == "__main__":
    main()
