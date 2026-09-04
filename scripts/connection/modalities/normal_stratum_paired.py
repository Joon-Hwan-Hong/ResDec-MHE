"""Paired test in the cognitively-normal stratum: metabolome vs oxylipins on the SAME 92 donors.

The three serum arms' normal strata are PERFECTLY NESTED -- metabolome 93 contains oxylipins 92
contains lipidome 74, at 100 percent overlap -- because all three are the same Serum450 draw measured
on three platforms. So the comparison between them is not confounded by sampling at all, which is
rare enough to be worth the formal test rather than a table of separate p-values.

Two correlations measured on the same people against the same outcome are DEPENDENT, so the
instrument is Williams's t for dependent correlations sharing one variable, which needs r(A,y),
r(B,y) AND r(A,B). Comparing two confidence intervals would be the wrong test and far too
conservative.

Each arm's predictor is the one already validated for the resilience residual -- trained on that
arm's own in-cohort donors, applied once to its own held-out donors -- and only then restricted to
the normal stratum. Restricting after fitting is essential; refitting inside the stratum would make
each arm a different, much weaker model.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29)
def num(x):
    try: return float(x)
    except Exception: return np.nan
def fitpred(Xtr,ytr,Xte):
    mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1.0
    a_,b_=(Xtr-mu)/sd,(Xte-mu)/sd; ymu=ytr.mean()
    inner=list(KFold(5,shuffle=True,random_state=42).split(a_))
    ba,bs_=ALPHAS[0],np.inf
    for al in ALPHAS:
        s=0.0
        for itr,iva in inner:
            m=Ridge(alpha=al).fit(a_[itr],ytr[itr]-ytr[itr].mean())
            s+=float(((m.predict(a_[iva])+ytr[itr].mean()-ytr[iva])**2).sum())
        if s<bs_: bs_,ba=s,al
    return Ridge(alpha=ba).fit(a_,ytr-ymu).predict(b_)+ymu
def williams_t(r_jk,r_jh,r_kh,n):
    R=1-r_jk**2-r_jh**2-r_kh**2+2*r_jk*r_jh*r_kh
    num_=(r_jk-r_jh)*np.sqrt((n-1)*(1+r_kh))
    den=np.sqrt(2*((n-1)/(n-3))*R+(((r_jk+r_jh)/2)**2)*((1-r_kh)**3))
    t=num_/den
    return float(t),int(n-3),float(2*stats.t.sf(abs(t),n-3))
def arm(name,md,coh):
    if name=="metabolome":
        d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
        bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
        s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
        d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    else:
        d=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
        d["ID"]=d["individualID"].astype(str)
    d=d[d["ID"].notna()].drop_duplicates("ID"); d=d.set_index(d["ID"].astype(str))
    feat=[c for c in d.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch")]
    inside=[i for i in d.index if i in coh]; outside=[i for i in d.index if i not in coh]
    keep=inside+outside
    m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]; te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    R1=d.loc[tr,feat].to_numpy(float); R2=d.loc[te,feat].to_numpy(float)
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
    def prep(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)
    L1,L2=prep(R1),prep(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
    return dict(zip(te,fitpred(L1[:,ok],np.array([tmap[i] for i in tr]),L2[:,ok]))),tmap
def main():
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    pm,tm=arm("metabolome",md,coh); po,to=arm("oxylipins",md,coh)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    key=lg.set_index(["ID","fu_year"]).sort_index()
    sh=[]
    for i in set(pm)&set(po):
        v=vis.get(i)
        if v is None or not np.isfinite(num(v)): continue
        try: row=key.loc[(i,float(v))]
        except KeyError: continue
        if getattr(row,"ndim",1)>1: row=row.iloc[0]
        if pd.notna(row.get("dcfdx")) and float(row.get("dcfdx"))==1: sh.append(i)
    sh=sorted(sh)
    y=np.array([tm[i] for i in sh]); a=np.array([pm[i] for i in sh]); b=np.array([po[i] for i in sh])
    ra=float(stats.pearsonr(y,a)[0]); rb=float(stats.pearsonr(y,b)[0]); rab=float(stats.pearsonr(a,b)[0])
    print(f"COGNITIVELY NORMAL, both arms, SAME {len(sh)} donors (one serum draw, two platforms):")
    print(f"  metabolome vs residual : r {ra:+.4f}")
    print(f"  oxylipins  vs residual : r {rb:+.4f}")
    print(f"  the two predictions    : r {rab:+.4f}")
    t,dfree,p=williams_t(ra,rb,rab,len(sh))
    print(f"\n  Williams t (metabolome minus oxylipins, dependent): t {t:+.3f}, df {dfree}, p {p:.4f}")
    print(f"  => {'SEPARATED' if p<0.05 else 'NOT separated at n=%d' % len(sh)}")
    Path("outputs/canonical/modalities_snapshot/normal_stratum_paired.json").write_text(json.dumps(
        {"n":len(sh),"r_metabolome":round(ra,4),"r_oxylipins":round(rb,4),
         "r_between":round(rab,4),"williams_t":round(t,3),"df":dfree,"p":round(p,4)},indent=2))


if __name__ == "__main__":
    main()
