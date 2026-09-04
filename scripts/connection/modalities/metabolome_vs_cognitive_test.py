"""THE clinical benchmark: does the serum metabolome beat a simple cognitive test?

This is the number the whole blood programme turns on and it has not been run for the metabolome.

EXP-148 ran it for PLASMA and the answer was brutal: cognition measured at the draw visit reached
r +0.4496 against the resilience residual, while the 7,289-analyte proteomic panel reached +0.1242. A
pencil-and-paper test beat the assay by a factor of three. If the same holds for the serum metabolome
then "an ante-mortem blood test predicts resilience" is true and clinically pointless, because the
cheaper measurement already in every clinic does better.

FOUR ARMS on the SAME held-out donors, so the comparison is exact:

    metabolome        1,565 metabolites
    cognition_at_draw ONE feature: cogn_global at the serum visit
    demographics      age at draw, sex, education, APOE e4 count
    all_three         everything together

Every arm is trained on the same in-cohort donors and predicts the same held-out donors through the
same ridge, so the only thing that differs is what the model is allowed to see.

THE DECISIVE QUANTITY IS NOT WHICH ARM WINS. It is whether the metabolome ADDS to the cognitive test,
because a marker that merely re-measures cognition is redundant no matter how well it scores, while a
marker that adds to it is worth something even if it scores lower on its own. That is a partial
correlation of the metabolome prediction with the target GIVEN cognition at draw, with its own
permuted null.

The cognitive score comes from the SomaScan sample metadata for plasma donors and from the RADC
per-visit table at the serum visit for the metabolome donors, because the Serum450 release carries no
cognitive score of its own. Which source supplies each number is printed.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200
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
def partial_r(x,y,C):
    C=np.asarray(C).reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    # cognition AT THE SERUM VISIT, from the RADC per-visit table
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    cog={}; age={}
    for i in mb.index:
        v=vis.get(i)
        if v is None or not np.isfinite(num(v)): continue
        try: row=key.loc[(i,float(v))]
        except KeyError: continue
        if getattr(row,"ndim",1)>1: row=row.iloc[0]
        c=num(row.get("cogn_global")); a=num(row.get("age_at_visit"))
        if np.isfinite(c): cog[i]=c
        if np.isfinite(a): age[i]=a
    print(f"cognition at the serum visit available for {len(cog)} of {len(mb)} donors "
          f"(source: RADC per-visit table at visitNumber)",flush=True)
    inside=[i for i in mb.index if i in coh]; outside=[i for i in mb.index if i not in coh]
    keep=inside+outside
    d=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in keep if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    # RESTRICT to donors with BOTH a metabolome and a cognitive score, so all arms share donors exactly
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i]) and i in cog]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i]) and i in cog]
    print(f"train {len(tr)} | held out {len(te)}  (both a metabolome AND a cognitive score)",flush=True)
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    R1=mb.loc[tr,feat].to_numpy(float); R2=mb.loc[te,feat].to_numpy(float)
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
    def col(ids,f): 
        v=np.array([f(i) for i in ids],dtype=float)
        v[~np.isfinite(v)]=np.nanmean(v); return v
    e4=lambda i: (str(int(num(M.at[i,"apoe_genotype"]))).count("4")
                  if (i in M.index and np.isfinite(num(M.at[i,"apoe_genotype"]))) else np.nan)
    COG1=col(tr,lambda i: cog.get(i,np.nan)).reshape(-1,1); COG2=col(te,lambda i: cog.get(i,np.nan)).reshape(-1,1)
    DEM1=np.column_stack([col(tr,lambda i: age.get(i,np.nan)),col(tr,lambda i: num(M.at[i,"msex"]) if i in M.index else np.nan),
                          col(tr,lambda i: num(M.at[i,"educ"]) if i in M.index else np.nan),col(tr,e4)])
    DEM2=np.column_stack([col(te,lambda i: age.get(i,np.nan)),col(te,lambda i: num(M.at[i,"msex"]) if i in M.index else np.nan),
                          col(te,lambda i: num(M.at[i,"educ"]) if i in M.index else np.nan),col(te,e4)])
    ARMS={"metabolome_1565":(L1[:,ok],L2[:,ok]),
          "cognition_at_draw_1":(COG1,COG2),
          "demographics_4":(DEM1,DEM2),
          "all_three":(np.hstack([L1[:,ok],COG1,DEM1]),np.hstack([L2[:,ok],COG2,DEM2]))}
    out={"n_train":len(tr),"n_heldout":len(te),"arms":{}}
    preds={}
    for nm,(A,Bm) in ARMS.items():
        p=fitpred(A,ytr,Bm); preds[nm]=p
        r=float(stats.pearsonr(yte,p)[0])
        r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        out["arms"][nm]={"n_feat":int(A.shape[1]),"r":round(r,4),"r2":round(r2,4),
                         "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                         "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
        a=out["arms"][nm]
        print(f"  {nm:22s} feats {a['n_feat']:5d}  r {a['r']:+.4f}  R2 {a['r2']:+.4f}  z {a['z']:+.2f}  p {a['p']:.4f}",flush=True)
    a=partial_r(preds["metabolome_1565"],yte,preds["cognition_at_draw_1"].reshape(-1,1))
    na=np.array([partial_r(preds["metabolome_1565"],rng.permutation(yte),preds["cognition_at_draw_1"].reshape(-1,1)) for _ in range(N_NULL)])
    b=partial_r(preds["cognition_at_draw_1"],yte,preds["metabolome_1565"].reshape(-1,1))
    nb=np.array([partial_r(preds["cognition_at_draw_1"],rng.permutation(yte),preds["metabolome_1565"].reshape(-1,1)) for _ in range(N_NULL)])
    out["metabolome_given_cognition"]={"partial_r":round(a,4),"z":round(float((a-na.mean())/na.std(ddof=1)),3),
                                       "p":round((int((na>=a).sum())+1)/(N_NULL+1),4)}
    out["cognition_given_metabolome"]={"partial_r":round(b,4),"z":round(float((b-nb.mean())/nb.std(ddof=1)),3),
                                       "p":round((int((nb>=b).sum())+1)/(N_NULL+1),4)}
    print(f"\n  METABOLOME GIVEN COGNITION : partial r {out['metabolome_given_cognition']['partial_r']:+.4f} "
          f"z {out['metabolome_given_cognition']['z']:+.2f} p {out['metabolome_given_cognition']['p']:.4f}",flush=True)
    print(f"  COGNITION GIVEN METABOLOME : partial r {out['cognition_given_metabolome']['partial_r']:+.4f} "
          f"z {out['cognition_given_metabolome']['z']:+.2f} p {out['cognition_given_metabolome']['p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/metabolome_vs_cognitive_test.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/metabolome_vs_cognitive_test.json")


if __name__ == "__main__":
    main()
