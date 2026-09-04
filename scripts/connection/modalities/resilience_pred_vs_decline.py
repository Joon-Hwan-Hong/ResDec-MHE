"""Does the RESILIENCE-trained serum predictor carry prognostic signal for future decline?

The slope-trained arm was a clean null (held-out r -0.1173, z -1.45, p 0.9154, n 125; alpha pinned
at the grid maximum, so the inner CV found nothing in training either). But that arm trained on a
NOISY outcome -- a per-donor OLS slope over a median of 3 visits -- and a weak model of a noisy
target is the least powerful configuration available.

The resilience-trained model is the strong one (held-out r +0.3897, z +5.52). If the resilience axis
carries any prognostic information, that predictor should track subsequent decline even though it
never saw a slope. This asks exactly that, on the held-out donors who have both, and it separates
"the serum has no prognostic signal" from "training on a 3-visit slope has no power".

Also reported: whether the resilience RESIDUAL ITSELF tracks decline slope. If the project's own
estimand does not predict decline, then no marker of it can, and the null is a property of the
TARGET rather than of blood.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200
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
    inside=[i for i in mb.index if i in coh]; outside=[i for i in mb.index if i not in coh]
    keep=inside+outside
    d=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in keep if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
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
    pred=fitpred(L1[:,ok],np.array([tmap[i] for i in tr]),L2[:,ok])
    predmap=dict(zip(te,pred))
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    slope={}
    for i,g in lg[lg["ID"].isin(vis)].groupby("ID"):
        v=vis.get(i)
        if v is None or not np.isfinite(float(v)): continue
        a=g[g["fu_year"]>=float(v)].dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year")
        a=a.iloc[:-1]   # D530: drop the final assessment; it is effectively the target's own endpoint
        if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
        slope[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
    sh=[i for i in te if i in slope]
    x=np.array([predmap[i] for i in sh]); y=np.array([slope[i] for i in sh]); tgt=np.array([tmap[i] for i in sh])
    r=float(stats.pearsonr(x,y)[0])
    nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
    z=float((r-nr.mean())/nr.std(ddof=1))
    out={"n":len(sh),"pred_vs_slope_r":round(r,4),
         "pred_vs_slope_rho":round(float(stats.spearmanr(x,y)[0]),4),
         "z":round(z,3),"p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
         "pred_vs_residual_r":round(float(stats.pearsonr(x,tgt)[0]),4),
         "residual_vs_slope_r":round(float(stats.pearsonr(tgt,y)[0]),4),
         "residual_vs_slope_p":float(stats.pearsonr(tgt,y)[1])}
    print(json.dumps(out,indent=2))
    print(f"\nheld-out donors with predictor AND slope: {len(sh)}")
    print(f"  resilience-trained predictor vs DECLINE SLOPE : r {r:+.4f} z {z:+.2f} p {out['p']:.4f}")
    print(f"  same predictor vs the RESILIENCE RESIDUAL     : r {out['pred_vs_residual_r']:+.4f}  (sanity)")
    print(f"  the RESIDUAL TARGET itself vs decline slope   : r {out['residual_vs_slope_r']:+.4f} p {out['residual_vs_slope_p']:.4g}")
    Path("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json").write_text(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
