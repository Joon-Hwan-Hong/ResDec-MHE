"""Do the OTHER blood arms also predict subsequent decline? Plasma is the well-powered one.

The serum metabolome's resilience-trained predictor tracks future decline at r +0.2313 (p 0.0149,
n 125). Two questions follow, and both are cheap:

  * does the PLASMA proteome do it too? Its held-out set is 710 donors and its sample metadata
    carries its own `Visit` column, so it is far better powered than the serum arms for this.
  * does the serum LIPIDOME do it?

Each arm's predictor is the one already validated for the RESILIENCE RESIDUAL -- trained on that
arm's in-cohort donors, predicting its own held-out donors -- and is then correlated with the
donor's post-draw cognitive slope. No model is retrained on slope; EXP-154 showed that has no power.

The slope is computed from the visit the sample was DRAWN at, forward. For plasma that visit comes
from the SomaScan sample metadata's own `Visit` field; for the serum arms from the Serum450
biospecimen `visitNumber`. Both are stated because they are different sources and a silent mix would
misalign the follow-up window by whatever the two conventions differ by.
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
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    serum_visit=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
    plasma_visit=dict(zip(sm["projid"].astype(str),sm["Visit"]))
    def slopes(vismap):
        out={}
        for i,g in lg[lg["ID"].isin(vismap)].groupby("ID"):
            v=vismap.get(i)
            if v is None or not np.isfinite(float(v)): continue
            a=g[g["fu_year"]>=float(v)].dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year")
            # D530: the FINAL assessment is dropped. The residual target's outcome (cogn_global at
            # death) differs from that last visit by a mean of only 0.0235, so leaving it in makes the
            # target's own endpoint one of the points the slope is fitted through, and inflated
            # r(residual, slope) from +0.36 to +0.53 with no biology involved.
            a=a.iloc[:-1]
            if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
            out[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
        return out
    ARMS={}
    d=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",low_memory=False)
    d=d.merge(sm[["projid_visit","projid"]],on="projid_visit",how="inner"); d["ID"]=d["projid"].astype(str)
    dp=d[d["ID"].notna()].drop_duplicates("ID")           # dedupe FIRST, then index from the DEDUPED frame;
    ARMS["plasma"]=(dp.set_index(dp["ID"].astype(str)),False,plasma_visit)   # indexing from the pre-dedup frame is a length mismatch
    bk=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
    bk["ID"]=bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bkd=bk[bk["ID"].notna()].drop_duplicates("ID")
    ARMS["lipidome"]=(bkd.set_index(bkd["ID"].astype(str)),True,serum_visit)
    res={}
    for name,(frame,dolog,vismap) in ARMS.items():
        feat=[c for c in frame.select_dtypes(include=[np.number]).columns if c not in ("projid_visit","visit","Batch")]
        inside=[i for i in frame.index if i in coh]; outside=[i for i in frame.index if i not in coh]
        keep=inside+outside
        dd=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        dd=dd.loc[[x for x in keep if x in dd.index]].reset_index()
        d2,names=missingness_indicators(binarize_axes(dd,["dlbdx","hspath_typ"],missing="nan"),
                                        AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
        design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
        fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
        tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]; te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        R1=frame.loc[tr,feat].to_numpy(float); R2=frame.loc[te,feat].to_numpy(float)
        det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
        hm=np.empty(R1.shape[1])
        for j in range(R1.shape[1]):
            g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
        def prep(A):
            A=A.copy()
            for j in range(A.shape[1]):
                bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
                if bad.any(): A[bad,j]=hm[j]
            return np.log(A) if dolog else A
        L1,L2=prep(R1),prep(R2)
        ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
        pred=fitpred(L1[:,ok],np.array([tmap[i] for i in tr]),L2[:,ok])
        pm=dict(zip(te,pred)); sl=slopes(vismap)
        sh=[i for i in te if i in sl]
        if len(sh)<40:
            print(f"{name}: only {len(sh)} held-out donors have a slope, skipping",flush=True); continue
        x=np.array([pm[i] for i in sh]); y=np.array([sl[i] for i in sh]); tg=np.array([tmap[i] for i in sh])
        r=float(stats.pearsonr(x,y)[0])
        nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        res[name]={"n":len(sh),"r":round(r,4),"rho":round(float(stats.spearmanr(x,y)[0]),4),"z":round(z,3),
                   "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                   "residual_vs_slope_r":round(float(stats.pearsonr(tg,y)[0]),4)}
        print(f"{name:10s} n {len(sh):3d} | predictor vs DECLINE r {r:+.4f} z {z:+.2f} p {res[name]['p']:.4f}"
              f"  |  residual-vs-slope on these donors r {res[name]['residual_vs_slope_r']:+.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/all_arms_vs_decline.json").write_text(json.dumps(res,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/all_arms_vs_decline.json")


if __name__ == "__main__":
    main()
