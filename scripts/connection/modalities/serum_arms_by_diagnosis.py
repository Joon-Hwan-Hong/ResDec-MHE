"""LIPIDOME / OXYLIPIN version of EXP-158: do the other two serum arms reach the cognitively normal?\n\nBoth are RAW (EXP-152 scale audit: sd ratios 2573x and 3696x, Leiden with exact zeros), so the\nbelow-detection half-min then log then training-only QC pipeline applies, exactly as in their\nheld-out arms. Selected by the ARM env var so both run through identical code.

This is where a real clinical test would be deployed. A marker that only separates people who are
already impaired is a staging tool; a marker that works in the cognitively normal is a screening
tool, and only the second escapes the programme's original problem.

The held-out metabolome donors are stratified by their DIAGNOSIS AT THE DRAW VISIT (`dcfdx_lv` in the
RADC longitudinal table at the serum visit): 1 = no cognitive impairment, 2/3 = MCI, 4+ = dementia.
The predictor is unchanged -- trained once on the in-cohort donors against the resilience residual,
never refitted per stratum, because refitting inside a stratum would make each subgroup a different
model and destroy the comparison.

WHAT WOULD MAKE THIS UNINTERPRETABLE, and it is checked rather than assumed: if the resilience
residual has almost no variance among the cognitively normal, then no marker can correlate with it
there and a null would be about the target, not the blood. The residual's SD is therefore printed per
stratum beside every correlation.

Permuted null within each stratum, so the comparison instrument does not change with n.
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
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    ARM=os.environ.get("ARM","baker")
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    if ARM=="baker":
        mb=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
        mb["ID"]=mb["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    else:
        mb=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
        mb["ID"]=mb["individualID"].astype(str)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch")]
    inside=[i for i in mb.index if i in coh]; outside=[i for i in mb.index if i not in coh]
    keep=inside+outside
    d=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in keep if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]; te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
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
    pred=fitpred(L1[:,ok],np.array([tmap[i] for i in tr]),L2[:,ok]); pm=dict(zip(te,pred))
    # diagnosis AT THE DRAW VISIT
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    dx={}
    for i in te:
        v=vis.get(i)
        if v is None or not np.isfinite(num(v)): continue
        try: row=key.loc[(i,float(v))]
        except KeyError: continue
        if getattr(row,"ndim",1)>1: row=row.iloc[0]
        dx[i]=num(row.get("dcfdx"))
    STRATA={"cognitively NORMAL (dcfdx 1)":lambda v: v==1,
            "MCI (dcfdx 2-3)":lambda v: v in (2,3),
            "dementia (dcfdx >=4)":lambda v: v>=4}
    out={}
    print(f"held-out {len(te)} | with a diagnosis at the draw visit {len(dx)}\n",flush=True)
    for label,f in STRATA.items():
        sub=[i for i in te if i in dx and np.isfinite(dx[i]) and f(dx[i])]
        if len(sub)<25:
            print(f"  {label:30s} n {len(sub):3d} -- too few, skipped",flush=True); continue
        x=np.array([pm[i] for i in sub]); y=np.array([tmap[i] for i in sub])
        r=float(stats.pearsonr(x,y)[0])
        nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        out[label]={"n":len(sub),"r":round(r,4),"z":round(z,3),
                    "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                    "target_sd":round(float(y.std(ddof=1)),4)}
        a=out[label]
        print(f"  {label:30s} n {a['n']:3d}  r {a['r']:+.4f}  z {a['z']:+.2f}  p {a['p']:.4f}"
              f"   | residual SD in this stratum {a['target_sd']:.4f}",flush=True)
    allx=np.array([pm[i] for i in te]); ally=np.array([tmap[i] for i in te])
    print(f"\n  (all held-out, for reference)      n {len(te)}  r {stats.pearsonr(allx,ally)[0]:+.4f}"
          f"   | residual SD {ally.std(ddof=1):.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/serum_by_diagnosis_ARM.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_by_diagnosis_ARM.json")


if __name__ == "__main__":
    main()
