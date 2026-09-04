"""The clinical benchmark applied to the BRAIN side: does the SRM panel beat a cognitive test?

EXP-167 ran this for the serum metabolome and the answer reframed the whole blood programme: one
cognitive score at the draw visit reaches r +0.5048 against the metabolome's +0.3523, but the
metabolome still ADDS to it (partial r +0.1762, p 0.0050).

The brain arms have never faced the same benchmark, and they should, for two reasons. First, fairness:
if a cognitive test beats blood it very likely beats brain too, and a programme that reports the
brain model's +0.16846 without that comparison is quoting an unbenchmarked number. Second, the brain
side is where the project's own model lives, so "what does the tissue add over a bedside test" is the
question the model exists to answer.

THE COGNITIVE SCORE FOR BRAIN DONORS IS NOT THE SAME QUANTITY, and that must be said rather than
glossed. Brain tissue is taken at death, so there is no draw visit. The comparison uses `dcfdx` and
`cogn_global` at the visit CLOSEST TO 3 YEARS BEFORE DEATH -- the same construction EXP-163 adopted
after showing that a diagnosis taken AT death selects on the target's own outcome and inverts the
answer. So this asks "does the panel beat a cognitive test taken three years before death", which is
the clinically meaningful framing and the one comparable to the blood arms' 2.53-2.96 year intervals.

FOUR ARMS on the same held-out donors: SRM panel, the cognitive score alone, demographics, and all
three. Then the partial correlation that actually decides it -- does the panel add to the test.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"; DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; GAP=3.0
META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
      "isControl","sample.type","Unnamed: 0","Replicate.Name"}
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
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    adeath={str(i):num(a) for i,a in zip(clin["individualID"].astype(str),clin["age_death"])}
    # cognition at the visit CLOSEST to GAP years before death (EXP-163 construction)
    cog={}; agev={}; gaps=[]
    for i,g in lg.groupby("ID"):
        dd=adeath.get(i)
        if dd is None or not np.isfinite(dd): continue
        g=g.dropna(subset=["cogn_global","age_at_visit"])
        if g.empty: continue
        gp=(dd-g["age_at_visit"].map(num)).to_numpy(float)
        k=np.nanargmin(np.abs(gp-GAP))
        if not np.isfinite(gp[k]) or gp[k]<1.0: continue
        cog[i]=num(g["cogn_global"].to_numpy()[k]); agev[i]=num(g["age_at_visit"].to_numpy()[k]); gaps.append(gp[k])
    print(f"cognitive score taken a median {np.median(gaps):.2f} y before death "
          f"(IQR {np.percentile(gaps,25):.2f}-{np.percentile(gaps,75):.2f}) for {len(cog)} donors",flush=True)
    d=pd.read_csv(D/"srm_data_1226.txt",sep="\t",low_memory=False)
    d=d[d["isControl"]!=True].copy()
    d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
    feat=[c for c in d.columns if c not in META]
    inside=[i for i in d.index if i in coh]; outside=[i for i in d.index if i not in coh]
    keep=inside+outside
    m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i]) and i in cog and np.isfinite(cog[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i]) and i in cog and np.isfinite(cog[i])]
    print(f"train {len(tr)} | held out {len(te)}  (SRM AND a pre-death cognitive score)",flush=True)
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    R1=d.loc[tr,feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    R2=d.loc[te,feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    mu=np.nanmean(R1,axis=0)
    for A in (R1,R2):
        bad=np.where(~np.isfinite(A))
        if bad[0].size: A[bad]=np.take(mu,bad[1])
    ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
    def col(ids,f):
        v=np.array([f(i) for i in ids],dtype=float); v[~np.isfinite(v)]=np.nanmean(v); return v
    e4=lambda i:(str(int(num(M.at[i,"apoe_genotype"]))).count("4")
                 if (i in M.index and np.isfinite(num(M.at[i,"apoe_genotype"]))) else np.nan)
    C1=col(tr,lambda i:cog.get(i,np.nan)).reshape(-1,1); C2=col(te,lambda i:cog.get(i,np.nan)).reshape(-1,1)
    D1=np.column_stack([col(tr,lambda i:agev.get(i,np.nan)),col(tr,lambda i:num(M.at[i,"msex"]) if i in M.index else np.nan),
                        col(tr,lambda i:num(M.at[i,"educ"]) if i in M.index else np.nan),col(tr,e4)])
    D2=np.column_stack([col(te,lambda i:agev.get(i,np.nan)),col(te,lambda i:num(M.at[i,"msex"]) if i in M.index else np.nan),
                        col(te,lambda i:num(M.at[i,"educ"]) if i in M.index else np.nan),col(te,e4)])
    ARMS={"srm_panel":(R1[:,ok],R2[:,ok]),"cognition_3y_pre_death_1":(C1,C2),
          "demographics_4":(D1,D2),"all_three":(np.hstack([R1[:,ok],C1,D1]),np.hstack([R2[:,ok],C2,D2]))}
    out={"n_train":len(tr),"n_heldout":len(te),"gap_years_median":round(float(np.median(gaps)),2),"arms":{}}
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
        print(f"  {nm:26s} feats {a['n_feat']:4d}  r {a['r']:+.4f}  R2 {a['r2']:+.4f}  z {a['z']:+.2f}  p {a['p']:.4f}",flush=True)
    for nm,x,C in (("srm_given_cognition",preds["srm_panel"],preds["cognition_3y_pre_death_1"]),
                   ("cognition_given_srm",preds["cognition_3y_pre_death_1"],preds["srm_panel"])):
        a=partial_r(x,yte,C.reshape(-1,1))
        na=np.array([partial_r(x,rng.permutation(yte),C.reshape(-1,1)) for _ in range(N_NULL)])
        out[nm]={"partial_r":round(a,4),"z":round(float((a-na.mean())/na.std(ddof=1)),3),
                 "p":round((int((na>=a).sum())+1)/(N_NULL+1),4)}
        o=out[nm]
        print(f"  {nm:26s} partial r {o['partial_r']:+.4f}  z {o['z']:+.2f}  p {o['p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_vs_cognitive_test.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/srm_vs_cognitive_test.json")


if __name__ == "__main__":
    main()
