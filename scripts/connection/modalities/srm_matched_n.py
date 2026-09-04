"""Is the TMT proteome's null about its FEATURE SET or about its TRAINING SIZE? Match n and see.

The targeted SRM panel reaches r +0.3158 held-out; the unbiased TMT discovery proteome reaches
+0.0988 (z +1.33, p 0.1343) with alpha pinned at the grid maximum. Two readings compete and they
imply opposite things about proteomics for this question:

  (a) PRIOR KNOWLEDGE WINS. A curated 67-protein panel concentrates the signal that 4,647 unbiased
      proteins dilute, so discovery proteomics is the wrong instrument here.
  (b) IT IS JUST n. SRM trains on 487 donors with 67 features (p/n = 0.14); TMT trains on 188 with
      4,647 (p/n = 24.7). That is a 180-fold difference in the ratio that governs ridge behaviour,
      and alpha pinning at the maximum is exactly what an over-parameterised fit does.

THE TEST. Re-run the SRM arm with its training set SUBSAMPLED to 188 donors, matching TMT exactly,
repeated over REPEATS random draws so the answer is not one lucky subsample. The held-out set is left
untouched, so only the training size changes.

    if SRM at n=188 still reaches ~+0.3     -> reading (a): the feature set is what matters
    if SRM at n=188 collapses toward +0.1   -> reading (b): TMT's null is a power artifact and says
                                               nothing about discovery proteomics

This is the cheap measurement that separates two explanations before either is quoted, which is what
the standing instruction asks for.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); REPEATS=25; MATCH_N=188
META_COLS={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
           "isControl","sample.type","Unnamed: 0","Replicate.Name"}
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
    return Ridge(alpha=ba).fit(a_,ytr-ymu).predict(b_)+ymu,ba
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    d=pd.read_csv(D/"srm_data_1226.txt",sep="\t",low_memory=False)
    d=d[d["isControl"]!=True].copy()
    d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
    feat=[c for c in d.columns if c not in META_COLS]
    X=d[feat].apply(pd.to_numeric,errors="coerce")
    inside=[i for i in d.index if i in coh]; outside=[i for i in d.index if i not in coh]
    keep=inside+outside
    m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    R1=X.loc[tr].to_numpy(float); R2=X.loc[te].to_numpy(float)
    mu=np.nanmean(R1,axis=0)
    for A in (R1,R2):
        bad=np.where(~np.isfinite(A))
        if bad[0].size: A[bad]=np.take(mu,bad[1])
    ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
    R1,R2=R1[:,ok],R2[:,ok]
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    p_full,a_full=fitpred(R1,ytr,R2)
    r_full=float(stats.pearsonr(yte,p_full)[0])
    print(f"SRM full: train {len(tr)} feats {R1.shape[1]} -> held-out r {r_full:+.4f} (alpha {a_full:.4g})",flush=True)
    rs=[]
    for k in range(REPEATS):
        sel=rng.choice(len(tr),size=MATCH_N,replace=False)
        p,_=fitpred(R1[sel],ytr[sel],R2)
        rs.append(float(stats.pearsonr(yte,p)[0]))
    rs=np.array(rs)
    print(f"SRM subsampled to n_train={MATCH_N}, {REPEATS} draws:",flush=True)
    print(f"   mean r {rs.mean():+.4f}  sd {rs.std(ddof=1):.4f}  min {rs.min():+.4f}  max {rs.max():+.4f}",flush=True)
    print(f"\n   TMT at n_train=188, 4,647 proteins: r +0.0988 (z +1.33, p 0.1343)",flush=True)
    print(f"   SRM at n_train=188,    67 proteins: r {rs.mean():+.4f}",flush=True)
    verdict=("FEATURE SET -- SRM holds up at matched n, so TMT's null is not merely power"
             if rs.mean()>0.25 else
             "PARTLY POWER -- SRM also degrades at n=188, so TMT's null is not clean evidence against discovery proteomics")
    print(f"   => {verdict}",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_matched_n.json").write_text(json.dumps(
        {"srm_full_r":round(r_full,4),"n_train_full":len(tr),"match_n":MATCH_N,"repeats":REPEATS,
         "srm_matched_mean_r":round(float(rs.mean()),4),"srm_matched_sd":round(float(rs.std(ddof=1)),4),
         "srm_matched_min":round(float(rs.min()),4),"srm_matched_max":round(float(rs.max()),4),
         "tmt_r":0.0988},indent=2))


if __name__ == "__main__":
    main()
