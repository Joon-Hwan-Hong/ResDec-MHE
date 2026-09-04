"""Do the two brain proteomics assays carry NON-OVERLAPPING resilience signal? Matched donors.

EXP-166 left a specific implication untested. The SRM panel's proteins carry signal when measured by
SRM (+0.2597 at matched n) and nothing when measured by TMT (+0.0232); yet the TMT proteome as a whole
reaches +0.1843. That says TMT's signal is in the ~8,700 proteins the SRM panel does NOT contain, and
if so the two assays should be partly ADDITIVE rather than redundant.

THE TEST IS UNUSUALLY CLEAN because every one of the 400 TMT donors also has SRM. Both arms train on
the SAME 188 in-cohort donors and predict the SAME 212 held-out donors, so the partial correlations
are not confounded by differing samples, differing training sizes, or differing folds -- the only thing
that differs is the assay.

Reported both ways, because "A adds to B" and "B adds to A" answer different questions and a reader
needs both to see whether either is subsumed.

TMT is run with NO absolute variance filter (EXP-166/D551: an absolute log-sd cut is meaningless on
ratio-compressed reporter intensities and monotonically destroys the signal). SRM is run as always,
with no log, since that release is already log-scale and centred.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200
META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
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
    return Ridge(alpha=ba).fit(a_,ytr-ymu).predict(b_)+ymu
def partial_r(x,y,C):
    C=np.asarray(C).reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])
def norm(k):
    mm=re.match(r"^b0*(\d+)\.(.+)$",str(k)); return f"b{int(mm.group(1))}.{mm.group(2)}" if mm else str(k)
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    # TMT donor set defines the shared cohort
    tm=pd.read_csv(B/"brain_proteomics_tmt/C1.median_polish_corrected_relative_reporter_abundance-8817x400.csv",low_memory=False)
    sm=pd.read_csv(B/"brain_proteomics_tmt/rosmap_50batch_specimen_metadata_for_batch_correction.csv",low_memory=False)
    ch2id={norm(k):str(v) for k,v in zip(sm["batch.channel"],sm["IndividualID"])}
    tcols=[c for c in tm.columns[1:] if ch2id.get(norm(c),"nan") not in ("nan","None","")]
    tids=[ch2id[norm(c)] for c in tcols]
    TM=pd.DataFrame(tm[tcols].to_numpy(float).T,index=tids)
    sr=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
    sr=sr[sr["isControl"]!=True].copy()
    sr["ID"]=sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr=sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    srm_cols=[c for c in sr.columns if c not in META]
    shared=[i for i in TM.index if i in sr.index]
    inside=[i for i in shared if i in coh]; outside=[i for i in shared if i not in coh]
    print(f"donors with BOTH assays: {len(shared)} | train {len(inside)} | held out {len(outside)}",flush=True)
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
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    # SRM: already log-scale, mean-impute from training
    R1=sr.loc[tr,srm_cols].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    R2=sr.loc[te,srm_cols].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    mu=np.nanmean(R1,axis=0)
    for A in (R1,R2):
        bad=np.where(~np.isfinite(A))
        if bad[0].size: A[bad]=np.take(mu,bad[1])
    ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
    p_srm=fitpred(R1[:,ok],ytr,R2[:,ok])
    # TMT: linear -> log, half-min from training, NO absolute variance filter (EXP-166)
    T1=TM.loc[tr].to_numpy(float); T2=TM.loc[te].to_numpy(float)
    det=np.array([np.mean(np.isfinite(T1[:,j])&(T1[:,j]>0)) for j in range(T1.shape[1])])
    hm=np.empty(T1.shape[1])
    for j in range(T1.shape[1]):
        g=T1[:,j][np.isfinite(T1[:,j])&(T1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def prep(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)
    L1,L2=prep(T1),prep(T2)
    okt=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>0)
    p_tmt=fitpred(L1[:,okt],ytr,L2[:,okt])
    rs=float(stats.pearsonr(yte,p_srm)[0]); rt=float(stats.pearsonr(yte,p_tmt)[0])
    rb=float(stats.pearsonr(p_srm,p_tmt)[0])
    print(f"  SRM feats {int(ok.sum())} -> r {rs:+.4f} | TMT feats {int(okt.sum())} -> r {rt:+.4f} | between {rb:+.4f}",flush=True)
    out={"n_train":len(tr),"n_heldout":len(te),"srm_r":round(rs,4),"tmt_r":round(rt,4),
         "between":round(rb,4),"srm_feats":int(ok.sum()),"tmt_feats":int(okt.sum())}
    for nm,x,C in (("tmt_given_srm",p_tmt,p_srm),("srm_given_tmt",p_srm,p_tmt)):
        a=partial_r(x,yte,C.reshape(-1,1))
        na=np.array([partial_r(x,rng.permutation(yte),C.reshape(-1,1)) for _ in range(N_NULL)])
        out[nm]={"partial_r":round(a,4),"z":round(float((a-na.mean())/na.std(ddof=1)),3),
                 "p":round((int((na>=a).sum())+1)/(N_NULL+1),4)}
        o=out[nm]
        print(f"  {nm:16s} partial r {o['partial_r']:+.4f}  z {o['z']:+.2f}  p {o['p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_tmt_additivity.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/srm_tmt_additivity.json")


if __name__ == "__main__":
    main()
