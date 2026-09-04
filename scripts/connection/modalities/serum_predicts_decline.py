"""PROSPECTIVE arm: does the serum metabolome predict SUBSEQUENT cognitive decline?

Everything in EXP-148 to EXP-153 predicts a POST-MORTEM residual -- cognition at death minus a
pathology fit. That is the project's estimand, but no clinician can act on it, and a blood marker
that only makes sense once the brain is on a slide has not escaped the programme's original problem.

THIS IS THE CLINICALLY MEANINGFUL VERSION OF THE SAME QUESTION. Serum drawn at ROSMAP visit V, and
the outcome is the donor's own rate of cognitive change over the visits that FOLLOW. Both quantities
exist in living people. 288 of the 448 Serum450 donors have at least 3 cognitive assessments at or
after their draw (median 3, IQR 2-4, max 21), so a per-donor slope is estimable.

OUTCOME: per-donor OLS slope of `cogn_global` on `age_at_visit`, from the draw visit onward, over
donors with >= MIN_VISITS assessments. Negative = decline. Slope on AGE and not on visit index,
because visit spacing is not exactly annual and an index would silently rescale the outcome per
donor.

THE CONTROL THAT MATTERS, and it is pre-specified: BASELINE COGNITION AT THE DRAW. Someone already
impaired declines differently from someone intact -- floor effects, regression to the mean, and
survivorship all act through it. An arm that predicts slope only because it reads baseline is not a
prognostic marker. So every result is reported both raw and conditioned on cognition at draw.

DESIGN otherwise identical to the held-out arms: train on the in-cohort donors, ONE prediction of
the donors outside the 516, below-detection half-min then log then training-only QC, ridge with
inner-CV alpha, 200 permuted draws.

A REAL SELECTION EFFECT, stated not discovered: requiring >= 3 post-draw visits selects donors who
SURVIVED and stayed in follow-up. Fast decliners and early deaths are under-represented, which
biases toward the null for a decline marker rather than toward a false positive.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_DETECT=0.50; MIN_SD=0.10; MIN_VISITS=3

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
    return Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu, best_a

def partial_r(x,y,C):
    if C is None: return float(stats.pearsonr(x,y)[0])
    C=np.asarray(C).reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def main():
    rng=np.random.default_rng(SEED)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None)
    lg=lg[lg["ID"].notna()]
    P=B/"serum_metabolomics_metabolon"
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    slope={}; base={}; nvis={}
    for i,g in lg[lg["ID"].isin(vis)].groupby("ID"):
        v=vis.get(i)
        if v is None or not np.isfinite(float(v)): continue
        a=g[(g["fu_year"]>=float(v))].dropna(subset=["cogn_global","age_at_visit"])
        if len(a)<MIN_VISITS: continue
        x=a["age_at_visit"].to_numpy(float); y=a["cogn_global"].to_numpy(float)
        if np.ptp(x)<1.0: continue
        slope[i]=float(np.polyfit(x,y,1)[0]); nvis[i]=len(a)
        base[i]=float(a.sort_values("fu_year")["cogn_global"].iloc[0])
    print(f"donors with an estimable post-draw slope (>= {MIN_VISITS} visits, >=1y span): {len(slope)}",flush=True)
    sl=np.array(list(slope.values()))
    print(f"  slope (cogn_global per year): median {np.median(sl):+.4f}  IQR {np.percentile(sl,25):+.4f} to "
          f"{np.percentile(sl,75):+.4f}  | declining (<0): {int((sl<0).sum())} of {len(sl)}",flush=True)
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    have=[i for i in mb.index if i in slope]
    tr=[i for i in have if i in coh]; te=[i for i in have if i not in coh]
    print(f"  with serum AND a slope: {len(have)}  -> train (in 516) {len(tr)} | HELD OUT {len(te)}",flush=True)
    if len(te)<40: raise SystemExit("held-out set too small")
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
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=MIN_DETECT)&(L1.std(0)>=MIN_SD)
    ytr=np.array([slope[i] for i in tr]); yte=np.array([slope[i] for i in te])
    p,alpha=fitpred(L1[:,ok],ytr,L2[:,ok])
    r=float(stats.pearsonr(yte,p)[0]); rho=float(stats.spearmanr(yte,p)[0])
    nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
    z=float((r-nr.mean())/nr.std(ddof=1))
    bte=np.array([base[i] for i in te]); nte=np.array([float(nvis[i]) for i in te])
    r_b=partial_r(p,yte,np.column_stack([bte]))
    r_bn=partial_r(p,yte,np.column_stack([bte,nte]))
    print(f"\nPROSPECTIVE held-out (alpha {alpha:.4g}, n {len(te)}, feats {int(ok.sum())}):",flush=True)
    print(f"  serum vs SUBSEQUENT decline slope : r {r:+.4f}  rho {rho:+.4f}  "
          f"null {nr.mean():+.4f}+/-{nr.std(ddof=1):.4f}  z {z:+.2f}  p {(int((nr>=r).sum())+1)/(N_NULL+1):.4f}",flush=True)
    print(f"  conditioned on cognition AT DRAW  : partial r {r_b:+.4f}",flush=True)
    print(f"  + also on number of follow-ups    : partial r {r_bn:+.4f}",flush=True)
    print(f"  (for reference) baseline cognition vs slope: r {stats.pearsonr(bte,yte)[0]:+.4f} "
          f"p {stats.pearsonr(bte,yte)[1]:.4g}",flush=True)
    Path("outputs/canonical/modalities_snapshot/serum_predicts_decline.json").write_text(json.dumps({
        "n_train":len(tr),"n_heldout":len(te),"n_feat":int(ok.sum()),"min_visits":MIN_VISITS,
        "r":round(r,4),"spearman":round(rho,4),"z":round(z,3),
        "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
        "partial_r_given_baseline":round(r_b,4),
        "partial_r_given_baseline_and_nvisits":round(r_bn,4),
        "baseline_vs_slope_r":round(float(stats.pearsonr(bte,yte)[0]),4)},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_predicts_decline.json")


if __name__ == "__main__":
    main()
