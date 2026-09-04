"""WHICH lipid classes carry the held-out resilience signal? Same design, one class at a time.

The whole-panel result: trained on the 214 in-cohort Baker donors, a single prediction of the 155
donors outside the 516 gives r +0.2001, R2 +0.0371, against a null of +0.0047 +/- 0.0836
(z +2.34, 2/200 draws, p 0.0149). That says a serum lipidome carries resilience signal. It does not
say WHICH lipids, and "which" is the part a biologist or a clinician can act on.

DESIGN, deliberately identical to the whole-panel test so the numbers are comparable: for each lipid
class with at least MIN_LIPIDS members, ridge over THAT CLASS ONLY, alpha by inner 5-fold CV on the
214 training donors alone, scaling on those 214 alone, one prediction of the 155 held-out donors,
scored against a 200-draw permuted null of the held-out target.

MULTIPLICITY IS REAL HERE and is corrected rather than mentioned. About 20 classes clear the size
threshold, so Benjamini-Hochberg is applied across all classes tested and the q-value is printed
beside every p. A class list read off uncorrected p-values would be a ranking of noise.

WHAT THIS CANNOT SETTLE. Lipid classes are correlated with each other and with total lipid load, so
a class that scores well is not thereby the CAUSAL carrier; it may be reading the same latent factor
as its neighbours. The honest output is a shortlist with effect sizes, not an attribution.
"""
from __future__ import annotations
import json, os
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_LIPIDS=8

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

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    bk=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
    bk["ROSMAP_IndividualID"]=bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bk=bk[bk["ROSMAP_IndividualID"].notna()].drop_duplicates("ROSMAP_IndividualID")
    dic=pd.read_csv(B/"serum_lipidomics_baker/ROSMAP_BAKER_LIPIDOMICS_SERUM450_DATA DICTIONARY_2026_05_01(JY).csv",low_memory=False)
    dic.columns=[c.strip() for c in dic.columns]
    dic["Lipid Name"]=dic["Lipid Name"].astype(str).str.strip()
    dic["Lipid Class"]=dic["Lipid Class"].astype(str).str.strip()
    name2cls=dict(zip(dic["Lipid Name"],dic["Lipid Class"]))
    inside=[d for d in bk["ROSMAP_IndividualID"] if d in set(coh)]
    outside=[d for d in bk["ROSMAP_IndividualID"] if d not in set(coh)]

    keep=inside+outside
    df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df=df.loc[[d for d in keep if d in df.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    bk=bk.set_index(bk["ROSMAP_IndividualID"].astype(str))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    lipnum=[c for c in bk.select_dtypes(include=[np.number]).columns]
    classes={}
    for c in lipnum:
        cl=name2cls.get(str(c).strip())
        if cl and cl!="nan": classes.setdefault(cl,[]).append(c)
    big={k:v for k,v in classes.items() if len(v)>=MIN_LIPIDS}
    print(f"train {len(tr)} | held-out {len(te)} | {len(lipnum)} lipids, {len(classes)} classes, "
          f"{len(big)} with >= {MIN_LIPIDS}",flush=True)

    rows=[]
    for cl,cols in sorted(big.items(), key=lambda kv:-len(kv[1])):
        R1=bk.loc[tr,cols].to_numpy(float); R2=bk.loc[te,cols].to_numpy(float)
        # EXP-151/152: Baker ships RAW concentrations (sd ratio 2573x). Same correction as every
        # other blood arm: below-detection half-min from TRAINING donors, log, training-only QC.
        det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
        hm=np.empty(R1.shape[1])
        for j in range(R1.shape[1]):
            gg=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(gg.min()/2.0) if gg.size else 1.0
        def _p(X):
            X=X.copy()
            for j in range(X.shape[1]):
                bad=(~np.isfinite(X[:,j]))|(X[:,j]<=0)
                if bad.any(): X[bad,j]=hm[j]
            return np.log(X)
        Xtr,Xte=_p(R1),_p(R2)
        g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(det>=0.50)&(Xtr.std(0)>=0.10)
        if g.sum()<3: continue
        p=fitpred(Xtr[:,g],ytr,Xte[:,g])
        r=float(stats.pearsonr(yte,p)[0])
  # ANALYTIC p (D566 sweep). The permuted p is floored at 1/(N_NULL+1) and ties there SET the
  # BH hit count, which distorted two registered results (D565, D566). The prediction is fixed
  # with respect to the held-out donors, so the held-out correlation is an ordinary Pearson
  # correlation and its analytic p has no floor. Permuted p kept alongside as a cross-check.
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        rows.append({"lipid_class":cl,"n_lipids":int(g.sum()),"r":round(r,4),
                     "null_mean":round(float(nr.mean()),4),
                     "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                     "p":float(stats.pearsonr(yte,p)[1]),
                     "p_permuted_floored":round((int((nr>=r).sum())+1)/(N_NULL+1),5)})
    rows.sort(key=lambda d:-d["z"])
    ps=np.array([d["p"] for d in rows]); order=np.argsort(ps); m=len(ps)
    q=np.empty(m); prev=1.0
    for rank,i in enumerate(order[::-1]):
        prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    for i,d in enumerate(rows): d["q_BH"]=round(float(q[i]),4); d["p"]=round(d["p"],4)
    print(f"\n{'class':12s} {'n':>4s} {'r':>8s} {'null':>8s} {'z':>7s} {'p':>7s} {'q_BH':>7s}")
    for d in rows:
        print(f"{d['lipid_class']:12s} {d['n_lipids']:4d} {d['r']:+8.4f} {d['null_mean']:+8.4f} "
              f"{d['z']:+7.2f} {d['p']:7.4f} {d['q_BH']:7.4f}")
    Path("outputs/canonical/modalities_snapshot/baker_lipid_classes.json").write_text(json.dumps(rows,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/baker_lipid_classes.json")


if __name__ == "__main__":
    main()
