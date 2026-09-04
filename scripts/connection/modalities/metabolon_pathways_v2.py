"""Pathway analysis RE-RUN through the corrected pipeline (log + training-only QC).

The first pathway run used RAW peak areas, which the calibration diagnosis showed to be unstable.
Its conclusion (Amino Acid survives BH, q 0.0149, beating the whole panel) therefore has to be
re-established on the corrected features or withdrawn. Everything else is unchanged: train on the
253 in-cohort donors, one prediction of the 194 held out, 200 permuted draws, BH across the
pathways tested at each level.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_N=8; MIN_DETECT=0.50; MIN_SD=0.10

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

def bh(ps):
    ps=np.asarray(ps); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]): prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    ann=pd.read_excel(P/"DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",
                      sheet_name="Chemical Annotation")
    ann["CHEM_ID"]=ann["CHEM_ID"].astype(str).str.strip()
    SUP=dict(zip(ann["CHEM_ID"],ann["SUPER_PATHWAY"].astype(str)))
    SUB=dict(zip(ann["CHEM_ID"],ann["SUB_PATHWAY"].astype(str)))
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    inside=[i for i in mb.index if i in coh]; outside=[i for i in mb.index if i not in coh]
    keep=inside+outside
    df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df=df.loc[[d for d in keep if d in df.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    RAWtr=mb.loc[tr,feat].to_numpy(float); RAWte=mb.loc[te,feat].to_numpy(float)
    detect=np.isfinite(RAWtr).mean(0)
    # LEAKAGE FIX (2026-08-19). The previous form called prep() separately on the training and
    # held-out matrices, and computed each feature's half-minimum from WHATEVER MATRIX IT WAS GIVEN,
    # so held-out NaNs were imputed with held-out minima -- test-set information entering the
    # features. The half-min is now computed ONCE from the TRAINING donors and applied unchanged to
    # both, which is what every other arm in EXP-152 already did. Measured effect on the headline:
    # r +0.3878 (leaky) against +0.3897 (clean), so the leakage was mildly DEGRADING, not inflating.
    _hm=np.empty(RAWtr.shape[1])
    for _j in range(RAWtr.shape[1]):
        _g=RAWtr[:,_j][np.isfinite(RAWtr[:,_j])]
        _hm[_j]=(_g.min()/2.0) if _g.size else 1.0
    def prep(X):
        X=X.copy()
        for j in range(X.shape[1]):
            bad=~np.isfinite(X[:,j])
            if bad.any(): X[bad,j]=_hm[j]
        return np.log(np.clip(X,1.0,None))
    Ltr,Lte=prep(RAWtr),prep(RAWte)
    ok=np.isfinite(Ltr).all(0)&(detect>=MIN_DETECT)&(Ltr.std(0)>=MIN_SD)
    print(f"train {len(tr)} held-out {len(te)} | metabolites passing training-only QC: {int(ok.sum())} of {len(feat)}",flush=True)
    idxmap={c:j for j,c in enumerate(feat)}
    for mapping,label in ((SUP,"SUPER_PATHWAY"),(SUB,"SUB_PATHWAY")):
        groups={}
        for c in feat:
            j=idxmap[c]
            if not ok[j]: continue
            k=mapping.get(str(c).strip())
            if k and k not in ("nan","None",""): groups.setdefault(k,[]).append(j)
        big={k:v for k,v in groups.items() if len(v)>=MIN_N}
        rows=[]
        for k,js in big.items():
            p=fitpred(Ltr[:,js],ytr,Lte[:,js])
            r,p_analytic=stats.pearsonr(yte,p); r=float(r)
            r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
            nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
            p_perm=(int((nr>=r).sum())+1)/(N_NULL+1)
            # ANALYTIC p, FOR THE SAME REASON AS THE SRM SCAN (D565). With N_NULL=200 the permuted p
            # cannot fall below 1/201 = 0.004975, and the original run had FOUR super-pathways tied at
            # exactly that floor, which is what produced their shared q of 0.0112 (0.004975 * 9/4).
            # The registered reading "amino-acid metabolism survives BH" was therefore never separated
            # from Xenobiotics, Carbohydrate and Cofactors, which tie it. The prediction is fixed with
            # respect to the held-out donors, so the held-out correlation is an ordinary Pearson
            # correlation and the analytic p has no floor.
            rows.append({"pathway":k,"n":len(js),"r":round(r,4),"r2":round(r2,4),
                         "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                         "p":float(p_analytic),"p_permuted_floored":round(p_perm,5)})
        if not rows: continue
        q=bh([d["p"] for d in rows])
        for i,d in enumerate(rows): d["q_BH"]=round(float(q[i]),4); d["p"]=round(d["p"],4)
        rows.sort(key=lambda d:-d["z"])
        print(f"\n=== {label} ({len(rows)} tested) ===")
        print(f"{'pathway':44s} {'n':>4s} {'r':>8s} {'R2':>8s} {'z':>7s} {'q_BH':>7s}")
        for d in rows[:14]:
            print(f"{d['pathway'][:43]:44s} {d['n']:4d} {d['r']:+8.4f} {d['r2']:+8.4f} {d['z']:+7.2f} {d['q_BH']:7.4f}")
        Path(f"outputs/canonical/modalities_snapshot/metabolon_{label.lower()}_v2.json").write_text(json.dumps(rows,indent=2))
    print("\nwrote v2 pathway jsons")


if __name__ == "__main__":
    main()
