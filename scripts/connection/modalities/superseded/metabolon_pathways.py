"""SUPERSEDED 2026-08-19 (EXP-160/D542) -- DO NOT REUSE.
This script carries the IMPUTATION LEAK: prep()/build() computed each feature's half-minimum
from whatever matrix it was handed, so held-out NaNs were imputed with HELD-OUT minima.
Its outputs are superseded by the leakage-free runs:
  metabolon_final.py     -> serum_heldout_corrected.py   (canonical held-out figures)
  metabolon_pathways.py  -> metabolon_pathways_v2.py     (canonical pathway figures)
Kept only so the registered history can be reproduced exactly.
"""

"""WHICH metabolic pathways carry the held-out resilience signal?

The whole-panel arm: 1,767 metabolites, trained on 253 in-cohort donors, one prediction of the 194
donors outside the 516 -- r +0.3306, R2 +0.0429, z +4.59, surviving 30-covariate adjustment
(+0.2745, z +3.44), reading cognition (r +0.3124) and not neuropathology (r -0.0106).

"A serum metabolome predicts resilience" is not yet biology. WHICH pathways is.

DESIGN, deliberately identical to the whole-panel test so the numbers are comparable: for each
Metabolon SUPER_PATHWAY, then each SUB_PATHWAY with at least MIN_N members, ridge over THAT pathway
alone, alpha by inner 5-fold CV on the 253 training donors, one prediction of the 194 held out, 200
permuted draws. Benjamini-Hochberg across all pathways tested at each level, q printed beside p.

WHY SUPER_PATHWAY FIRST. There are about nine of them, so the multiplicity is tractable and a
survivor means something. SUB_PATHWAY is far finer and is reported as a lead list only.

WHAT THIS CANNOT SETTLE, stated up front so the output is not over-read: metabolite pathways are
correlated with one another and with overall metabolic state, so a pathway that scores is not
thereby the causal carrier. This yields a ranked shortlist with effect sizes, not an attribution.
The lipidome's equivalent analysis produced NO class surviving correction (min q 0.229), which is
the outcome to expect if signal is distributed rather than localised.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_N=8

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
    for rank,i in enumerate(o[::-1]):
        prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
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
    sup=dict(zip(ann["CHEM_ID"],ann["SUPER_PATHWAY"].astype(str)))
    sub=dict(zip(ann["CHEM_ID"],ann["SUB_PATHWAY"].astype(str)))
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID")
    mb=mb.set_index(mb["ID"].astype(str))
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
    def imp(X):
        X=X.copy()
        for j in range(X.shape[1]):
            c=X[:,j]; bad=~np.isfinite(c)
            if bad.any():
                g=c[np.isfinite(c)]; c[bad]=(g.min()/2.0) if g.size else 0.0
        return X
    mapped=sum(1 for c in feat if str(c).strip() in sup)
    print(f"train {len(tr)} | held-out {len(te)} | {len(feat)} metabolites, {mapped} annotated",flush=True)

    for level,mapping,label in ((0,sup,"SUPER_PATHWAY"),(1,sub,"SUB_PATHWAY")):
        groups={}
        for c in feat:
            k=mapping.get(str(c).strip())
            if k and k not in ("nan","None",""): groups.setdefault(k,[]).append(c)
        big={k:v for k,v in groups.items() if len(v)>=MIN_N}
        rows=[]
        for k,cols in big.items():
            Xtr=imp(mb.loc[tr,cols].to_numpy(float)); Xte=imp(mb.loc[te,cols].to_numpy(float))
            g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(Xtr.std(0)>0)
            if g.sum()<3: continue
            p=fitpred(Xtr[:,g],ytr,Xte[:,g])
            r=float(stats.pearsonr(yte,p)[0])
  # ANALYTIC p (D566 sweep). The permuted p is floored at 1/(N_NULL+1) and ties there SET the
  # BH hit count, which distorted two registered results (D565, D566). The prediction is fixed
  # with respect to the held-out donors, so the held-out correlation is an ordinary Pearson
  # correlation and its analytic p has no floor. Permuted p kept alongside as a cross-check.
            nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
            rows.append({"pathway":k,"n":int(g.sum()),"r":round(r,4),
                         "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                         "p":float(stats.pearsonr(yte,p)[1]),
                         "p_permuted_floored":round((int((nr>=r).sum())+1)/(N_NULL+1),5)})
        if not rows: continue
        q=bh([d["p"] for d in rows])
        for i,d in enumerate(rows): d["q_BH"]=round(float(q[i]),4); d["p"]=round(d["p"],4)
        rows.sort(key=lambda d:-d["z"])
        print(f"\n=== {label} ({len(rows)} tested, >= {MIN_N} metabolites) ===",flush=True)
        print(f"{'pathway':44s} {'n':>4s} {'r':>8s} {'z':>7s} {'p':>7s} {'q_BH':>7s}")
        for d in rows[:18]:
            print(f"{d['pathway'][:43]:44s} {d['n']:4d} {d['r']:+8.4f} {d['z']:+7.2f} {d['p']:7.4f} {d['q_BH']:7.4f}")
        Path(f"outputs/canonical/modalities_snapshot/metabolon_{label.lower()}.json").write_text(json.dumps(rows,indent=2))
    print("\nwrote pathway jsons")
main()
