"""Prognostic pathway test at ~2x the n, by pooling in-cohort OUT-OF-FOLD with held-out predictions.

EXP-155 addendum 4 found a dissociation -- AMINO ACID metabolism carries the resilience RESIDUAL
(q 0.0112 in the main analysis) while XENOBIOTICS tracks the future decline SLOPE about equally on
both -- but nothing survived BH at n = 86, and I recorded that n as a TASK rather than a limit, with
two named ways to enlarge it. This is the first: use the in-cohort donors too.

HOW THE POOLING STAYS HONEST. A held-out donor's prediction comes from a model trained on all 253
in-cohort donors. An in-cohort donor's prediction must come from a model that never saw that donor,
so it is the OUT-OF-FOLD prediction across the project's own five folds. Both are therefore
predictions for unseen donors; they differ only in training-set size (253 against about 202), which
is stated because it makes the in-cohort predictions slightly weaker, not stronger. Nothing here
predicts a donor from a model that saw them.

The outcome is the endpoint-corrected slope (D530: final assessment dropped), which is what every
current decline figure uses.

BH across the pathways tested at each level. At the pooled n a moderate effect can clear where it
could not at 86, and a pathway that still fails is better bounded than before.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200; MIN_N=8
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
def bh(ps):
    ps=np.asarray(ps); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]): prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    ann=pd.read_excel(P/"DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",sheet_name="Chemical Annotation")
    ann["CHEM_ID"]=ann["CHEM_ID"].astype(str).str.strip()
    SUP=dict(zip(ann["CHEM_ID"],ann["SUPER_PATHWAY"].astype(str)))
    SUB=dict(zip(ann["CHEM_ID"],ann["SUB_PATHWAY"].astype(str)))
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
    okall=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
    ytr=np.array([tmap[i] for i in tr])
    # fold membership for the IN-COHORT donors, so their predictions are out-of-fold
    foldof={}
    for f,spec in enumerate(splits["folds"]):
        for s in spec["val"]: foldof[str(s)]=f
    tr_fold=np.array([foldof.get(i,-1) for i in tr])
    # endpoint-corrected slope
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    sl={}
    for i,g in lg[lg["ID"].isin(vis)].groupby("ID"):
        v=vis.get(i)
        if v is None or not np.isfinite(float(v)): continue
        a=g[g["fu_year"]>=float(v)].dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year").iloc[:-1]
        if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
        sl[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
    idx={c:j for j,c in enumerate(feat)}
    print(f"in-cohort {len(tr)} | held-out {len(te)} | with an endpoint-corrected slope: "
          f"in-cohort {sum(1 for i in tr if i in sl)}, held-out {sum(1 for i in te if i in sl)}",flush=True)
    for mapping,label in ((SUP,"SUPER_PATHWAY"),(SUB,"SUB_PATHWAY")):
        groups={}
        for c in feat:
            j=idx[c]
            if not okall[j]: continue
            k=mapping.get(str(c).strip())
            if k and k not in ("nan","None",""): groups.setdefault(k,[]).append(j)
        big={k:v for k,v in groups.items() if len(v)>=MIN_N}
        rows=[]
        for k,js in big.items():
            pooled={}
            pooled.update(dict(zip(te,fitpred(L1[:,js],ytr,L2[:,js]))))          # held-out
            for f in range(5):                                                   # in-cohort OOF
                m=tr_fold==f
                if m.sum()<3 or (~m).sum()<20: continue
                pooled.update(dict(zip([tr[q] for q in np.flatnonzero(m)],
                                       fitpred(L1[~m][:,js],ytr[~m],L1[m][:,js]))))
            sh=[i for i in pooled if i in sl]
            if len(sh)<40: continue
            x=np.array([pooled[i] for i in sh]); y=np.array([sl[i] for i in sh])
            tg=np.array([tmap[i] for i in sh])
            r=float(stats.pearsonr(x,y)[0])
  # ANALYTIC p (D566 sweep). The permuted p is floored at 1/(N_NULL+1) and ties there SET the
  # BH hit count, which distorted two registered results (D565, D566). The prediction is fixed
  # with respect to the held-out donors, so the held-out correlation is an ordinary Pearson
  # correlation and its analytic p has no floor. Permuted p kept alongside as a cross-check.
            nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
            rows.append({"pathway":k,"n_metab":len(js),"n":len(sh),
                         "r_residual":round(float(stats.pearsonr(x,tg)[0]),4),
                         "r_slope":round(r,4),
                         "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                         "p":float(stats.pearsonr(x,y)[1]),
                         "p_permuted_floored":round((int((nr>=r).sum())+1)/(N_NULL+1),5)})
        if not rows: continue
        q=bh([x["p"] for x in rows])
        for i2,x in enumerate(rows): x["q_BH"]=round(float(q[i2]),4); x["p"]=round(x["p"],4)
        rows.sort(key=lambda x:-x["z"])
        print(f"\n=== {label} vs FUTURE DECLINE, POOLED n={rows[0]['n']} (was 86) ===")
        print(f"{'pathway':40s} {'nm':>4s} {'r_resid':>8s} {'r_slope':>8s} {'z':>6s} {'q_BH':>7s}")
        for x in rows[:12]:
            star=" *" if x["q_BH"]<0.05 else ""
            print(f"{x['pathway'][:39]:40s} {x['n_metab']:4d} {x['r_residual']:+8.4f} {x['r_slope']:+8.4f} "
                  f"{x['z']:+6.2f} {x['q_BH']:7.4f}{star}")
        Path(f"outputs/canonical/modalities_snapshot/prognostic_pooled_{label.lower()}.json").write_text(json.dumps(rows,indent=2))
    print("\nwrote pooled prognostic pathway jsons")


if __name__ == "__main__":
    main()
