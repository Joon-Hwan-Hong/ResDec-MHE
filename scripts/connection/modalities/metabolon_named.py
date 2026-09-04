"""NAME the metabolites: rank on the training donors, TEST on the held-out ones.

Amino-acid metabolism survives BH correction as the carrier of the held-out serum resilience signal
(r +0.3486, z +4.65, q 0.0149, on 237 of 1,778 metabolites, beating the whole panel's +0.3306). The
remaining question a biologist would ask is WHICH MOLECULES.

WHY A TWO-STAGE DESIGN AND NOT 1,778 TESTS IN THE VALIDATION SET. Screening every metabolite in the
held-out data and correcting afterwards spends all the multiplicity budget on molecules the training
data already said were uninteresting. Instead:

    STAGE 1, DISCOVERY, on the 253 in-cohort training donors ONLY: rank every metabolite by the
             absolute Spearman correlation with the resilience target. The held-out donors are not
             touched, so nothing about them informs the selection.
    STAGE 2, VALIDATION, on the 194 held-out donors: test ONLY the top TOP_K, Benjamini-Hochberg
             across those TOP_K alone.

Spearman for the ranking because metabolite distributions are skewed and heavy-tailed even after
peak-area scaling, and a single outlier can manufacture a Pearson ranking.

The direction is reported with every hit: a POSITIVE r means more of the metabolite goes with MORE
resilience (better cognition than the pathology predicts). Direction is the part that makes a
metabolite a candidate for anything, and it is the part a magnitude ranking throws away.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
TOP_K=30

def bh(ps):
    ps=np.asarray(ps); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]):
        prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q

def main():
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    ann=pd.read_excel(P/"DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",
                      sheet_name="Chemical Annotation")
    ann["CHEM_ID"]=ann["CHEM_ID"].astype(str).str.strip()
    NAME=dict(zip(ann["CHEM_ID"],ann["CHEMICAL_NAME"].astype(str)))
    SUB=dict(zip(ann["CHEM_ID"],ann["SUB_PATHWAY"].astype(str)))
    SUP=dict(zip(ann["CHEM_ID"],ann["SUPER_PATHWAY"].astype(str)))
    HMDB=dict(zip(ann["CHEM_ID"],ann.get("HMDB",pd.Series([""]*len(ann))).astype(str)))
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
    # EXP-151: peak areas are RAW. zeros/NaN are BELOW DETECTION -> half-min from TRAINING donors,
    # then log, then QC on TRAINING donors only. Spearman is rank-based so the log cannot change the
    # STAGE 1 ranking; it matters for QC and for parity with every other corrected arm.
    detect=np.array([np.mean(np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)) for j in range(RAWtr.shape[1])])
    hm=np.empty(RAWtr.shape[1])
    for j in range(RAWtr.shape[1]):
        g=RAWtr[:,j][np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
    def _prep(X):
        X=X.copy()
        for j in range(X.shape[1]):
            bad=(~np.isfinite(X[:,j]))|(X[:,j]<=0)
            if bad.any(): X[bad,j]=hm[j]
        return np.log(X)
    Xtr,Xte=_prep(RAWtr),_prep(RAWte)
    QC=np.isfinite(Xtr).all(0)&(detect>=0.50)&(Xtr.std(0)>=0.10)
    Xtr[:,~QC]=np.nan; Xte[:,~QC]=np.nan     # QC-failed metabolites are excluded from STAGE 1
    print(f"STAGE 1 discovery on {len(tr)} training donors, {int(QC.sum())} of {len(feat)} "
          f"metabolites passing training-only QC (EXP-151 pipeline)",flush=True)
    disc=[]
    for j,c in enumerate(feat):
        v=Xtr[:,j]; ok=np.isfinite(v)
        if ok.sum()<len(v)*0.5 or np.nanstd(v[ok])==0: continue
        rho=float(stats.spearmanr(v[ok],ytr[ok])[0])
        if np.isfinite(rho): disc.append((abs(rho),j,c,rho,int(ok.sum())))
    disc.sort(reverse=True)
    top=disc[:TOP_K]
    print(f"   top |rho| in training: {top[0][0]:.4f} .. {top[-1][0]:.4f}",flush=True)
    print(f"\nSTAGE 2 validation on {len(te)} HELD-OUT donors, testing only those {TOP_K}",flush=True)
    rows=[]
    for _,j,c,rho_tr,ntr in top:
        v=Xte[:,j]; ok=np.isfinite(v)
        if ok.sum()<30: continue
        rho,p=stats.spearmanr(v[ok],yte[ok])
        key=str(c).strip()
        rows.append({"chem_id":key,"name":NAME.get(key,"?"),"super":SUP.get(key,"?"),
                     "sub":SUB.get(key,"?"),"hmdb":HMDB.get(key,""),
                     "rho_train":round(rho_tr,4),"n_train":ntr,
                     "rho_heldout":round(float(rho),4),"n_heldout":int(ok.sum()),
                     "p_heldout":float(p)})
    q=bh([r["p_heldout"] for r in rows])
    for i,r in enumerate(rows): r["q_BH"]=round(float(q[i]),4); r["p_heldout"]=round(r["p_heldout"],5)
    rows.sort(key=lambda r:r["p_heldout"])
    print(f"\n{'metabolite':42s} {'sub-pathway':30s} {'rho_tr':>7s} {'rho_ho':>7s} {'p_ho':>8s} {'q':>7s}")
    nsig=0
    for r in rows:
        star=" *" if r["q_BH"]<0.05 else ""
        if r["q_BH"]<0.05: nsig+=1
        print(f"{r['name'][:41]:42s} {r['sub'][:29]:30s} {r['rho_train']:+7.3f} {r['rho_heldout']:+7.3f} "
              f"{r['p_heldout']:8.5f} {r['q_BH']:7.4f}{star}")
    print(f"\n{nsig} of {len(rows)} replicate at q_BH < 0.05 in the held-out donors")
    same=sum(1 for r in rows if np.sign(r['rho_train'])==np.sign(r['rho_heldout']))
    print(f"sign agreement train vs held-out: {same} of {len(rows)}")
    Path("outputs/canonical/modalities_snapshot/metabolon_named.json").write_text(json.dumps(rows,indent=2))
    print("wrote outputs/canonical/modalities_snapshot/metabolon_named.json")


if __name__ == "__main__":
    main()
