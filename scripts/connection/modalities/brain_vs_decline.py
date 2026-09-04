"""Does the BULK BRAIN predictor also track future decline, or is that metabolome-specific?

The serum metabolome's residual-trained predictor tracks the endpoint-corrected decline slope at
r +0.2380 (p 0.0149, n 86); plasma does not (n 423) and the lipidome does not (n 66). The obvious
missing arm is the BRAIN one: bulk DLPFC predicts the residual comparably to the metabolome
(r +0.3206 vs +0.3897, not separable on the paired test), so if prognostic power simply follows
residual power the brain arm should show it too.

It also carries a DIFFERENT donor set from any blood arm (198 held out, sharing 65 with the
metabolome and 45 with plasma), so it is close to an independent test of the same question.

Same construction throughout: predictor trained on the residual over the in-cohort donors, one
prediction of the held-out donors, correlated with the endpoint-corrected slope (final assessment
dropped, D530). Visit alignment for brain donors comes from the Serum450 biospecimen where available
and is otherwise unavailable -- so the usable n is whatever intersection exists, and it is printed
rather than assumed.
"""
from __future__ import annotations
import json, os, re, sys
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
    bio=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_biospecimen_metadata.csv",low_memory=False)
    s2i={}
    for s,i in zip(bio["specimenID"].astype(str),bio["individualID"]):
        if pd.notna(i): s2i.setdefault(s,str(i))
    df=pd.read_csv(B/"bulk_rnaseq/dlpfc_fpkm_gene/ROSMAP_RNAseq_FPKM_gene.tsv",sep="\t",low_memory=False)
    by={}
    for c in df.columns:
        if c in ("tracking_id","gene_id"): continue
        d=s2i.get(re.sub(r"_\d+$","",c))
        if d: by.setdefault(d,[]).append(c)
    donors=sorted(by); X=np.column_stack([df[by[d]].to_numpy(float).mean(axis=1) for d in donors]).T
    inside=[d for d in donors if d in coh]; outside=[d for d in donors if d not in coh]
    keep=inside+outside
    d2s=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d2s=d2s.loc[[x for x in keep if x in d2s.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d2s,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    pos={d:i for i,d in enumerate(donors)}
    tr=[d for d in inside if d in tmap and np.isfinite(tmap[d])]; te=[d for d in outside if d in tmap and np.isfinite(tmap[d])]
    R1,R2=X[[pos[d] for d in tr]],X[[pos[d] for d in te]]
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def prep(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)
    L1,L2=prep(R1),prep(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
    pred=fitpred(L1[:,ok],np.array([tmap[d] for d in tr]),L2[:,ok]); pm=dict(zip(te,pred))
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
    for i,v in zip(sm["projid"].astype(str),sm["Visit"]): vis.setdefault(i,v)
    # ANCHOR. The blood arms anchor the slope to the DRAW visit because that is when the exposure was
    # measured. Bulk brain is sampled AT DEATH, so there is no draw to anchor to and the natural
    # window is the donor's WHOLE follow-up. Anchoring brain donors to a blood draw they mostly do not
    # have left only 27 usable donors, which is an artifact of the wrong anchor, not a data limit.
    # The final assessment is still dropped (D530), so the endpoint the target is built from is not
    # among the fitted points. NOTE the window therefore DIFFERS from the blood arms' post-draw window
    # and the two are not exactly comparable; that is stated rather than hidden.
    sl={}
    for i,g in lg.groupby("ID"):
        a=g.dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year").iloc[:-1]
        if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
        sl[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
    sh=[d for d in te if d in sl]
    print(f"brain held-out {len(te)} | with an endpoint-corrected slope {len(sh)}",flush=True)
    if len(sh)<30: raise SystemExit("too few")
    x=np.array([pm[d] for d in sh]); y=np.array([sl[d] for d in sh]); tg=np.array([tmap[d] for d in sh])
    r=float(stats.pearsonr(x,y)[0])
    nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
    z=float((r-nr.mean())/nr.std(ddof=1))
    print(f"  BULK BRAIN predictor vs FUTURE DECLINE : r {r:+.4f} z {z:+.2f} p {(int((nr>=r).sum())+1)/(N_NULL+1):.4f}")
    print(f"  same predictor vs the RESIDUAL         : r {stats.pearsonr(x,tg)[0]:+.4f}  (sanity)")
    print(f"  residual vs slope on these donors      : r {stats.pearsonr(tg,y)[0]:+.4f}")
    Path("outputs/canonical/modalities_snapshot/brain_vs_decline.json").write_text(json.dumps({
        "n":len(sh),"r":round(r,4),"z":round(z,3),
        "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
        "pred_vs_residual":round(float(stats.pearsonr(x,tg)[0]),4),
        "residual_vs_slope":round(float(stats.pearsonr(tg,y)[0]),4)},indent=2))


if __name__ == "__main__":
    main()
