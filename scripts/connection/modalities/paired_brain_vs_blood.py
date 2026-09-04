"""The PAIRED comparison: brain vs serum metabolome on the SAME donors, with a proper test.

EXP-153 put an ante-mortem serum metabolome (r +0.3897) nominally above a post-mortem bulk brain
transcriptome (r +0.3206; +0.3094 batch-corrected) on the same DESIGN. D525 refused to call that
"blood beats brain" for three reasons. Batch was the second and is now settled by measurement:
correcting it LOWERED the brain arm, so brain was not depressed.

The THIRD reason stands and is what this settles: the two held-out sets share only **65** donors, so
the two r values came from different samples and cannot be differenced. Two correlations measured on
different people are not comparable no matter how far apart they look.

THE ONLY VALID TEST is a paired one on the shared donors, and it must respect that the two
correlations are DEPENDENT (same outcome y, two predictors measured on the same people). That is
Steiger's test for two dependent correlations sharing one variable, via Williams's t, which needs
r(brain,y), r(blood,y) AND r(brain,blood). A naive comparison of two confidence intervals is the
wrong instrument and would be far too conservative.

BOTH predictors are the held-out predictions already produced by the arms this compares, rebuilt
here identically (train on that arm's in-cohort donors, predict the held-out) and then RESTRICTED to
the shared donors. Restricting AFTER fitting is essential: refitting on the 65 would make them two
different, much weaker models.

n = 65 is small and the honest expected outcome is a wide interval that does not separate them. That
is still the right answer to record, and it is a different statement from "blood beats brain".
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
META=B/"metadata/synapse_canonical"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); SEED=42; MIN_DETECT=0.50; MIN_SD=0.10

def num(x):
    try: return float(x)
    except Exception: return np.nan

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

def williams_t(r_jk, r_jh, r_kh, n):
    """Steiger/Williams test for two DEPENDENT correlations sharing variable j (the outcome)."""
    R = 1 - r_jk**2 - r_jh**2 - r_kh**2 + 2*r_jk*r_jh*r_kh
    num_ = (r_jk - r_jh) * np.sqrt((n-1)*(1+r_kh))
    den = np.sqrt(2*((n-1)/(n-3))*R + (((r_jk+r_jh)/2)**2)*((1-r_kh)**3))
    t = num_/den
    return float(t), int(n-3), float(2*stats.t.sf(abs(t), n-3))

def build_target(md, inside, outside):
    keep=inside+outside
    d=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in keep if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    return dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))

def prep_log_qc(R1,R2):
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def p(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)
    L1,L2=p(R1),p(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=MIN_DETECT)&(L1.std(0)>=MIN_SD)
    return L1[:,ok],L2[:,ok]

def main():
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    # ---- brain ----
    bio=pd.read_csv(META/"ROSMAP_biospecimen_metadata.csv",low_memory=False)
    s2i={}
    for s,i in zip(bio["specimenID"].astype(str), bio["individualID"]):
        if pd.notna(i): s2i.setdefault(s,str(i))
    df=pd.read_csv(B/"bulk_rnaseq/dlpfc_fpkm_gene/ROSMAP_RNAseq_FPKM_gene.tsv",sep="\t",low_memory=False)
    by={}
    for c in df.columns:
        if c in ("tracking_id","gene_id"): continue
        d=s2i.get(re.sub(r"_\d+$","",c))
        if d: by.setdefault(d,[]).append(c)
    bdon=sorted(by); Xb=np.column_stack([df[by[d]].to_numpy(float).mean(axis=1) for d in bdon]).T
    bin_,bout=[d for d in bdon if d in coh],[d for d in bdon if d not in coh]
    tb=build_target(md,bin_,bout)
    posb={d:i for i,d in enumerate(bdon)}
    btr=[d for d in bin_ if d in tb and np.isfinite(tb[d])]; bte=[d for d in bout if d in tb and np.isfinite(tb[d])]
    L1,L2=prep_log_qc(Xb[[posb[d] for d in btr]],Xb[[posb[d] for d in bte]])
    pb=fitpred(L1,np.array([tb[d] for d in btr]),L2)
    brain=dict(zip(bte,pb))
    # ---- serum metabolome ----
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2m=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2m)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mb=mb.set_index(mb["ID"].astype(str))
    feat=[c for c in mb.select_dtypes(include=[np.number]).columns]
    min_,mout=[i for i in mb.index if i in coh],[i for i in mb.index if i not in coh]
    tm=build_target(md,min_,mout)
    mtr=[i for i in min_ if i in tm and np.isfinite(tm[i])]; mte=[i for i in mout if i in tm and np.isfinite(tm[i])]
    M1,M2=prep_log_qc(mb.loc[mtr,feat].to_numpy(float),mb.loc[mte,feat].to_numpy(float))
    pm=fitpred(M1,np.array([tm[i] for i in mtr]),M2)
    blood=dict(zip(mte,pm))
    shared=sorted(set(brain)&set(blood))
    print(f"brain held-out {len(brain)} | blood held-out {len(blood)} | SHARED {len(shared)}",flush=True)
    y=np.array([tb[d] for d in shared])          # same target construction differs per arm's fit;
    y2=np.array([tm[d] for d in shared])         # report their agreement so the choice is visible
    print(f"  the two target builds agree on the shared donors: r {stats.pearsonr(y,y2)[0]:+.6f}",flush=True)
    xb=np.array([brain[d] for d in shared]); xm=np.array([blood[d] for d in shared])
    r_b=float(stats.pearsonr(y,xb)[0]); r_m=float(stats.pearsonr(y,xm)[0]); r_bm=float(stats.pearsonr(xb,xm)[0])
    print(f"\nON THE {len(shared)} SHARED DONORS:")
    print(f"  brain  vs target : r {r_b:+.4f}")
    print(f"  blood  vs target : r {r_m:+.4f}")
    print(f"  brain  vs blood  : r {r_bm:+.4f}   <- how much they agree with EACH OTHER")
    t,dfree,p=williams_t(r_m,r_b,r_bm,len(shared))
    print(f"\n  Williams t for blood-minus-brain (dependent correlations): t {t:+.3f}, df {dfree}, p {p:.4f}")
    print(f"  => {'SEPARATED' if p<0.05 else 'NOT SEPARATED at n=%d' % len(shared)}")
    Path("outputs/canonical/modalities_snapshot/paired_brain_vs_blood.json").write_text(json.dumps({
        "n_shared":len(shared),"r_brain":round(r_b,4),"r_blood":round(r_m,4),
        "r_brain_blood":round(r_bm,4),"williams_t":round(t,3),"df":dfree,"p":round(p,4),
        "target_build_agreement_r":round(float(stats.pearsonr(y,y2)[0]),6)},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/paired_brain_vs_blood.json")


if __name__ == "__main__":
    main()
