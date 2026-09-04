"""SUPERSEDED 2026-08-19 (EXP-160/D542) -- DO NOT REUSE.
This script carries the IMPUTATION LEAK: prep()/build() computed each feature's half-minimum
from whatever matrix it was handed, so held-out NaNs were imputed with HELD-OUT minima.
Its outputs are superseded by the leakage-free runs:
  metabolon_final.py     -> serum_heldout_corrected.py   (canonical held-out figures)
  metabolon_pathways.py  -> metabolon_pathways_v2.py     (canonical pathway figures)
Kept only so the registered history can be reproduced exactly.
"""

"""FINAL Metabolon arm: log transform plus training-only QC. The version that should be quoted.

THREE THINGS WENT WRONG AND ARE FIXED HERE, in the order they were found.

1. **Peak areas were used RAW.** Median sd across metabolites 1.24e6, max 1.8e9, a 1458x spread and
   heavy right skew. Standardising divides by sd but does not fix skew. Symptom: in-cohort fold1
   produced predictions with sd 1.935 against a target sd of 0.988, R2 -4.01, and the pooled
   in-cohort R2 was -0.9190. FIX: log, which is the field standard and what the comparable SomaScan
   release already ships. Logged, the in-cohort worst fold goes from -4.01 to -0.087.

2. **A few pathological features destroyed the held-out CALIBRATION.** Held-out predictions carried a
   constant offset of +3.59 against a target mean of +0.028, giving R2 -11.27 while Pearson r was
   +0.3932. The per-feature train-to-held-out mean shift is a median of 0.086 sd, but the MAXIMUM is
   433 sd: metabolites near-constant in the training donors, so a tiny training sd blows up the
   standardised held-out values, and ridge multiplies that through into a large constant bias.

3. **The imputation could manufacture such a feature.** A metabolite missing in nearly every training
   sample becomes a near-constant half-minimum column.

THE FIX, and it is leakage-free BY CONSTRUCTION: every filter is computed on the TRAINING donors
alone and then applied to the held-out donors unchanged.

    MIN_DETECT   a metabolite must be actually detected (not imputed) in at least this fraction of
                 TRAINING samples
    MIN_SD       and carry at least this log-scale sd in TRAINING samples

No held-out value, label, or distribution enters either decision, so the held-out set stays a
genuine held-out set. Both the unfiltered and filtered results are printed so the effect of the QC
is visible rather than asserted.

R2 is reported three ways because they answer different questions: AS-IS (can this model be applied
to a new sample untouched), OFFSET-REMOVED (is the RANKING plus scale right, recalibration aside),
and Pearson r (is there an association at all). A biomarker moved to a new cohort is always
recalibrated, so the middle number is the honest one for a transfer claim, and it is labelled.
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42
MIN_DETECT=0.50; MIN_SD=0.10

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

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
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
    detect_tr=np.isfinite(RAWtr).mean(0)                       # TRAINING detection rate
    def prep(X):
        X=X.copy()
        for j in range(X.shape[1]):
            c=X[:,j]; bad=~np.isfinite(c)
            if bad.any():
                g=c[np.isfinite(c)]; c[bad]=(g.min()/2.0) if g.size else 1.0
        return np.log(np.clip(X,1.0,None))
    Ltr,Lte=prep(RAWtr),prep(RAWte)
    sd_tr=Ltr.std(0)                                           # TRAINING log-scale sd
    out={}
    for tag,mask in (("no_QC", np.isfinite(Ltr).all(0)&(sd_tr>0)),
                     ("train_only_QC", np.isfinite(Ltr).all(0)&(detect_tr>=MIN_DETECT)&(sd_tr>=MIN_SD))):
        Xtr,Xte=Ltr[:,mask],Lte[:,mask]
        p,alpha=fitpred(Xtr,ytr,Xte)
        r=float(stats.pearsonr(yte,p)[0])
        r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
        pc=p-p.mean()+yte.mean()
        r2c=1-float(((yte-pc)**2).sum())/float(((yte-yte.mean())**2).sum())
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        print(f"[{tag}] feats {int(mask.sum())} alpha {alpha:.4g} | r {r:+.4f} z {z:+.2f} "
              f"| R2 as-is {r2:+.4f} | R2 offset-removed {r2c:+.4f} | offset {p.mean()-yte.mean():+.3f}",flush=True)
        out[tag]={"n_feat":int(mask.sum()),"alpha":float(alpha),"r":round(r,4),"z":round(z,3),
                  "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                  "r2_asis":round(r2,4),"r2_offset_removed":round(r2c,4),
                  "offset":round(float(p.mean()-yte.mean()),4)}
    out["n_train"]=len(tr); out["n_heldout"]=len(te)
    out["qc"]={"min_detect_train":MIN_DETECT,"min_log_sd_train":MIN_SD,
               "note":"both thresholds computed on TRAINING donors only"}
    Path("outputs/canonical/modalities_snapshot/metabolon_final.json").write_text(json.dumps(out,indent=2))
    print(f"\ntrain {len(tr)} held-out {len(te)} | wrote outputs/canonical/modalities_snapshot/metabolon_final.json")
main()
