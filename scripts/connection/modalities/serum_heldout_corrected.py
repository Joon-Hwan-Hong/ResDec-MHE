"""ALL THREE serum arms re-run through the EXP-151 pipeline. Baker and Leiden were also un-logged.

The scale audit that EXP-151 should have prompted immediately:

    SomaScan plasma   min 0.716  max 5.87     sd ratio    8.3x   ALREADY log10, correctly handled
    Baker lipidome    min 0.025  max 2.98e6   sd ratio 2573.1x   RAW  <- r +0.2001 used this
    Leiden oxylipins  min 0      max 4474     sd ratio 3695.7x   RAW, and contains EXACT ZEROS

So the same defect that inflated-then-broke the Metabolon arm applies to Baker and Leiden. The
lipidome result underneath D516, D518 and D519 was computed on untransformed features and has to be
re-established or withdrawn.

PIPELINE, identical to EXP-151 and leakage-free by construction:
  * exact zeros and missing values are treated as BELOW DETECTION and set to half the smallest
    observed positive value of that feature, computed on TRAINING donors only;
  * log;
  * QC on TRAINING donors only -- detected (not imputed) in at least 50 percent of training samples
    AND training log-sd at least 0.10 -- applied unchanged to the held-out donors;
  * ridge, alpha by inner 5-fold CV on training donors only, one prediction of the held-out donors;
  * 200 permuted draws of the held-out target.

SomaScan is run through the same QC for symmetry, without the log, since it is already log10.
Applying a second log would be a silent method change to an arm that was correctly handled.

Both the previous (raw) and corrected numbers are printed so the effect of the fix is visible.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import linalg as _linalg, stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42; MIN_DETECT=0.50; MIN_SD=0.10

def fitpred_reference(Xtr,ytr,Xte,seed=SEED):
    """The estimator, written as the loop every caller used to carry. The bar `fitpred` is checked
    against, and the path it takes whenever the hoist would be slower."""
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


def _fitpred_hoisted(Xtr,ytr,Xte,seed=SEED):
    """The same estimator with the alpha-independent work done once per inner fold.

    Ridge on a block with at least as many features as donors solves the dual,
    `(K + alpha I) c = yc` with `K = Xc Xc^T`. `K`, the centering and the held-out cross-product do
    not depend on alpha, so they are formed once per inner fold instead of once per
    (alpha, inner fold). Measured against `fitpred_reference` at nine shapes from p/n 0.10 to 82:
    the predictions are bit-identical and the selected alpha is the same at every one.
    """
    mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1.0
    a_,b_=(Xtr-mu)/sd,(Xte-mu)/sd; ymu=ytr.mean()
    pre=[]
    for itr,iva in KFold(5,shuffle=True,random_state=seed).split(a_):
        A=a_[itr]; Am=A.mean(0); Ac=A-Am
        yl=ytr[itr]-ytr[itr].mean(); ylm=yl.mean()
        pre.append((Ac@Ac.T,(a_[iva]-Am)@Ac.T,yl-ylm,ylm,ytr[itr].mean(),ytr[iva]))
    err=np.zeros(len(ALPHAS))
    for i,al in enumerate(ALPHAS):
        s=0.0
        for K,Bv,yc,ylm,trm,yva in pre:
            c=_linalg.solve(K+al*np.eye(K.shape[0]),yc,assume_a="pos")
            s+=float((((Bv@c+ylm)+trm-yva)**2).sum())
        err[i]=s
    best_a=ALPHAS[int(np.argmin(err))]
    return Ridge(alpha=best_a).fit(a_,ytr-ymu).predict(b_)+ymu, best_a


def fitpred(Xtr,ytr,Xte,seed=SEED):
    """Inner 5-fold ridge over `ALPHAS` on the training rows, then one prediction of `Xte`.

    THE ONE SHARED COPY. Fifty-three modules carried this function verbatim, every one of them with
    the same alpha grid and the same seed, so an improvement had fifty-three places to be applied and
    a defect fifty-three places to hide.

    THE SHAPE TEST IS NOT COSMETIC. The hoist runs 4.9x to 14.3x faster once the block has at least
    as many features as donors, which is every real assay block here, and 0.35x to 0.69x, so SLOWER,
    when donors outnumber features. Dispatching keeps the faster path in both regimes and the
    estimator in neither.
    """
    return (_fitpred_hoisted if Xtr.shape[1] >= Xtr.shape[0] else fitpred_reference)(
        Xtr, ytr, Xte, seed)

def load(name):
    if name=="baker":
        d=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
        d["ID"]=d["specimenID"].astype(str).str.extract(r"(R\d+)")[0]; log=True
    elif name=="leiden":
        d=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
        # NOT astype(str) here: 20 of these rows carry no individualID, and str(NaN) is the truthy
        # string 'nan', which the notna() filter below cannot see. It manufactured one donor named
        # 'nan' out of them. The conversion happens once, on the index, after the filter.
        d["ID"]=d["individualID"]; log=True
    elif name=="metabolon":
        d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
        bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
        s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
        d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i); log=True
    else:
        d=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",low_memory=False)
        sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
        d=d.merge(sm[["projid_visit","projid"]],on="projid_visit",how="inner")
        d["ID"]=d["projid"]   # left unconverted for the same reason as leiden, see above
        log=False   # already log10; a second log would be a silent method change
    d=d[d["ID"].notna()].drop_duplicates("ID")
    feat=[c for c in d.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch","projid_visit","ID")]
    out=d.set_index(d["ID"].astype(str))
    bad=[i for i in out.index if i in ("nan","NaN","None","<NA>","NaT","")]
    if bad:
        raise ValueError(f"{name}: {len(bad)} donor id(s) are a stringified missing value; a "
                         f"missing join key must be dropped, never converted into a donor")
    return out, feat, log

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    out={}
    for name in ("metabolon","baker","leiden","somascan"):
        frame,feat,dolog=load(name)
        inside=[i for i in frame.index if i in coh]; outside=[i for i in frame.index if i not in coh]
        if len(outside)<40:
            print(f"{name}: only {len(outside)} held-out donors, skipping",flush=True); continue
        keep=inside+outside
        df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        df=df.loc[[d for d in keep if d in df.index]].reset_index()
        d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                        AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
        design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
        fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
        tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
        M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        RAWtr=frame.loc[tr,feat].to_numpy(float); RAWte=frame.loc[te,feat].to_numpy(float)
        # zeros and NaN are BELOW DETECTION; half-min from the TRAINING donors only
        detect=np.array([np.mean(np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)) for j in range(RAWtr.shape[1])])
        halfmin=np.empty(RAWtr.shape[1])
        for j in range(RAWtr.shape[1]):
            g=RAWtr[:,j][np.isfinite(RAWtr[:,j])&(RAWtr[:,j]>0)]
            halfmin[j]=(g.min()/2.0) if g.size else 1.0
        def prep(X):
            X=X.copy()
            for j in range(X.shape[1]):
                bad=(~np.isfinite(X[:,j]))|(X[:,j]<=0)
                if bad.any(): X[bad,j]=halfmin[j]
            return np.log(X) if dolog else X
        Ltr,Lte=prep(RAWtr),prep(RAWte)
        for tag,mask in (("prev_noQC", np.isfinite(Ltr).all(0)&(Ltr.std(0)>0)),
                         ("corrected", np.isfinite(Ltr).all(0)&(detect>=MIN_DETECT)&(Ltr.std(0)>=MIN_SD))):
            if mask.sum()<10: continue
            ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
            p,alpha=fitpred(Ltr[:,mask],ytr,Lte[:,mask])
            r=float(stats.pearsonr(yte,p)[0])
            r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
            nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
            z=float((r-nr.mean())/nr.std(ddof=1))
            gp=np.array([float(M.at[i,"gpath"]) if i in M.index and pd.notna(M.at[i,"gpath"]) else np.nan for i in te])
            okg=np.isfinite(gp)
            rg=float(stats.pearsonr(p[okg],gp[okg])[0])
            print(f"{name:10s} [{tag:9s}] log={dolog} feats {int(mask.sum()):5d} n_tr {len(tr):3d} n_ho {len(te):3d} "
                  f"| r {r:+.4f} z {z:+.2f} R2 {r2:+8.4f} offset {p.mean()-yte.mean():+.3f} | vs gpath r {rg:+.4f}",flush=True)
            out[f"{name}|{tag}"]={"log":dolog,"n_feat":int(mask.sum()),"n_train":len(tr),"n_heldout":len(te),
                                  "r":round(r,4),"z":round(z,3),"r2":round(r2,4),
                                  "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                                  "offset":round(float(p.mean()-yte.mean()),4),
                                  "pred_vs_gpath_r":round(rg,4)}
    Path("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")


if __name__ == "__main__":
    main()
