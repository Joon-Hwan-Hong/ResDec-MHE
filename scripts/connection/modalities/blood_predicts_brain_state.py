"""CONNECTING the two modalities: can blood predict the BRAIN MODEL'S OUTPUT, not cognition?

THE CRITICISM THIS ANSWERS, and it is correct. Every arm so far swapped the input matrix -- snRNA for
serum, for plasma, for a protein panel -- and re-ran the same pipeline against the same cognitive
target. That produces parallel arms, not a connected result. It does not advance the project's thesis;
it sets up rivals to it.

THE CONNECTED QUESTION. The project's asset is a model that reads a post-mortem brain and produces a
per-donor resilience estimate. If an ante-mortem blood assay can reproduce THAT ESTIMATE, then blood
is a non-invasive READOUT OF THE BRAIN STATE the model measures, and the post-mortem work becomes the
thing that DEFINES a quantity a living person can be tested for. That is a different claim from "blood
also predicts cognition", and it is the one the project's original blood-to-brain framing wanted.

THREE TARGETS, all on the 253 in-cohort donors who have both (the model only has predictions there):

  1  BRAIN MODEL PREDICTION   the model's own out-of-fold resilience estimate.
     A hit means blood is a proxy for what the brain model sees.
  2  BRAIN MODEL ERROR        target minus prediction, i.e. what the model gets WRONG.
     A hit means blood tells you WHEN TO DISTRUST the brain model, which is useful even if blood
     cannot replace it.
  3  THE RESIDUAL ITSELF      the original target, reported only as the reference already known.

WHY 1 AND 2 ARE NOT THE SAME AS 3. The model's prediction and its error are ORTHOGONAL by
construction of a fitted model, so a blood assay that predicts the target can do so by tracking either
one. Separating them says whether blood is reading the same signal the brain model reads, or a
different signal the model misses. Those imply opposite next steps: the first says blood can substitute
for tissue, the second says blood and tissue should be combined.

Predictions are out-of-fold on the project's own five folds throughout, and the brain readout is the
canonical stacked composite `val_predictions_best.npz`, never the final-epoch encoder file behind the
retracted T2 figure. Fold-wise imputation, per the EXP-160 leakage discipline.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
ALPHAS=np.logspace(-1,6,29); N_NULL=200
SRM_META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
          "isControl","sample.type","Unnamed: 0","Replicate.Name"}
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
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    brain={}
    for f in range(5):
        z=np.load(PRED/f"fold{f}"/"val_predictions_best.npz",allow_pickle=True)
        for s,p in zip(z["subject_ids"],z["predictions"]): brain[str(s)]=float(p)
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    def load(which):
        if which=="serum_metabolome":
            d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
            bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
            s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
            d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
            d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
            return d[[c for c in d.select_dtypes(include=[np.number]).columns]], True
        d=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",low_memory=False)
        sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
        d=d.merge(sm[["projid_visit","projid"]],on="projid_visit",how="inner"); d["ID"]=d["projid"].astype(str)
        d=d.drop_duplicates("ID").set_index("ID")
        return d[[c for c in d.select_dtypes(include=[np.number]).columns if c!="projid_visit"]], False
    RES={}
    for which in ("serum_metabolome","plasma_proteome"):
        X,dolog=load(which)
        donors=[i for i in X.index if i in pos and i in brain and np.isfinite(oof[pos[i]])]
        idx=np.array([pos[i] for i in donors]); fs=fold_of[idx]
        A=X.loc[donors].to_numpy(float)
        folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
        for tr,va in folds:                        # fold-wise imputation (EXP-160 discipline)
            if dolog:
                for j in range(A.shape[1]):
                    g=A[tr,j][np.isfinite(A[tr,j])&(A[tr,j]>0)]
                    fill=(g.min()/2.0) if g.size else 1.0
                    for blk in (tr,va):
                        bad=blk[(~np.isfinite(A[blk,j]))|(A[blk,j]<=0)]
                        if bad.size: A[bad,j]=fill
            else:
                mu=np.nanmean(A[tr],axis=0)
                for blk in (tr,va):
                    bad=np.where(~np.isfinite(A[np.ix_(blk,range(A.shape[1]))]))
                    if bad[0].size: A[blk[bad[0]],bad[1]]=np.take(mu,bad[1])
        if dolog: A=np.log(np.clip(A,1e-12,None))
        keep=np.isfinite(A).all(0)&(A.std(0)>0); A=A[:,keep]
        y_res=oof[idx]
        y_pred=np.array([brain[i] for i in donors])
        y_err=y_res-y_pred
        print(f"\n=== {which}: {len(donors)} donors with BOTH, {A.shape[1]} features ===",flush=True)
        print(f"    (sanity) brain prediction vs residual on these donors: r {stats.pearsonr(y_pred,y_res)[0]:+.4f}",flush=True)
        print(f"    (sanity) brain ERROR vs brain PREDICTION: r {stats.pearsonr(y_err,y_pred)[0]:+.4f}  <- ~0 by construction",flush=True)
        out={}
        for nm,y in (("brain_model_PREDICTION",y_pred),("brain_model_ERROR",y_err),("the_residual_itself",y_res)):
            p=np.full(len(donors),np.nan)
            for tr,va in folds: p[va]=fitpred(A[tr],y[tr],A[va])
            r=float(stats.pearsonr(y,p)[0])
            nr=np.array([float(stats.pearsonr(rng.permutation(y),p)[0]) for _ in range(N_NULL)])
            z=float((r-nr.mean())/nr.std(ddof=1))
            out[nm]={"r":round(r,4),"z":round(z,3),"p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
            print(f"  blood -> {nm:24s} r {out[nm]['r']:+.4f}  z {out[nm]['z']:+.2f}  p {out[nm]['p']:.4f}",flush=True)
        RES[which]={"n":len(donors),"n_feat":int(A.shape[1]),
                    "brain_pred_vs_residual":round(float(stats.pearsonr(y_pred,y_res)[0]),4),"arms":out}
    Path("outputs/canonical/modalities_snapshot/blood_predicts_brain_state.json").write_text(json.dumps(RES,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/blood_predicts_brain_state.json")


if __name__ == "__main__":
    main()
