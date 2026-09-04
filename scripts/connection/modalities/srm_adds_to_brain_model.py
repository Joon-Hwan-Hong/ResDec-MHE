"""Does the SRM brain protein panel add to the snRNA MODEL? 487 in-cohort donors, the best-powered version.

The serum metabolome adds independent information to the model's composite (partial r +0.1399,
z +2.16, p 0.0348 on 253 in-cohort donors, EXP-160). The SRM panel is a much better-powered test of
the same question -- **487 in-cohort donors against 253** -- and it asks something different, because
SRM is the SAME TISSUE the model is built from. A blood assay adding information is unsurprising; a
second brain assay adding information says the model is leaving brain signal on the table.

Both readouts are out-of-fold on the SAME project folds so neither is advantaged:
  * model      = the canonical stacked composite, `val_predictions_best.npz`, verified against
                 `best_vs_tabpfn_summary.json` (NOT `val_predictions_final.npz`, the final-epoch
                 encoder behind the retracted T2 "+0.0757").
  * SRM        = ridge over the panel, alpha by inner 5-fold CV on the training split only, scored
                 out-of-fold on the same folds. No log (the release is already log-scale and centred);
                 NaNs imputed at the FOLD-WISE training column mean, so a donor's imputation never
                 depends on the fold they are scored in -- the leakage discipline of EXP-160/D542.

Asked as a partial correlation rather than a stacked model, for the reason given in EXP-160: stacking
two predictors and quoting the gain invites optimism unless the stack is itself cross-validated, and
the partial correlation answers "is there independent information" directly with the same null
machinery as every other arm.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
ALPHAS=np.logspace(-1,6,29); N_NULL=200
META_COLS={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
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
def partial_r(x,y,C):
    C=np.asarray(C).reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])
def main():
    rng=np.random.default_rng(42)
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    model={}
    for f in range(5):
        z=np.load(PRED/f"fold{f}"/"val_predictions_best.npz",allow_pickle=True)
        for s,p in zip(z["subject_ids"],z["predictions"]): model[str(s)]=float(p)
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    out={}
    for fn,label in (("srm_data_1226.txt","SRM_round1_67prot"),("final_srm_data.txt","SRM_round2_119pep")):
        d=pd.read_csv(D/fn,sep="\t",low_memory=False)
        d=d[d["isControl"]!=True].copy()
        d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
        d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
        feat=[c for c in d.columns if c not in META_COLS]
        donors=[i for i in d.index if i in pos and i in model and np.isfinite(oof[pos[i]])]
        idx=np.array([pos[i] for i in donors]); y=oof[idx]; fs=fold_of[idx]
        X=d.loc[donors,feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
        folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
        for tr,va in folds:                      # FOLD-WISE imputation (EXP-160 discipline)
            mu=np.nanmean(X[tr],axis=0)
            for blk in (tr,va):
                bad=np.where(~np.isfinite(X[np.ix_(blk,range(X.shape[1]))]))
                if bad[0].size:
                    rows=blk[bad[0]]; X[rows,bad[1]]=np.take(mu,bad[1])
        keep=np.isfinite(X).all(0)&(X.std(0)>0); X=X[:,keep]
        ps=np.full(len(donors),np.nan)
        for tr,va in folds: ps[va]=fitpred(X[tr],y[tr],X[va])
        pm=np.array([model[i] for i in donors])
        rm=float(stats.pearsonr(y,pm)[0]); rs=float(stats.pearsonr(y,ps)[0]); rr=float(stats.pearsonr(pm,ps)[0])
        a=partial_r(ps,y,pm.reshape(-1,1)); b=partial_r(pm,y,ps.reshape(-1,1))
        na=np.array([partial_r(ps,rng.permutation(y),pm.reshape(-1,1)) for _ in range(N_NULL)])
        nb=np.array([partial_r(pm,rng.permutation(y),ps.reshape(-1,1)) for _ in range(N_NULL)])
        out[label]={"n":len(donors),"n_feat":int(keep.sum()),
                    "model_r":round(rm,4),"srm_r":round(rs,4),"model_vs_srm_r":round(rr,4),
                    "srm_given_model":{"partial_r":round(a,4),"z":round(float((a-na.mean())/na.std(ddof=1)),3),
                        "p":round((int((na>=a).sum())+1)/(N_NULL+1),4)},
                    "model_given_srm":{"partial_r":round(b,4),"z":round(float((b-nb.mean())/nb.std(ddof=1)),3),
                        "p":round((int((nb>=b).sum())+1)/(N_NULL+1),4)}}
        o=out[label]
        print(f"{label}: n {o['n']} feats {o['n_feat']}",flush=True)
        print(f"   snRNA model OOF r {o['model_r']:+.4f} | SRM OOF r {o['srm_r']:+.4f} | between {o['model_vs_srm_r']:+.4f}",flush=True)
        print(f"   SRM given MODEL : partial r {o['srm_given_model']['partial_r']:+.4f} z {o['srm_given_model']['z']:+.2f} p {o['srm_given_model']['p']:.4f}",flush=True)
        print(f"   MODEL given SRM : partial r {o['model_given_srm']['partial_r']:+.4f} z {o['model_given_srm']['z']:+.2f} p {o['model_given_srm']['p']:.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json")


if __name__ == "__main__":
    main()
