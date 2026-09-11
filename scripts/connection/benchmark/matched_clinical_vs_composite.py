"""Donor-matched version of the clinical benchmark: score the 3y-pre-death cognitive score
against the SAME canonical per-fold residual target, on the SAME 516 donors, with the SAME
5-fold scheme and the SAME mean-of-per-fold-R2 reduction the +0.16846 composite figure uses."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
GAP=3.0; ALPHAS=np.logspace(-1,6,29)
def num(x):
    try: return float(x)
    except Exception: return np.nan
sp=json.loads((ROOT/"outputs/splits.json").read_text())
folds=sp["folds"]
print("n folds:",len(folds),"keys:",list(folds[0].keys()) if isinstance(folds,list) else list(folds.keys()))
clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
adeath={str(i):num(a) for i,a in zip(clin["individualID"].astype(str),clin["age_death"])}
lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
cog={}; gaps=[]
for i,g in lg.groupby("ID"):
    dd=adeath.get(i)
    if dd is None or not np.isfinite(dd): continue
    g=g.dropna(subset=["cogn_global","age_at_visit"])
    if g.empty: continue
    gp=(dd-g["age_at_visit"].map(num)).to_numpy(float)
    k=np.nanargmin(np.abs(gp-GAP))
    if not np.isfinite(gp[k]) or gp[k]<1.0: continue
    cog[i]=num(g["cogn_global"].to_numpy()[k]); gaps.append(gp[k])
z0=np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)
ids=[str(s) for s in z0["subject_ids"]]
tgt={f: dict(zip(ids,np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float))) for f in range(5)}
have=[i for i in ids if i in cog and np.isfinite(cog[i])]
print(f"of the {len(ids)} model-cohort donors, {len(have)} have a cognitive score >=1y and nearest 3y pre-death; median gap {np.median([g for i,g in zip(cog.keys(),gaps)]):.2f}y (all donors)")
# composite predictions
comp={}
for f in range(5):
    z=np.load(PRED/f"fold{f}"/"val_predictions_best.npz",allow_pickle=True)
    for s,pr in zip(z["subject_ids"],z["predictions"]): comp.setdefault(f,{})[str(s)]=float(pr)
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
r2_cog=[]; r2_comp=[]; r2_comp_sub=[]; ns=[]
for f,fd in enumerate(folds):
    val=set(str(x) for x in fd["val"]); tr=[i for i in ids if i not in val]; te=[i for i in ids if i in val]
    trc=[i for i in tr if i in cog and np.isfinite(cog[i]) and np.isfinite(tgt[f][i])]
    tec=[i for i in te if i in cog and np.isfinite(cog[i]) and np.isfinite(tgt[f][i])]
    ytr=np.array([tgt[f][i] for i in trc]); yte=np.array([tgt[f][i] for i in tec])
    p=fitpred(np.array([[cog[i]] for i in trc]),ytr,np.array([[cog[i]] for i in tec]))
    r2=1-((yte-p)**2).sum()/((yte-yte.mean())**2).sum()
    r2_cog.append(r2)
    # composite on the SAME fold, all its val donors
    teA=[i for i in te if i in comp[f] and np.isfinite(tgt[f][i])]
    yA=np.array([tgt[f][i] for i in teA]); pA=np.array([comp[f][i] for i in teA])
    r2_comp.append(1-((yA-pA)**2).sum()/((yA-yA.mean())**2).sum())
    # composite restricted to the donors the cognitive arm could score
    yB=np.array([tgt[f][i] for i in tec]); pB=np.array([comp[f][i] for i in tec])
    r2_comp_sub.append(1-((yB-pB)**2).sum()/((yB-yB.mean())**2).sum())
    ns.append((len(trc),len(tec),len(teA)))
    print(f"fold{f}: n_train_cog {len(trc):3d} n_val_cog {len(tec):3d} n_val_all {len(teA):3d} | "
          f"R2 cog {r2_cog[-1]:+.4f}  R2 composite(all val) {r2_comp[-1]:+.4f}  R2 composite(same donors) {r2_comp_sub[-1]:+.4f}")
print(f"\nMEAN-OF-FOLDS  cognitive score {np.mean(r2_cog):+.5f} | composite all-val {np.mean(r2_comp):+.5f} | composite donor-matched {np.mean(r2_comp_sub):+.5f}")
# The numbers above backed a headline claim and were stored NOWHERE: this script printed them and
# exited, so the only copy lived in one terminal. Written 2026-08-25 after the provenance sweep
# (EXP-288) found the row pointing at a directory because there was no file to point at.
_OUT = ROOT / "outputs/canonical/cogn_residual/matched_clinical_vs_composite.json"
_OUT.parent.mkdir(parents=True, exist_ok=True)
_OUT.write_text(json.dumps({
    "gap_years": GAP,
    "per_fold": {"n_train_cog": [int(a) for a, _, _ in ns],
                 "n_val_cog": [int(b) for _, b, _ in ns],
                 "n_val_all": [int(c) for _, _, c in ns],
                 "r2_cognitive_score": [float(x) for x in r2_cog],
                 "r2_composite_all_val": [float(x) for x in r2_comp],
                 "r2_composite_donor_matched": [float(x) for x in r2_comp_sub]},
    "mean_of_folds": {"cognitive_score": float(np.mean(r2_cog)),
                      "composite_all_val": float(np.mean(r2_comp)),
                      "composite_donor_matched": float(np.mean(r2_comp_sub))},
    "estimand": ("Mean-of-per-fold R2 against the SAME canonical per-fold residual target, on the "
                 "same 516 donors and the same 5-fold scheme the composite figure uses. The "
                 "cognitive score is taken at least GAP years before death."),
    "bounds": ("Donor-matched and all-val differ because not every donor has a cognitive score at "
               "the required lead time; quote the donor-matched column against the composite, since "
               "comparing different donor sets is what the matching exists to avoid."),
}, indent=2))
print(f"wrote {_OUT}")
