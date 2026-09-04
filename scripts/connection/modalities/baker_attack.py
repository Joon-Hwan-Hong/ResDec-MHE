"""ATTACK the held-out serum-lipidome result. Which variable is actually carrying it?

THE RESULT UNDER ATTACK. Trained on the 214 in-cohort Baker donors, one prediction of the 155
donors outside the 516: r +0.2001, R2 +0.0371, null +0.0047 +/- 0.0836, z +2.34, p 0.0149.

THE SHARPEST THREAT IS NOT DEMOGRAPHICS, WHICH WAS ALREADY TESTED AND SURVIVED. It is PATHOLOGY
LEAKAGE. The resilience target is cognition minus a LINEAR function of nine pathology terms. The
lipidome demonstrably tracks pathology (its gpath positive control fired at z +3.44 in-cohort). If
the linear residualisation left ANY pathology-related variance in the target -- through curvature,
through measurement error in the pathology scores, or through an unmodelled axis -- then a
pathology-tracking predictor scores on the residual while carrying no resilience at all. That would
make the whole result a restatement of "blood reads AD pathology", which EXP-148 already showed.

FIVE CONDITIONING SETS, each a partial correlation between the held-out lipid prediction and the
held-out resilience residual, each with its own 200-draw permuted null so the comparison instrument
never changes:

    none              the raw held-out association, reproduced here as the anchor
    pathology_linear  gpath + the 7 continuous co-path axes + the 2 binarised ones
    pathology_curved  the above PLUS gpath^2, tangles, amyloid and braaksc -- the terms a LINEAR
                      residualisation on gpath cannot absorb. This is the decisive one.
    health            med_con_sum_bl (comorbidity count), smoking, alcohol, late-life activity,
                      stroke, age at baseline, post-mortem interval
    everything        pathology_curved + health + age/sex/educ/APOE

If the association survives `pathology_curved`, leakage is excluded and the lipidome is reading
something the pathology scores do not contain. If it collapses there, the result is EXP-148 again in
a different assay and must be retracted as a resilience finding.

WHAT THIS STILL CANNOT TEST, and it is named rather than hidden: STATIN and other lipid-lowering
MEDICATION. ROSMAP records it, but not in `data/metadata_ROSMAP/metadata.csv`. Cholesteryl esters
ranked second among lipid classes, which is exactly where a statin effect would show. Pulling the
RADC medication file is a TASK and it is the next thing this arm needs, not a limitation.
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
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42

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

def partial_r(x,y,C):
    """Pearson r between x and y after regressing both on C (with intercept)."""
    if C is None or C.shape[1]==0: return float(stats.pearsonr(x,y)[0])
    lr=LinearRegression().fit(C,x); rx=x-lr.predict(C)
    lr=LinearRegression().fit(C,y); ry=y-lr.predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def main():
    rng=np.random.default_rng(SEED)
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    bk=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
    bk["ROSMAP_IndividualID"]=bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bk=bk[bk["ROSMAP_IndividualID"].notna()].drop_duplicates("ROSMAP_IndividualID")
    inside=[d for d in bk["ROSMAP_IndividualID"] if d in coh]
    outside=[d for d in bk["ROSMAP_IndividualID"] if d not in coh]
    keep=inside+outside
    df=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df=df.loc[[d for d in keep if d in df.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(df,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    bk2=bk.set_index(bk["ROSMAP_IndividualID"].astype(str))
    lip=[c for c in bk2.select_dtypes(include=[np.number]).columns]
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
    Xtr=bk2.loc[tr,lip].to_numpy(float); Xte=bk2.loc[te,lip].to_numpy(float)
    g=np.isfinite(Xtr).all(0)&np.isfinite(Xte).all(0)&(Xtr.std(0)>0)
    ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
    pred=fitpred(Xtr[:,g],ytr,Xte[:,g])
    print(f"held-out n {len(te)} | lipids {int(g.sum())} | raw r {stats.pearsonr(yte,pred)[0]:+.4f}",flush=True)

    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    def cols(names_):
        out=[]
        for c in names_:
            if c not in M.columns: print(f"   (missing covariate {c})",flush=True); continue
            v=np.array([num(M.at[i,c]) if i in M.index else np.nan for i in te])
            if np.isfinite(v).sum()<len(v)*0.5: print(f"   (covariate {c} too sparse)",flush=True); continue
            v[~np.isfinite(v)]=np.nanmean(v); out.append(v)
        return np.column_stack(out) if out else np.empty((len(te),0))

    path_lin=design
    path_curve=design+["tangles","amyloid","braaksc"]
    health=["med_con_sum_bl","smoking_bl","alcohol_g_bl","ldai_bl","r_stroke_lv","age_bl","pmi"]
    demo=["age_death","msex","educ"]
    SETS={"none":[], "pathology_linear":path_lin, "pathology_curved":path_curve,
          "health":health, "everything":path_curve+health+demo}
    out={}
    for name,cs in SETS.items():
        C=cols(cs)
        if name in ("pathology_curved","everything"):
            gp=cols(["gpath"])
            if gp.shape[1]: C=np.hstack([C,gp**2])
        r=partial_r(pred,yte,C if C.shape[1] else None)
        nr=np.array([partial_r(pred,rng.permutation(yte),C if C.shape[1] else None) for _ in range(N_NULL)])
        rec={"n_cov":int(C.shape[1]),"partial_r":round(r,4),"null_mean":round(float(nr.mean()),4),
             "null_sd":round(float(nr.std(ddof=1)),4),
             "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
             "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
        out[name]=rec
        print(f"  {name:18s} cov {rec['n_cov']:3d}  partial r {rec['partial_r']:+.4f}  "
              f"null {rec['null_mean']:+.4f}+/-{rec['null_sd']:.4f}  z {rec['z']:+.2f}  p {rec['p']:.4f}",flush=True)

    # does the prediction track pathology in the held-out set at all?
    gp=np.array([num(M.at[i,"gpath"]) if i in M.index else np.nan for i in te])
    ok=np.isfinite(gp)
    print(f"\n  held-out prediction vs gpath: r {stats.pearsonr(pred[ok],gp[ok])[0]:+.4f} "
          f"(p {stats.pearsonr(pred[ok],gp[ok])[1]:.4f}, n {int(ok.sum())})",flush=True)
    cg=np.array([num(M.at[i,"cogn_global"]) if i in M.index else np.nan for i in te])
    ok2=np.isfinite(cg)
    print(f"  held-out prediction vs RAW cogn_global: r {stats.pearsonr(pred[ok2],cg[ok2])[0]:+.4f} "
          f"(p {stats.pearsonr(pred[ok2],cg[ok2])[1]:.4f}, n {int(ok2.sum())})",flush=True)
    out["heldout_pred_vs_gpath_r"]=round(float(stats.pearsonr(pred[ok],gp[ok])[0]),4)
    out["heldout_pred_vs_raw_cogn_r"]=round(float(stats.pearsonr(pred[ok2],cg[ok2])[0]),4)
    Path("outputs/canonical/modalities_snapshot/baker_attack.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/baker_attack.json")


if __name__ == "__main__":
    main()
