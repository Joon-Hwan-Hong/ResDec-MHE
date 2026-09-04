"""THE decisive remaining confound for the serum-lipidome resilience result: lipid-lowering DRUGS.

D518 excluded pathology leakage (partial r RISES to +0.2232 conditioning on gpath^2, tangles,
amyloid and braaksc; the held-out predictor does not track gpath at all, r -0.0362 p 0.6547) and
excluded demographics and general health. One confound was named as untested and is tested here.

STATINS ALTER EXACTLY THESE SPECIES. Cholesteryl esters ranked second among lipid classes, which is
where a statin effect would appear first. If the lipid predictor is reading medication status, and
medication status tracks cognition through any route -- healthcare access, adherence, the
indication itself -- the result is not resilience biology.

THE DATA WAS ON DISK. `dataset_810_long_10-30-2023.csv` is the FULL RADC longitudinal table, 32,142
visit-rows over 3,771 donors, carrying `age_at_visit`, `fu_year` and 29 medication flags including
`statin_rx` and `lipid_lowering_nonstatin_rx`. An earlier arm in this project already used it (it is
the file that produced `ad_rx`, the prescription flag behind the D475 retraction).

THE VISIT JOIN, and how the key was chosen rather than assumed. The Serum450 biospecimen table gives
a `visitNumber` for all 369 Baker donors. Baker's own specimenID contains a "V003"-style field that
is NOT the visit: its values are 0,3,5,6,7,9,10,... and ZERO of 369 match the biospecimen
visitNumber, so it is discarded. Mapping `fu_year = visitNumber` matched 363 of 369 donors against
347 for -1 and 338 for +1, so offset 0 is used, chosen BY COVERAGE. The three candidate offsets give
draw-age medians of 86.0 / 86.8 / 87.8, so a sub-year ambiguity in the exact draw age remains and is
stated rather than hidden. Statin use is persistent year to year, so the medication covariate is
robust to that ambiguity in a way a precise interval would not be.

OUTPUTS: (1) the draw-to-death interval this arm has been unable to quote, and (2) the held-out
partial correlation conditioning on medication, alone and on top of everything else.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; SEED=42
MEDS=["statin_rx","lipid_lowering_nonstatin_rx"]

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
    if C is None or C.shape[1]==0: return float(stats.pearsonr(x,y)[0])
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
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

    # ---- medication + draw age at the serum visit ----
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None)
    mbs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(mbs["individualID"].astype(str),mbs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    rec={}
    for i in set(inside)|set(outside):
        v=vis.get(i)
        if v is None or not np.isfinite(num(v)): continue
        try: row=key.loc[(i,float(v))]
        except KeyError: continue
        if hasattr(row,"iloc") and getattr(row,"ndim",1)>1: row=row.iloc[0]
        rec[i]={"age_at_visit":num(row.get("age_at_visit")),
                **{m:num(row.get(m)) for m in MEDS}}
    print(f"medication+age resolved for {len(rec)} of {len(set(inside)|set(outside))} Baker donors",flush=True)
    ad={str(i):num(a) for i,a in zip(cl["individualID"].astype(str),cl["age_death"])}
    gaps=np.array([ad[i]-rec[i]["age_at_visit"] for i in rec
                   if i in ad and np.isfinite(ad[i]) and np.isfinite(rec[i]["age_at_visit"])])
    print(f"\nDRAW-TO-DEATH INTERVAL, Serum450 (n={len(gaps)} with both endpoints exact):")
    if len(gaps):
        print(f"  median {np.median(gaps):.2f} y | IQR {np.percentile(gaps,25):.2f}-{np.percentile(gaps,75):.2f} "
              f"| min {gaps.min():.2f} | max {gaps.max():.2f} | negative {int((gaps<0).sum())}",flush=True)
    st=np.array([rec[i]["statin_rx"] for i in rec if np.isfinite(rec[i]["statin_rx"])])
    print(f"  statin_rx at the serum visit: {int(st.sum())} of {len(st)} on a statin ({100*st.mean():.1f}%)",flush=True)

    # ---- rebuild target, held-out prediction ----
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

    M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    def cov(names_,extra_med=False):
        out=[]
        for c in names_:
            if c not in M.columns: continue
            v=np.array([num(M.at[i,c]) if i in M.index else np.nan for i in te])
            if np.isfinite(v).sum()<len(v)*0.5: continue
            v[~np.isfinite(v)]=np.nanmean(v); out.append(v)
        if extra_med:
            for m in MEDS:
                v=np.array([rec[i][m] if i in rec else np.nan for i in te])
                if np.isfinite(v).sum()<len(v)*0.5:
                    print(f"   (med {m} too sparse on held-out)",flush=True); continue
                v[~np.isfinite(v)]=np.nanmean(v); out.append(v)
        return np.column_stack(out) if out else np.empty((len(te),0))

    health=["med_con_sum_bl","smoking_bl","ldai_bl","r_stroke_lv","age_bl","pmi"]
    demo=["age_death","msex","educ"]
    SETS={"none":([],False),"medication_only":([],True),
          "pathology_curved_plus_med":(design+["tangles","amyloid","braaksc"],True),
          "everything_plus_med":(design+["tangles","amyloid","braaksc"]+health+demo,True)}
    out={}
    for name,(cs,em) in SETS.items():
        C=cov(cs,em)
        r=partial_r(pred,yte,C if C.shape[1] else None)
        nr=np.array([partial_r(pred,rng.permutation(yte),C if C.shape[1] else None) for _ in range(N_NULL)])
        out[name]={"n_cov":int(C.shape[1]),"partial_r":round(r,4),
                   "null_mean":round(float(nr.mean()),4),"null_sd":round(float(nr.std(ddof=1)),4),
                   "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                   "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
        o=out[name]
        print(f"  {name:28s} cov {o['n_cov']:3d}  partial r {o['partial_r']:+.4f}  "
              f"null {o['null_mean']:+.4f}+/-{o['null_sd']:.4f}  z {o['z']:+.2f}  p {o['p']:.4f}",flush=True)
    stv=np.array([rec[i]["statin_rx"] if i in rec else np.nan for i in te])
    ok=np.isfinite(stv)
    print(f"\n  held-out prediction vs statin_rx: r {stats.pearsonr(pred[ok],stv[ok])[0]:+.4f} "
          f"(p {stats.pearsonr(pred[ok],stv[ok])[1]:.4f}, n {int(ok.sum())}, on statin {int(stv[ok].sum())})",flush=True)
    print(f"  target vs statin_rx: r {stats.pearsonr(yte[ok],stv[ok])[0]:+.4f} "
          f"(p {stats.pearsonr(yte[ok],stv[ok])[1]:.4f})",flush=True)
    out["interval"]={"n":int(len(gaps)),"median_y":round(float(np.median(gaps)),2) if len(gaps) else None,
                     "iqr":[round(float(np.percentile(gaps,25)),2),round(float(np.percentile(gaps,75)),2)] if len(gaps) else None}
    out["statin_frac"]=round(float(st.mean()),4)
    out["heldout_pred_vs_statin_r"]=round(float(stats.pearsonr(pred[ok],stv[ok])[0]),4)
    Path("outputs/canonical/modalities_snapshot/baker_statin_and_interval.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/baker_statin_and_interval.json")


if __name__ == "__main__":
    main()
