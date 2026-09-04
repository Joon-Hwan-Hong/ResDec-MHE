"""OUT-OF-SAMPLE test of EXP-161's line: does the SRM arm's prognostic power match its prediction?

EXP-161 found that across five arms an arm's correlation with the FUTURE DECLINE slope is almost
exactly its correlation with the RESIDUAL: Pearson +0.9746, fitted slope 0.990, intercept -0.0243.
I registered that as descriptive, with the honest caveat that five arms is five points and that both
columns per arm share donors and predictions.

The SRM proteomics arm (EXP-162) was acquired AFTER that line was fitted and is not one of its five
points. It predicts the residual at r +0.3158 on 716 held-out donors, so the line makes a specific
numerical prediction for a quantity not yet measured:

    predicted r(SRM prediction, decline slope) = 0.990 * 0.3158 - 0.0243 = +0.2884

That is a real out-of-sample test, which is worth far more than adding a sixth point to a descriptive
correlation. If the measurement lands near +0.29 the relationship survives a genuine prediction; if it
lands far off, EXP-161's line was a five-point coincidence and should be withdrawn.

The outcome is the same shared definition used in EXP-161: the slope over the donor's WHOLE follow-up
with the final assessment dropped (D530), so the target's own endpoint is not among the fitted points.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"; DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200
META_COLS={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
           "isControl","sample.type","Unnamed: 0","Replicate.Name"}
PRED_SLOPE=0.990; PRED_INT=-0.0243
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
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    SLOPE={}
    for i,g in lg.groupby("ID"):
        a=g.dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year").iloc[:-1]
        if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
        SLOPE[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
    out={}
    for fn,label,r_res in (("srm_data_1226.txt","SRM_round1_67prot",0.3158),
                           ("final_srm_data.txt","SRM_round2_119pep",0.2833)):
        d=pd.read_csv(D/fn,sep="\t",low_memory=False)
        d=d[d["isControl"]!=True].copy()
        d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
        d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
        feat=[c for c in d.columns if c not in META_COLS and c!="ID"]
        X=d[feat].apply(pd.to_numeric,errors="coerce")
        inside=[i for i in d.index if i in coh]; outside=[i for i in d.index if i not in coh]
        keep=inside+outside
        m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
        d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                        AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
        design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
        fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
        tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        R1=X.loc[tr].to_numpy(float); R2=X.loc[te].to_numpy(float)
        mu=np.nanmean(R1,axis=0)
        for A in (R1,R2):
            bad=np.where(~np.isfinite(A))
            if bad[0].size: A[bad]=np.take(mu,bad[1])
        ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
        p=fitpred(R1[:,ok],np.array([tmap[i] for i in tr]),R2[:,ok]); pm=dict(zip(te,p))
        sh=[i for i in te if i in SLOPE]
        x=np.array([pm[i] for i in sh]); y=np.array([SLOPE[i] for i in sh]); tg=np.array([tmap[i] for i in sh])
        r=float(stats.pearsonr(x,y)[0])
        nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        # D546's untested hypothesis: is the excess prognostic signal a DISEASE-TRAJECTORY component
        # travelling with pathology, or a resilience one? Condition the prediction-to-slope link on the
        # pathology design plus its curved terms, exactly as the blood arms were attacked.
        from sklearn.linear_model import LinearRegression
        M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
        def _cov(cs):
            o=[]
            for c in cs:
                if c not in M.columns: continue
                v=np.array([float(M.at[i,c]) if (i in M.index and pd.notna(M.at[i,c])) else np.nan for i in sh])
                if np.isfinite(v).sum()<len(v)*0.5: continue
                v[~np.isfinite(v)]=np.nanmean(v); o.append(v)
            return np.column_stack(o) if o else np.empty((len(sh),0))
        C=_cov(design+["tangles","amyloid","braaksc"])
        gp=_cov(["gpath"])
        if gp.shape[1]: C=np.hstack([C,gp**2])
        rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
        r_path=float(stats.pearsonr(rx,ry)[0])
        nrp=np.array([float(stats.pearsonr(rx,rng.permutation(ry))[0]) for _ in range(N_NULL)])
        z_path=float((r_path-nrp.mean())/nrp.std(ddof=1))
        print(f"   conditioned on pathology({C.shape[1]} cov): partial r {r_path:+.8f}  z {z_path:+.3f}",flush=True)
        pred=PRED_SLOPE*r_res+PRED_INT
        se=1/np.sqrt(len(sh)-3)
        lo,hi=np.tanh(np.arctanh(r)-1.96*se),np.tanh(np.arctanh(r)+1.96*se)
        out[label]={"n":len(sh),"r_vs_slope":round(r,4),"z":round(z,3),
                    "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                    "r_vs_residual_heldout":r_res,
                    "EXP161_predicted_r":round(float(pred),4),
                    "ci95":[round(float(lo),4),round(float(hi),4)],
                    "prediction_inside_ci":bool(lo<=pred<=hi),
                    "residual_vs_slope":round(float(stats.pearsonr(tg,y)[0]),4)}
        a=out[label]
        print(f"{label}: n {a['n']}  observed r(pred, slope) {a['r_vs_slope']:+.4f}  z {a['z']:+.2f}  p {a['p']:.4f}",flush=True)
        print(f"   EXP-161 PREDICTED {a['EXP161_predicted_r']:+.4f} | observed 95% CI [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}]"
              f" -> prediction inside CI: {a['prediction_inside_ci']}",flush=True)
        print(f"   (residual vs slope on these donors: {a['residual_vs_slope']:+.4f})",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_vs_decline_pathcond.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/srm_vs_decline_pathcond.json")


if __name__ == "__main__":
    main()
