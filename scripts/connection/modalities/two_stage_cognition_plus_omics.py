"""REALISING the molecular increment: a two-stage model instead of concatenation.

THE PROBLEM THIS SOLVES, stated as EXP-167/168 left it. A single cognitive score beats every
molecular panel (serum +0.5048 vs +0.3523; brain +0.6789 vs +0.3232), yet each panel still ADDS to it
as a partial correlation (+0.1762 and +0.1424, both significant). But pouring the panel and the score
into ONE ridge is WORSE than the score alone (+0.4022 vs +0.5048; +0.6365 vs +0.6789). Thousands of
weak features dilute one strong feature under a shared penalty. I registered that as an ENGINEERING
TASK twice. This is the task.

THE DESIGN, and it respects the asymmetry rather than pretending it is absent:

    STAGE 1  fit cognition alone on the TRAINING donors. One feature, no penalty problem.
    STAGE 2  fit the molecular panel on STAGE 1'S TRAINING RESIDUAL -- what cognition could not
             explain. The panel is therefore never asked to compete with the score, only to explain
             the part left over.
    COMBINE  prediction = stage-1 prediction + stage-2 prediction.

Stage 2's own alpha is chosen by inner CV on the training donors, exactly as every other arm's is, so
this adds no new tuning freedom. Nothing about the held-out donors enters either stage.

FOUR ARMS REPORTED SIDE BY SIDE so the claim is falsifiable:
    cognition alone            the bar
    panel alone                what the molecules do unaided
    naive concatenation        the failure mode being fixed
    two-stage                  the fix

If two-stage beats cognition alone, the increment is realisable and the programme has a usable model.
If it does not, then the partial correlation is real but not exploitable by this route, and that is
worth knowing and registering rather than assuming the fix must work.

Run for BOTH the serum metabolome (ante-mortem, the clinically interesting one) and the SRM brain
panel (post-mortem, the better-powered one).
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
ALPHAS=np.logspace(-1,6,29); N_NULL=200; GAP=3.0
SRM_META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
          "isControl","sample.type","Unnamed: 0","Replicate.Name"}
def num(x):
    try: return float(x)
    except Exception: return np.nan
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
    mod=Ridge(alpha=ba).fit(a_,ytr-ymu)
    return mod.predict(b_)+ymu, mod.predict(a_)+ymu     # held-out AND in-sample training fit
def score(y,p):
    r=float(stats.pearsonr(y,p)[0])
    return r, 1-float(((y-p)**2).sum())/float(((y-y.mean())**2).sum())
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    adeath={str(i):num(a) for i,a in zip(clin["individualID"].astype(str),clin["age_death"])}
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    vis=dict(zip(bs["individualID"].astype(str),bs["visitNumber"]))
    key=lg.set_index(["ID","fu_year"]).sort_index()
    def cog_at_visit(ids):
        out={}
        for i in ids:
            v=vis.get(i)
            if v is None or not np.isfinite(num(v)): continue
            try: row=key.loc[(i,float(v))]
            except KeyError: continue
            if getattr(row,"ndim",1)>1: row=row.iloc[0]
            c=num(row.get("cogn_global"))
            if np.isfinite(c): out[i]=c
        return out
    def cog_pre_death(ids):
        out={}
        for i in ids:
            dd=adeath.get(i)
            if dd is None or not np.isfinite(dd): continue
            g=lg[lg["ID"]==i].dropna(subset=["cogn_global","age_at_visit"])
            if g.empty: continue
            gp=(dd-g["age_at_visit"].map(num)).to_numpy(float)
            k=np.nanargmin(np.abs(gp-GAP))
            if np.isfinite(gp[k]) and gp[k]>=1.0: out[i]=num(g["cogn_global"].to_numpy()[k])
        return out
    def load(which):
        if which=="serum_metabolome":
            d=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
            s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
            d["ID"]=d["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
            d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
            return d[[c for c in d.select_dtypes(include=[np.number]).columns]], True, cog_at_visit
        d=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
        d=d[d["isControl"]!=True].copy()
        d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
        d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
        return d[[c for c in d.columns if c not in SRM_META]].apply(pd.to_numeric,errors="coerce"), False, cog_pre_death
    RES={}
    for which in ("serum_metabolome","srm_brain_panel"):
        X,dolog,cogfn=load(which)
        inside=[i for i in X.index if i in coh]; outside=[i for i in X.index if i not in coh]
        cog=cogfn(list(X.index))
        keep=inside+outside
        m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
        m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
        d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                        AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
        design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
        fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
        tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i]) and i in cog]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i]) and i in cog]
        ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
        R1=X.loc[tr].to_numpy(float); R2=X.loc[te].to_numpy(float)
        if dolog:
            det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
            hm=np.empty(R1.shape[1])
            for j in range(R1.shape[1]):
                g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1.0
            def prep(A):
                A=A.copy()
                for j in range(A.shape[1]):
                    bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
                    if bad.any(): A[bad,j]=hm[j]
                return np.log(A)
            R1,R2=prep(R1),prep(R2)
            ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(det>=0.50)&(R1.std(0)>=0.10)
        else:
            mu=np.nanmean(R1,axis=0)
            for A in (R1,R2):
                bad=np.where(~np.isfinite(A))
                if bad[0].size: A[bad]=np.take(mu,bad[1])
            ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
        R1,R2=R1[:,ok],R2[:,ok]
        C1=np.array([cog[i] for i in tr]).reshape(-1,1); C2=np.array([cog[i] for i in te]).reshape(-1,1)
        print(f"\n=== {which}: train {len(tr)} | held out {len(te)} | features {R1.shape[1]} ===",flush=True)
        arms={}
        p_cog,fit_cog=fitpred(C1,ytr,C2);      arms["cognition_alone"]=p_cog
        p_pan,_      =fitpred(R1,ytr,R2);      arms["panel_alone"]=p_pan
        p_cat,_      =fitpred(np.hstack([R1,C1]),ytr,np.hstack([R2,C2])); arms["naive_concat"]=p_cat
        # TWO-STAGE: panel fits what cognition could not explain, on TRAINING donors only
        resid_tr=ytr-fit_cog
        p_stage2,_=fitpred(R1,resid_tr,R2)
        arms["two_stage"]=p_cog+(p_stage2-resid_tr.mean())
        out={}
        for nm,p in arms.items():
            r,r2=score(yte,p)
            nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
            out[nm]={"r":round(r,4),"r2":round(r2,4),
                     "z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                     "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4)}
            a=out[nm]
            print(f"  {nm:20s} r {a['r']:+.4f}  R2 {a['r2']:+.4f}  z {a['z']:+.2f}  p {a['p']:.4f}",flush=True)
        d_r=out["two_stage"]["r"]-out["cognition_alone"]["r"]
        d_r2=out["two_stage"]["r2"]-out["cognition_alone"]["r2"]
        print(f"  => two-stage minus cognition alone:  dr {d_r:+.4f}   dR2 {d_r2:+.4f}"
              f"   {'GAIN' if d_r2>0 else 'NO GAIN'}",flush=True)
        RES[which]={"n_train":len(tr),"n_heldout":len(te),"n_feat":int(R1.shape[1]),"arms":out,
                    "two_stage_minus_cognition":{"delta_r":round(d_r,4),"delta_r2":round(d_r2,4)}}
    Path("outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json").write_text(json.dumps(RES,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json")


if __name__ == "__main__":
    main()
