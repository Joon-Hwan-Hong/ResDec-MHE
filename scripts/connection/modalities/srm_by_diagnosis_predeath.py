"""The ROSMAP brain SRM proteomics panel on the same held-out design as every other arm.

WHAT THIS IS, after a correction. EXP-146 called label-free mass spectrometry "the largest overlap of
any modality, 487 of 516, larger than the model's own snRNA-seq" and EXP-147 recorded its matrix as
un-located. Both are now resolved: the biospecimen table's "label free mass spectrometry" and the
assay table's `LC-SRM` are ONE assay under two names, and it is a **TARGETED PANEL** -- 67 protein
columns in Round 1, 119 peptide columns in Round 2 -- not a discovery proteome. So the modality is
real and the donor count is real, but "largest modality" was a statement about DONORS, never about
molecular breadth, and it should never have implied a proteome-wide resource.

WHY IT IS STILL WORTH RUNNING. 1,211 donors resolve, 487 inside the 516 and **724 outside**, which is
the largest held-out set of any brain arm in this series (bulk RNA had 195). A targeted panel of ~100
proteins on 724 unseen donors is a well-powered test of whether a small, deliberately chosen protein
set reaches the resilience residual.

SCALE, checked and not assumed: values run from -8.8 to +9.6 with a median of exactly 0 and negatives
present, so the release is ALREADY log-transformed and centred, as its "normalized corrected data"
label says. **No log is applied here.** Applying one would both change the estimator and fail on the
negative values. This is the same check that caught the raw Metabolon peak areas in EXP-151, run
before rather than after.

Process controls (`isControl == True`, 129 and 153 rows) are dropped before anything else. The join
key `subject.id` is the NUMERIC RADC projid and goes through ROSMAP_clinical.csv.

Both rounds are run separately rather than merged, because they are different feature sets measured
on overlapping samples and merging them would silently create a wider panel than either release.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200
META_COLS={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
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
    return Ridge(alpha=ba).fit(a_,ytr-ymu).predict(b_)+ymu,ba
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    out={}
    for fn,label in (("srm_data_1226.txt","SRM_round1_67prot"),("final_srm_data.txt","SRM_round2_119pep")):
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
        M=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        R1=X.loc[tr].to_numpy(float); R2=X.loc[te].to_numpy(float)
        # ALREADY log-scale and centred (min -8.8, median 0, negatives present) -> NO log.
        # The few NaNs are imputed at the TRAINING column mean, computed once and applied to both.
        mu=np.nanmean(R1,axis=0)
        for A in (R1,R2):
            bad=np.where(~np.isfinite(A))
            if bad[0].size: A[bad]=np.take(mu,bad[1])
        ok=np.isfinite(R1).all(0)&np.isfinite(R2).all(0)&(R1.std(0)>0)
        ytr=np.array([tmap[i] for i in tr]); yte=np.array([tmap[i] for i in te])
        p,alpha=fitpred(R1[:,ok],ytr,R2[:,ok])
        r=float(stats.pearsonr(yte,p)[0]); rho=float(stats.spearmanr(yte,p)[0])
        r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
        nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        # STRATIFY by clinical diagnosis AT DEATH. Unlike the blood arms there is no draw visit --
        # brain tissue is taken post mortem -- so the stratum is `cogdx` from the cross-sectional
        # metadata, the diagnosis nearest the end of life, NOT `dcfdx` at a draw. That is a different
        # question from EXP-158's and the two must not be tabulated as if they were the same: the
        # blood arms ask "does the marker work in people who were normal WHEN SAMPLED", this asks
        # "does it work in people who were never diagnosed".
        # RANGE-RESTRICTION FIX. Stratifying by `cogdx` AT DEATH truncates the target by construction:
        # the residual is cognition-at-death minus pathology, so an "unimpaired at death" stratum is
        # selected on the very outcome the target is built from. Measured directly: residual SD by
        # cogdx stratum is 0.61 / 0.62 / 0.94, against the blood arms' near-equal 0.96 / 1.02 / 0.92
        # where the diagnosis was taken at a DRAW visit years earlier.
        # So the diagnosis is taken from the longitudinal table at the visit CLOSEST TO 3 YEARS BEFORE
        # DEATH -- matching the blood arms' median draw-to-death interval of 2.96 y -- which restores
        # a stratifier measured at a different time from the target's outcome.
        _lg=pd.read_csv(B/"metadata/from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv",low_memory=False)
        _lg["ID"]=_lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None)
        _lg=_lg[_lg["ID"].notna()]
        _ad={str(i):num(a) for i,a in zip(clin["individualID"].astype(str),clin["age_death"])}
        _dx={}
        for _i,_g in _lg.groupby("ID"):
            _d=_ad.get(_i)
            if _d is None or not np.isfinite(_d): continue
            _g=_g.dropna(subset=["dcfdx","age_at_visit"])
            if _g.empty: continue
            _gap=(_d-_g["age_at_visit"].map(num)).to_numpy(float)
            _k=np.nanargmin(np.abs(_gap-3.0))
            if not np.isfinite(_gap[_k]) or _gap[_k]<1.0: continue   # need a real pre-death gap
            _dx[_i]=(num(_g["dcfdx"].to_numpy()[_k]),float(_gap[_k]))
        cogdx=np.array([_dx[i][0] if i in _dx else np.nan for i in te])
        _gaps=np.array([_dx[i][1] for i in te if i in _dx])
        print(f"   diagnosis taken a median {np.median(_gaps):.2f} y before death "
              f"(IQR {np.percentile(_gaps,25):.2f}-{np.percentile(_gaps,75):.2f}) for {len(_gaps)} of {len(te)} donors",flush=True)
        for lab,f in (("no impairment ~3y pre-death (dcfdx 1)",lambda v:v==1),
                      ("MCI ~3y pre-death (dcfdx 2-3)",lambda v:v in (2,3)),
                      ("dementia ~3y pre-death (dcfdx >=4)",lambda v:v>=4)):
            m=np.array([np.isfinite(v) and f(v) for v in cogdx])
            if m.sum()<25:
                print(f"     {lab:36s} n {int(m.sum()):3d} -- too few",flush=True); continue
            rr=float(stats.pearsonr(yte[m],p[m])[0])
            nn=np.array([float(stats.pearsonr(rng.permutation(yte[m]),p[m])[0]) for _ in range(N_NULL)])
            zz=float((rr-nn.mean())/nn.std(ddof=1))
            print(f"     {lab:36s} n {int(m.sum()):3d}  r {rr:+.4f}  z {zz:+.2f}  "
                  f"p {(int((nn>=rr).sum())+1)/(N_NULL+1):.4f}  | residual SD {yte[m].std(ddof=1):.4f}",flush=True)
            out.setdefault(label+"|strata",{})[lab]={"n":int(m.sum()),"r":round(rr,4),"z":round(zz,3),
                "p":round((int((nn>=rr).sum())+1)/(N_NULL+1),4),"target_sd":round(float(yte[m].std(ddof=1)),4)}
        gp=np.array([num(M.at[i,"gpath"]) if i in M.index else np.nan for i in te]); og=np.isfinite(gp)
        cg=np.array([num(M.at[i,"cogn_global"]) if i in M.index else np.nan for i in te]); oc=np.isfinite(cg)
        out[label]={"n_train":len(tr),"n_heldout":len(te),"n_feat":int(ok.sum()),"alpha":float(alpha),
                    "r":round(r,4),"spearman":round(rho,4),"r2":round(r2,4),
                    "z":round(z,3),"p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                    "offset":round(float(p.mean()-yte.mean()),4),
                    "pred_vs_gpath_r":round(float(stats.pearsonr(p[og],gp[og])[0]),4),
                    "pred_vs_cogn_r":round(float(stats.pearsonr(p[oc],cg[oc])[0]),4)}
        a=out[label]
        print(f"{label}: train {a['n_train']} held-out {a['n_heldout']} feats {a['n_feat']} alpha {a['alpha']:.4g}",flush=True)
        print(f"   r {a['r']:+.4f} rho {a['spearman']:+.4f} R2 {a['r2']:+.4f} z {a['z']:+.2f} p {a['p']:.4f} offset {a['offset']:+.3f}",flush=True)
        print(f"   vs gpath {a['pred_vs_gpath_r']:+.4f} | vs cogn_global {a['pred_vs_cogn_r']:+.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/srm_by_diagnosis_predeath.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/srm_by_diagnosis_predeath.json")


if __name__ == "__main__":
    main()
