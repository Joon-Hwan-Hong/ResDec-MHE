"""Is r(resilience residual, future decline slope) = +0.5228 partly CIRCULAR? Attack it.

EXP-155 reported that the post-mortem resilience residual correlates with a living donor's
subsequent cognitive decline rate at r +0.5228 (n 524, p 4.3e-38), and called it the first evidence
that the estimand means something before death.

THE THREAT. The residual is `cogn_global at death` minus a pathology fit. The slope is an OLS fit
through the cognitive assessments running FROM the draw UP TO death. Exact equality between the
target's outcome and the last assessment is 0 percent -- but the mean absolute difference is
**0.0235**, on a scale where the residual's sd is about 0.95 and the annual slope about -0.16. So the
target's outcome is effectively the LAST POINT of the trajectory being fitted. A donor with high
final cognition then gets BOTH a high residual AND a shallower slope, mechanically, with no biology
involved.

THE TEST. Recompute each donor's slope with the FINAL assessment dropped, so the endpoint the target
is built from is not among the points the slope is fitted through, and re-correlate. Reported at
three severities because dropping one point may not be enough if the last few visits are close
together:

    drop 0   the original, for reference
    drop 1   the final assessment excluded
    drop 2   the final two excluded

Donors need >= 3 remaining assessments spanning >= 1 year after each drop, so n falls as the drop
deepens; n is printed with every figure. If r survives at drop 1 and drop 2, the association is not
an artifact of the shared endpoint. If it collapses, EXP-155's headline is retracted.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]

def main():
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
    vismap=dict(zip(sm["projid"].astype(str),sm["Visit"]))     # the n=524 set, the best powered one
    ids=[i for i in vismap]
    d=md[md["ROSMAP_IndividualID"].isin(ids)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in ids if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    inside=[x for x in d2["ROSMAP_IndividualID"].astype(str) if x in coh]
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    out={}
    for drop in (0,1,2):
        sl={}
        for i,g in lg[lg["ID"].isin(vismap)].groupby("ID"):
            v=vismap.get(i)
            if v is None or not np.isfinite(float(v)): continue
            a=g[g["fu_year"]>=float(v)].dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year")
            if drop: a=a.iloc[:-drop] if len(a)>drop else a.iloc[0:0]
            if len(a)<3: continue
            x=a["age_at_visit"].to_numpy(float); y=a["cogn_global"].to_numpy(float)
            if np.ptp(x)<1.0: continue
            sl[i]=float(np.polyfit(x,y,1)[0])
        sh=[i for i in sl if i in tmap and np.isfinite(tmap[i])]
        yy=np.array([sl[i] for i in sh]); tt=np.array([tmap[i] for i in sh])
        r,p=stats.pearsonr(tt,yy); rho=stats.spearmanr(tt,yy)[0]
        out[f"drop{drop}"]={"n":len(sh),"r":round(float(r),4),"rho":round(float(rho),4),"p":float(p)}
        print(f"  drop {drop} final visit(s): n {len(sh):3d}  residual vs slope  r {r:+.4f}  rho {rho:+.4f}  p {p:.3g}",flush=True)
    Path("outputs/canonical/modalities_snapshot/decline_circularity_check.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/decline_circularity_check.json")


if __name__ == "__main__":
    main()
