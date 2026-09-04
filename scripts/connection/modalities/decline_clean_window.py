"""The FULLY CLEAN decline test D530 named: fit the slope only on visits well separated from death.

D530 showed the residual-vs-slope correlation was partly circular (the target's outcome is
effectively the slope's last point) and dropping the final assessment cut r from +0.5319 to +0.3607.
It also said dropping one or two visits REDUCES the dependency without eliminating it, because
cognition is autocorrelated, and that the clean version fits the slope on early post-draw visits only.

THIS IS THAT VERSION. The slope is fitted only on assessments that are at least GAP years BEFORE
death, so the window the trajectory is measured in is separated from the endpoint the target is built
from by a real time gap rather than by a count of visits. Three gaps are reported, because the
correct separation is not obvious and picking one silently would be a method choice hidden as an
implementation detail.

If r stays near +0.35 as the gap widens, the association is between the trajectory and the endpoint
and not between the endpoint and itself. If it decays toward zero with gap, then what looked like
prognosis was proximity to death.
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
def num(x):
    try: return float(x)
    except Exception: return np.nan
def main():
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    adeath={str(i):num(a) for i,a in zip(cl["individualID"].astype(str),cl["age_death"])}
    sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
    vismap=dict(zip(sm["projid"].astype(str),sm["Visit"]))
    # age_death in the SomaScan metadata is NOT top-coded; prefer it, fall back to clinical
    for i,a in zip(sm["projid"].astype(str),sm["age_death"].map(num)):
        if np.isfinite(a): adeath[i]=a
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
    for gap in (0.0,1.0,2.0,3.0):
        sl={}
        for i,g in lg[lg["ID"].isin(vismap)].groupby("ID"):
            v=vismap.get(i); ad=adeath.get(i,np.nan)
            if v is None or not np.isfinite(float(v)) or not np.isfinite(ad): continue
            a=g[g["fu_year"]>=float(v)].dropna(subset=["cogn_global","age_at_visit"])
            a=a[a["age_at_visit"].map(num) <= ad-gap]        # only visits >= gap years BEFORE death
            if len(a)<3: continue
            x=a["age_at_visit"].to_numpy(float); y=a["cogn_global"].to_numpy(float)
            if np.ptp(x)<1.0: continue
            sl[i]=float(np.polyfit(x,y,1)[0])
        sh=[i for i in sl if i in tmap and np.isfinite(tmap[i])]
        if len(sh)<30:
            print(f"  gap {gap:.0f}y: only {len(sh)} donors, skipping",flush=True); continue
        yy=np.array([sl[i] for i in sh]); tt=np.array([tmap[i] for i in sh])
        r,p=stats.pearsonr(tt,yy)
        out[f"gap{gap:.0f}y"]={"n":len(sh),"r":round(float(r),4),
                               "rho":round(float(stats.spearmanr(tt,yy)[0]),4),"p":float(p)}
        print(f"  slope uses only visits >= {gap:.0f}y before death: n {len(sh):3d}  "
              f"residual vs slope r {r:+.4f}  rho {stats.spearmanr(tt,yy)[0]:+.4f}  p {p:.3g}",flush=True)
    Path("outputs/canonical/modalities_snapshot/decline_clean_window.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/decline_clean_window.json")


if __name__ == "__main__":
    main()
