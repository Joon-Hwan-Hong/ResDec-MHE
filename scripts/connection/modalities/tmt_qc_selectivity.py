"""Does TMT lose the INFORMATIVE proteins specifically, or lose them at random?

EXP-165 showed the SRM panel beats TMT on the same proteins (+0.2597 against +0.0066 at matched
training size) and pointed at the QC as the mechanism: only 34 of the 62 shared symbols survive TMT's
training-only filter. That is suggestive but incomplete, because "TMT drops half of them" is
compatible with two very different worlds:

  RANDOM LOSS   TMT drops proteins for reasons unrelated to whether they carry resilience signal.
                Then the remaining 34 should still work, and TMT's failure is about the PRECISION of
                what survives, not about WHICH survives.
  SELECTIVE LOSS TMT preferentially loses exactly the informative ones. Then panel design has a rule
                attached to it: a discovery assay cannot substitute for a targeted one BECAUSE the
                analytes worth targeting are the ones it measures worst.

THE TEST. Each SRM protein is scored for how much it carries the resilience residual, measured ON THE
SRM SIDE and on TRAINING DONORS ONLY (so nothing about the held-out set or about TMT informs the
ranking). Then ask whether that score differs between the SRM proteins TMT keeps and the ones TMT
drops, by Mann-Whitney, which does not assume a distribution over 62 points.

If the kept and dropped groups do not differ, the loss is random with respect to signal and EXP-165's
mechanism is precision alone. If the dropped ones score higher, the loss is selective and the finding
generalises into a design rule.

Also reported for completeness: TMT's own detection rate and log-sd for each shared symbol, which are
the two quantities the QC actually thresholds on, so the reader can see WHAT was dropped and not only
how many.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
D1=B/"brain_proteomics_srm"; D2=B/"brain_proteomics_tmt"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
      "isControl","sample.type","Unnamed: 0","Replicate.Name"}
MIN_DETECT=0.50; MIN_SD=0.10
def main():
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    # ---- SRM side: per-protein |Spearman| with the residual, TRAINING donors only ----
    s=pd.read_csv(D1/"srm_data_1226.txt",sep="\t",low_memory=False)
    s=s[s["isControl"]!=True].copy()
    s["ID"]=s["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    s=s[s["ID"].notna()].drop_duplicates("ID").set_index("ID")
    srm_cols=[c for c in s.columns if c not in META]
    inside=[i for i in s.index if i in coh]; outside=[i for i in s.index if i not in coh]
    keep=inside+outside
    m2=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    m2=m2.loc[[x for x in keep if x in m2.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(m2,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
    ytr=np.array([tmap[i] for i in tr])
    score={}
    for c in srm_cols:
        v=pd.to_numeric(s.loc[tr,c],errors="coerce").to_numpy(float)
        ok=np.isfinite(v)
        if ok.sum()<len(v)*0.5 or np.nanstd(v[ok])==0: continue
        rho=stats.spearmanr(v[ok],ytr[ok])[0]
        if np.isfinite(rho):
            base=c.split("_")[0]
            score[base]=max(score.get(base,0.0),abs(float(rho)))
    print(f"SRM proteins scored on {len(tr)} TRAINING donors: {len(score)} base symbols",flush=True)
    # ---- TMT side: detection rate and log-sd on the SAME training donors ----
    m=pd.read_csv(D2/"C1.median_polish_corrected_relative_reporter_abundance-8817x400.csv",low_memory=False)
    sym=np.array([str(x).split("|")[0] for x in m.iloc[:,0]])
    sm=pd.read_csv(D2/"rosmap_50batch_specimen_metadata_for_batch_correction.csv",low_memory=False)
    import re
    def norm(k):
        mm=re.match(r"^b0*(\d+)\.(.+)$", str(k))
        return f"b{int(mm.group(1))}.{mm.group(2)}" if mm else str(k)
    ch2id={norm(k):str(v) for k,v in zip(sm["batch.channel"],sm["IndividualID"])}
    cols=[c for c in m.columns[1:] if ch2id.get(norm(c),"nan") not in ("nan","None","")]
    ids=[ch2id[norm(c)] for c in cols]
    tr_tmt=[k for k,d in enumerate(ids) if d in coh]
    X=m[cols].to_numpy(float).T[tr_tmt]      # TMT training donors x proteins
    det=np.array([np.mean(np.isfinite(X[:,j])&(X[:,j]>0)) for j in range(X.shape[1])])
    with np.errstate(invalid="ignore",divide="ignore"):
        L=np.log(np.where(np.isfinite(X)&(X>0),X,np.nan))
    sd=np.nanstd(L,axis=0)
    rows=[]
    for base,sc in score.items():
        j=np.flatnonzero(sym==base)
        if j.size==0: continue
        j=j[0]
        rows.append({"protein":base,"srm_signal":round(sc,4),
                     "tmt_detect":round(float(det[j]),4),"tmt_log_sd":round(float(sd[j]),4),
                     "tmt_kept":bool(det[j]>=MIN_DETECT and np.isfinite(sd[j]) and sd[j]>=MIN_SD)})
    df=pd.DataFrame(rows)
    kept=df[df["tmt_kept"]]["srm_signal"].to_numpy()
    drop=df[~df["tmt_kept"]]["srm_signal"].to_numpy()
    print(f"\nshared symbols scored on both sides: {len(df)}  (TMT keeps {len(kept)}, drops {len(drop)})",flush=True)
    print(f"  SRM |rho| among TMT-KEPT    : median {np.median(kept):.4f}  mean {kept.mean():.4f}",flush=True)
    print(f"  SRM |rho| among TMT-DROPPED : median {np.median(drop):.4f}  mean {drop.mean():.4f}",flush=True)
    u,p=stats.mannwhitneyu(drop,kept,alternative="two-sided")
    print(f"  Mann-Whitney (dropped vs kept): U {u:.1f}, p {p:.4f}",flush=True)
    verdict=("SELECTIVE -- TMT preferentially loses the informative proteins" if p<0.05 and np.median(drop)>np.median(kept)
             else "NOT SELECTIVE -- the loss is unrelated to how much signal a protein carries")
    print(f"  => {verdict}",flush=True)
    print(f"\n  top SRM-signal proteins and whether TMT keeps them:",flush=True)
    for _,r in df.sort_values("srm_signal",ascending=False).head(12).iterrows():
        print(f"    {r['protein']:10s} SRM |rho| {r['srm_signal']:.4f}  TMT detect {r['tmt_detect']:.2f} "
              f"log-sd {r['tmt_log_sd']:.3f}  kept={r['tmt_kept']}",flush=True)
    df.to_csv("outputs/canonical/modalities_snapshot/tmt_qc_selectivity.csv",index=False)
    Path("outputs/canonical/modalities_snapshot/tmt_qc_selectivity.json").write_text(json.dumps(
        {"n_shared":len(df),"n_kept":int(len(kept)),"n_dropped":int(len(drop)),
         "median_signal_kept":round(float(np.median(kept)),4),
         "median_signal_dropped":round(float(np.median(drop)),4),
         "mannwhitney_u":float(u),"p":round(float(p),4),"verdict":verdict},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/tmt_qc_selectivity.{csv,json}")


if __name__ == "__main__":
    main()
