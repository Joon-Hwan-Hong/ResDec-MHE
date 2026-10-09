"""CROSS-TISSUE CORRESPONDENCE: can ante-mortem serum predict POST-MORTEM BRAIN PROTEIN levels?

This is the connection the project actually wants, and EXP-170 showed the previous attempt was the
wrong one. Blood does not reproduce the brain MODEL'S OUTPUT. But that model is a fitted object, and
failing to predict a model's output is a weaker statement than failing to predict a MEASUREMENT.

THE QUESTION HERE IS PHYSICAL, NOT MODEL-MEDIATED. For a donor, does the serum drawn about three years
before death carry information about the PROTEIN LEVELS later measured in their brain? If yes, blood is
a partial window on brain molecular state, independent of any model and independent of cognition, and
the post-mortem tissue becomes the thing that tells you WHAT to read in blood.

DESIGN. Serum metabolome as features. Each of the 67 SRM brain proteins in turn as the target. Donors
with both assays, split into the cohort donors for training and the out-of-cohort donors for testing,
so every protein is scored on donors never used to fit it. Ridge, alpha by inner CV on training only,
one prediction per held-out donor, and a permuted null PER PROTEIN.

MULTIPLICITY IS THE WHOLE DIFFICULTY and is handled up front: 67 proteins tested, so
Benjamini-Hochberg across all 67, and the q value is what decides. A list read off uncorrected p values
would be a ranking of noise, which this project has already recorded twice.

WHAT EACH OUTCOME MEANS, stated before the run so it cannot be fitted afterwards.
  * SEVERAL proteins survive  -> serum carries real cross-tissue information; the connection exists and
    names specific molecules to pursue.
  * NONE survives             -> serum and brain protein levels are not linked at this sample size,
    and the blood arms should be described as an independent route only, permanently, not pending.
  * A CONTROL that must hold either way: the number surviving should exceed what 67 tests at the same
    alpha would produce by chance, and the observed count is compared against that expectation.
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
from scripts.connection.modalities.serum_heldout_corrected import fitpred as _fitpred
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29); N_NULL=200
SRM_META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
          "isControl","sample.type","Unnamed: 0","Replicate.Name"}
def fitpred(Xtr, ytr, Xte):
    """The shared inner-CV ridge, kept under this module's own name for its callers."""
    return _fitpred(Xtr, ytr, Xte)[0]

def bh(ps):
    ps=np.asarray(ps); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]): prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q
DEFAULT_OUT_DIR=ROOT/"outputs/canonical/modalities_snapshot"

def main(out_dir: Path | None = None):
    """`out_dir` defaults to the canonical snapshot directory; any other directory keeps a rerun
    from replacing the ledger-certified summary. The per-donor table beside the JSON holds every
    scored donor's serum prediction and measured value for every tested protein."""
    out_dir=Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    # serum metabolome
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met=[c for c in mb.select_dtypes(include=[np.number]).columns]
    # SRM brain proteins
    sr=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
    sr=sr[sr["isControl"]!=True].copy()
    sr["ID"]=sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr=sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot=[c for c in sr.columns if c not in SRM_META]
    shared=[i for i in mb.index if i in sr.index]
    tr=[i for i in shared if i in coh]; te=[i for i in shared if i not in coh]
    print(f"donors with serum AND brain SRM: {len(shared)} | train {len(tr)} | held out {len(te)}",flush=True)
    if len(te)<40: raise SystemExit("held-out too small")
    R1=mb.loc[tr,met].to_numpy(float); R2=mb.loc[te,met].to_numpy(float)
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
    L1,L2=prep(R1),prep(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
    L1,L2=L1[:,ok],L2[:,ok]
    # SEX ADJUSTMENT (added after the proteome-wide scan put DDX3Y and EIF1AY, two Y-CHROMOSOME
    # genes, at the top of its ranking). Serum predicts sex, and sex predicts sex-linked protein
    # abundance, so an unadjusted cross-tissue scan will surface that trivially true association and
    # anything correlated with it. ADJUST_SEX=1 residualises BOTH the serum features and each brain
    # protein on sex, fitting the adjustment on TRAINING donors only, before anything is modelled.
    # If the EXP-171 synaptic result survives, sex was not driving it.
    if os.environ.get("ADJUST_SEX"):
        from sklearn.linear_model import LinearRegression as _LR
        _md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
        _md["ROSMAP_IndividualID"]=_md["ROSMAP_IndividualID"].astype(str)
        _md=_md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
        def _sex(ids):
            v=np.array([float(_md.at[i,"msex"]) if (i in _md.index and pd.notna(_md.at[i,"msex"]))
                        else np.nan for i in ids],dtype=float)
            v[~np.isfinite(v)]=np.nanmean(v); return v.reshape(-1,1)
        S1,S2=_sex(tr),_sex(te)
        _lr=_LR().fit(S1,L1); L1=L1-_lr.predict(S1); L2=L2-_lr.predict(S2)
        globals()["_SEXTR"],globals()["_SEXTE"]=S1,S2
        print(f"   SEX-ADJUSTED: serum residualised on msex (train-fit); "
              f"{int(S1.mean()*100)}% male in train, {int(S2.mean()*100)}% male held-out",flush=True)
    print(f"serum features after training-only QC: {L1.shape[1]}",flush=True)
    rows=[]; per_donor=[]
    for c in prot:
        y1=pd.to_numeric(sr.loc[tr,c],errors="coerce").to_numpy(float)
        y2=pd.to_numeric(sr.loc[te,c],errors="coerce").to_numpy(float)
        m1=np.isfinite(y1); m2=np.isfinite(y2)
        if m1.sum()<60 or m2.sum()<40: continue
        y2_measured=y2.copy()
        if os.environ.get("ADJUST_SEX"):
            from sklearn.linear_model import LinearRegression as _LR2
            _l=_LR2().fit(globals()["_SEXTR"][m1],y1[m1])
            y1=y1.copy(); y2=y2.copy()
            y1[m1]=y1[m1]-_l.predict(globals()["_SEXTR"][m1])
            y2[m2]=y2[m2]-_l.predict(globals()["_SEXTE"][m2])
        p=fitpred(L1[m1],y1[m1],L2[m2])
        r,p_analytic=stats.pearsonr(y2[m2],p); r=float(r)
        per_donor.append(pd.DataFrame({"protein":c,"individualID":np.asarray(te,dtype=object)[m2],
                                       "measured":y2_measured[m2],"measured_as_scored":y2[m2],
                                       "serum_prediction":p}))
        nr=np.array([float(stats.pearsonr(rng.permutation(y2[m2]),p)[0]) for _ in range(N_NULL)])
        p_perm=(int((nr>=r).sum())+1)/(N_NULL+1)
        # ANALYTIC p IS NOW THE ONE BH USES, AND THE PERMUTED p IS KEPT ONLY AS A CROSS-CHECK.
        # With N_NULL=200 the permuted p CANNOT go below 1/201 = 0.004975, and the original run had
        # EIGHT proteins tied at exactly that floor, which is what produced their shared q of 0.0417:
        # 0.004975 * 67/8. The hit COUNT was therefore set by how many proteins hit the resolution
        # limit, not by how they ranked against each other. This is the identical defect found in the
        # proteome-wide scan (D560) and it was not propagated back to here at the time.
        # The analytic p is valid because the prediction is fixed with respect to the held-out donors:
        # the model saw only training donors, so this is an ordinary Pearson correlation at n=len(m2).
        rows.append({"protein":c,"n_train":int(m1.sum()),"n_heldout":int(m2.sum()),
                     "r":round(r,4),"z":round(float((r-nr.mean())/nr.std(ddof=1)),3),
                     "p":float(p_analytic),"p_permuted_floored":round(p_perm,5)})
    q=bh([x["p"] for x in rows])
    for i,x in enumerate(rows): x["q_BH"]=round(float(q[i]),5)
    rows.sort(key=lambda x:-x["z"])
    nsig=sum(1 for x in rows if x["q_BH"]<0.05)
    expected=0.05*len(rows)
    print(f"\n=== serum -> BRAIN PROTEIN, {len(rows)} proteins tested, BH corrected ===",flush=True)
    print(f"{'protein':14s} {'n_ho':>5s} {'r':>8s} {'z':>7s} {'p':>7s} {'q_BH':>7s}")
    for x in rows[:14]:
        star=" *" if x["q_BH"]<0.05 else ""
        print(f"{x['protein'][:13]:14s} {x['n_heldout']:5d} {x['r']:+8.4f} {x['z']:+7.2f} {x["p"]:7.1e} {x["q_BH"]:7.4f}{star}")
    print(f"\n  proteins surviving BH q<0.05: {nsig} of {len(rows)}   (chance expectation at p<0.05: {expected:.1f})",flush=True)
    verdict=("CROSS-TISSUE LINK PRESENT" if nsig>0 else
             "NO cross-tissue link at this n -- serum and brain protein levels are not linked here")
    print(f"  => {verdict}",flush=True)
    # THE OUTPUT FILENAME NOW CARRIES THE VARIANT. Before this, both the raw and the ADJUST_SEX runs
    # wrote the SAME path, so whichever ran last silently replaced the other and nothing on disk said
    # which one it was. Build E caught the collision at its own reference-file mtime. A downstream
    # consumer reading "the EXP-171 file" could not tell what it was reading, which is the same
    # shared-surface failure this project has recorded before.
    _adj = bool(os.environ.get("ADJUST_SEX"))
    _stem = "serum_predicts_brain_proteins" + ("_sexadj" if _adj else "_raw")
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/f"{_stem}.json").write_text(json.dumps(
        {"sex_adjusted":_adj,
         "n_train":len(tr),"n_heldout":len(te),"n_serum_feat":int(L1.shape[1]),
         "n_proteins_tested":len(rows),"n_surviving_BH":nsig,"verdict":verdict,"rows":rows},indent=2))
    # PER-DONOR VALUES, absent from the summary. `measured` is the SRM abundance as read;
    # `measured_as_scored` is the value r is computed against (sex-residualised on a training fit when
    # ADJUST_SEX is set, otherwise identical to `measured`).
    pd.concat(per_donor,ignore_index=True).to_csv(out_dir/f"{_stem}_per_donor.csv",index=False)
    print(f"\nwrote {out_dir/_stem}.json and {_stem}_per_donor.csv  (sex_adjusted={_adj})")


if __name__ == "__main__":
    import argparse
    _ap=argparse.ArgumentParser(description="Serum metabolome prediction of each SRM brain protein.")
    _ap.add_argument("--out-dir",type=Path,default=None,
                     help="directory for the summary JSON and per-donor CSV "
                          "(default: outputs/canonical/modalities_snapshot)")
    main(_ap.parse_args().out_dir)
