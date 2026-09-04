"""The ROSMAP TMT DISCOVERY proteome on the standard held-out design. 8,817 proteins.

WHY THIS AND NOT THE SRM PANEL AGAIN. EXP-162's SRM arm is a TARGETED panel of 67 proteins chosen on
prior AD knowledge, which is why its efficiency (67 proteins reaching r +0.3158) must not be read as
an architecture result. TMT quantitation is the opposite: an unbiased discovery proteome, **8,817
proteins x 400 channels**, median-polish batch-corrected (file `C1....8817x400.csv`, 53.5 MB). It
answers the question the SRM panel cannot: does a brain proteome carry resilience signal when the
proteins are NOT pre-selected for relevance?

DONORS: 400 channels carry an IndividualID (the 100 GIS global-internal-standard channels are already
excluded from this matrix), **188 inside the 516 and 212 outside** -- smaller than SRM's 487/716 but a
genuine held-out set.

SCALE CHECKED BEFORE MODELLING, which is now the standing discipline after EXP-151: values run 0.73
to 1.6e6 with a median of 3,101, no negatives, and a per-protein sd ratio of **662x**. It is LINEAR
reporter abundance, so a log IS required here -- the opposite of the SRM release, which was already
log-scale and centred. Two proteomics releases from the same consortium on opposite scales is exactly
why the check is run per dataset rather than assumed from the assay type.

PIPELINE, identical to every other arm: below-detection half-min computed from the TRAINING donors
only and applied unchanged to the held-out (7.29 percent of cells are missing), then log, then QC on
training donors only (detected in >= 50 percent, log-sd >= 0.10), then ridge with inner-CV alpha, one
prediction of the held-out donors, 200 permuted draws.

Rows are keyed `SYMBOL|UNIPROT`, so the protein identity is carried and a pathway-level follow-up is
possible without another download.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_tmt"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200; MIN_DETECT=0.50
# MIN_SD is now a swept parameter. The QC-selectivity table showed TMT's dropped proteins are
# DETECTED in 100 percent of donors and fail only on variance (log-sd 0.089 to 0.099 against a
# 0.10 threshold) -- TMT reporter-ion ratio compression, not missingness. A threshold that sits
# exactly in that band is doing a great deal of work, so it must be shown not to be the cause of
# the null rather than assumed innocent.
MIN_SD=float(os.environ.get('MIN_SD','0.10'))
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
    m=pd.read_csv(D/"C1.median_polish_corrected_relative_reporter_abundance-8817x400.csv",low_memory=False)
    prot=m.iloc[:,0].astype(str).to_numpy()
    M=m.iloc[:,1:]
    sm=pd.read_csv(D/"rosmap_50batch_specimen_metadata_for_batch_correction.csv",low_memory=False)
    # JOIN BUG FIXED (2026-08-19). The matrix zero-pads the batch number (`b01.127C`) and the
    # specimen metadata does not (`b1.127C`), so batches 1-9 silently failed to match and 72 of 400
    # channels were dropped -- a 22 percent data loss that looked like missing metadata. Both sides
    # are normalised to an unpadded batch number before joining, and the recovered count is asserted.
    import re as _re
    def _norm(k):
        mm=_re.match(r"^b0*(\d+)\.(.+)$", str(k))
        return f"b{int(mm.group(1))}.{mm.group(2)}" if mm else str(k)
    ch2id={_norm(k):str(v) for k,v in zip(sm["batch.channel"], sm["IndividualID"])}
    cols=[c for c in M.columns if ch2id.get(_norm(c),"nan") not in ("nan","None","")]
    ids=[ch2id[_norm(c)] for c in cols]
    assert len(cols)>=395, f"expected ~400 joined channels, got {len(cols)} -- the key normalisation is wrong"
    # one channel per donor; assert rather than assume, a duplicate would leak across the split
    assert len(set(ids))==len(ids), "a donor appears in more than one channel; de-duplicate first"
    X=M[cols].to_numpy(float).T          # donors x proteins
    inside=[i for i,d in enumerate(ids) if d in coh]; outside=[i for i,d in enumerate(ids) if d not in coh]
    print(f"channels with a donor {len(ids)} | in cohort {len(inside)} | held out {len(outside)}",flush=True)
    keep=[ids[i] for i in inside]+[ids[i] for i in outside]
    d0=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d0=d0.loc[[x for x in keep if x in d0.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d0,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    inside_ids=set(ids[i] for i in inside)
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(inside_ids)],target="cogn_global",axes=design)
    tmap=dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
    MM=d2.set_index(d2["ROSMAP_IndividualID"].astype(str))
    tr=[i for i in inside if ids[i] in tmap and np.isfinite(tmap[ids[i]])]
    te=[i for i in outside if ids[i] in tmap and np.isfinite(tmap[ids[i]])]
    R1,R2=X[tr],X[te]
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def prep(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A)                      # LINEAR reporter abundance -> log IS required
    L1,L2=prep(R1),prep(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=MIN_DETECT)&(L1.std(0)>=MIN_SD)
    # RESTRICTED ARM. 62 of the SRM panel's 66 symbols are present here, so restricting TMT to exactly
    # those separates two explanations of the full proteome's null: is it the IDENTITY of the proteins
    # (prior knowledge picks the informative ones) or the ASSAY (SRM measures them better than TMT)?
    # Same donors, same pipeline, same held-out set -- only the column set changes.
    _srm={"AK4","ANKRD40","AP2A2","APOE","APP","BCL2L1","BIN1","C1QA","CD2AP","CD44","CD47","CPLX2",
          "DOCK2","FBXO2","GFAP","GPNMB","HLA-DRA","INPP5D","ITGAM","MS4A4A","MS4A6A","NEFL","NRGN",
          "PICALM","PLCG2","PSEN1","PTK2B","RIN3","SNAP25","SORL1","SYT1","TREM2","TYROBP","VGF"}
    _sym=np.array([str(x).split("|")[0] for x in prot])
    if os.environ.get("RESTRICT_TO_SRM"):
        import csv as _csv
        _s=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",nrows=2,low_memory=False)
        _cols={c.split("_")[0] for c in _s.columns if c not in {
            "sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
            "isControl","sample.type","Unnamed: 0","Replicate.Name"}}
        ok=ok & np.isin(_sym,list(_cols))
        print(f"   RESTRICTED to the SRM panel's symbols: {int(ok.sum())} TMT columns retained",flush=True)
    ytr=np.array([tmap[ids[i]] for i in tr]); yte=np.array([tmap[ids[i]] for i in te])
    p,alpha=fitpred(L1[:,ok],ytr,L2[:,ok])
    r=float(stats.pearsonr(yte,p)[0]); rho=float(stats.spearmanr(yte,p)[0])
    r2=1-float(((yte-p)**2).sum())/float(((yte-yte.mean())**2).sum())
    nr=np.array([float(stats.pearsonr(rng.permutation(yte),p)[0]) for _ in range(N_NULL)])
    z=float((r-nr.mean())/nr.std(ddof=1))
    gp=np.array([num(MM.at[ids[i],"gpath"]) if ids[i] in MM.index else np.nan for i in te]); og=np.isfinite(gp)
    cg=np.array([num(MM.at[ids[i],"cogn_global"]) if ids[i] in MM.index else np.nan for i in te]); oc=np.isfinite(cg)
    out={"n_train":len(tr),"n_heldout":len(te),"n_proteins_total":int(X.shape[1]),
         "n_proteins_passing_QC":int(ok.sum()),"alpha":float(alpha),
         "r":round(r,4),"spearman":round(rho,4),"r2":round(r2,4),"z":round(z,3),
         "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
         "offset":round(float(p.mean()-yte.mean()),4),
         "pred_vs_gpath_r":round(float(stats.pearsonr(p[og],gp[og])[0]),4),
         "pred_vs_cogn_r":round(float(stats.pearsonr(p[oc],cg[oc])[0]),4)}
    print(f"TMT discovery proteome: train {out['n_train']} held-out {out['n_heldout']} | "
          f"proteins {out['n_proteins_passing_QC']} of {out['n_proteins_total']} pass training-only QC",flush=True)
    print(f"   alpha {out['alpha']:.4g} | r {out['r']:+.4f} rho {out['spearman']:+.4f} R2 {out['r2']:+.4f} "
          f"z {out['z']:+.2f} p {out['p']:.4f} offset {out['offset']:+.3f}",flush=True)
    print(f"   vs gpath {out['pred_vs_gpath_r']:+.4f} | vs cogn_global {out['pred_vs_cogn_r']:+.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/tmt_proteome_arm.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/tmt_proteome_arm.json")


if __name__ == "__main__":
    main()
