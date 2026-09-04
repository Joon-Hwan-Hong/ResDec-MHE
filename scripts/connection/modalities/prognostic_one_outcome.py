"""Brain and blood arms on ONE outcome definition, so the prognostic numbers are finally comparable.

D533 left this as a task and it is bookkeeping, not data. The brain arm's decline window was the
donor's WHOLE follow-up (it is sampled at death, so it has no draw to anchor to) while the blood arms
used only POST-DRAW visits. The wider window is estimated from more assessments and sits closer to
death, so the two arms were scored against outcomes of different quality and their r values could not
be ranked -- visible directly in that residual-vs-slope is +0.5590 on the wide window against +0.3700
on the three-year-separated one.

ONE DEFINITION FOR BOTH: the slope over the donor's ENTIRE follow-up with the FINAL assessment
dropped (D530, so the target's own endpoint is not among the fitted points). This is the brain arm's
native window; applying it to the blood arms discards the "prospective from the draw" framing, which
is a real loss and is why BOTH windows are reported rather than one replacing the other. What this
version answers is narrower and cleaner: given one outcome, how do the substrates compare.

Each arm: predictor trained on the RESILIENCE RESIDUAL over its own in-cohort donors, one prediction
of its own held-out donors, correlated with the shared-definition slope, 200 permuted draws.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
from src.data.residualization import apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); DS=B/"metadata/from_proj_molecular_determinants"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
AXES=["gpath","cvda_4gp2","caa_4gp","arteriol_scler","tdp_st4","ci_num2_gct","ci_num2_mct"]
ALPHAS=np.logspace(-1,6,29); N_NULL=200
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
def build(md,inside,outside):
    keep=inside+outside
    d=md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    d=d.loc[[x for x in keep if x in d.index]].reset_index()
    d2,names=missingness_indicators(binarize_axes(d,["dlbdx","hspath_typ"],missing="nan"),
                                    AXES+["dlbdx_bin","hspath_typ_bin"],fill=0.0,return_names=True)
    design=AXES+["dlbdx_bin","hspath_typ_bin"]+names
    fit=fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],target="cogn_global",axes=design)
    return dict(zip(d2["ROSMAP_IndividualID"].astype(str),apply_residual(d2,target="cogn_global",fit=fit)))
def prep_qc(R1,R2,dolog):
    det=np.array([np.mean(np.isfinite(R1[:,j])&(R1[:,j]>0)) for j in range(R1.shape[1])])
    hm=np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g=R1[:,j][np.isfinite(R1[:,j])&(R1[:,j]>0)]; hm[j]=(g.min()/2.0) if g.size else 1e-6
    def p(A):
        A=A.copy()
        for j in range(A.shape[1]):
            bad=(~np.isfinite(A[:,j]))|(A[:,j]<=0)
            if bad.any(): A[bad,j]=hm[j]
        return np.log(A) if dolog else A
    L1,L2=p(R1),p(R2)
    ok=np.isfinite(L1).all(0)&np.isfinite(L2).all(0)&(det>=0.50)&(L1.std(0)>=0.10)
    return L1[:,ok],L2[:,ok],int(ok.sum())
def main():
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str); md=md.drop_duplicates("ROSMAP_IndividualID")
    lg=pd.read_csv(DS/"dataset_810_long_10-30-2023.csv",low_memory=False)
    cl=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(cl["projid"],cl["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    lg["ID"]=lg["projid"].map(lambda v:p2i.get(int(v)) if pd.notna(v) else None); lg=lg[lg["ID"].notna()]
    SLOPE={}
    for i,g in lg.groupby("ID"):
        a=g.dropna(subset=["cogn_global","age_at_visit"]).sort_values("fu_year").iloc[:-1]
        if len(a)<3 or np.ptp(a["age_at_visit"].to_numpy(float))<1.0: continue
        SLOPE[i]=float(np.polyfit(a["age_at_visit"].to_numpy(float),a["cogn_global"].to_numpy(float),1)[0])
    print(f"shared outcome: whole-follow-up slope, final assessment dropped -> {len(SLOPE)} donors",flush=True)
    ARMS={}
    bio=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_biospecimen_metadata.csv",low_memory=False)
    s2i={}
    for s,i in zip(bio["specimenID"].astype(str),bio["individualID"]):
        if pd.notna(i): s2i.setdefault(s,str(i))
    df=pd.read_csv(B/"bulk_rnaseq/dlpfc_fpkm_gene/ROSMAP_RNAseq_FPKM_gene.tsv",sep="\t",low_memory=False)
    by={}
    for c in df.columns:
        if c in ("tracking_id","gene_id"): continue
        d=s2i.get(re.sub(r"_\d+$","",c))
        if d: by.setdefault(d,[]).append(c)
    dn=sorted(by)
    ARMS["bulk_brain"]=(pd.DataFrame(np.column_stack([df[by[d]].to_numpy(float).mean(axis=1) for d in dn]).T,index=dn),True)
    P=B/"serum_metabolomics_metabolon"
    mb=pd.read_csv(P/"SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(P/"ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2m=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2m)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID"); mbi=mb.set_index(mb["ID"].astype(str))
    ARMS["serum_metabolome"]=(mbi[[c for c in mbi.select_dtypes(include=[np.number]).columns]],True)
    d0=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv",low_memory=False)
    sm=pd.read_csv(B/"plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv",low_memory=False)
    d0=d0.merge(sm[["projid_visit","projid"]],on="projid_visit",how="inner"); d0["ID"]=d0["projid"].astype(str)
    dp=d0[d0["ID"].notna()].drop_duplicates("ID")
    ARMS["plasma_proteome"]=(dp.set_index(dp["ID"].astype(str))[[c for c in dp.select_dtypes(include=[np.number]).columns if c!="projid_visit"]],False)
    # the two serum arms omitted from the first run; a comparison table missing two of its five rows
    # is not a comparison table
    bk=pd.read_csv(B/"serum_lipidomics_baker/DATA_ROSMAP_Baker_Lipidomics_Blood450_Rnumbers_20260422_1353.csv",low_memory=False)
    bk["ID"]=bk["specimenID"].astype(str).str.extract(r"(R\d+)")[0]
    bkd=bk[bk["ID"].notna()].drop_duplicates("ID")
    ARMS["serum_lipidome"]=(bkd.set_index(bkd["ID"].astype(str))[[c for c in bkd.select_dtypes(include=[np.number]).columns]],True)
    ld=pd.read_csv(B/"serum_oxylipins_leiden/ROSMAP_Leiden_Serum450_DATA_20260422_1133.csv",low_memory=False)
    ld["ID"]=ld["individualID"].astype(str)
    ldd=ld[ld["ID"].notna()].drop_duplicates("ID")
    ARMS["serum_oxylipins"]=(ldd.set_index(ldd["ID"].astype(str))[[c for c in ldd.select_dtypes(include=[np.number]).columns if c not in ("visit","Batch")]],True)
    res={}
    for name,(frame,dolog) in ARMS.items():
        inside=[i for i in frame.index if i in coh]; outside=[i for i in frame.index if i not in coh]
        tmap=build(md,inside,outside)
        tr=[i for i in inside if i in tmap and np.isfinite(tmap[i])]
        te=[i for i in outside if i in tmap and np.isfinite(tmap[i])]
        L1,L2,nf=prep_qc(frame.loc[tr].to_numpy(float),frame.loc[te].to_numpy(float),dolog)
        pred=fitpred(L1,np.array([tmap[i] for i in tr]),L2); pm=dict(zip(te,pred))
        sh=[i for i in te if i in SLOPE]
        if len(sh)<30:
            print(f"{name}: {len(sh)} donors, skipping",flush=True); continue
        x=np.array([pm[i] for i in sh]); y=np.array([SLOPE[i] for i in sh]); tg=np.array([tmap[i] for i in sh])
        r=float(stats.pearsonr(x,y)[0])
        nr=np.array([float(stats.pearsonr(x,rng.permutation(y))[0]) for _ in range(N_NULL)])
        z=float((r-nr.mean())/nr.std(ddof=1))
        res[name]={"n":len(sh),"n_feat":nf,"r_vs_slope":round(r,4),"z":round(z,3),
                   "p":round((int((nr>=r).sum())+1)/(N_NULL+1),4),
                   "r_vs_residual":round(float(stats.pearsonr(x,tg)[0]),4),
                   "residual_vs_slope":round(float(stats.pearsonr(tg,y)[0]),4)}
        a=res[name]
        print(f"{name:18s} n {a['n']:3d} feats {a['n_feat']:5d} | vs SLOPE r {a['r_vs_slope']:+.4f} z {a['z']:+.2f} "
              f"p {a['p']:.4f} | vs residual {a['r_vs_residual']:+.4f} | residual-vs-slope {a['residual_vs_slope']:+.4f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/prognostic_one_outcome.json").write_text(json.dumps(res,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/prognostic_one_outcome.json")


if __name__ == "__main__":
    main()
