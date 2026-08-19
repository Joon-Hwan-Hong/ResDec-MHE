"""Build C: does a variant that shifts a SERUM METABOLITE also shift a POST-MORTEM BRAIN PROTEIN?

THE ONE THING THIS DESIGN BUYS. Every other arm connecting blood to brain in this project is
correlational and cannot separate "serum acts on brain" from "brain state alters peripheral
metabolism". Genotype is fixed at conception, so it cannot be reverse-caused by disease, ageing,
medication or agonal state. Instrumenting the metabolite on genotype therefore carries a direction
that no observational arm here carries.

WHAT IT DOES NOT BUY, stated once. Fixed-at-conception removes reverse causation. It does not remove
horizontal pleiotropy, where the variant reaches the brain protein by a route that does not pass
through the metabolite, and it does not remove population stratification, where ancestry moves allele
frequency and both traits together. The first is tested below where the instrument count allows it and
the second is adjusted with genetic PCs. This is Mendelian-randomisation FLAVOURED. It is not a
licensed causal claim.

PRE-COMMITTED BEFORE ANY RESULT WAS LOOKED AT:
  * Instruments come from an external published atlas (Shin et al. 2014, Metabolon serum, PMID
    24816252), never from these donors. See `build_instruments.py` for why.
  * Instruments within a metabolite are LD-pruned at r^2 > 0.1, keeping the variant with the smaller
    published p, because correlated instruments break the 2SLS variance.
  * A metabolite enters the pair-level stage only if its first-stage F in THIS cohort is >= 10. F is a
    function of the instrument and the exposure alone and never touches the brain protein, so this
    filter is independent of the outcome under the null and cannot manufacture a hit. Below 10 the
    2SLS estimate is biased toward the confounded observational association, which is precisely the
    bias the design exists to avoid, so reporting such pairs would defeat the purpose.
  * The tested set is (metabolites clearing F >= 10) x (all QC-passing SRM proteins), and BH runs
    across exactly that set.

WHY THERE IS NO TRAIN/TEST SPLIT. Splitting guards against selecting the instrument in the sample that
estimates the effect. Selection happened in 7,824 external donors, so the guard is already in place and
splitting would only discard power. The first-stage COEFFICIENT is re-estimated here because a
one-sample Wald ratio requires it; re-estimating a coefficient is not re-selecting a variant.

A NULL IS AN ACCEPTABLE RESULT AND IS ONLY INFORMATIVE WITH ITS FLOOR. The minimum detectable effect
is computed at the realised standard errors, and reported beside the distribution of OBSERVATIONAL
effects in the same donors, because the question a null has to answer is not "was anything
significant" but "could an effect of the size actually seen have been detected at all".
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats

ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
SRM_META={"subject.id","isControl","Batch","batch","sample.id","Sample.ID","projid","ID"}
LD_R2=0.10; F_MIN=10.0; MAF_MIN=0.01; CALL_MIN=0.95; DET_MIN=0.50; SD_MIN=0.10

def bh(ps):
    ps=np.asarray(ps,float); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]):
        prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q

def resid(Y,C):
    """Residualise columns of Y on covariates C (which already carries an intercept)."""
    b,*_=np.linalg.lstsq(C,Y,rcond=None); return Y-C@b

def tsls(y,x,Z,C):
    """2SLS of y on endogenous x with instruments Z and exogenous covariates C.

    Returns the structural coefficient on x, its standard error, and the first-stage partial F for
    the instruments. All three come from the same fit so they cannot describe different models.
    """
    n=len(y); W=np.column_stack([x,C]); V=np.column_stack([Z,C])
    Q,_=np.linalg.qr(V); PW=Q@(Q.T@W); Py=Q@(Q.T@y)
    A=PW.T@W
    try: Ainv=np.linalg.inv(A)
    except np.linalg.LinAlgError: return np.nan,np.nan,np.nan
    beta=Ainv@(PW.T@y)
    u=y-W@beta
    dof=n-W.shape[1]
    if dof<=0: return np.nan,np.nan,np.nan
    s2=float(u@u)/dof
    Var=s2*Ainv
    # first-stage partial F for the instruments, over and above the covariates
    bc,*_=np.linalg.lstsq(C,x,rcond=None); rss_r=float(((x-C@bc)**2).sum())
    bf,*_=np.linalg.lstsq(V,x,rcond=None); rss_f=float(((x-V@bf)**2).sum())
    k=Z.shape[1]; d2=n-V.shape[1]
    F=((rss_r-rss_f)/k)/(rss_f/d2) if (d2>0 and rss_f>0) else np.nan
    return float(beta[0]),float(np.sqrt(max(Var[0,0],0.0))),float(F)

def sargan(y,x,Z,C):
    """Overidentification test. Rejects when the instruments disagree about the effect, which is the
    signature of horizontal pleiotropy in at least one of them. Needs k >= 2."""
    n=len(y); W=np.column_stack([x,C]); V=np.column_stack([Z,C])
    Q,_=np.linalg.qr(V); PW=Q@(Q.T@W)
    try: beta=np.linalg.inv(PW.T@W)@(PW.T@y)
    except np.linalg.LinAlgError: return np.nan,np.nan
    u=y-W@beta
    Pu=Q@(Q.T@u)
    stat=n*float(Pu@Pu)/float(u@u) if float(u@u)>0 else np.nan
    df=Z.shape[1]-1
    return (float(stat), float(stats.chi2.sf(stat,df))) if df>=1 else (np.nan,np.nan)

def egger(y,x,Z,C):
    """MR-Egger intercept over the per-instrument Wald ratios. A non-zero intercept is directional
    horizontal pleiotropy. Needs k >= 3 to have a residual degree of freedom."""
    k=Z.shape[1]
    if k<3: return np.nan,np.nan
    bx=[];by=[];sy=[]
    for j in range(k):
        Vj=np.column_stack([Z[:,j],C])
        bfx,*_=np.linalg.lstsq(Vj,x,rcond=None); bx.append(bfx[0])
        bfy,*_=np.linalg.lstsq(Vj,y,rcond=None)
        r=y-Vj@bfy; dof=len(y)-Vj.shape[1]
        XtXinv=np.linalg.pinv(Vj.T@Vj)
        se=np.sqrt(max(float(r@r)/dof*XtXinv[0,0],1e-300))
        by.append(bfy[0]); sy.append(se)
    bx=np.array(bx); by=np.array(by); sy=np.array(sy)
    sgn=np.sign(bx); sgn[sgn==0]=1.0
    bx,by=bx*sgn,by*sgn                      # Egger requires exposure coefficients oriented positive
    w=1.0/np.maximum(sy**2,1e-300)
    X=np.column_stack([np.ones(k),bx]); Wd=np.diag(w)
    try: cf=np.linalg.inv(X.T@Wd@X)@(X.T@Wd@by)
    except np.linalg.LinAlgError: return np.nan,np.nan
    r=by-X@cf; dof=k-2
    s2=float(r@Wd@r)/dof
    Var=s2*np.linalg.inv(X.T@Wd@X)
    se0=np.sqrt(max(Var[0,0],0.0))
    return float(cf[0]), float(2*stats.t.sf(abs(cf[0]/se0),dof)) if se0>0 else np.nan

def main():
    res={}
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    clin["ID"]=clin["individualID"].astype(str)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str))
         if pd.notna(p) and str(i)!="nan"}
    def num(v):
        try: return float(str(v).replace("+",""))
        except Exception: return np.nan
    cl=clin.drop_duplicates("ID").set_index("ID")
    cl["age_death_n"]=cl["age_death"].map(num); cl["pmi_n"]=cl["pmi"].map(num)

    # ---- serum metabolome: RAW peak areas, so it needs a log (per-dataset, not per-assay-family) ----
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")

    # ---- SRM brain panel: ALREADY log scale, so it is NOT logged again ----
    sr=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
    sr=sr[sr["isControl"]!=True].copy()
    sr["ID"]=sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr=sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot=[c for c in sr.columns if c not in SRM_META and pd.api.types.is_numeric_dtype(sr[c])]

    G=pd.read_parquet(OUT/"instrument_dosages.parquet")
    vm=pd.read_csv(OUT/"instrument_variants.tsv",sep="\t")
    inst=pd.read_csv(OUT/"instruments.tsv",sep="\t")
    pcs=pd.read_parquet(OUT/"ancestry_pcs.parquet") if (OUT/"ancestry_pcs.parquet").is_file() else None
    res["ancestry_pcs_used"]=bool(pcs is not None)

    ids=sorted(set(mb.index)&set(sr.index)&set(G.index)&set(cl.index))
    if pcs is not None: ids=sorted(set(ids)&set(pcs.index))
    res["n_analysis"]=len(ids)
    print(f"analysis donors (serum & SRM & WGS & clinical{' & PCs' if pcs is not None else ''}): {len(ids)}",flush=True)

    # ---- covariates ----
    cparts=[np.ones(len(ids)), cl.loc[ids,"age_death_n"].to_numpy(float),
            cl.loc[ids,"msex"].to_numpy(float), cl.loc[ids,"pmi_n"].to_numpy(float)]
    cnames=["intercept","age_death","msex","pmi"]
    if pcs is not None:
        for c in pcs.columns: cparts.append(pcs.loc[ids,c].to_numpy(float)); cnames.append(c)
    C=np.column_stack(cparts)
    for j in range(1,C.shape[1]):                       # mean-impute a missing covariate cell
        bad=~np.isfinite(C[:,j])
        if bad.any(): C[bad,j]=np.nanmean(C[:,j])
    res["covariates"]=cnames

    # ---- exposures: log, QC, standardise ----
    chem_ids=sorted(set(int(x) for x in inst["CHEM_ID"].unique()))
    Xd={}
    for cid in chem_ids:
        col=str(cid)
        if col not in mb.columns: continue
        v=pd.to_numeric(mb.loc[ids,col],errors="coerce").to_numpy(float)
        good=np.isfinite(v)&(v>0)
        if good.mean()<DET_MIN: continue
        v2=v.copy(); v2[~good]=np.nanmin(v[good])/2.0
        lv=np.log(v2)
        if lv.std()<SD_MIN: continue
        Xd[cid]=(lv-lv.mean())/lv.std()
    res["metabolites_with_instrument_and_qc"]=len(Xd)

    # ---- outcomes: SRM is already log; standardise, drop columns that are too sparse ----
    Yd={}
    for p in prot:
        v=pd.to_numeric(sr.loc[ids,p],errors="coerce").to_numpy(float)
        if np.isfinite(v).mean()<0.80: continue
        v=np.where(np.isfinite(v),v,np.nanmean(v))
        if v.std()==0: continue
        Yd[p]=(v-v.mean())/v.std()
    res["proteins_passing_qc"]=len(Yd)

    # ---- instruments per metabolite: MAF and call-rate filter, then LD prune ----
    ok_var=set(vm.loc[(vm["call_rate"]>=CALL_MIN)&(vm["alt_af"]>=MAF_MIN)&(vm["alt_af"]<=1-MAF_MIN),"rsid"])
    Gm=G.loc[ids]
    fs=[]; Zd={}
    for cid in sorted(Xd):
        cand=inst[inst["CHEM_ID"]==cid].sort_values("p")
        rs=[r for r in cand["SNPS"].tolist() if r in ok_var and r in Gm.columns]
        seen=[]
        for r in rs:
            d=Gm[r].to_numpy(float)
            if not np.isfinite(d).all(): d=np.where(np.isfinite(d),d,np.nanmean(d))
            if d.std()==0: continue
            if any(abs(np.corrcoef(d,Gm[s].fillna(Gm[s].mean()).to_numpy(float))[0,1])**2>LD_R2 for s in seen):
                continue
            seen.append(r)
        if not seen: continue
        Z=np.column_stack([np.where(np.isfinite(Gm[s].to_numpy(float)),Gm[s].to_numpy(float),
                                    np.nanmean(Gm[s].to_numpy(float))) for s in seen])
        x=Xd[cid]
        bc,*_=np.linalg.lstsq(C,x,rcond=None); rss_r=float(((x-C@bc)**2).sum())
        V=np.column_stack([Z,C])
        bf,*_=np.linalg.lstsq(V,x,rcond=None); rss_f=float(((x-V@bf)**2).sum())
        k=Z.shape[1]; d2=len(ids)-V.shape[1]
        F=((rss_r-rss_f)/k)/(rss_f/d2) if (d2>0 and rss_f>0) else np.nan
        nm=cand["DISEASE/TRAIT"].iloc[0]
        fs.append({"CHEM_ID":cid,"trait":nm,"n_instruments":k,"instruments":",".join(seen),
                   "first_stage_F":round(float(F),3),
                   "r2_instruments":round(float((rss_r-rss_f)/rss_r),4)})
        Zd[cid]=(Z,seen)
    FS=pd.DataFrame(fs).sort_values("first_stage_F",ascending=False)
    FS.to_csv(OUT/"first_stage.tsv",sep="\t",index=False)
    res["metabolites_with_usable_instruments"]=int(len(FS))
    res["metabolites_F_ge_10"]=int((FS["first_stage_F"]>=F_MIN).sum())
    res["first_stage_F_median"]=round(float(FS["first_stage_F"].median()),3) if len(FS) else None
    res["first_stage_F_max"]=round(float(FS["first_stage_F"].max()),3) if len(FS) else None
    print(f"metabolites with usable instruments: {len(FS)} | clearing F>=10: {res['metabolites_F_ge_10']}",flush=True)
    print(FS.head(15).to_string(index=False),flush=True)

    strong=FS[FS["first_stage_F"]>=F_MIN]["CHEM_ID"].tolist()
    res["n_pairs_tested"]=len(strong)*len(Yd)
    rows=[]
    for cid in strong:
        Z,seen=Zd[cid]; x=Xd[cid]
        for p,y in Yd.items():
            b,se,F=tsls(y,x,Z,C)
            if not np.isfinite(b) or not np.isfinite(se) or se<=0: continue
            z=b/se; pv=float(2*stats.norm.sf(abs(z)))
            # observational comparator on the SAME covariate adjustment
            Wo=np.column_stack([x,C]); bo,*_=np.linalg.lstsq(Wo,y,rcond=None)
            ro=y-Wo@bo; dofo=len(y)-Wo.shape[1]
            seo=float(np.sqrt(float(ro@ro)/dofo*np.linalg.pinv(Wo.T@Wo)[0,0]))
            sg,sp=sargan(y,x,Z,C) if Z.shape[1]>=2 else (np.nan,np.nan)
            ei,ep=egger(y,x,Z,C)
            rows.append({"CHEM_ID":cid,"trait":FS.set_index("CHEM_ID").loc[cid,"trait"],
                         "protein":p,"n":len(ids),"k_instruments":Z.shape[1],
                         "first_stage_F":round(F,3),
                         "beta_MR":round(b,4),"se_MR":round(se,4),"p_MR":pv,
                         "beta_obs":round(float(bo[0]),4),"se_obs":round(seo,4),
                         "sargan_p":sp,"egger_intercept":ei,"egger_p":ep})
    R=pd.DataFrame(rows)
    res["n_pairs_estimated"]=int(len(R))
    if len(R):
        R["q_BH"]=bh(R["p_MR"].to_numpy())
        R=R.sort_values("p_MR")
        R.to_csv(OUT/"mr_pairs.tsv",sep="\t",index=False)
        res["n_pairs_BH_q05"]=int((R["q_BH"]<0.05).sum())
        res["min_p"]=float(R["p_MR"].min()); res["min_q"]=float(R["q_BH"].min())
        res["expected_false_positives_at_p05"]=round(0.05*len(R),1)
        res["n_pairs_p05_uncorrected"]=int((R["p_MR"]<0.05).sum())
        # ---- the detectable-effect floor, which is what makes a null informative ----
        med_se=float(R["se_MR"].median()); m=len(R)
        z_bh=float(stats.norm.isf(0.05/(2*m)))
        res["floor"]={
            "units":"SD of brain protein per SD of serum metabolite",
            "median_se_MR":round(med_se,4),
            "mde_alpha05_power80":round(2.802*med_se,4),
            "mde_BH_power80":round((z_bh+0.8416)*med_se,4),
            "best_se_MR":round(float(R["se_MR"].min()),4),
            "mde_BH_power80_best_instrument":round((z_bh+0.8416)*float(R["se_MR"].min()),4),
            "median_abs_beta_observational":round(float(R["beta_obs"].abs().median()),4),
            "p90_abs_beta_observational":round(float(R["beta_obs"].abs().quantile(0.90)),4),
            "max_abs_beta_observational":round(float(R["beta_obs"].abs().max()),4),
        }
        # What this design would need to reach effects of the size actually observed. Stating the
        # required n converts "underpowered" from an adjective into a number a reader can act on.
        # Standard errors scale as 1/sqrt(n) at fixed instrument strength, so the multiplier is the
        # squared ratio of the floor to the target effect.
        for lab,tgt in (("median_observational",res["floor"]["median_abs_beta_observational"]),
                        ("p90_observational",res["floor"]["p90_abs_beta_observational"]),
                        ("max_observational",res["floor"]["max_abs_beta_observational"])):
            if tgt and tgt>0:
                res["floor"][f"n_required_for_{lab}"]=int(round(
                    len(ids)*(res["floor"]["mde_BH_power80"]/tgt)**2))
        # ---- what WOULD be needed, which is what separates a hard ceiling from an engineering gap ----
        # For a just-identified model with standardised exposure and outcome, the MR standard error is
        # SE ~= 1 / sqrt(n * r2), where r2 is the share of exposure variance the instrument explains.
        # That approximation is not assumed here, it is CHECKED against the realised best standard
        # error below, so the extrapolation rests on a validated relation rather than a textbook one.
        FSs=FS[FS["first_stage_F"]>=F_MIN]
        r2_best=float(FSs["r2_instruments"].max())
        se_pred=1.0/np.sqrt(len(ids)*r2_best)
        z80=0.8416
        tgt=res["floor"]["max_abs_beta_observational"]
        pa={"se_formula_check":{"predicted_best_se":round(se_pred,4),
                                "realised_best_se":res["floor"]["best_se_MR"],
                                "ratio":round(se_pred/res["floor"]["best_se_MR"],3)},
            "best_instrument_r2":round(r2_best,4),
            "target_effect_used":tgt,
            "target_effect_meaning":"largest covariate-adjusted OBSERVATIONAL metabolite-protein "
                                    "association seen in these same donors, used to calibrate what "
                                    "an effect worth detecting would plausibly look like",
            # the multiplicity-free best case: one pre-specified pair, best available instrument
            "mde_single_prespecified_pair_best_instrument":round((1.96+z80)*res["floor"]["best_se_MR"],4),
            # the ceiling case: a PERFECT instrument (r2 = 1) at the donor count actually available
            "mde_perfect_instrument_at_this_n_BH":round((z_bh+z80)/np.sqrt(len(ids)),4),
            "mde_perfect_instrument_at_this_n_single_test":round((1.96+z80)/np.sqrt(len(ids)),4),
            "n_required_perfect_instrument_single_test":int(round(((1.96+z80)/tgt)**2)),
            "n_required_perfect_instrument_BH":int(round(((z_bh+z80)/tgt)**2)),
            "n_required_best_real_instrument_BH":int(round(((z_bh+z80)/tgt)**2/r2_best)),
            "n_available_serum_wgs_srm":len(ids)}
        res["power_analysis"]=pa
        res["pleiotropy"]={
            "pairs_with_k_ge_2_sargan":int(R["sargan_p"].notna().sum()),
            "pairs_sargan_p_lt_05":int((R["sargan_p"]<0.05).sum()),
            "pairs_with_k_ge_3_egger":int(R["egger_p"].notna().sum()),
            "pairs_egger_p_lt_05":int((R["egger_p"]<0.05).sum()),
            "metabolites_with_k_ge_2":int((FS[FS["first_stage_F"]>=F_MIN]["n_instruments"]>=2).sum()),
            "metabolites_with_k_ge_3":int((FS[FS["first_stage_F"]>=F_MIN]["n_instruments"]>=3).sum()),
        }
        print(R.head(12).to_string(index=False),flush=True)
    (OUT/"mr_results.json").write_text(json.dumps(res,indent=2,default=float))
    print(json.dumps(res,indent=2,default=float))

if __name__=="__main__": main()
