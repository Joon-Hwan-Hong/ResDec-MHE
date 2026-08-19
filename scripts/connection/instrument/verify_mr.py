"""Guards for the two things Build C's conclusion actually rests on.

A null result is only worth reporting if the machinery that produced it demonstrably works, so each
check below is written to FAIL on a specific defect rather than to confirm a property that a broken
implementation would also satisfy.

CHECK 1, the 2SLS estimator. The laziest wrong implementation returns the OLS coefficient, which on
this data would look entirely plausible and would silently destroy the design, since OLS is exactly
the confounded observational estimate the instrument exists to avoid. So the check does two things a
returned-OLS would fail: it reproduces the point estimate through an INDEPENDENT manual two-stage fit,
and it confirms that the 2SLS estimate DIFFERS from OLS on real data. It also checks the exactly
identified case where the Wald ratio has a closed form, and confirms the standard error against an
independently coded sandwich expression.

CHECK 2, the first stage against known biology. If genotype extraction, the b37 coordinate lookup or
the donor crosswalk were wrong, every instrument would be noise and the first-stage F would collapse
to nothing, which is indistinguishable from "these instruments are weak" by looking at F alone. The
discriminating test is whether the STRONGEST first-stage signals land on the loci the literature says
they should. Bilirubin through UGT1A1 and arachidonate through the FADS cluster are the canonical
serum mQTLs, and recovering them is evidence the pipeline is sound and the weakness is real.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
sys.path.insert(0,str(Path("/host/milan/tank/Joon/proj_ml_snrna/.worktrees/connection-instrument/scripts/connection/instrument")))
from run_mr import tsls
OUT=Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/instrument")

def manual_2sls(y,x,Z,C):
    """Point estimate by an explicit two-stage fit, coded independently of `tsls`."""
    V=np.column_stack([Z,C])
    b1,*_=np.linalg.lstsq(V,x,rcond=None); xhat=V@b1
    W=np.column_stack([xhat,C]); b2,*_=np.linalg.lstsq(W,y,rcond=None)
    return float(b2[0])

def manual_se(y,x,Z,C):
    """Standard error from the textbook 2SLS covariance, coded independently of `tsls`."""
    n=len(y); W=np.column_stack([x,C]); V=np.column_stack([Z,C])
    P=V@np.linalg.pinv(V.T@V)@V.T
    A=np.linalg.inv(W.T@P@W); beta=A@(W.T@P@y)
    u=y-W@beta; s2=float(u@u)/(n-W.shape[1])
    return float(np.sqrt((s2*A)[0,0])), float(beta[0])

def main():
    rng=np.random.default_rng(0); fails=[]; out={}

    # --- synthetic data with a KNOWN causal effect and a confounder that biases OLS ---
    n=4000; beta_true=0.40
    Z=rng.binomial(2,0.3,size=(n,2)).astype(float)
    C=np.column_stack([np.ones(n),rng.normal(size=n)])
    U=rng.normal(size=n)                                   # confounder in BOTH x and y
    x=0.6*Z[:,0]+0.5*Z[:,1]+1.2*U+0.4*C[:,1]+rng.normal(size=n)
    y=beta_true*x+1.5*U+0.3*C[:,1]+rng.normal(size=n)
    b,se,F=tsls(y,x,Z,C)
    b_man=manual_2sls(y,x,Z,C); se_man,b_man2=manual_se(y,x,Z,C)
    bo=np.linalg.lstsq(np.column_stack([x,C]),y,rcond=None)[0][0]
    out["synthetic"]={"beta_true":beta_true,"beta_2sls":round(b,4),"beta_manual":round(b_man,4),
                      "se_2sls":round(se,5),"se_manual":round(se_man,5),"beta_ols_confounded":round(float(bo),4),
                      "first_stage_F":round(F,1)}
    if abs(b-b_man)>1e-8: fails.append(f"2SLS point estimate disagrees with manual two-stage: {b} vs {b_man}")
    if abs(se-se_man)>1e-8: fails.append(f"2SLS SE disagrees with manual sandwich: {se} vs {se_man}")
    if abs(b-beta_true)>4*se: fails.append(f"2SLS did not recover the known effect: {b} vs {beta_true}")
    if abs(bo-beta_true)<2*se: fails.append("OLS was NOT biased here, so this check cannot detect a returned-OLS bug")

    # --- exactly identified case: 2SLS must equal the Wald ratio, and must NOT equal OLS ---
    Z1=Z[:,:1]
    b1,se1,_=tsls(y,x,Z1,C)
    def coef(t,M):
        bb,*_=np.linalg.lstsq(M,t,rcond=None); return float(bb[0])
    Vm=np.column_stack([Z1,C])
    wald=coef(y,Vm)/coef(x,Vm)
    out["just_identified"]={"beta_2sls":round(b1,6),"wald_ratio":round(wald,6)}
    if abs(b1-wald)>1e-8: fails.append(f"just-identified 2SLS != Wald ratio: {b1} vs {wald}")

    # --- on the REAL data the 2SLS estimate must differ from OLS, or the code is returning OLS ---
    R=pd.read_csv(OUT/"mr_pairs.tsv",sep="\t")
    d=(R["beta_MR"]-R["beta_obs"]).abs()
    out["real_data"]={"pairs":int(len(R)),"median_abs_diff_MR_minus_OLS":round(float(d.median()),4),
                      "pairs_identical_to_OLS":int((d<1e-9).sum())}
    if (d<1e-9).any(): fails.append("some MR estimates are byte-identical to OLS: estimator is not instrumenting")

    # --- first stage against known biology ---
    FS=pd.read_csv(OUT/"first_stage.tsv",sep="\t")
    inst=pd.read_csv(OUT/"instruments.tsv",sep="\t")
    g=dict(zip(inst["SNPS"],inst["MAPPED_GENE"].astype(str)))
    top=FS.sort_values("first_stage_F",ascending=False).head(6)
    out["positive_controls"]=[{"trait":r["trait"],"F":r["first_stage_F"],
                               "instruments":r["instruments"],
                               "mapped_genes":[g.get(s,"?") for s in str(r["instruments"]).split(",")]}
                              for _,r in top.iterrows()]
    bili=FS[FS["trait"].str.contains("Bilirubin",case=False,na=False)]
    arach=FS[FS["trait"].str.contains("Arachidonate",case=False,na=False)]
    if bili.empty or bili["first_stage_F"].max()<20:
        fails.append("bilirubin instrument did not reach F>=20; canonical UGT1A1 mQTL not recovered")
    if arach.empty or arach["first_stage_F"].max()<10:
        fails.append("arachidonate instrument did not reach F>=10; canonical FADS mQTL not recovered")
    bg=[g.get(s,"?") for s in str(bili.iloc[0]["instruments"]).split(",")] if len(bili) else []
    ag=[g.get(s,"?") for s in str(arach.iloc[0]["instruments"]).split(",")] if len(arach) else []
    if not any("UGT1A" in x.upper() for x in bg): fails.append(f"bilirubin instrument not at UGT1A1, got {bg}")
    if not any("FADS" in x.upper() or "TMEM258" in x.upper() for x in ag):
        fails.append(f"arachidonate instrument not at the FADS cluster, got {ag}")

    # --- variant-level sanity: call rate and allele frequency ---
    vm=pd.read_csv(OUT/"instrument_variants.tsv",sep="\t")
    out["variants"]={"n":int(len(vm)),"min_call_rate":round(float(vm["call_rate"].min()),4),
                     "af_range":[round(float(vm["alt_af"].min()),4),round(float(vm["alt_af"].max()),4)],
                     "n_monomorphic":int(((vm["alt_af"]<=0)|(vm["alt_af"]>=1)).sum())}
    if vm["call_rate"].min()<0.90: fails.append("a variant has call rate below 0.90")

    out["FAILURES"]=fails
    (OUT/"verify_mr.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
    print("\nVERDICT:", "ALL CHECKS PASS" if not fails else f"{len(fails)} FAILURE(S)")
    return 1 if fails else 0

if __name__=="__main__": sys.exit(main())
