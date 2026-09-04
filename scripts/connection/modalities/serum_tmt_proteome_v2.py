"""Proteome-wide serum -> brain, RE-RUN with the null resolution and the sex confound both fixed.

TWO DEFECTS IN MY FIRST ATTEMPT, both mine, both fatal to it (EXP-172/D560):

  1. **The BH was unreachable.** I used 100 permuted draws for runtime, flooring p at 1/101 = 0.0099.
     Over 8,817 tests, BH at rank 1 gives q = 0.0099 * 8817 = 87, and **1,746 proteins would have to
     share the floor before any q < 0.05 was even possible**. Zero hits was arithmetic, not data.
  2. **Sex contaminated the ranking.** The two top proteins were DDX3Y and EIF1AY, both Y-chromosome.
     Serum predicts sex and sex predicts Y-linked abundance, so an unadjusted scan surfaces that and
     everything correlated with it.

THE FIX FOR (1) IS NOT MORE PERMUTATIONS, IT IS THE RIGHT TEST. The prediction vector is fitted on the
TRAINING donors and is therefore FIXED with respect to the held-out donors. So the held-out
correlation between a fixed vector and the truth is an ordinary Pearson correlation, and its exact
analytic p (t with n-2 df) is valid. That removes the resolution floor entirely and is also far
cheaper than 8,817 permutation sets. The permuted null was never the right instrument here; it is the
right instrument when the thing being tested was itself chosen using the data being tested on.

THE FIX FOR (2): sex is residualised out of BOTH the serum features and each brain protein, with the
adjustment FITTED ON TRAINING DONORS ONLY. EXP-171's SRM result already survived this unchanged (8 of
8 hits identical), so the adjustment is known not to destroy a real cross-tissue signal.

Everything else follows the standing rules: TMT is LINEAR so it is logged (EXP-166); NO absolute
variance filter (D551, it destroys TMT signal monotonically); serum below-detection half-min and QC
from TRAINING donors only (D542).

Reported: hits at BH q < 0.05, the count against chance, and the synaptic enrichment against the
PROTEOME-WIDE base rate, which is the comparison the curated SRM panel could not provide.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29)
SYN={"SV2B","SV2A","SV2C","SYT1","SYT11","SYT12","SNAP25","SNAP91","STX1A","STX1B","STX4","STX7",
     "STX12","STXBP1","STXBP3","STXBP5","SYN1","SYN2","SYN3","VAMP1","VAMP2","VAMP3","CPLX1","CPLX2",
     "NRGN","RAB3A","RAB3B","SYP","SYPL1","VGF","NPTX2","VSNL1","VAPB","VAPA","NSF","NAPA","AP2M1",
     "AP2B1","DNM1","AMPH","SYNGR1","SYNJ1","PCLO","BSN","RIMS1","UNC13A","CADPS","SYNPO","SYT7"}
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
def bh(ps):
    ps=np.asarray(ps); m=len(ps); o=np.argsort(ps); q=np.empty(m); prev=1.0
    for rank,i in enumerate(o[::-1]): prev=min(prev, ps[i]*m/(m-rank)); q[i]=prev
    return q
def norm(k):
    mm=re.match(r"^b0*(\d+)\.(.+)$",str(k)); return f"b{int(mm.group(1))}.{mm.group(2)}" if mm else str(k)
def main():
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    md=pd.read_csv(ROOT/"data/metadata_ROSMAP/metadata.csv",low_memory=False)
    md["ROSMAP_IndividualID"]=md["ROSMAP_IndividualID"].astype(str)
    md=md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met=[c for c in mb.select_dtypes(include=[np.number]).columns]
    tm=pd.read_csv(B/"brain_proteomics_tmt/C1.median_polish_corrected_relative_reporter_abundance-8817x400.csv",low_memory=False)
    sym=np.array([str(x).split("|")[0] for x in tm.iloc[:,0]])
    sm=pd.read_csv(B/"brain_proteomics_tmt/rosmap_50batch_specimen_metadata_for_batch_correction.csv",low_memory=False)
    ch2id={norm(k):str(v) for k,v in zip(sm["batch.channel"],sm["IndividualID"])}
    cols=[c for c in tm.columns[1:] if ch2id.get(norm(c),"nan") not in ("nan","None","")]
    ids=[ch2id[norm(c)] for c in cols]
    TM=pd.DataFrame(tm[cols].to_numpy(float).T,index=ids)
    shared=[i for i in mb.index if i in TM.index]
    tr=[i for i in shared if i in coh]; te=[i for i in shared if i not in coh]
    print(f"donors with serum AND TMT: {len(shared)} | train {len(tr)} | held out {len(te)}",flush=True)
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
    def sexcol(idl):
        v=np.array([float(md.at[i,"msex"]) if (i in md.index and pd.notna(md.at[i,"msex"])) else np.nan
                    for i in idl],dtype=float)
        v[~np.isfinite(v)]=np.nanmean(v); return v.reshape(-1,1)
    S1,S2=sexcol(tr),sexcol(te)
    lr=LinearRegression().fit(S1,L1); L1=L1-lr.predict(S1); L2=L2-lr.predict(S2)
    print(f"serum features after QC: {L1.shape[1]} | SEX-ADJUSTED (train-fit); "
          f"male {100*S1.mean():.0f}% train / {100*S2.mean():.0f}% held out",flush=True)
    Y1=TM.loc[tr].to_numpy(float); Y2=TM.loc[te].to_numpy(float)
    rows=[]
    for j in range(Y1.shape[1]):
        y1,y2=Y1[:,j],Y2[:,j]
        m1=np.isfinite(y1)&(y1>0); m2=np.isfinite(y2)&(y2>0)
        if m1.sum()<60 or m2.sum()<40: continue
        a1,a2=np.log(y1[m1]),np.log(y2[m2])          # LINEAR -> log (EXP-166); NO variance filter (D551)
        if a1.std()==0 or a2.std()==0: continue
        l=LinearRegression().fit(S1[m1],a1)           # sex out of the TARGET too, train-fit
        a1=a1-l.predict(S1[m1]); a2=a2-l.predict(S2[m2])
        if a1.std()==0 or a2.std()==0: continue
        p=fitpred(L1[m1],a1,L2[m2])
        if np.std(p)==0: continue
        # ANALYTIC p: the prediction is fixed w.r.t. the held-out donors, so this is an ordinary
        # Pearson correlation. No permutation, no resolution floor.
        r,pv=stats.pearsonr(a2,p)
        rows.append({"protein":sym[j],"n_ho":int(m2.sum()),"r":round(float(r),4),"p":float(pv)})
        if len(rows)%2000==0: print(f"   {len(rows)} proteins done",flush=True)
    q=bh([x["p"] for x in rows])
    for i,x in enumerate(rows): x["q_BH"]=round(float(q[i]),5); x["p"]=float(x["p"])
    rows.sort(key=lambda x:x["p"])
    hits=[x for x in rows if x["q_BH"]<0.05]
    n=len(rows)
    print(f"\n=== serum -> TMT proteome, SEX-ADJUSTED, ANALYTIC p: {n} proteins ===",flush=True)
    print(f"  surviving BH q<0.05: {len(hits)}   (chance at p<0.05: {0.05*n:.0f})",flush=True)
    for x in rows[:15]:
        star=" *" if x["q_BH"]<0.05 else ""
        print(f"    {x['protein'][:16]:17s} n {x['n_ho']:3d}  r {x['r']:+.4f}  p {x['p']:.3e}  q {x['q_BH']:.5f}{star}",flush=True)
    allp=[x["protein"] for x in rows]; hp=[x["protein"] for x in hits]
    ns_all=sum(1 for x in allp if x in SYN); ns_hit=sum(1 for x in hp if x in SYN)
    print(f"\n  synaptic in the tested proteome: {ns_all} of {n} ({100*ns_all/max(n,1):.2f}%)",flush=True)
    print(f"  synaptic among hits            : {ns_hit} of {len(hp)}",flush=True)
    if hp and ns_all:
        tab=[[ns_hit,len(hp)-ns_hit],[ns_all-ns_hit,(n-ns_all)-(len(hp)-ns_hit)]]
        odds,pv=stats.fisher_exact(tab)
        print(f"  Fisher exact: odds {odds:.2f}, p {pv:.4g}",flush=True)
    Path("outputs/canonical/modalities_snapshot/serum_tmt_proteome_v2.json").write_text(json.dumps(
        {"n_train":len(tr),"n_heldout":len(te),"n_proteins":n,"n_hits":len(hits),
         "sex_adjusted":True,"p_method":"analytic Pearson, no floor",
         "synaptic_in_proteome":ns_all,"synaptic_in_hits":ns_hit,"top":rows[:80],
         # EVERY row is kept, not just the top 80. The per-protein r values are the input to the
         # SET-LEVEL test, which is the only instrument with power here: at n=125 across 8817 tests
         # a single protein needs r about 0.38 to survive BH, while the effects EXP-171 found on the
         # curated panel were +0.18 to +0.25. Testing 62 synaptic proteins as ONE set asks the same
         # question at a multiplicity the data can actually support.
         "all_rows":rows},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_tmt_proteome_v2.json")


if __name__ == "__main__":
    main()
