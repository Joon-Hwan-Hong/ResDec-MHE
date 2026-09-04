"""Does the serum-to-brain SYNAPTIC signature survive an UNBIASED proteome? 8,817 proteins, not 67.

EXP-171 found serum predicts brain protein levels and that the hits are synaptic beyond the SRM
panel's own composition (6 of 8 hits synaptic against a 27 percent base rate, Fisher p 0.0036). That
test is correct as far as it goes, but the panel contains only 67 proteins CHOSEN for AD relevance,
so it can only report enrichment WITHIN a pre-selected list. It cannot say whether synaptic proteins
are what serum tracks across the proteome, because the proteome was never offered.

The TMT discovery proteome removes that limit: **8,817 proteins, unbiased**, on donors overlapping the
same serum set. If the synaptic signature is real it should reappear when nothing was pre-selected. If
it does not, EXP-171's enrichment was a property of the panel and must be described that way.

DESIGN, identical in structure to EXP-171 so the two are comparable: serum metabolome as features,
each TMT protein as a target, trained on cohort donors and scored on the out-of-cohort donors, with a
permuted null per protein.

TWO THINGS DIFFER AND BOTH ARE FORCED BY THE DATA, not chosen:
  * TMT is LINEAR reporter abundance so it is logged, whereas SRM ships already log-scale. Checked, not
    assumed (EXP-166).
  * **NO absolute variance filter** on the TMT side. D551 measured that a log-sd cut destroys TMT
    signal monotonically because reporter-ion ratio compression puts fully-detected proteins just
    under any fixed threshold.

MULTIPLICITY. Testing 8,817 proteins is a different regime from 67. Benjamini-Hochberg across all of
them, and the headline is the COUNT surviving against the chance expectation, not any individual hit.
Then the same synaptic-enrichment test as EXP-171, now against the proteome-wide base rate rather than
a curated panel's, which is the comparison that actually settles the question.

To keep the run bounded the per-protein null uses fewer draws than EXP-171 (8,817 proteins x 200 draws
is 1.8 million fits); the null is 100 draws, and because BH is applied to a p that is floored at
1/(N+1) the floor is reported explicitly rather than hidden.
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
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29); N_NULL=100
SYN={"SV2B","SV2A","SV2C","SYT1","SYT11","SYT12","SNAP25","SNAP91","STX1A","STX1B","STX4","STX7",
     "STX12","STXBP1","STXBP5","SYN1","SYN2","SYN3","VAMP1","VAMP2","VAMP3","CPLX1","CPLX2","NRGN",
     "RAB3A","RAB3B","SYP","SYPL1","VGF","NPTX2","VSNL1","VAPB","VAPA","NSF","NAPA","AP2M1","AP2B1",
     "DNM1","AMPH","SYNGR1","SYNJ1","PCLO","BSN","RIMS1","UNC13A","CADPS","ATP6V1A","SYNPO"}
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
    rng=np.random.default_rng(42)
    coh=set(str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"])
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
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
    TM=pd.DataFrame(tm[cols].to_numpy(float).T,index=ids,columns=sym)
    shared=[i for i in mb.index if i in TM.index]
    tr=[i for i in shared if i in coh]; te=[i for i in shared if i not in coh]
    print(f"donors with serum AND TMT: {len(shared)} | train {len(tr)} | held out {len(te)}",flush=True)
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
    print(f"serum features after training-only QC: {L1.shape[1]}  |  TMT proteins: {TM.shape[1]}",flush=True)
    Y1=TM.loc[tr].to_numpy(float); Y2=TM.loc[te].to_numpy(float)
    rows=[]
    for j in range(Y1.shape[1]):
        y1,y2=Y1[:,j],Y2[:,j]
        m1=np.isfinite(y1)&(y1>0); m2=np.isfinite(y2)&(y2>0)
        if m1.sum()<60 or m2.sum()<40: continue
        a1,a2=np.log(y1[m1]),np.log(y2[m2])     # TMT is LINEAR (EXP-166) -> log; NO variance filter (D551)
        if a1.std()==0: continue
        p=fitpred(L1[m1],a1,L2[m2])
        r=float(stats.pearsonr(a2,p)[0])
        nr=np.array([float(stats.pearsonr(rng.permutation(a2),p)[0]) for _ in range(N_NULL)])
        rows.append({"protein":sym[j],"n_ho":int(m2.sum()),"r":round(r,4),
                     "p":(int((nr>=r).sum())+1)/(N_NULL+1)})
        if len(rows)%1500==0: print(f"   {len(rows)} proteins done",flush=True)
    q=bh([x["p"] for x in rows])
    for i,x in enumerate(rows): x["q_BH"]=round(float(q[i]),4); x["p"]=round(x["p"],4)
    rows.sort(key=lambda x:(x["q_BH"],-x["r"]))
    hits=[x for x in rows if x["q_BH"]<0.05]
    n=len(rows); exp=0.05*n
    print(f"\n=== serum -> TMT proteome: {n} proteins tested, p floored at {1/(N_NULL+1):.4f} ===",flush=True)
    print(f"  surviving BH q<0.05: {len(hits)}   (chance expectation at p<0.05: {exp:.0f})",flush=True)
    for x in rows[:12]:
        print(f"    {x['protein'][:16]:17s} n {x['n_ho']:3d}  r {x['r']:+.4f}  p {x['p']:.4f}  q {x['q_BH']:.4f}",flush=True)
    allp=[x["protein"] for x in rows]; hp=[x["protein"] for x in hits]
    ns_all=sum(1 for p in allp if p in SYN); ns_hit=sum(1 for p in hp if p in SYN)
    print(f"\n  synaptic in the tested proteome : {ns_all} of {n} ({100*ns_all/max(n,1):.1f}%)",flush=True)
    print(f"  synaptic among the hits         : {ns_hit} of {len(hp)} ({100*ns_hit/max(len(hp),1):.1f}%)",flush=True)
    if hp:
        tab=[[ns_hit,len(hp)-ns_hit],[ns_all-ns_hit,(n-ns_all)-(len(hp)-ns_hit)]]
        odds,pv=stats.fisher_exact(tab)
        print(f"  Fisher exact: odds {odds:.2f}, p {pv:.4g}  => "
              f"{'SYNAPTIC ENRICHED proteome-wide' if pv<0.05 and odds>1 else 'NOT synaptic-enriched proteome-wide'}",flush=True)
    Path("outputs/canonical/modalities_snapshot/serum_predicts_tmt_proteome.json").write_text(json.dumps(
        {"n_train":len(tr),"n_heldout":len(te),"n_proteins":n,"n_hits":len(hits),
         "chance_expectation":exp,"synaptic_in_proteome":ns_all,"synaptic_in_hits":ns_hit,
         "top":rows[:60]},indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/serum_predicts_tmt_proteome.json")


if __name__ == "__main__":
    main()
