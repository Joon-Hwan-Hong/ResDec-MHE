"""MEDIATION: does the brain synaptic state carry the serum -> resilience effect?

This is the connection idea with the strongest claim attached, and the first time all three links
exist in one donor set. EXP-171 established serum -> brain synaptic proteins. Earlier arms established
serum -> resilience. The chain serum -> BRAIN -> resilience has never been tested, and it is what the
whole programme implies: that a peripheral signal matters BECAUSE it tracks a brain state.

    X  serum metabolome, expressed as its out-of-fold prediction of the residual
    M  the brain synaptic mediator, in TWO pre-committed forms (below)
    Y  the cognitive-resilience residual

TWO MEDIATOR DEFINITIONS, both run, because choosing one after seeing the data is exactly how a
mediation analysis becomes narrative-fitting:
  * M1  the 8 BH-surviving proteins of EXP-171 (SV2B, SYT12, CD44, SYT1, STX4, GSTP1, VGF, VAPB),
        combined by their first principal component. SPECIFIC and pre-registered, low multiplicity.
  * M2  a synaptic score over ALL 18 synaptic/SNARE-family proteins in the panel, again by first PC.
        MORE POWER, less specific. If M1 mediates and M2 does not, the effect is carried by those
        eight and not by synaptic content in general.

PRE-COMMITTED READINGS, written before the run:
  * indirect effect significant, direct effect shrinks  -> the brain synaptic state CARRIES the serum
    signal, which is the mechanistic chain the programme implies.
  * indirect null, direct unchanged                     -> serum and brain reach the outcome in
    parallel, and EXP-171's cross-tissue link is real but not on the path to cognition.
  * both significant                                    -> partial mediation, the ordinary outcome.

THE TEMPORAL CAVEAT, stated up front because it bounds every reading. Serum is drawn about three
years before death; the brain proteins AND the cognitive outcome are both measured AT death. So the
exposure precedes the mediator, but the MEDIATOR AND OUTCOME ARE CONCURRENT. That ordering cannot
distinguish "serum shapes synapses which preserve cognition" from "a third process degrades synapses
and cognition together, and serum tracks it". No causal language is warranted from this design, and
none will be used. What mediation buys here is a consistency test: if the chain does NOT hold, the
mechanistic story is excluded; if it does, the story survives one more attempt to kill it.

Inference is a nonparametric bootstrap over donors (percentile CI on the indirect effect), which is
the standard for a product-of-coefficients estimator whose sampling distribution is skewed.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
ALPHAS=np.logspace(-1,6,29); N_BOOT=2000
SRM_META={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
          "isControl","sample.type","Unnamed: 0","Replicate.Name"}
M1=["SV2B","SYT12","CD44","SYT1","STX4","GSTP1","VGF","VAPB"]
SYN18={"SV2B","SYT1","SYT12","SNAP25","STX1A","STX1B","STX4","STX7","STX12","STXBP1","SYN1","SYN2",
       "VAMP1","CPLX2","NRGN","VSNL1","VAPB","VGF"}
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
def z(v): 
    s=v.std(ddof=1); return (v-v.mean())/(s if s>0 else 1.0)
def main():
    rng=np.random.default_rng(42)
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    mb=pd.read_csv(B/"serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",low_memory=False)
    bs=pd.read_csv(B/"serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",low_memory=False)
    s2i=dict(zip(bs["specimenID"].astype(str),bs["individualID"].astype(str)))
    mb["ID"]=mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb=mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met=[c for c in mb.select_dtypes(include=[np.number]).columns]
    sr=pd.read_csv(B/"brain_proteomics_srm/srm_data_1226.txt",sep="\t",low_memory=False)
    sr=sr[sr["isControl"]!=True].copy()
    sr["ID"]=sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr=sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot=[c for c in sr.columns if c not in SRM_META]
    donors=[i for i in mb.index if i in sr.index and i in pos and np.isfinite(oof[pos[i]])]
    print(f"donors with serum + brain SRM + the target: {len(donors)}",flush=True)
    idx=np.array([pos[i] for i in donors]); Y=oof[idx]; fs=fold_of[idx]
    folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
    A=mb.loc[donors,met].to_numpy(float)
    for tr,va in folds:                       # fold-wise below-detection imputation (EXP-160)
        for j in range(A.shape[1]):
            g=A[tr,j][np.isfinite(A[tr,j])&(A[tr,j]>0)]
            fill=(g.min()/2.0) if g.size else 1.0
            for blk in (tr,va):
                bad=blk[(~np.isfinite(A[blk,j]))|(A[blk,j]<=0)]
                if bad.size: A[bad,j]=fill
    A=np.log(A); keep=np.isfinite(A).all(0)&(A.std(0)>=0.10); A=A[:,keep]
    X=np.full(len(donors),np.nan)
    for tr,va in folds: X[va]=fitpred(A[tr],Y[tr],A[va])       # serum exposure, out-of-fold
    print(f"  X (serum OOF prediction) vs Y: r {stats.pearsonr(X,Y)[0]:+.4f}",flush=True)
    def mediator(names,label):
        cols=[c for c in prot if c.split("_")[0] in names]
        if not cols: return None,label,0
        Mraw=sr.loc[donors,cols].apply(pd.to_numeric,errors="coerce").to_numpy(float)
        mu=np.nanmean(Mraw,axis=0)
        bad=np.where(~np.isfinite(Mraw))
        if bad[0].size: Mraw[bad]=np.take(mu,bad[1])
        g=Mraw.std(0)>0
        return PCA(n_components=1,random_state=0).fit_transform(z(pd.DataFrame(Mraw[:,g]).to_numpy()))[:,0],label,int(g.sum())
    out={"n":len(donors),"X_vs_Y_r":round(float(stats.pearsonr(X,Y)[0]),4),"mediators":{}}
    for names,label in ((set(M1),"M1_8_BH_proteins"),(SYN18,"M2_all_synaptic_panel")):
        M,label,ncol=mediator(names,label)
        if M is None: continue
        Xs,Ms,Ys=z(X),z(M),z(Y)
        a=float(LinearRegression().fit(Xs.reshape(-1,1),Ms).coef_[0])          # X -> M
        bc=LinearRegression().fit(np.column_stack([Xs,Ms]),Ys).coef_           # M -> Y | X, and X -> Y | M
        b,cp=float(bc[1]),float(bc[0])
        c=float(LinearRegression().fit(Xs.reshape(-1,1),Ys).coef_[0])          # total
        ind=[]
        n=len(Xs)
        for _ in range(N_BOOT):
            s=rng.integers(0,n,n)
            aa=float(LinearRegression().fit(Xs[s].reshape(-1,1),Ms[s]).coef_[0])
            bb=float(LinearRegression().fit(np.column_stack([Xs[s],Ms[s]]),Ys[s]).coef_[1])
            ind.append(aa*bb)
        ind=np.array(ind); lo,hi=np.percentile(ind,[2.5,97.5])
        sig=not (lo<=0<=hi)
        out["mediators"][label]={"n_proteins":ncol,"a_X_to_M":round(a,4),"b_M_to_Y_given_X":round(b,4),
            "c_total":round(c,4),"c_prime_direct":round(cp,4),"indirect_ab":round(a*b,4),
            "boot_ci":[round(float(lo),4),round(float(hi),4)],"indirect_significant":bool(sig),
            "prop_mediated":round(float((a*b)/c),4) if abs(c)>1e-9 else None}
        o=out["mediators"][label]
        print(f"\n  {label}  ({ncol} proteins)",flush=True)
        print(f"    a  X->M            {o['a_X_to_M']:+.4f}",flush=True)
        print(f"    b  M->Y | X        {o['b_M_to_Y_given_X']:+.4f}",flush=True)
        print(f"    c  total X->Y      {o['c_total']:+.4f}",flush=True)
        print(f"    c' direct X->Y|M   {o['c_prime_direct']:+.4f}",flush=True)
        print(f"    ab INDIRECT        {o['indirect_ab']:+.4f}   95% CI [{o['boot_ci'][0]:+.4f}, {o['boot_ci'][1]:+.4f}]"
              f"   {'MEDIATION' if sig else 'no mediation'}",flush=True)
        if o["prop_mediated"] is not None:
            print(f"    proportion mediated {o['prop_mediated']:+.3f}",flush=True)
    Path("outputs/canonical/modalities_snapshot/mediation_serum_brain_resilience.json").write_text(json.dumps(out,indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/mediation_serum_brain_resilience.json")


if __name__ == "__main__":
    main()
