"""ATTACKING THE VGF RESULT. Three ways it could be trivially true, tested on 487 in-cohort donors.

VGF is now the single molecule the connection programme converges on: the most resilience-relevant of
the 67 SRM brain proteins (r +0.2695), serum-readable out of sample (q 0.0417), the protein whose removal
collapses the readable set's apparent relevance, and the carrier of whatever mediation the design detects.
A result carrying that much weight should be attacked before it is believed, not after.

ATTACK 1: IS IT JUST A NEURON COUNT? The residual is cognition adjusted for pathology, and donors who
kept more neurons keep more cognition. If brain VGF simply indexes how much neuronal tissue survived,
then "VGF predicts resilience" is a tissue-census result wearing a molecular label, and the interesting
reading is gone. PC1 of the 67-protein panel is the panel's own global abundance axis and is the
available proxy for that census. The test is VGF against the residual before and after removing PC1.

  There is already a strong INTERNAL control on this, which is what makes the attack worth running
  rather than assuming. Six of the eight serum-readable proteins are synaptic-vesicle machinery
  (SYT1, SV2B, STX4, VAPB, plus CD44 and GSTP1) and their relevance is at noise: +0.0306, -0.0121,
  -0.0005, +0.0176, -0.0711, -0.0989. A pure "more surviving neurons" account predicts that synaptic
  proteins track resilience TOGETHER. They do not. So VGF is already dissociated from bulk synaptic
  content, and this attack asks whether the dissociation survives an explicit adjustment.

ATTACK 2: DOES IT READ COGNITION OR PATHOLOGY? The registered claim for the serum arms is that they
read cognition and NOT neuropathology, and Build D showed that claim does not automatically transfer to
a narrower set. So it must be tested for VGF specifically rather than inherited. VGF is correlated
against raw cognition and against gpath separately. Reading cognition and not gpath is what "resilience
biology" means here; reading gpath would make it a disease-burden marker.

ATTACK 3: IS IT AN ARTIFACT OF THE RESIDUAL'S CONSTRUCTION? The residual removes pathology from
cognition by a fitted model. If VGF's association appears only against the residual and not against raw
cognition, the association may belong to the residualisation rather than to biology. Both are reported.

WHAT WOULD FALSIFY THE VGF STORY, stated before the run so it cannot be softened afterwards.
  * VGF's partial r against the residual collapses toward zero once PC1 is removed -> it is an abundance
    readout. Say so plainly and withdraw the molecular framing.
  * VGF correlates with gpath as strongly as with cognition -> it is a pathology marker, not resilience.
  * VGF's association exists against the residual but not against raw cognition -> it is an artifact of
    the residual construction and must be described as such.
Any of the three, and the VGF thread is reported as a negative and the connection programme's headline
changes. All numbers carry n. Nothing here is held out, because every quantity is a correlation on the
in-cohort donors and no model is fitted to be scored.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name"}
SYNVES = {"SYT1", "SV2B", "STX4", "VAPB", "SYT12", "SNAP25", "STX1A", "STX1B", "SYN1", "SYN2", "SYN3",
          "VAMP1", "CPLX2", "STXBP1", "STXBP5", "STXBP6", "SYT7", "SYT11", "SYT2", "RAB3A", "SYP"}


def partial_r(x, y, z):
    """r(x,y) with z removed from both, by least squares."""
    Z = z.reshape(-1, 1)
    rx = x - LinearRegression().fit(Z, x).predict(Z)
    ry = y - LinearRegression().fit(Z, y).predict(Z)
    return stats.pearsonr(rx, ry)


def main():
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan)
    for f, spec in enumerate(splits["folds"]):
        t = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = t[pos[str(s)]]

    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in SRM_META]

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")

    donors = [i for i in sr.index if i in pos and np.isfinite(oof[pos[i]]) and i in md.index]
    Y = np.array([oof[pos[i]] for i in donors], float)
    cog = pd.to_numeric(md.loc[donors, "cogn_global"], errors="coerce").to_numpy(float)
    gp = pd.to_numeric(md.loc[donors, "gpath"], errors="coerce").to_numpy(float)
    print(f"donors: {len(donors)} in-cohort with SRM, an out-of-fold target and metadata", flush=True)

    # ---- panel matrix and its global abundance axis ----
    M = sr.loc[donors, prot].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    mu = np.nanmean(M, axis=0); bad = np.where(~np.isfinite(M))
    if bad[0].size: M[bad] = np.take(mu, bad[1])
    Mz = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1.0)
    pca = PCA(n_components=3, random_state=0).fit(Mz)
    PCs = pca.transform(Mz)
    pc1 = PCs[:, 0]
    print(f"panel PC1 explains {pca.explained_variance_ratio_[0]*100:.1f}% of panel variance "
          f"(PC2 {pca.explained_variance_ratio_[1]*100:.1f}%)", flush=True)
    print(f"  PC1 vs residual: r {stats.pearsonr(pc1,Y)[0]:+.4f}   PC1 vs cognition: "
          f"r {stats.pearsonr(pc1[np.isfinite(cog)],cog[np.isfinite(cog)])[0]:+.4f}", flush=True)

    out = {"n_donors": len(donors), "pc1_var_explained": round(float(pca.explained_variance_ratio_[0]), 4),
           "pc1_vs_residual_r": round(float(stats.pearsonr(pc1, Y)[0]), 4), "proteins": {}}

    print(f"\n{'protein':10s} {'n':>4s} {'r_resid':>8s} {'partial_PC1':>12s} {'r_cogn':>8s} "
          f"{'r_gpath':>8s} {'|PC1 load|':>10s}")
    rows = []
    for c in prot:
        g = c.split("_")[0].upper()
        y = pd.to_numeric(sr.loc[donors, c], errors="coerce").to_numpy(float)
        m = np.isfinite(y)
        if m.sum() < 60: continue
        r_res = float(stats.pearsonr(y[m], Y[m])[0])
        pr, pp = partial_r(y[m], Y[m], pc1[m])
        mc = m & np.isfinite(cog); mg = m & np.isfinite(gp)
        r_cog = float(stats.pearsonr(y[mc], cog[mc])[0]) if mc.sum() > 30 else np.nan
        r_gp = float(stats.pearsonr(y[mg], gp[mg])[0]) if mg.sum() > 30 else np.nan
        load = abs(float(pca.components_[0][prot.index(c)]))
        rows.append({"protein": g, "col": c, "n": int(m.sum()), "r_residual": round(r_res, 4),
                     "partial_r_given_PC1": round(float(pr), 4), "partial_p": float(pp),
                     "r_cognition": round(r_cog, 4), "r_gpath": round(r_gp, 4),
                     "abs_PC1_loading": round(load, 4), "is_synaptic_vesicle": g in SYNVES})
    rows.sort(key=lambda x: -abs(x["r_residual"]))
    for x in rows[:10]:
        print(f"{x['protein'][:9]:10s} {x['n']:4d} {x['r_residual']:+8.4f} {x['partial_r_given_PC1']:+12.4f} "
              f"{x['r_cognition']:+8.4f} {x['r_gpath']:+8.4f} {x['abs_PC1_loading']:10.4f}")
    out["proteins"] = rows

    v = next(x for x in rows if x["protein"] == "VGF")
    print(f"\n=== ATTACK 1: is VGF a neuron/abundance count? ===")
    print(f"  VGF vs residual, raw        : {v['r_residual']:+.4f}  n {v['n']}")
    print(f"  VGF vs residual, PC1 removed: {v['partial_r_given_PC1']:+.4f}  p {v['partial_p']:.2e}")
    keep = abs(v["partial_r_given_PC1"]) > 0.6 * abs(v["r_residual"])
    print(f"  retained {100*abs(v['partial_r_given_PC1'])/abs(v['r_residual']):.0f}% of the association"
          f"  => {'SURVIVES' if keep else 'COLLAPSES, it is an abundance readout'}")

    sv = [x for x in rows if x["is_synaptic_vesicle"] and x["protein"] != "VGF"]
    mabs = float(np.mean([abs(x["r_residual"]) for x in sv]))
    print(f"\n  INTERNAL CONTROL: {len(sv)} other synaptic-vesicle proteins in the panel, "
          f"mean |r| vs residual {mabs:.4f} against VGF's {abs(v['r_residual']):.4f}")
    print(f"    a pure surviving-neuron account predicts these track resilience TOGETHER with VGF")

    print(f"\n=== ATTACK 2: does VGF read COGNITION or PATHOLOGY? ===")
    print(f"  VGF vs raw cognition : {v['r_cognition']:+.4f}")
    print(f"  VGF vs gpath         : {v['r_gpath']:+.4f}")
    print(f"  => {'reads COGNITION, not pathology' if abs(v['r_cognition'])>2*abs(v['r_gpath']) else 'reads BOTH; not a clean resilience marker'}")

    print(f"\n=== ATTACK 3: artifact of the residual construction? ===")
    print(f"  vs residual {v['r_residual']:+.4f} | vs raw cognition {v['r_cognition']:+.4f}")
    print(f"  => {'present against BOTH, so not a residualisation artifact' if abs(v['r_cognition'])>0.5*abs(v['r_residual']) else 'ONLY against the residual: treat as a construction artifact'}")

    out["vgf"] = v
    out["internal_control_mean_abs_r_other_synaptic_vesicle"] = round(mabs, 4)
    out["n_other_synaptic_vesicle"] = len(sv)
    p = ROOT / "outputs/canonical/modalities_snapshot/vgf_attack.json"
    p.write_text(json.dumps(out, indent=2)); print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
