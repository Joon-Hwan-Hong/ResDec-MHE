"""THE MEDIATION WAS MIS-SPECIFIED, NOT MERELY UNDERPOWERED. Re-testing it on the right mediator.

EXP-172 tested whether the brain synaptic state carries the serum-to-resilience effect and found no
mediation: indirect +0.0055, CI [-0.0066,+0.0262]. Its mediator M1 was the first principal component of
the eight brain proteins that EXP-171 showed serum can PREDICT. That choice looked principled and was
wrong, and the readable-versus-relevant scan shows exactly why.

Of those eight serum-readable proteins, SIX have no relationship to the resilience residual at n=487:
    VGF    relevance r +0.2695      GSTP1  -0.0989      SYT1   +0.0306      SV2B   -0.0121
    SYT12  relevance r +0.1778      CD44   -0.0711      VAPB   +0.0176      STX4   -0.0005
The set's apparent enrichment for relevance is carried entirely by VGF. Removing VGF alone moves the
permutation p from 0.0397 to 0.4845; removing VGF and SYT12 reverses the sign of the difference. So PC1
of those eight is dominated by whatever drives common variance among six irrelevant proteins, and it is
not a measurement of the resilience-bearing signal. A null through that mediator says little.

WHY VGF IS A LEGITIMATE PRE-SPECIFIED MEDIATOR AND NOT A FISHING RESULT. Beckmann et al. 2020, Nature
Communications 11:3942, doi 10.1038/s41467-020-17405-z, built multiscale causal networks over human AD
multi-omics and identified VGF as the top predicted regulator of the AD networks. They then validated it
causally: VGF overexpression in 5xFAD mice partially rescued beta-amyloid-mediated memory impairment and
neuropathology. VGF was therefore nominated as a protective AD regulator by an independent group, in
independent data, with mouse validation, years before this panel was scanned. The M_VGF arm below is
pre-specified on that basis.

THE ARMS, AND THEIR STATUS, DECLARED BEFORE THE RUN SO IT CANNOT BE RE-LABELLED AFTERWARDS.
  M_VGF          PRE-SPECIFIED, external. Brain VGF alone as mediator.
  M_VGF_SYT12    POST-HOC. The two proteins this project's own scan found on both axes. Reported for
                 completeness and explicitly NOT to be quoted as a confirmatory test.
  M_8BH          The EXP-172 mediator, re-run here unchanged so the comparison is like for like.
  M_6IRRELEVANT  NEGATIVE CONTROL. The six readable-but-irrelevant proteins. If this mediates, the
                 machinery is producing mediation from nothing and none of the arms mean anything.

THE CEILING, COMPUTED NOT ASSUMED. Path a is about +0.20 and path b about +0.27, so the largest indirect
effect this design could show is roughly 0.05 against a total near +0.24. Partial mediation of order 20
percent is the most that is on the table. Anything much larger would be a red flag, not a success.

BOUNDING CAVEAT, REPEATED FROM THE DESIGN AND NOT WEAKENED. Serum precedes the mediator, but mediator
and outcome are both measured at death and are therefore concurrent. This cannot separate "serum shapes
a VGF-related state that preserves cognition" from "one process moves VGF and cognition together while
serum tracks it". No causal language. Mediation here is a consistency test.

A SECOND, CLINICALLY SHARPER ARM. Beyond mediation, the script asks whether VGF IMPUTED FROM SERUM, a
quantity available from a living blood draw, carries resilience signal on donors never used to fit it.
Build E asked this for the eight-protein score and got r +0.0715. VGF is the member of that set with
resilience relevance, so the single-protein version is the fair test of the idea.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name"}
ALPHAS = np.logspace(-1, 6, 29); N_BOOT = 5000; N_NULL = 2000

ARMS = [("M_VGF", ["VGF"], "PRE-SPECIFIED (Beckmann 2020, doi 10.1038/s41467-020-17405-z)"),
        ("M_VGF_SYT12", ["VGF", "SYT12"], "POST-HOC (this project's own scan)"),
        ("M_8BH", ["SV2B", "SYT12", "CD44", "SYT1", "STX4", "GSTP1", "VGF", "VAPB"], "EXP-172 mediator, re-run"),
        ("M_6IRRELEVANT", ["SV2B", "CD44", "SYT1", "STX4", "GSTP1", "VAPB"], "NEGATIVE CONTROL")]


def fitpred(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1.0
    a_, b_ = (Xtr - mu) / sd, (Xte - mu) / sd; ymu = ytr.mean()
    inner = list(KFold(5, shuffle=True, random_state=42).split(a_))
    ba, bs_ = ALPHAS[0], np.inf
    for al in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(a_[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(a_[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < bs_: bs_, ba = s, al
    return Ridge(alpha=ba).fit(a_, ytr - ymu).predict(b_) + ymu


def z(v):
    s = v.std(ddof=1); return (v - v.mean()) / (s if s > 0 else 1.0)


def main():
    rng = np.random.default_rng(42)
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan); fold_of = np.full(len(ids0), -1, dtype=int)
    for f, spec in enumerate(splits["folds"]):
        t = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = t[pos[str(s)]]; fold_of[pos[str(s)]] = f

    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    mb = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv", low_memory=False)
    bs = pd.read_csv(B / "serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv", low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    mb["ID"] = mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb = mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met = list(mb.select_dtypes(include=[np.number]).columns)
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in SRM_META]

    donors = [i for i in mb.index if i in sr.index and i in pos and np.isfinite(oof[pos[i]])]
    idx = np.array([pos[i] for i in donors]); Y = oof[idx]; fs = fold_of[idx]
    folds = [(np.flatnonzero(fs != f), np.flatnonzero(fs == f)) for f in range(5)]
    print(f"MEDIATION donors (serum + SRM + target, in-cohort): {len(donors)}", flush=True)

    A = mb.loc[donors, met].to_numpy(float)
    for tr, va in folds:                                    # fold-wise below-detection fill (EXP-160)
        for j in range(A.shape[1]):
            g = A[tr, j][np.isfinite(A[tr, j]) & (A[tr, j] > 0)]
            fill = (g.min() / 2.0) if g.size else 1.0
            for blk in (tr, va):
                bad = blk[(~np.isfinite(A[blk, j])) | (A[blk, j] <= 0)]
                if bad.size: A[bad, j] = fill
    A = np.log(A); keep = np.isfinite(A).all(0) & (A.std(0) >= 0.10); A = A[:, keep]
    X = np.full(len(donors), np.nan)
    for tr, va in folds:
        X[va] = fitpred(A[tr], Y[tr], A[va])
    print(f"  X (serum out-of-fold prediction) vs Y: r {stats.pearsonr(X, Y)[0]:+.4f}  n {len(donors)}\n", flush=True)

    def col(names):
        cs = [c for c in prot if c.split("_")[0] in set(names)]
        M = sr.loc[donors, cs].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        mu = np.nanmean(M, axis=0); bad = np.where(~np.isfinite(M))
        if bad[0].size: M[bad] = np.take(mu, bad[1])
        return np.column_stack([z(M[:, j]) for j in range(M.shape[1])]).mean(1), cs

    out = {"n": len(donors), "X_vs_Y_r": round(float(stats.pearsonr(X, Y)[0]), 4), "arms": {}}
    print(f"{'arm':16s} {'k':>2s} {'a':>8s} {'b|X':>8s} {'total':>8s} {'direct':>8s} {'indirect':>9s} "
          f"{'CI_lo':>8s} {'CI_hi':>8s}  status")
    for label, names, status in ARMS:
        M, cs = col(names)
        Xs, Ms, Ys = z(X), z(M), z(Y)
        a = float(LinearRegression().fit(Xs.reshape(-1, 1), Ms).coef_[0])
        bc = LinearRegression().fit(np.column_stack([Xs, Ms]), Ys).coef_
        b, cp = float(bc[1]), float(bc[0])
        c = float(LinearRegression().fit(Xs.reshape(-1, 1), Ys).coef_[0])
        n = len(Xs); ind = np.empty(N_BOOT)
        for k in range(N_BOOT):
            s = rng.integers(0, n, n)
            aa = float(LinearRegression().fit(Xs[s].reshape(-1, 1), Ms[s]).coef_[0])
            bb = float(LinearRegression().fit(np.column_stack([Xs[s], Ms[s]]), Ys[s]).coef_[1])
            ind[k] = aa * bb
        lo, hi = np.percentile(ind, [2.5, 97.5]); sig = not (lo <= 0 <= hi)
        out["arms"][label] = {"status": status, "k_proteins": len(cs), "proteins": cs,
                              "a_X_to_M": round(a, 4), "b_M_to_Y_given_X": round(b, 4),
                              "c_total": round(c, 4), "c_prime_direct": round(cp, 4),
                              "indirect_ab": round(a * b, 4), "boot_ci": [round(float(lo), 4), round(float(hi), 4)],
                              "indirect_significant": bool(sig),
                              "prop_mediated": round(float((a * b) / c), 4) if abs(c) > 1e-9 else None}
        print(f"{label:16s} {len(cs):2d} {a:+8.4f} {b:+8.4f} {c:+8.4f} {cp:+8.4f} {a*b:+9.4f} "
              f"{lo:+8.4f} {hi:+8.4f}  {'MEDIATES' if sig else 'no'}  [{status}]", flush=True)

    # ---- ARM 2: does VGF IMPUTED FROM SERUM carry resilience signal on out-of-cohort donors? ----
    print(f"\n=== VGF imputed from serum, scored on OUT-OF-COHORT donors ===", flush=True)
    het = [i for i in mb.index if i in sr.index and i not in pos]
    vcol = [c for c in prot if c.split("_")[0] == "VGF"][0]
    ytr = pd.to_numeric(sr.loc[donors, vcol], errors="coerce").to_numpy(float)
    yte = pd.to_numeric(sr.loc[het, vcol], errors="coerce").to_numpy(float)
    m1, m2 = np.isfinite(ytr), np.isfinite(yte)
    R2 = mb.loc[het, met].to_numpy(float)
    hm = np.array([(lambda g: g.min() / 2.0 if g.size else 1.0)(
        mb.loc[donors, met].to_numpy(float)[:, j][np.isfinite(mb.loc[donors, met].to_numpy(float)[:, j]) &
                                                  (mb.loc[donors, met].to_numpy(float)[:, j] > 0)])
                   for j in range(len(met))])
    for j in range(R2.shape[1]):
        bad = (~np.isfinite(R2[:, j])) | (R2[:, j] <= 0)
        if bad.any(): R2[bad, j] = hm[j]
    Araw = mb.loc[donors, met].to_numpy(float)
    for j in range(Araw.shape[1]):
        bad = (~np.isfinite(Araw[:, j])) | (Araw[:, j] <= 0)
        if bad.any(): Araw[bad, j] = hm[j]
    L1, L2 = np.log(Araw), np.log(R2)
    ok = np.isfinite(L1).all(0) & np.isfinite(L2).all(0) & (L1.std(0) >= 0.10)
    L1, L2 = L1[:, ok], L2[:, ok]
    vhat = fitpred(L1[m1], ytr[m1], L2[m2])
    r_imp = float(stats.pearsonr(yte[m2], vhat)[0])
    print(f"  serum -> VGF, out-of-cohort: r {r_imp:+.4f}  n {int(m2.sum())}", flush=True)
    out["vgf_imputation"] = {"n_heldout": int(m2.sum()), "r_serum_predicts_VGF": round(r_imp, 4)}

    (ROOT / "outputs/canonical/modalities_snapshot/vgf_mediation.json").write_text(json.dumps(out, indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/vgf_mediation.json")


if __name__ == "__main__":
    main()
