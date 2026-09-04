"""THE PROPERLY POWERED VERSION OF THE PRE-SPECIFIED VGF MEDIATION TEST.

At n=250 the VGF mediation was a near miss: indirect +0.0257, 95 percent CI [-0.0016,+0.0624], about
11 percent mediated. The bootstrap standard error implies roughly 390 donors would be needed to resolve
it. This script runs the same test on EVERY donor for whom the three quantities exist, which is 444.

N WAS FIXED BY DATA AVAILABILITY, NOT BY THE RESULT. This is the complete set of donors carrying serum,
an SRM brain panel and a residual target. It is run ONCE, at that n, and reported whichever way it lands.
Adding donors until a p value crosses a threshold would be sampling to a foregone conclusion, so there is
no third, larger run to come: 444 is all there is.

WHY POOLING IS LEGITIMATE HERE, AND THE ONE ASYMMETRY IT CARRIES. Build E established that the pathology
residual is fitted on in-cohort donors and then APPLIED to everyone, so all 444 donors share a single
target construction rather than two. That is the key fact that makes pooling clean, and it is reused
here rather than reinvented. The one genuine asymmetry is the serum exposure X: in-cohort donors get an
out-of-fold prediction, out-of-cohort donors get a prediction from a model trained on all in-cohort
donors. Both are honest out-of-sample predictions, but they carry different shrinkage, so COHORT
MEMBERSHIP IS CARRIED AS A COVARIATE in every path and the two groups are reported separately as well.

THE ARMS ARE UNCHANGED FROM THE n=250 RUN and were declared before that run.
  M_VGF          PRE-SPECIFIED, external (Beckmann 2020, Nat Commun 11:3942, doi 10.1038/s41467-020-17405-z,
                 which nominated VGF as the top causal regulator of AD networks and showed VGF
                 overexpression partially rescues memory impairment in 5xFAD mice).
  M_VGF_SYT12    POST-HOC, this project's own scan. Never to be quoted as confirmatory.
  M_8BH          The EXP-172 mediator, re-run so the dilution is visible on the same donors.
  M_6IRRELEVANT  NEGATIVE CONTROL. If this mediates, nothing else here means anything.

BOUNDING CAVEAT, UNCHANGED AND NOT WEAKENED BY THE LARGER N. Serum precedes the mediator, but mediator
and outcome are both measured at death and are concurrent. This design cannot separate "serum shapes a
VGF-related state that preserves cognition" from "one process moves VGF and cognition together while
serum tracks it". No causal language. More donors buy precision, not direction.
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
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name"}
ALPHAS = np.logspace(-1, 6, 29); N_BOOT = 10000
ARMS = [("M_VGF", ["VGF"], "PRE-SPECIFIED external"),
        ("M_VGF_SYT12", ["VGF", "SYT12"], "POST-HOC"),
        ("M_8BH", ["SV2B", "SYT12", "CD44", "SYT1", "STX4", "GSTP1", "VGF", "VAPB"], "EXP-172 mediator"),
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
    coh = set(str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"])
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
    prot = [c for c in sr.columns if c not in SRM_META and c != "ID"]

    shared = [i for i in mb.index if i in sr.index]
    tr_all = [i for i in shared if i in coh]; te_all = [i for i in shared if i not in coh]

    # ---- ONE residual construction for everyone: fit on in-cohort, apply to all (Build E's path) ----
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID")
    keep = tr_all + te_all
    m2 = md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    m2 = m2.loc[[x for x in keep if x in m2.index]].reset_index()
    d2, ind_names = missingness_indicators(
        binarize_axes(m2, ["dlbdx", "hspath_typ"], missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + ind_names
    fit_rows = d2[d2["ROSMAP_IndividualID"].isin(set(tr_all))]
    assert len(fit_rows) == len(tr_all), "pathology fit must see exactly the in-cohort donors"
    fit = fit_pathology_residual(fit_rows, target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str), apply_residual(d2, target="cogn_global", fit=fit)))

    train = [i for i in tr_all if i in tmap and np.isfinite(tmap[i])]
    heldout = [i for i in te_all if i in tmap and np.isfinite(tmap[i])]
    assert not (set(train) & set(heldout)), "cohort groups overlap"
    donors = train + heldout
    grp = np.array([0] * len(train) + [1] * len(heldout), float)   # 0 = in-cohort, 1 = out-of-cohort
    Y = np.array([tmap[i] for i in donors], float)
    print(f"POOLED donors: {len(donors)} = {len(train)} in-cohort + {len(heldout)} out-of-cohort", flush=True)
    print(f"  target SD: in-cohort {Y[grp==0].std(ddof=1):.4f} | out-of-cohort {Y[grp==1].std(ddof=1):.4f}", flush=True)

    # ---- serum matrix, below-detection fill from IN-COHORT donors only, then log ----
    Araw = mb.loc[donors, met].to_numpy(float)
    tri = np.flatnonzero(grp == 0)
    hm = np.empty(Araw.shape[1])
    for j in range(Araw.shape[1]):
        g = Araw[tri, j][np.isfinite(Araw[tri, j]) & (Araw[tri, j] > 0)]
        hm[j] = (g.min() / 2.0) if g.size else 1.0
    for j in range(Araw.shape[1]):
        bad = (~np.isfinite(Araw[:, j])) | (Araw[:, j] <= 0)
        if bad.any(): Araw[bad, j] = hm[j]
    L = np.log(Araw)
    ok = np.isfinite(L).all(0) & (L[tri].std(0) >= 0.10)
    L = L[:, ok]
    print(f"  serum features after in-cohort QC: {L.shape[1]}", flush=True)

    # ---- X: out-of-fold within in-cohort; trained-on-all-in-cohort for out-of-cohort ----
    X = np.full(len(donors), np.nan)
    kf = KFold(5, shuffle=True, random_state=1234)
    for itr, iva in kf.split(tri):
        X[tri[iva]] = fitpred(L[tri[itr]], Y[tri[itr]], L[tri[iva]])
    tei = np.flatnonzero(grp == 1)
    X[tei] = fitpred(L[tri], Y[tri], L[tei])
    assert np.isfinite(X).all()
    for g, nm in ((0, "in-cohort"), (1, "out-of-cohort")):
        s = grp == g
        print(f"  X vs Y, {nm:14s}: r {stats.pearsonr(X[s], Y[s])[0]:+.4f}  n {int(s.sum())}", flush=True)
    print(f"  X vs Y, POOLED        : r {stats.pearsonr(X, Y)[0]:+.4f}  n {len(donors)}\n", flush=True)

    def med(names):
        cs = [c for c in prot if c.split("_")[0] in set(names)]
        M = sr.loc[donors, cs].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        mu = np.nanmean(M, axis=0); bad = np.where(~np.isfinite(M))
        if bad[0].size: M[bad] = np.take(mu, bad[1])
        return np.column_stack([z(M[:, j]) for j in range(M.shape[1])]).mean(1), cs

    out = {"n_pooled": len(donors), "n_in_cohort": len(train), "n_out_of_cohort": len(heldout),
           "n_serum_features": int(L.shape[1]),
           "X_vs_Y_r_pooled": round(float(stats.pearsonr(X, Y)[0]), 4), "arms": {}}
    print(f"{'arm':16s} {'k':>2s} {'a':>8s} {'b|X':>8s} {'total':>8s} {'direct':>8s} {'indirect':>9s} "
          f"{'CI_lo':>8s} {'CI_hi':>8s} {'%med':>6s}  verdict")
    G = z(grp)
    for label, names, status in ARMS:
        M, cs = med(names)
        Xs, Ms, Ys = z(X), z(M), z(Y)
        # cohort membership carried as a covariate in every path
        a = float(LinearRegression().fit(np.column_stack([Xs, G]), Ms).coef_[0])
        bc = LinearRegression().fit(np.column_stack([Xs, Ms, G]), Ys).coef_
        b, cp = float(bc[1]), float(bc[0])
        c = float(LinearRegression().fit(np.column_stack([Xs, G]), Ys).coef_[0])
        n = len(Xs); ind = np.empty(N_BOOT)
        for k in range(N_BOOT):
            s = rng.integers(0, n, n)
            aa = float(LinearRegression().fit(np.column_stack([Xs[s], G[s]]), Ms[s]).coef_[0])
            bb = float(LinearRegression().fit(np.column_stack([Xs[s], Ms[s], G[s]]), Ys[s]).coef_[1])
            ind[k] = aa * bb
        lo, hi = np.percentile(ind, [2.5, 97.5]); sig = not (lo <= 0 <= hi)
        pm = float((a * b) / c) if abs(c) > 1e-9 else float("nan")
        out["arms"][label] = {"status": status, "k_proteins": len(cs), "proteins": cs,
                              "a_X_to_M": round(a, 4), "b_M_to_Y_given_X": round(b, 4),
                              "c_total": round(c, 4), "c_prime_direct": round(cp, 4),
                              "indirect_ab": round(a * b, 4),
                              "boot_ci": [round(float(lo), 4), round(float(hi), 4)],
                              "indirect_significant": bool(sig), "prop_mediated": round(pm, 4)}
        print(f"{label:16s} {len(cs):2d} {a:+8.4f} {b:+8.4f} {c:+8.4f} {cp:+8.4f} {a*b:+9.4f} "
              f"{lo:+8.4f} {hi:+8.4f} {pm*100:+6.1f}  {'MEDIATES' if sig else 'no'}  [{status}]", flush=True)

    # ---- PER-GROUP REPEAT. The pooled X-to-Y correlation differs sharply by cohort (+0.17 in-cohort
    # against +0.40 out-of-cohort), which is expected because the pathology residual was FITTED on the
    # in-cohort donors and is therefore shrunk for them (target SD 0.9269 against 1.0627). Carrying
    # cohort as a covariate corrects the mean but NOT the slope, so a pooled indirect effect could be a
    # mixture of two different relationships rather than one common effect. If VGF mediates in both
    # groups separately, the pooled number is real. If it mediates in only one, the pooled significance
    # is an artifact of pooling and must not be quoted.
    print(f"\n=== PER-GROUP REPEAT (is the pooled effect common, or a mixture?) ===")
    print(f"{'arm':16s} {'group':14s} {'n':>4s} {'a':>8s} {'b|X':>8s} {'indirect':>9s} {'CI_lo':>8s} {'CI_hi':>8s}  verdict")
    out["per_group"] = {}
    for label, names, status in ARMS:
        M, cs = med(names)
        for gv, nm in ((0, "in-cohort"), (1, "out-of-cohort")):
            s = grp == gv
            Xs, Ms, Ys = z(X[s]), z(M[s]), z(Y[s])
            a = float(LinearRegression().fit(Xs.reshape(-1, 1), Ms).coef_[0])
            b = float(LinearRegression().fit(np.column_stack([Xs, Ms]), Ys).coef_[1])
            n = len(Xs); ind = np.empty(N_BOOT)
            for k in range(N_BOOT):
                q = rng.integers(0, n, n)
                aa = float(LinearRegression().fit(Xs[q].reshape(-1, 1), Ms[q]).coef_[0])
                bb = float(LinearRegression().fit(np.column_stack([Xs[q], Ms[q]]), Ys[q]).coef_[1])
                ind[k] = aa * bb
            lo, hi = np.percentile(ind, [2.5, 97.5]); sig = not (lo <= 0 <= hi)
            out["per_group"].setdefault(label, {})[nm] = {
                "n": int(n), "a": round(a, 4), "b": round(b, 4), "indirect": round(a * b, 4),
                "boot_ci": [round(float(lo), 4), round(float(hi), 4)], "significant": bool(sig)}
            print(f"{label:16s} {nm:14s} {n:4d} {a:+8.4f} {b:+8.4f} {a*b:+9.4f} {lo:+8.4f} {hi:+8.4f}  "
                  f"{'MEDIATES' if sig else 'no'}", flush=True)

    (ROOT / "outputs/canonical/modalities_snapshot/vgf_mediation_pooled.json").write_text(json.dumps(out, indent=2))
    print("\nwrote outputs/canonical/modalities_snapshot/vgf_mediation_pooled.json")


if __name__ == "__main__":
    main()
