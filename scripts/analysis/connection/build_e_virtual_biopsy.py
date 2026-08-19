"""BUILD E, the VIRTUAL BIOPSY: does a brain protein level IMPUTED from ante-mortem serum
carry any of the resilience signal that the MEASURED post-mortem protein carries?

THE QUESTION. Ante-mortem serum predicts 8 of 67 brain SRM proteins on held-out donors
(EXP-171, r +0.18 to +0.25, BH q<0.05, chance expectation 3.4). That is a statement about
protein levels, not about cognition. This build asks the substitution question directly:
push those IMPUTED protein values into a resilience model and see how much of the tissue
measurement's performance survives.

THE ONLY INTERPRETABLE FORM OF THE ANSWER is a ratio. An imputed score alone says nothing,
because the measured proteins' own score on the same donors is the ceiling that any
imputation route is bounded by. So every imputed number here is printed beside the measured
number on the SAME donors, and the ratio is the headline.

EXPECTED OUTCOME, WRITTEN BEFORE THE RUN so it cannot be fitted afterwards. Each of the 8
proteins is recovered at r +0.18 to +0.25, so imputation retains roughly 3 to 6 percent of a
single protein's variance. The honest prior is that this recovers VERY LITTLE, and the value
of the build is quantifying how little with a null attached rather than demonstrating a
success. A large recovery would be a surprise and is attacked below rather than believed.

FOUR ARMS, all scored on the SAME held-out donors against the SAME target:
  A  MEASURED ceiling      measured proteins -> residual.       The bound.
  B  IMPUTED, model on measured  measured proteins -> residual, applied to imputed values.
  C  IMPUTED, model on imputed   out-of-fold imputed proteins -> residual, applied to imputed.
                            This is the honest virtual biopsy: at deployment nothing but blood
                            exists, so train and test both sit on the imputed scale.
  D  DIRECT SERUM comparator     serum -> residual, no protein bottleneck. Arms B and C are
                            functions of serum routed through an 8 or 67 dimensional protein
                            bottleneck, so arm D is the bound they cannot exceed by construction,
                            and it says whether the bottleneck buys anything.

TWO PROTEIN SETS, both run: the 8 that survived BH in EXP-171, and the full 67-protein panel,
so the reader can see whether restricting to the well-imputed subset helps.

TWO NULLS, because they test different claims.
  * PERMUTED TARGET, 200 draws: is this arm's r different from zero on these donors.
  * SHUFFLED SERUM, whole pipeline re-run with donor-to-serum pairing destroyed: does the
    imputed arm REQUIRE a real serum-to-brain link. This doubles as the leak detector. If any
    held-out information reached the imputed values through some path other than the serum
    signal, the shuffled run would still score above zero.

LEAKAGE DISCIPLINE, which this project has already paid for once (D542, five scripts leaked
held-out minima into held-out imputation). Every quantity fitted here is fitted on training
donors only:
  1. the serum QC (detection fraction, half-minimum fill value, standard deviation filter),
  2. the ridge imputers, one per protein,
  3. the column means used to fill missing measured protein values,
  4. the pathology coefficients defining the resilience residual,
  5. the resilience ridge itself.
Training-donor imputed values are OUT OF FOLD within the training set, with the serum QC
recomputed inside each fold, so a training donor's imputed value never depends on that donor.
The assertions in `_assert_disjoint` and the per-fold feature counts printed by the run are the
evidence, and the shuffled-serum null is the end-to-end confirmation.

DONOR SETS. Serum metabolome and the SRM round-1 panel overlap on 445 donors. 250 are inside
the 516-donor snRNA cohort and are the TRAINING set; 195 are outside it and 194 of those carry
a finite residual, which is the held-out scoring set. The one dropped donor lacks a value the
residual needs.

SCALE, checked not assumed. Metabolon serum is RAW peak area and is logged here. The SRM
release is already log-scale and centred and is NOT logged again. Process controls
(`isControl == True`, 129 rows of 1340) are dropped before anything else; round 1 contains no
`Sample_615`, that technical control lives in the round-2 release which this build does not use.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve()
WORKTREE_ROOT = HERE.parents[3]
sys.path.insert(0, str(WORKTREE_ROOT))
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

MAIN = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = MAIN / "outputs/canonical/cogn_residual/copath_all/cache"
EXP171 = MAIN / ".scratchpad/modalities/serum_predicts_brain_proteins.json"
OUT = MAIN / ".scratchpad/connection/imputation"

AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well",
            "subject.id", "isControl", "sample.type", "Unnamed: 0", "Replicate.Name"}
BH8 = ["SV2B", "SYT12", "CD44", "SYT1", "STX4", "GSTP1", "VGF", "VAPB"]
ALPHAS = np.logspace(-1, 6, 29)
N_NULL = 200
N_BOOT = 2000
N_SHUFFLE = {"BH8": 50, "ALL67": 30}
OOF_SPLIT_SEED = 1234
N_JOBS = 4


# --------------------------------------------------------------------------- primitives
def fitpred(Xtr, ytr, Xte):
    """Ridge with the alpha chosen by inner 5-fold CV on the TRAINING rows only.

    Standardisation uses training moments and is applied unchanged to the test rows, so a test
    row never contributes to any statistic used to transform it.
    """
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    a_, b_ = (Xtr - mu) / sd, (Xte - mu) / sd
    ymu = ytr.mean()
    inner = list(KFold(5, shuffle=True, random_state=42).split(a_))
    best_alpha, best_sse = ALPHAS[0], np.inf
    for al in ALPHAS:
        sse = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(a_[itr], ytr[itr] - ytr[itr].mean())
            sse += float(((m.predict(a_[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if sse < best_sse:
            best_sse, best_alpha = sse, al
    pred = Ridge(alpha=best_alpha).fit(a_, ytr - ymu).predict(b_) + ymu
    return pred, float(best_alpha)


def williams_t(r_jk, r_jh, r_kh, n):
    """Williams' test for two dependent correlations sharing the criterion j.

    r_jk = criterion vs predictor k, r_jh = criterion vs predictor h, r_kh = the two predictors.
    Returns (t, p_two_sided, df).
    """
    det = 1.0 - r_jk ** 2 - r_jh ** 2 - r_kh ** 2 + 2.0 * r_jk * r_jh * r_kh
    rbar = (r_jk + r_jh) / 2.0
    denom = (2.0 * (n - 1) / (n - 3)) * det + (rbar ** 2) * ((1.0 - r_kh) ** 3)
    if denom <= 0:
        return float("nan"), float("nan"), n - 3
    t = (r_jk - r_jh) * np.sqrt((n - 1) * (1.0 + r_kh) / denom)
    p = float(2.0 * stats.t.sf(abs(t), df=n - 3))
    return float(t), p, n - 3


def score(y, pred, rng, n_null=N_NULL):
    r = float(stats.pearsonr(y, pred)[0])
    rho = float(stats.spearmanr(y, pred)[0])
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    nr = np.array([float(stats.pearsonr(rng.permutation(y), pred)[0]) for _ in range(n_null)])
    return {"n": int(len(y)), "r": round(r, 4), "spearman": round(rho, 4), "r2": round(r2, 4),
            "z_vs_permuted_target": round(float((r - nr.mean()) / nr.std(ddof=1)), 3),
            "p_permuted_target": round((int((nr >= r).sum()) + 1) / (n_null + 1), 4)}


# --------------------------------------------------------------------------- data
def load_all():
    coh = set(str(s) for s in np.load(CACHE / "residual_target_fold0.npz",
                                      allow_pickle=True)["subject_ids"])
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}

    mb = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_"
                         "RECURATED Aug2025 PEAK AREA DATA.csv", low_memory=False)
    bs = pd.read_csv(B / "serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_"
                         "biospecimen_metadata_20260312_1626.csv", low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    mb["ID"] = mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb = mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met = [c for c in mb.select_dtypes(include=[np.number]).columns]

    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    n_ctrl = int((sr["isControl"] == True).sum())  # noqa: E712
    sr = sr[sr["isControl"] != True].copy()  # noqa: E712
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in SRM_META and c != "ID"]

    shared = [i for i in mb.index if i in sr.index]
    tr_all = [i for i in shared if i in coh]
    te_all = [i for i in shared if i not in coh]

    md = pd.read_csv(MAIN / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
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
    assert len(fit_rows) == len(tr_all), "pathology fit must see exactly the training donors"
    fit = fit_pathology_residual(fit_rows, target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                    apply_residual(d2, target="cogn_global", fit=fit)))

    train = [i for i in tr_all if i in tmap and np.isfinite(tmap[i])]
    heldout = [i for i in te_all if i in tmap and np.isfinite(tmap[i])]
    return {"serum": mb, "met": met, "srm": sr, "prot": prot, "train": train,
            "heldout": heldout, "tmap": tmap, "n_srm_controls_dropped": n_ctrl,
            "n_shared": len(shared), "n_train_all": len(tr_all), "n_heldout_all": len(te_all),
            "n_pathology_fit_rows": int(len(fit_rows))}


def _assert_disjoint(a, b, what):
    inter = set(a) & set(b)
    assert not inter, f"{what}: {len(inter)} donors appear on both sides"


# --------------------------------------------------------------------------- serum prep
def serum_prep(serum_mat, met_index, fit_rows, apply_rows):
    """Log-transform and QC the serum matrix with every statistic taken from `fit_rows` only.

    `serum_mat` is the raw peak-area matrix indexed by donor position. Returns the fit-row and
    apply-row logged matrices restricted to the surviving features, plus that feature count.
    """
    R1 = serum_mat[fit_rows][:, met_index]
    R2 = serum_mat[apply_rows][:, met_index]
    det = np.array([np.mean(np.isfinite(R1[:, j]) & (R1[:, j] > 0)) for j in range(R1.shape[1])])
    hm = np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g = R1[:, j][np.isfinite(R1[:, j]) & (R1[:, j] > 0)]
        hm[j] = (g.min() / 2.0) if g.size else 1.0

    def prep(A):
        A = A.copy()
        for j in range(A.shape[1]):
            bad = (~np.isfinite(A[:, j])) | (A[:, j] <= 0)
            if bad.any():
                A[bad, j] = hm[j]
        return np.log(A)

    L1, L2 = prep(R1), prep(R2)
    ok = np.isfinite(L1).all(0) & np.isfinite(L2).all(0) & (det >= 0.50) & (L1.std(0) >= 0.10)
    return L1[:, ok], L2[:, ok], int(ok.sum())


def impute_block(serum_mat, met_index, Y, fit_rows, apply_rows):
    """Impute every protein column of `Y` for `apply_rows` from serum fitted on `fit_rows`."""
    L1, L2, n_feat = serum_prep(serum_mat, met_index, fit_rows, apply_rows)
    out = np.empty((len(apply_rows), Y.shape[1]))
    for c in range(Y.shape[1]):
        y = Y[fit_rows, c]
        m = np.isfinite(y)
        out[:, c] = fitpred(L1[m], y[m], L2)[0]
    return out, n_feat


# --------------------------------------------------------------------------- one pipeline pass
def pipeline(serum_mat, met_index, Y, ytr, yte, tr_pos, te_pos, rng, verbose=False):
    """Run all four arms for one protein set on one serum-to-donor assignment.

    `serum_mat` rows are indexed by the SAME donor positions as `Y`, so permuting its rows is
    exactly the shuffled-serum null.
    """
    _assert_disjoint(tr_pos, te_pos, "training and held-out donor positions")

    # held-out imputation: fitted on training rows only, applied to held-out rows
    I_te, n_feat_te = impute_block(serum_mat, met_index, Y, tr_pos, te_pos)

    # training out-of-fold imputation: per fold, the fitted rows exclude the predicted rows and
    # the serum QC is recomputed inside the fold
    I_tr = np.empty((len(tr_pos), Y.shape[1]))
    fold_feats = []
    tr_pos = np.asarray(tr_pos)
    for f_tr, f_va in KFold(5, shuffle=True, random_state=OOF_SPLIT_SEED).split(tr_pos):
        rows_fit, rows_val = tr_pos[f_tr], tr_pos[f_va]
        _assert_disjoint(rows_fit, rows_val, "out-of-fold imputation fold")
        blk, nf = impute_block(serum_mat, met_index, Y, rows_fit, rows_val)
        I_tr[f_va] = blk
        fold_feats.append(nf)

    # measured matrices, missing values filled at the TRAINING column mean
    M_tr = Y[tr_pos].copy()
    M_te = Y[te_pos].copy()
    colmu = np.nanmean(M_tr, axis=0)
    for A in (M_tr, M_te):
        bad = np.where(~np.isfinite(A))
        if bad[0].size:
            A[bad] = np.take(colmu, bad[1])
    keep = np.isfinite(M_tr).all(0) & np.isfinite(M_te).all(0) & (M_tr.std(0) > 0)

    L_tr, L_te, n_serum_feat = serum_prep(serum_mat, met_index, tr_pos, te_pos)

    preds, alphas = {}, {}
    preds["A_measured_ceiling"], alphas["A_measured_ceiling"] = fitpred(M_tr[:, keep], ytr, M_te[:, keep])
    pB, aB = fitpred(M_tr[:, keep], ytr, I_te[:, keep])
    preds["B_imputed_model_on_measured"], alphas["B_imputed_model_on_measured"] = pB, aB
    pC, aC = fitpred(I_tr[:, keep], ytr, I_te[:, keep])
    preds["C_imputed_model_on_imputed"], alphas["C_imputed_model_on_imputed"] = pC, aC
    preds["D_serum_direct"], alphas["D_serum_direct"] = fitpred(L_tr, ytr, L_te)

    res = {k: dict(score(yte, v, rng), alpha=alphas[k]) for k, v in preds.items()}
    if verbose:
        print(f"    serum features (train-only QC): held-out block {n_feat_te}, "
              f"OOF folds {fold_feats}, arm D {n_serum_feat}", flush=True)
    return {"arms": res, "preds": preds, "n_proteins_used": int(keep.sum()),
            "n_serum_feat_heldout_block": n_feat_te, "n_serum_feat_oof_folds": fold_feats,
            "imputed_heldout": I_te, "measured_heldout": M_te, "keep": keep}


# --------------------------------------------------------------------------- driver
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    D = load_all()
    train, heldout, tmap = D["train"], D["heldout"], D["tmap"]
    _assert_disjoint(train, heldout, "training and held-out donor ids")
    ids = train + heldout
    tr_pos = np.arange(len(train))
    te_pos = np.arange(len(train), len(ids))

    serum_mat = D["serum"].loc[ids, D["met"]].to_numpy(float)
    met_index = np.arange(serum_mat.shape[1])
    ytr = np.array([tmap[i] for i in train])
    yte = np.array([tmap[i] for i in heldout])

    print(f"donors: serum AND SRM {D['n_shared']} | in-cohort {D['n_train_all']} "
          f"out-of-cohort {D['n_heldout_all']}", flush=True)
    print(f"with a finite residual: train {len(train)} held-out {len(heldout)} | "
          f"SRM process controls dropped {D['n_srm_controls_dropped']} | "
          f"pathology fit rows {D['n_pathology_fit_rows']}", flush=True)
    print(f"held-out target SD {yte.std(ddof=1):.4f} (n {len(yte)}), "
          f"training target SD {ytr.std(ddof=1):.4f} (n {len(ytr)})", flush=True)

    sets = {"BH8": BH8, "ALL67": D["prot"]}
    for name, plist in sets.items():
        missing = [p for p in plist if p not in D["prot"]]
        assert not missing, f"{name}: proteins absent from the panel: {missing}"

    results = {"donors": {"n_serum_and_srm": D["n_shared"], "n_train": len(train),
                          "n_heldout": len(heldout),
                          "n_heldout_before_target_filter": D["n_heldout_all"],
                          "n_srm_controls_dropped": D["n_srm_controls_dropped"],
                          "heldout_target_sd": round(float(yte.std(ddof=1)), 4),
                          "train_target_sd": round(float(ytr.std(ddof=1)), 4)},
               "protein_sets": {}}

    exp171 = {r["protein"]: r for r in json.loads(EXP171.read_text())["rows"]}

    for name, plist in sets.items():
        print(f"\n=== protein set {name}: {len(plist)} proteins ===", flush=True)
        Y = D["srm"].loc[ids, plist].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        out = pipeline(serum_mat, met_index, Y, ytr, yte, tr_pos, te_pos, rng, verbose=True)
        arms = out["arms"]

        # imputation fidelity on the held-out donors, the EXP-171 reproduction check
        fid = []
        for j, p in enumerate(plist):
            m = np.isfinite(Y[te_pos, j])
            r = float(stats.pearsonr(Y[te_pos, j][m], out["imputed_heldout"][m, j])[0])
            row = {"protein": p, "n_heldout": int(m.sum()), "r_imputation": round(r, 4)}
            if p in exp171:
                row["r_exp171"] = exp171[p]["r"]
                row["n_exp171"] = exp171[p]["n_heldout"]
            fid.append(row)
        fid.sort(key=lambda x: -x["r_imputation"])

        # measured vs imputed, the paired comparison and the ratio
        comps = {}
        rA = float(stats.pearsonr(yte, out["preds"]["A_measured_ceiling"])[0])
        for arm in ("B_imputed_model_on_measured", "C_imputed_model_on_imputed", "D_serum_direct"):
            pv = out["preds"][arm]
            rX = float(stats.pearsonr(yte, pv)[0])
            r_kh = float(stats.pearsonr(out["preds"]["A_measured_ceiling"], pv)[0])
            t, pw, df = williams_t(rA, rX, r_kh, len(yte))
            bo, bd = [], []
            n = len(yte)
            brng = np.random.default_rng(7)
            for _ in range(N_BOOT):
                b = brng.integers(0, n, n)
                if np.std(yte[b]) == 0:
                    continue
                ra = float(stats.pearsonr(yte[b], out["preds"]["A_measured_ceiling"][b])[0])
                rx = float(stats.pearsonr(yte[b], pv[b])[0])
                bd.append(ra - rx)
                bo.append(rx / ra if ra != 0 else np.nan)
            bo = np.array([v for v in bo if np.isfinite(v)])
            bd = np.array(bd)
            comps[arm] = {
                "n": n,
                "r_arm": round(rX, 4), "r_measured_ceiling": round(rA, 4),
                "ratio_r_arm_over_ceiling": round(rX / rA, 4) if rA != 0 else None,
                "ratio_r2_arm_over_ceiling": round((rX ** 2) / (rA ** 2), 4) if rA != 0 else None,
                "ratio_bootstrap_ci95": [round(float(np.percentile(bo, 2.5)), 4),
                                         round(float(np.percentile(bo, 97.5)), 4)],
                "gap_ceiling_minus_arm": round(rA - rX, 4),
                "gap_bootstrap_ci95": [round(float(np.percentile(bd, 2.5)), 4),
                                       round(float(np.percentile(bd, 97.5)), 4)],
                "n_bootstrap": int(bd.size),
                "corr_between_predictions": round(r_kh, 4),
                "williams_t_ceiling_minus_arm": round(t, 4), "williams_p": round(pw, 4),
                "williams_df": df,
            }

        # shuffled-serum null: destroy the donor-to-serum pairing and rerun the whole pipeline
        n_sh = N_SHUFFLE[name]
        print(f"  shuffled-serum null, {n_sh} draws, n_jobs={N_JOBS} ...", flush=True)

        def one_draw(seed):
            r_ = np.random.default_rng(seed)
            perm = r_.permutation(serum_mat.shape[0])
            o = pipeline(serum_mat[perm], met_index, Y, ytr, yte, tr_pos, te_pos,
                         np.random.default_rng(seed + 1), verbose=False)
            return {k: o["arms"][k]["r"] for k in o["arms"]}

        draws = Parallel(n_jobs=N_JOBS)(delayed(one_draw)(1000 + k) for k in range(n_sh))
        shuf = {}
        for arm in arms:
            v = np.array([d[arm] for d in draws])
            obs = arms[arm]["r"]
            sd = float(v.std(ddof=1))
            rec = {"n_draws": n_sh, "null_mean_r": round(float(v.mean()), 4),
                   "null_sd_r": round(sd, 4), "null_max_r": round(float(v.max()), 4),
                   "p_vs_shuffled_serum": round((int((v >= obs).sum()) + 1) / (n_sh + 1), 4)}
            # `sd == 0.0` is the wrong test for a degenerate null. Arm A is invariant, so every
            # draw returns the same rounded r, but numpy's mean of 50 identical floats can land
            # one ulp off that value, leaving sd about 3e-17 and a z of order 1 computed from
            # nothing but rounding. `build_e_arm_a_invariance.py` confirms arm A is bit-identical
            # in-process and across joblib workers, so the threshold is what needs widening.
            if sd < 1e-12:
                # arm A never touches serum, so shuffling the serum rows must leave it EXACTLY
                # unchanged. A non-zero spread here would mean the shuffle reached a channel it
                # is not supposed to reach, so this degenerate case is the check, not a failure.
                rec["z_vs_shuffled_serum"] = None
                rec["invariant_under_serum_shuffle"] = bool(np.all(v == obs))
            else:
                rec["z_vs_shuffled_serum"] = round((obs - float(v.mean())) / sd, 3)
            shuf[arm] = rec

        results["protein_sets"][name] = {
            "n_proteins_requested": len(plist), "n_proteins_used": out["n_proteins_used"],
            "proteins": plist,
            "n_serum_feat_heldout_block": out["n_serum_feat_heldout_block"],
            "n_serum_feat_oof_folds": out["n_serum_feat_oof_folds"],
            "arms": arms, "vs_ceiling": comps,
            "shuffled_serum_null": shuf, "imputation_fidelity": fid,
        }

        print(f"  {'arm':32s} {'n':>4s} {'r':>8s} {'rho':>8s} {'R2':>8s} {'z_permY':>8s} {'p_permY':>8s}")
        for k in ("A_measured_ceiling", "B_imputed_model_on_measured",
                  "C_imputed_model_on_imputed", "D_serum_direct"):
            a = arms[k]
            print(f"  {k:32s} {a['n']:4d} {a['r']:+8.4f} {a['spearman']:+8.4f} {a['r2']:+8.4f} "
                  f"{a['z_vs_permuted_target']:+8.2f} {a['p_permuted_target']:8.4f}", flush=True)
        for k, c in comps.items():
            print(f"  ratio {k:30s} r {c['r_arm']:+.4f} / ceiling {c['r_measured_ceiling']:+.4f} "
                  f"= {c['ratio_r_arm_over_ceiling']} CI95 {c['ratio_bootstrap_ci95']} | "
                  f"Williams t {c['williams_t_ceiling_minus_arm']:+.3f} p {c['williams_p']:.4f}",
                  flush=True)
        for k, s in shuf.items():
            zs = ("invariant" if s["z_vs_shuffled_serum"] is None
                  else f"z {s['z_vs_shuffled_serum']:+.2f}")
            print(f"  shuffled-serum {k:28s} null r {s['null_mean_r']:+.4f} "
                  f"+- {s['null_sd_r']:.4f} (max {s['null_max_r']:+.4f}) "
                  f"{zs} p {s['p_vs_shuffled_serum']:.4f}", flush=True)
        print(f"  imputation fidelity, held-out (n {fid[0]['n_heldout']}), best 8 of {len(fid)}:")
        for row in fid[:8]:
            ref = (f" | EXP-171 r {row['r_exp171']:+.4f} on n {row['n_exp171']}"
                   if "r_exp171" in row else "")
            print(f"    {row['protein']:10s} r {row['r_imputation']:+.4f} "
                  f"(n {row['n_heldout']}){ref}", flush=True)

    results["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "build_e_virtual_biopsy.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {OUT/'build_e_virtual_biopsy.json'} in {results['runtime_sec']:.0f}s", flush=True)


main()
