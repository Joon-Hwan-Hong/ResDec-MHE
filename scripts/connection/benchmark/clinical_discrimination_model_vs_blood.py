"""Post-mortem brain model against ante-mortem blood, on the same clinical contrast and the same donors.

WHAT THIS ADDS TO EXP-222. That experiment showed serum separates the resilient from the vulnerable
within the Braak IV-VI stratum. It never asked the question the project actually exists to answer:
**how does the snRNA model itself do on that contrast, and does blood add anything to it?** Those two
arms have never been put on one clinical axis, and the comparison only means something on SHARED
donors: this project has already been burned once by an unmatched comparison inflating a margin by
about 0.11 R2 (section 1.6 of the control doc).

A CIRCULARITY BOUND THAT MUST BE READ BEFORE THE MODEL'S NUMBER. The model is trained to predict a
COGNITIVE residual. `cogdx` is a COGNITIVE diagnosis. The model arm is therefore **a re-expression of
its own training target in clinical units, not independent validation of it.** Its predictions are
genuinely out-of-fold, so no donor's own outcome informed its own score and the AUC is not inflated in
the machine-learning sense. But a high AUC here is close to a restatement of the R2 already reported,
and it must never be presented as a second, confirming result. What it IS good for: R2 does not tell a
clinician anything, and this converts an established number into the metric a clinical reader uses.

The serum arm carries no such bound. Serum is an independent ante-mortem assay of a different tissue.

THE PREDICTIONS USED ARE THE HONEST ONES. `outputs/audit_nested_v2/seed42/fold*/val_predictions_best.npz`
are the NESTED run: best epoch chosen on a 62-donor inner validation split carved out of the training
portion, then scored on the held-out outer fold. The epoch-selected canonical predictions are NOT used,
because those select on the fold they score (D607) and would inflate this too.

THE ARMS.

    demographics        age at death, sex, education                     (what the clinic has free)
    model               the snRNA residual prediction, used AS IS         (no fitting at all)
    serum               the metabolome, CV-fit                            (independent ante-mortem)
    model + serum       both, CV-fit                                      (does blood ADD to brain?)

The model arm is scored with NO fitting: the prediction is already a resilience score, so its AUC is
just the probability a resilient donor scores above a vulnerable one. That is the most conservative
form of it, since there is no second fitting stage to exploit.

Everything is restricted to the donors present in EVERY arm, so all AUCs are on one donor set and the
paired bootstraps are genuinely paired.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
NESTED = ROOT / "outputs/audit_nested_v2/seed42"
OUT = ROOT / "outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json"

BRAAK_MIN = 4
N_FOLDS = 5
N_BOOT = 2000
SEED = 42


def load_model_predictions() -> pd.Series:
    """Concatenate the five held-out outer folds of the NESTED run into one out-of-fold score."""
    ids, pred = [], []
    for k in range(5):
        f = NESTED / f"fold{k}/val_predictions_best.npz"
        z = np.load(f, allow_pickle=True)
        ids.extend([str(s) for s in z["subject_ids"]])
        pred.extend([float(v) for v in z["predictions"]])
    s = pd.Series(pred, index=ids)
    if s.index.duplicated().any():
        raise SystemExit(f"a donor appears in more than one outer fold: {s.index[s.index.duplicated()][:5]}")
    return s


def auc_ci(y, s, n_boot=N_BOOT):
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        if len(np.unique(y[i])) > 1:
            draws.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(roc_auc_score(y, s)), float(lo), float(hi)


def paired(y, a, b, label):
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        if len(np.unique(y[i])) > 1:
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    print(f"  {label:<44}{d.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p {p:.4f}")
    return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "p": float(p)}


def main() -> int:
    model = load_model_predictions()
    print(f"nested out-of-fold model predictions: {len(model)} donors")

    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")

    # the model's subject ids are ROSMAP projid-style Rxxxxxxx; map them onto individualID
    if not model.index.isin(md.index).any():
        alt = {str(r): i for r, i in zip(clin.get("Study", clin.iloc[:, 0]), clin["individualID"])}
        raise SystemExit("model subject ids do not match the metadata index; "
                         f"examples {list(model.index[:3])} vs {list(md.index[:3])} ({len(alt)} alt keys)")

    bs = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    ser = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED "
                          "Aug2025 PEAK AREA DATA.csv", low_memory=False)
    ser["ID"] = ser["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    ser = ser[ser["ID"].notna()].drop_duplicates("ID").set_index("ID")
    ser = ser[list(ser.select_dtypes(include=[np.number]).columns)]

    braak = pd.to_numeric(md["braaksc"], errors="coerce")
    cogdx = pd.to_numeric(md["cogdx"], errors="coerce")
    stratum = md[(braak >= BRAAK_MIN) & ((cogdx == 1) | (cogdx >= 4))]

    have_model = stratum.index.intersection(model.index)
    have_serum = stratum.index.intersection(ser.index)
    common = have_model.intersection(have_serum)
    print(f"\nBraak >= {BRAAK_MIN} with a usable cogdx: {len(stratum)}")
    print(f"  with the snRNA model : {len(have_model)}")
    print(f"  with serum           : {len(have_serum)}")
    print(f"  with BOTH (the matched set every arm is scored on): {len(common)}")
    if len(common) < 40:
        print("\n  the matched set is too small to carry a paired AUC comparison; reporting the counts only")
        OUT.write_text(json.dumps({"n_stratum": len(stratum), "n_model": len(have_model),
                                   "n_serum": len(have_serum), "n_common": len(common),
                                   "verdict": "UNDERPOWERED: matched set below 40"}, indent=2))
        return 0

    d = stratum.loc[common]
    y = (pd.to_numeric(d["cogdx"], errors="coerce") == 1).astype(int).to_numpy()
    print(f"  resilient {int(y.sum())} | vulnerable {int((1-y).sum())} | "
          f"prevalence {y.mean():.3f}")

    mvec = model.loc[common].to_numpy(float)
    A = ser.loc[common].to_numpy(float)
    base = np.column_stack([pd.to_numeric(d["age_death"], errors="coerce").to_numpy(float),
                            pd.to_numeric(d["msex"], errors="coerce").to_numpy(float),
                            pd.to_numeric(d["educ"], errors="coerce").to_numpy(float)])
    bad = ~np.isfinite(base)
    if bad.any():
        base[bad] = np.take(np.nanmedian(base, axis=0), np.where(bad)[1])

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    sc = {k: np.full(len(y), np.nan) for k in ("demographics", "serum", "model_serum", "model_fit")}
    for tr, te in skf.split(A, y):
        M = A.copy()
        for j in range(M.shape[1]):
            g = M[tr, j][np.isfinite(M[tr, j]) & (M[tr, j] > 0)]
            fill = (g.min() / 2.0) if g.size else 1.0
            for blk in (tr, te):
                b_ = blk[(~np.isfinite(M[blk, j])) | (M[blk, j] <= 0)]
                if b_.size:
                    M[b_, j] = fill
        M = np.log(np.clip(M, 1e-12, None))
        M = M[:, np.isfinite(M[tr]).all(0) & (M[tr].std(0) > 0)]
        mu, sd = M[tr].mean(0), M[tr].std(0)
        sd[sd == 0] = 1.0
        M = (M - mu) / sd

        def norm(X):
            m, s = X[tr].mean(0), X[tr].std(0)
            s[s == 0] = 1.0
            return (X - m) / s

        Bn = norm(base)
        Mo = norm(mvec.reshape(-1, 1))
        for key, X, C in (("demographics", Bn, 1.0), ("serum", M, 0.01),
                          ("model_fit", Mo, 1.0),
                          ("model_serum", np.column_stack([M, Mo]), 0.01)):
            clf = LogisticRegression(penalty="l2", C=C, max_iter=5000, solver="lbfgs")
            clf.fit(X[tr], y[tr])
            sc[key][te] = clf.predict_proba(X[te])[:, 1]

    # Is the demographic baseline a real baseline, or a noise fit? Established for the parent
    # experiment and re-checked here: if no covariate carries signal on its own, the fitted score's
    # expected AUC is 0.500 and any realised departure is fluctuation. Comparing an arm against a
    # DOWNWARD fluctuation manufactures margin, so the reference below is CHANCE.
    print("\nIS THE DEMOGRAPHIC BASELINE A REAL BASELINE? marginal AUC of each covariate alone:")
    marg = {}
    for j, cname in enumerate(("age_death", "msex", "educ")):
        a_ = roc_auc_score(y, base[:, j])
        r_ = stats.pointbiserialr(y, base[:, j])
        print(f"  {cname:<12} AUC {a_:.4f}   r {r_.statistic:+.4f}   p {r_.pvalue:.4f}")
        marg[cname] = {"auc": float(a_), "r": float(r_.statistic), "p": float(r_.pvalue)}
    noise_fit = all(m["p"] > 0.05 for m in marg.values())
    if noise_fit:
        print("  -> NO covariate reaches p<0.05. The fitted demographic arm is a NOISE FIT; its")
        print("     realised AUC is NOT a baseline to take increments over. Reference is CHANCE (0.500).")

    print(f"\n{'arm':<42}{'AUC':>8}{'95% CI':>20}{'vs chance':>12}")
    res = {"n_common": int(len(common)), "n_resilient": int(y.sum()),
           "n_stratum": int(len(stratum)), "n_model_only": int(len(have_model)),
           "n_serum_only": int(len(have_serum)), "prevalence": float(y.mean())}
    arms = {"model, UNFITTED (raw resilience score)": mvec,
            "model, CV-fit": sc["model_fit"],
            "demographics (age, sex, education)": sc["demographics"],
            "serum metabolome": sc["serum"],
            "model + serum": sc["model_serum"]}
    for name, s in arms.items():
        a, lo, hi = auc_ci(y, s)
        excl = "excludes" if (lo > 0.5 or hi < 0.5) else "covers"
        print(f"{name:<42}{a:>8.4f}   [{lo:.4f}, {hi:.4f}]{excl:>12}")
        res[name] = {"auc": a, "ci95": [lo, hi], "excess_over_chance": a - 0.5,
                     "ci_excludes_chance": bool(lo > 0.5 or hi < 0.5)}

    # The only comparison worth a paired bootstrap is the one between two arms that BOTH carry signal.
    # Margins against the noise-fit demographic arm are not reported: they measure how far that fit
    # happened to fall below chance, which is a property of the fold split, not of either assay.
    print("\nPAIRED bootstrap on the matched donors, between the two arms that carry signal:")
    res["paired"] = {"model vs serum": paired(y, mvec, sc["serum"], "model (brain) vs serum (blood)")}

    # DOES BLOOD ADD TO BRAIN? Not answerable by throwing 4,785 serum columns and one model column into
    # one penalised fit: the model column is swamped and the combination scores WORSE than the model
    # alone, which is a fitting artifact and not a finding. The question is whether the serum SCORE
    # carries outcome information beyond the model score, so it is asked of the two scores directly.
    # Both columns are out-of-fold, so neither saw its own donor's outcome. The Wald test on the serum
    # coefficient is the reportable quantity; the combined AUC is in-sample and is NOT quoted.
    import statsmodels.api as sm
    zs = lambda v: (v - v.mean()) / (v.std() if v.std() else 1.0)
    X2 = sm.add_constant(np.column_stack([zs(mvec), zs(sc["serum"])]))
    fit2 = sm.Logit(y, X2).fit(disp=0)
    fit1 = sm.Logit(y, sm.add_constant(zs(mvec).reshape(-1, 1))).fit(disp=0)
    lr = 2 * (fit2.llf - fit1.llf)
    p_lr = float(stats.chi2.sf(lr, 1))
    print(f"\n  does BLOOD add to BRAIN? serum coefficient given the model score: "
          f"{fit2.params[2]:+.4f}, Wald p {fit2.pvalues[2]:.4f}")
    print(f"    likelihood-ratio test of adding serum to the model score: chi2 {lr:.3f}, p {p_lr:.4f}")
    print(f"    Spearman between the two scores: {stats.spearmanr(mvec, sc['serum']).statistic:+.4f}")
    res["blood_adds_to_brain"] = {
        "serum_coef_given_model": float(fit2.params[2]), "wald_p": float(fit2.pvalues[2]),
        "lr_chi2": float(lr), "lr_p": p_lr,
        "spearman_between_scores": float(stats.spearmanr(mvec, sc["serum"]).statistic),
        "note": ("Both columns are out-of-fold. The combined AUC is in-sample and deliberately not "
                 "quoted; the coefficient and LR tests are the reportable quantities.")}
    # IS THIS ONE ROUTE MEASURED TWICE? The likelihood-ratio result above says the serum score
    # improves a fit that already has the model score. That is often read as the serum carrying
    # information of a different KIND, and the step does not follow. Two noisy measurements of ONE
    # underlying quantity, with independent errors, agree with each other at the PRODUCT of their
    # separate agreements with the outcome, which is low by construction; each then carries error
    # the other lacks, so adding the second improves the fit. Both halves are what one route
    # predicts, so the observed cross-correlation has to be read against that prediction rather
    # than against zero.
    #
    # The prediction and the observation are bootstrapped TOGETHER on the same resampled donors, so
    # the interval is on their DIFFERENCE and the donors' own sampling variance cancels.
    rng = np.random.default_rng(SEED)
    obs_r = float(stats.spearmanr(mvec, sc["serum"]).statistic)
    pred_r = float(stats.spearmanr(mvec, y).statistic * stats.spearmanr(sc["serum"], y).statistic)
    gaps = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        o = stats.spearmanr(mvec[idx], sc["serum"][idx]).statistic
        e = (stats.spearmanr(mvec[idx], y[idx]).statistic
             * stats.spearmanr(sc["serum"][idx], y[idx]).statistic)
        if np.isfinite(o) and np.isfinite(e):
            gaps.append(o - e)
    gaps = np.asarray(gaps)
    gap_ci = [round(float(np.percentile(gaps, 2.5)), 4),
              round(float(np.percentile(gaps, 97.5)), 4)]
    print(f"\n  ONE ROUTE OR TWO? observed cross-correlation {obs_r:+.4f}, "
          f"one shared route predicts {pred_r:+.4f}")
    print(f"    gap {obs_r - pred_r:+.4f}, 95% CI {gap_ci} over {gaps.size} usable draws")
    res["one_route_or_two"] = {
        "n": int(len(y)),
        "observed_spearman_between_scores": round(obs_r, 4),
        "one_route_prediction": round(pred_r, 4),
        "components": {
            "model_vs_outcome": round(float(stats.spearmanr(mvec, y).statistic), 4),
            "serum_vs_outcome": round(float(stats.spearmanr(sc["serum"], y).statistic), 4),
        },
        "gap": round(obs_r - pred_r, 4),
        "gap_ci95": gap_ci,
        "n_boot_usable": int(gaps.size),
        "reading": ("A gap whose interval covers zero means these donors cannot separate one "
                    "shared route from two. It does not affirm one route; it says the "
                    "likelihood-ratio result is not evidence for two."),
    }
    res["baseline_marginals"] = marg
    res["demographics_is_a_noise_fit"] = bool(noise_fit)

    res["circularity_bound"] = (
        "The model arm is a RE-EXPRESSION of its own training target in clinical units, not independent "
        "validation: it is trained on a cognitive residual and cogdx is a cognitive diagnosis. Its "
        "predictions are genuinely out-of-fold (nested, best epoch chosen on an inner split), so the AUC "
        "is not inflated in the ML sense, but it must never be cited as a second confirming result. The "
        "serum arm carries no such bound.")
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
