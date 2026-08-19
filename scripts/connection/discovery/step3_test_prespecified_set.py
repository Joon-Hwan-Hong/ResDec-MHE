"""STEP 3 of Build D. Test the pre-specified metabolite sets, and only them, on held-out donors.

WHAT WAS FIXED BEFORE THIS SCRIPT COULD SEE THE OUTCOME. Steps 1 and 2 ran to completion and wrote
step1_brain_axis.json and step2_metabolite_set.json. Step 1 saw brain proteins and the residual and
never the serum matrix. Step 2 saw the serum ANNOTATION and KEGG and never the residual. Only this
script sees both, and by then the sets are frozen on disk with a timestamp.

THE ARMS.
  N  synaptic vesicle cycle compounds, 3 metabolites
  W  neuroactive ligand-receptor compounds, 12 metabolites, a superset of N
  S  the Metabolon SUB_PATHWAYs those anchors occupy, 146 metabolites
  WHOLE  every metabolite passing the same training-only QC, the registered comparator

TWO CONTROLS, and the second is the point of the build.
  1. A permuted null per arm: the held-out residual is shuffled 2000 times against the arm's own
     prediction, which answers "is this arm better than nothing".
  2. A SIZE-MATCHED RANDOM METABOLITE SET, 2000 draws per arm size, each fitted and scored by the
     identical procedure. This answers the only question that matters here: did brain guidance beat
     picking that many metabolites at random. An arm that beats its permuted null but sits at the
     middle of its random distribution has shown that serum predicts resilience, which was already
     known, and has shown nothing about the brain.

Benjamini-Hochberg runs across the three pre-specified arms. WHOLE is a reference quantity, not a
fourth hypothesis, and is excluded from the correction.

RIDGE. Alpha by inner 5-fold CV on training donors over the same 29-point grid the registered serum
arms used. The solver here is an SVD ridge path rather than a loop over sklearn fits, because 2000
random draws times 29 alphas times 5 folds is not affordable as separate fits. The two are checked
against each other on the real arms before any of this runs, and the run aborts if they disagree.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from common import (  # noqa: E402
    ALPHAS,
    RESULTS,
    SEED,
    bh,
    cohort_ids,
    load_serum,
    load_srm,
    metadata,
    residual_target,
    serum_matrices,
)

N_PERM = 2000
N_RANDOM = 2000
SOLVER_TOL = 1e-8


def _ridge_path_coef(A: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Coefficients for every alpha at once. A is centred, y is centred. Returns p x n_alpha."""
    U, d, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ y
    scale = d[:, None] / (d[:, None] ** 2 + alphas[None, :])
    return Vt.T @ (scale * Uy[:, None])


def fitpred(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, seed: int = SEED):
    """Inner-CV alpha then one prediction of the held-out donors. Mirrors the registered arms."""
    inner = list(KFold(5, shuffle=True, random_state=seed).split(Ztr))
    err = np.zeros(len(ALPHAS))
    for itr, iva in inner:
        A = Ztr[itr]
        mu = A.mean(0)
        ymu = ytr[itr].mean()
        coef = _ridge_path_coef(A - mu, ytr[itr] - ymu, ALPHAS)
        pred = (Ztr[iva] - mu) @ coef + ymu
        err += ((pred - ytr[iva][:, None]) ** 2).sum(0)
    best = float(ALPHAS[int(np.argmin(err))])
    mu = Ztr.mean(0)
    ymu = ytr.mean()
    coef = _ridge_path_coef(Ztr - mu, ytr - ymu, np.array([best]))[:, 0]
    return (Zte - mu) @ coef + ymu, best


def fitpred_sklearn(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, seed: int = SEED):
    """The registered arms' exact code path, kept as the reference the fast solver is checked against."""
    inner = list(KFold(5, shuffle=True, random_state=seed).split(Ztr))
    best_a, best = ALPHAS[0], np.inf
    for al in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(Ztr[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(Ztr[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < best:
            best, best_a = s, al
    ymu = ytr.mean()
    return Ridge(alpha=best_a).fit(Ztr, ytr - ymu).predict(Zte) + ymu, float(best_a)


def main() -> None:
    rng = np.random.default_rng(SEED)
    frozen = json.loads((RESULTS / "step2_metabolite_set.json").read_text())
    print(f"metabolite sets frozen at {frozen['frozen_utc']}", flush=True)

    coh = cohort_ids()
    mb, feat, ann = load_serum()
    md = metadata()
    known = set(md["ROSMAP_IndividualID"])
    inside = [i for i in mb.index if i in coh and i in known]
    outside = [i for i in mb.index if i not in coh and i in known]
    tmap = residual_target(inside + outside, set(inside))
    train = [i for i in inside if np.isfinite(tmap.get(i, np.nan))]
    test = [i for i in outside if np.isfinite(tmap.get(i, np.nan))]
    ytr = np.array([tmap[i] for i in train])
    yte = np.array([tmap[i] for i in test])
    print(f"serum donors: train {len(train)} in-cohort | held out {len(test)} outside the 516", flush=True)
    print(f"held-out residual: mean {yte.mean():+.4f} sd {yte.std(ddof=1):.4f}", flush=True)

    # THE LEAK CHANNEL THIS ASSERTION CLOSES. Step 1 chose the axis using the residual on the SRM
    # donors inside the 516. If any of those donors were also in the serum held-out set, a test
    # donor's outcome would have helped pick which KEGG maps define the metabolite set. The two are
    # disjoint by construction, in-cohort against out-of-cohort, but "by construction" is a claim
    # about code and this measures it. The script FAILS rather than reporting a number.
    sr, _srm_proteins = load_srm()
    srm_donors = [i for i in sr.index if i in known]
    srm_tmap = residual_target(srm_donors, {i for i in srm_donors if i in coh})
    axis_train = {i for i in srm_donors if i in coh and np.isfinite(srm_tmap.get(i, np.nan))}
    overlap = axis_train & set(test)
    print(
        f"axis-selection donors (SRM, in-cohort, finite residual): {len(axis_train)} | "
        f"intersection with the {len(test)} serum held-out donors: {len(overlap)}",
        flush=True,
    )
    if overlap:
        raise SystemExit(f"axis selection saw {len(overlap)} of the serum held-out donors")

    L_tr, L_te, ok = serum_matrices(mb, feat, train, test)
    kept = [c for c, k in zip(feat, ok) if k]
    print(f"metabolites passing training-only QC: {len(kept)} of {len(feat)}", flush=True)
    mu, sd = L_tr[:, ok].mean(0), L_tr[:, ok].std(0)
    sd[sd == 0] = 1.0
    Ztr = (L_tr[:, ok] - mu) / sd
    Zte = (L_te[:, ok] - mu) / sd
    pos = {c: j for j, c in enumerate(kept)}

    arms = {}
    for name in ("N_synaptic_vesicle_cycle", "W_neuroactive_ligand", "S_sub_pathway_expansion"):
        members = frozen["sets"][name]
        idx = [pos[c] for c in members if c in pos]
        arms[name] = {"members": members, "idx": idx}
        dropped = [c for c in members if c not in pos]
        print(
            f"{name}: {len(members)} in the frozen set, {len(idx)} survive QC"
            + (f", dropped {dropped}" if dropped else ""),
            flush=True,
        )
    arms["WHOLE_panel"] = {"members": kept, "idx": list(range(len(kept)))}

    # The fast solver is a reassociation of the registered one, so it is checked on a VALUE, on the
    # real arms, before it is trusted for the 2000-draw control.
    for name, a in arms.items():
        if not a["idx"]:
            continue
        p_fast, al_fast = fitpred(Ztr[:, a["idx"]], ytr, Zte[:, a["idx"]])
        p_ref, al_ref = fitpred_sklearn(Ztr[:, a["idx"]], ytr, Zte[:, a["idx"]])
        dev = float(np.max(np.abs(p_fast - p_ref)))
        print(f"  solver check {name}: alpha {al_fast:g} vs {al_ref:g}, max|dpred| {dev:.3e}", flush=True)
        if al_fast != al_ref or dev > SOLVER_TOL:
            raise SystemExit(f"solver disagreement on {name}: alphas {al_fast} {al_ref}, dev {dev}")

    gpath = pd.to_numeric(md.set_index("ROSMAP_IndividualID")["gpath"], errors="coerce")
    gp = np.array([float(gpath.get(i, np.nan)) for i in test])
    okg = np.isfinite(gp)

    perms = np.array([rng.permutation(len(yte)) for _ in range(N_PERM)])
    results = {}
    for name, a in arms.items():
        if not a["idx"]:
            results[name] = {"n_feat": 0, "note": "no member survived QC"}
            continue
        pred, alpha = fitpred(Ztr[:, a["idx"]], ytr, Zte[:, a["idx"]])
        r = float(stats.pearsonr(yte, pred)[0])
        r2 = 1 - float(((yte - pred) ** 2).sum()) / float(((yte - yte.mean()) ** 2).sum())
        null = np.array([float(stats.pearsonr(yte[p], pred)[0]) for p in perms])
        z = float((r - null.mean()) / null.std(ddof=1))
        p_perm = (int((null >= r).sum()) + 1) / (N_PERM + 1)
        results[name] = {
            "n_feat": len(a["idx"]),
            "n_train": len(train),
            "n_heldout": len(test),
            "alpha": alpha,
            "r": round(r, 4),
            "r2": round(r2, 4),
            "z_vs_permuted": round(z, 3),
            "p_permuted": round(p_perm, 5),
            # The DETECTABLE-EFFECT FLOOR, so a null in any arm is readable rather than mute:
            # the held-out r this arm would have needed to clear p 0.05 against its own null.
            "r_needed_for_p05_vs_permuted": round(float(np.quantile(null, 0.95)), 4),
            "pred_vs_gpath_r": round(float(stats.pearsonr(pred[okg], gp[okg])[0]), 4),
        }

    fam = ["N_synaptic_vesicle_cycle", "W_neuroactive_ligand", "S_sub_pathway_expansion"]
    fam = [f for f in fam if "p_permuted" in results[f]]
    q = bh([results[f]["p_permuted"] for f in fam])
    for f, qq in zip(fam, q):
        results[f]["q_BH_across_3_arms"] = round(float(qq), 4)

    # THE CONTROL THE BUILD EXISTS FOR: size-matched random metabolite sets.
    rng_rand = np.random.default_rng(SEED + 1)
    n_kept = len(kept)
    for name in fam:
        k = results[name]["n_feat"]
        obs = results[name]["r"]
        draws = np.empty(N_RANDOM)
        for b in range(N_RANDOM):
            cols = rng_rand.choice(n_kept, size=k, replace=False)
            pr, _ = fitpred(Ztr[:, cols], ytr, Zte[:, cols])
            draws[b] = float(stats.pearsonr(yte, pr)[0])
        results[name]["random_control"] = {
            "k": k,
            "n_draws": N_RANDOM,
            "random_r_mean": round(float(draws.mean()), 4),
            "random_r_sd": round(float(draws.std(ddof=1)), 4),
            "random_r_p50": round(float(np.median(draws)), 4),
            "random_r_p95": round(float(np.quantile(draws, 0.95)), 4),
            "observed_r": obs,
            "percentile_of_observed": round(float((draws < obs).mean() * 100), 2),
            "p_vs_random": round((int((draws >= obs).sum()) + 1) / (N_RANDOM + 1), 5),
            "z_vs_random": round(float((obs - draws.mean()) / draws.std(ddof=1)), 3),
            "r_needed_for_p05_vs_random": round(float(np.quantile(draws, 0.95)), 4),
        }
        print(
            f"  random control {name}: k {k}, observed r {obs:+.4f}, random mean {draws.mean():+.4f} "
            f"sd {draws.std(ddof=1):.4f}, percentile {results[name]['random_control']['percentile_of_observed']:.1f}, "
            f"p {results[name]['random_control']['p_vs_random']:.4f}",
            flush=True,
        )

    qr = bh([results[f]["random_control"]["p_vs_random"] for f in fam])
    for f, qq in zip(fam, qr):
        results[f]["random_control"]["q_BH_across_3_arms"] = round(float(qq), 4)

    print("\n=== Build D held-out result, n_heldout " f"{len(test)} donors outside the 516 ===")
    print(f"{'arm':30s} {'k':>4s} {'r':>8s} {'R2':>8s} {'z_perm':>7s} {'q_BH':>7s} {'p_rand':>7s} {'pct':>6s}")
    for name in ["N_synaptic_vesicle_cycle", "W_neuroactive_ligand", "S_sub_pathway_expansion", "WHOLE_panel"]:
        v = results[name]
        if "r" not in v:
            print(f"{name:30s} {'-':>4s}  {v.get('note','')}")
            continue
        rc = v.get("random_control")
        print(
            f"{name:30s} {v['n_feat']:4d} {v['r']:+8.4f} {v['r2']:+8.4f} {v['z_vs_permuted']:+7.2f} "
            f"{v.get('q_BH_across_3_arms', float('nan')):7.4f} "
            f"{(rc['p_vs_random'] if rc else float('nan')):7.4f} "
            f"{(rc['percentile_of_observed'] if rc else float('nan')):6.1f}"
        )

    payload = {
        "n_train": len(train),
        "n_heldout": len(test),
        "n_metabolites_after_QC": len(kept),
        "n_perm": N_PERM,
        "n_random_draws": N_RANDOM,
        "frozen_utc": frozen["frozen_utc"],
        "axis_proteins": frozen["axis_proteins"],
        "n_axis_selection_donors": len(axis_train),
        "axis_train_x_serum_heldout_overlap": len(overlap),
        "arms": results,
    }
    out = RESULTS / "step3_heldout_result.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")


main()
