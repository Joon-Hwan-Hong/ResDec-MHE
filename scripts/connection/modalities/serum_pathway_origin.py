"""Where does the serum resilience signal sit, by metabolic origin?

WHAT THE PAPER CAN AND CANNOT SAY. It can say the serum metabolome reaches the resilience residual at
r 0.3897. It cannot say what the metabolome is doing. Metabolon ships super- and sub-pathway
annotations for every one of its 1,778 features and no analysis in this project has opened them.

THE OBVIOUS ANALYSIS IS THE WRONG ONE. Ranking features by their univariate correlation with the
residual and counting hits per pathway rewards whichever pathway has the most members, which is the
same defect as ranking cell types by a count of significant genes: it measures the panel's
composition until that is controlled. This project has recorded that shape more than once.

THE INSTRUMENT USED HERE. Each pathway is fitted as its own arm through the DEPLOYED serum pipeline,
the same one that produced 0.3897: below-detection values to half the training minimum, log,
training-only QC, ridge with alpha by inner cross-validation on training donors, train inside the
516-donor model cohort and score outside it. **Each arm is then read against a SIZE-MATCHED null**:
200 random feature sets of the same size drawn from the whole panel, scored the same way. A pathway
beats its null or it does not, and its size cannot buy it anything.

WHY THE NULL HOLDS ALPHA. Refitting alpha inside every null draw costs 145 ridge fits per draw for a
comparison the arm's own regularisation already fixes, and a null free to choose a huge alpha
predicts a near-constant and returns zero by construction. The arm's alpha is used, which is both
cheaper and the harder test.

PARTIAL COVERAGE IS THE PANEL. Pathways differ in size, from 5 members to 84. Every pathway with at
least 5 surviving features is reported on its own features against its own size-matched null and its
own detectable r, none is dropped for being small, and no pathway carries a pass or fail verdict.

THE 361 UNANNOTATED FEATURES ARE A CATEGORY, NOT A GAP. Metabolon leaves them without a super-pathway
because their chemistry is uncharacterised, not because the file is incomplete. They are fitted as
their own arm and reported beside the named ones.

RUN: .venv/bin/python -u scripts/connection/modalities/serum_pathway_origin.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared, zblock  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import (  # noqa: E402
    AXES, SEED, fitpred, load,
)
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP/serum_metabolomics_metabolon")
DICT = B / "DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/serum_pathway_origin.json"
MIN_MEMBERS = 5
N_NULL = 200
UNANNOTATED = "(no super-pathway assigned)"


def seeded(label: str) -> np.random.Generator:
    """A generator determined by `label`, so no arm's null depends on how many ran before it."""
    return np.random.default_rng(
        SEED ^ int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big"))


def annotations() -> pd.DataFrame:
    a = pd.read_excel(DICT, sheet_name="Chemical Annotation")
    a["CHEM_ID"] = a["CHEM_ID"].astype(str)
    a["SUPER_PATHWAY"] = a["SUPER_PATHWAY"].fillna(UNANNOTATED)
    return a.set_index("CHEM_ID")[["SUPER_PATHWAY", "SUB_PATHWAY", "CHEMICAL_NAME"]]


def score(pred: np.ndarray, y: np.ndarray) -> float:
    return float(stats.pearsonr(y, pred)[0]) if pred.std() > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-null", type=int, default=N_NULL)
    args = ap.parse_args()

    frame, feat, dolog = load("metabolon")
    ann = annotations()
    missing = [c for c in feat if str(c) not in ann.index]
    if missing:
        raise RuntimeError(f"{len(missing)} panel features have no annotation row (e.g. "
                           f"{missing[:3]}); the join is by CHEM_ID and must be complete.")

    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    coh = {str(s) for s in np.load(CACHE / "residual_target_fold0.npz",
                                   allow_pickle=True)["subject_ids"]}
    inside = [i for i in frame.index if i in coh]
    outside = [i for i in frame.index if i not in coh]
    keep = inside + outside
    df = md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df = df.loc[[d for d in keep if d in df.index]].reset_index()
    d2, names = missingness_indicators(
        binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
    fit = fit_pathology_residual(d2[d2["ROSMAP_IndividualID"].isin(set(inside))],
                                 target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                    apply_residual(d2, target="cogn_global", fit=fit)))
    tr = [d for d in inside if d in tmap and np.isfinite(tmap[d])]
    te = [d for d in outside if d in tmap and np.isfinite(tmap[d])]
    ytr = np.array([tmap[d] for d in tr])
    yte = np.array([tmap[d] for d in te])
    print(f"donors: {len(tr)} train (inside the 516) / {len(te)} held out")

    # ONE preprocessing pass over the whole panel, so a pathway arm is a COLUMN SUBSET of exactly
    # the matrix the full arm uses. Preprocessing each pathway separately would give each its own
    # detection and variance thresholds and make the comparison between pathways incoherent.
    # `prepared` returns the surviving mask, so which feature each column is comes from the helper
    # rather than from a second copy of its thresholds here.
    Ltr, Lte, mask = prepared(frame, feat, dolog, tr, te)
    cols = [str(c) for c, k in zip(feat, mask) if k]
    if Ltr.shape[1] != len(cols):
        raise RuntimeError(f"the mask names {len(cols)} features against the {Ltr.shape[1]} columns "
                           f"returned; they must be the same selection.")
    Ztr, Zte = zblock(Ltr, Lte)
    print(f"features: {len(feat)} in the panel, {len(cols)} surviving training-only QC")

    full_pred, full_alpha = fitpred(Ztr, ytr, Zte)
    r_full = score(full_pred, yte)
    print(f"full panel on these donors: r {r_full:+.4f} (alpha {full_alpha:g})")

    sup = ann.loc[cols, "SUPER_PATHWAY"].to_numpy()
    sub = ann.loc[cols, "SUB_PATHWAY"].fillna(UNANNOTATED).to_numpy()
    idx_of = {c: i for i, c in enumerate(cols)}

    def arm(members: list[str], label: str) -> dict:
        j = np.array([idx_of[m] for m in members])
        pred, alpha = fitpred(Ztr[:, j], ytr, Zte[:, j])
        r = score(pred, yte)
        rng = seeded(label)
        mu, sd = Ztr[:, j].mean(0), Ztr[:, j].std(0)
        sd = np.where(sd == 0, 1.0, sd)
        draws = np.empty(args.n_null)
        for i in range(args.n_null):
            k = rng.choice(len(cols), size=len(j), replace=False)
            a, b = Ztr[:, k], Zte[:, k]
            m2, s2 = a.mean(0), a.std(0)
            s2 = np.where(s2 == 0, 1.0, s2)
            q = Ridge(alpha=alpha).fit((a - m2) / s2, ytr - ytr.mean()).predict((b - m2) / s2) \
                + ytr.mean()
            draws[i] = score(q, yte)
        return {"n_features": len(j), "r": round(r, 4), "alpha": float(alpha),
                "_draws": draws.tolist(),
                "size_matched_null_mean": round(float(draws.mean()), 4),
                "size_matched_null_sd": round(float(draws.std()), 4),
                "z_over_size_matched_null": round(float((r - draws.mean()) / draws.std()), 2)
                if draws.std() > 0 else None,
                "p_one_sided": round((int((draws >= r).sum()) + 1) / (args.n_null + 1), 4),
                "detectable_r_80pct": round(float(np.tanh(
                    (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(len(te) - 3))), 4)}

    report = {
        "question": "Where the serum resilience signal sits by metabolic origin, using Metabolon's "
                    "own super- and sub-pathway annotation.",
        "why_a_size_matched_null": "counting features that correlate with the target rewards the "
                                   "pathway with the most members; every arm here is read against "
                                   "200 random feature sets of its OWN size, so size buys nothing",
        "pipeline": "the deployed serum arm: half-min below detection from training donors, log, "
                    "training-only QC, ridge with alpha by inner CV, train inside the 516 and score "
                    "outside",
        "n_train": len(tr), "n_heldout": len(te),
        "n_features_in_panel": len(feat), "n_features_after_qc": len(cols),
        "full_panel_r_on_these_donors": round(r_full, 4),
        "published_full_panel_r": 0.3897,
        "unannotated_label": UNANNOTATED,
        "super_pathways": {}, "sub_pathways": {},
    }

    print("\nSUPER-PATHWAYS")
    for name in sorted(set(sup)):
        members = [c for c, s_ in zip(cols, sup) if s_ == name]
        if len(members) < MIN_MEMBERS:
            continue
        a = arm(members, f"super|{name}")
        report["super_pathways"][str(name)] = a
        print(f"  {str(name)[:42]:44s} k {a['n_features']:4d}  r {a['r']:+.4f}  "
              f"null {a['size_matched_null_mean']:+.4f} +/- {a['size_matched_null_sd']:.4f}  "
              f"z {a['z_over_size_matched_null']}  p {a['p_one_sided']:.4f}")

    print("\nSUB-PATHWAYS with at least 5 surviving features")
    for name in sorted(set(sub)):
        members = [c for c, s_ in zip(cols, sub) if s_ == name]
        if len(members) < MIN_MEMBERS:
            continue
        report["sub_pathways"][str(name)] = arm(members, f"sub|{name}")
    top = sorted(report["sub_pathways"].items(),
                 key=lambda kv: -(kv[1]["z_over_size_matched_null"] or -99))
    for name, a in top[:12]:
        print(f"  {name[:42]:44s} k {a['n_features']:4d}  r {a['r']:+.4f}  "
              f"null {a['size_matched_null_mean']:+.4f} +/- {a['size_matched_null_sd']:.4f}  "
              f"z {a['z_over_size_matched_null']}  p {a['p_one_sided']:.4f}")
    print(f"  ... {len(report['sub_pathways'])} sub-pathways in the artifact, all reported")

    # MULTIPLICITY, CARRIED BY A NULL OF THE MAXIMUM. 80-odd sub-pathways are tested, so the best z
    # among them is not the z of a single test. Each pathway's own null draws are reused: draw i is
    # standardised against that pathway's OTHER draws, leaving itself out, and the maximum is taken
    # across pathways for each i. That is the distribution the observed best z has to beat, and it
    # costs no extra fits.
    def family_wise(block: dict) -> dict:
        names = [k for k, v in block.items() if v.get("_draws")]
        if not names:
            return {}
        D = np.array([block[k]["_draws"] for k in names])
        n = D.shape[1]
        tot, tot2 = D.sum(1, keepdims=True), (D ** 2).sum(1, keepdims=True)
        mu_loo = (tot - D) / (n - 1)
        var_loo = (tot2 - D ** 2) / (n - 1) - mu_loo ** 2
        sd_loo = np.sqrt(np.clip(var_loo, 1e-12, None))
        z_loo = (D - mu_loo) / sd_loo
        null_max = z_loo.max(0)
        null_min = z_loo.min(0)
        obs = np.array([block[k]["z_over_size_matched_null"] or -99.0 for k in names])
        best = int(np.argmax(obs))
        worst = int(np.argmin(obs))
        return {"n_arms": len(names),
                "best_arm": names[best], "best_z": round(float(obs[best]), 2),
                "worst_arm": names[worst], "worst_z": round(float(obs[worst]), 2),
                "null_of_the_min_mean": round(float(null_min.mean()), 2),
                "null_of_the_min_sd": round(float(null_min.std()), 2),
                "null_of_the_min_p05": round(float(np.percentile(null_min, 5)), 2),
                "family_wise_p_worst": round(
                    float((np.sum(null_min <= obs[worst]) + 1) / (n + 1)), 4),
                "why_both_tails": "an arm doing markedly WORSE than a random set of its size is as "
                                  "much a result as one doing better, and the maximum's null does "
                                  "not price the minimum",
                "null_of_the_max_mean": round(float(null_max.mean()), 2),
                "null_of_the_max_sd": round(float(null_max.std()), 2),
                "null_of_the_max_p95": round(float(np.percentile(null_max, 95)), 2),
                "family_wise_p": round(float((np.sum(null_max >= obs[best]) + 1) / (n + 1)), 4),
                "how_read": "the best z among all arms against the distribution of the best z under "
                            "the null, so the number of arms tested is priced in"}

    report["family_wise_super"] = family_wise(report["super_pathways"])
    report["family_wise_sub"] = family_wise(report["sub_pathways"])
    for tag in ("super", "sub"):
        f = report[f"family_wise_{tag}"]
        if f:
            print(f"\n  FAMILY-WISE over {f['n_arms']} {tag}-pathways: best is {f['best_arm']} at "
                  f"z {f['best_z']}, null of the max {f['null_of_the_max_mean']} +/- "
                  f"{f['null_of_the_max_sd']} (p95 {f['null_of_the_max_p95']}), "
                  f"family-wise p {f['family_wise_p']}")
            print(f"    worst is {f['worst_arm']} at z {f['worst_z']}, null of the min "
                  f"{f['null_of_the_min_mean']} +/- {f['null_of_the_min_sd']} "
                  f"(p05 {f['null_of_the_min_p05']}), family-wise p {f['family_wise_p_worst']}")

    for block in (report["super_pathways"], report["sub_pathways"]):
        for v in block.values():
            v.pop("_draws", None)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
