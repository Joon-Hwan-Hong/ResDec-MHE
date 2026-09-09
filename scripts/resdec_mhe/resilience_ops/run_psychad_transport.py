"""Transport the ROSMAP-fitted base to PsychAD, and test whether it is AD-specific.

TWO QUESTIONS, IN ORDER, and the second is only readable if the first works.

  1. Does a ROSMAP-fitted model read cognitive resilience in PsychAD at all? 762 donors, an
     independent cohort by construction (all Mount Sinai, zero ROSMAP-sourced, EXP-344).
  2. Is what it reads SPECIFIC to Alzheimer pathology? PsychAD holds 320 AD donors and 128 whose
     cognitive impairment has a primary cause that is not AD (schizophrenia, vascular, tauopathy,
     Braak mean 2.789 against AD's 4.419). A model that reads resilience to AD pathology should
     track the residual in the first group and not in the second.

THE SPECIFICITY TEST IS A DIFFERENCE, NOT TWO P-VALUES. "The AD arm reached significance and the
comparator did not" is not a test of the difference between them, so the null is built by PERMUTING
THE DIAGNOSIS LABEL across donors with predictions and residuals held fixed. EXP-344 measured what
each contrast can resolve: pooled AD against low-AD-pathology resolves a Fisher z difference of
0.2959, so if AD reaches 0.40 the comparator must fall below +0.1271. Single-disorder contrasts
resolve only an all-or-nothing specificity and are reported with that bound beside them rather than
read as findings.

TWO TARGET PAIRINGS, RUN TOGETHER BECAUSE THEY CLAIM DIFFERENT THINGS.
  * RESIDUAL to RESIDUAL is primary: the deployed model predicts a pathology-adjusted residual, so
    pairing it with PsychAD's CDR-minus-Braak-and-CERAD residual matches the estimand.
  * COGNITION to CDR is the comparator, matching EXP-335's forward SEA-AD arm, which transported
    `cogn_global` to a cognitive composite and reached Spearman 0.4602.

THE FEATURE SPACE IS THE DEPLOYED FOLD-0 TOP-2000, MINUS WHAT PSYCHAD CANNOT MEASURE. 96 of those
2,000 features sit on genes absent from PsychAD's `var`, where the pseudobulk is NaN because a gene
nobody measured is not a gene measured at zero. Those 96 are dropped from BOTH context and query,
leaving 1,904. A sensitivity additionally drops the 43 features in cell types present in fewer than
half of PsychAD donors, which are the anatomically absent superclusters of a DLPFC sample; they are
KEPT in the primary because an all-zeros row for an absent cell type is exactly how the deployed
model encodes a ROSMAP donor lacking that type.

DIRECTION ONLY. CDR takes seven levels and the residual 99 distinct values over 762 donors, heavily
tied (EXP-337), so every reported statistic is a rank correlation and none is a calibration claim.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/run_psychad_transport.py --n-perm 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    filter_usable_subjects, resolve_tabpfn_cache_dir, top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.analysis.replication.base_transport import select_top_k, transport_one_fold  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.data.feature_loaders import load_flat_features, load_targets  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

PSYCHAD_PB = _ROOT / "outputs/canonical/psychad_pseudobulk.npz"
META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata")
RESID_DIR = _ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
ROSMAP_RESID = RESID_DIR / "residual_target_fold0.npz"  # fold 0, the deployed default
OUT = _ROOT / "outputs/canonical/psychad_transport.json"

FEATURE_SET, TOP_K, FOLD = "A", 2000, 0
BRACKET, SEED, DEVICE = "raw", 42, "cuda"
TABPFN_CACHE = "/host/milan/tank/Joon/__external_programs/tabpfn"
N_PANEL, N_CT = 4785, 31
SENTINEL = "missing|unknown"
CERAD = {"None/No AD/C0": 0, "Sparse/Possible/C1": 1,
         "Moderate/Probable/C2": 2, "Frequent/Definite/C3": 3}
BRAAK = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
LOW_AD_PATHOLOGY = ["SCZ", "Vascular", "Tauopathy"]
ANY_NON_AD = ["DLBD", "SCZ", "Vascular", "Tauopathy", "FTD", "PD"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("psychad_transport")


def scored(f: pd.DataFrame, c: str) -> pd.Series:
    return f[c].notna() & ~f[c].astype(str).str.contains(SENTINEL, case=False, na=False)


def psychad_frame() -> pd.DataFrame:
    """The 762 usable donors with their residual, CDR and primary diagnosis."""
    ind = pd.read_csv(META / "NPS-AD_individual_metadata.csv", low_memory=False)
    d = ind[ind["CDR"].notna() & scored(ind, "Braak") & scored(ind, "amyCerad")].copy()
    d["braak_n"] = d["Braak"].astype(str).str.extract(r"Stage\s+(I{1,3}|IV|V|VI)")[0].map(BRAAK)
    d["cerad_n"] = d["amyCerad"].astype(str).map(CERAD)
    d["cdr_n"] = pd.to_numeric(d["CDR"], errors="coerce")
    d = d[d[["braak_n", "cerad_n", "cdr_n"]].notna().all(axis=1)].copy()
    P = d[["braak_n", "cerad_n"]].to_numpy(float)
    y = d["cdr_n"].to_numpy(float)
    raw_resid = y - LinearRegression().fit(P, y).predict(P)
    # ORIENTATION, and without it every number below reads backwards. PsychAD's residual is
    # CDR minus what pathology predicts, so HIGHER means MORE impaired than expected, which is the
    # OPPOSITE of ROSMAP's cognition-minus-pathology residual. Negating both PsychAD targets puts
    # them on ROSMAP's orientation, so a positive correlation means agreement and the number is
    # directly comparable to EXP-335's forward SEA-AD arm of +0.4602.
    d["residual"] = -raw_resid
    d["cdr_oriented"] = -d["cdr_n"]
    neuro = pd.read_csv(META / "NPS-AD_neuropathology_and_diagnosis_metadata.csv", low_memory=False)
    d = d.merge(neuro[["IndividualID", "Tier1_crossDis_dx"]],
                left_on="individualID", right_on="IndividualID", how="left")
    return d.set_index(d["individualID"].astype(str))


def feature_masks(pb: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> dict:
    """Which of the deployed top-k features PsychAD can actually supply."""
    nan_flat = np.isnan(pb).any(0).ravel()
    unmeasured = nan_flat[idx]
    ct_of = idx // N_PANEL
    rare_ct = np.where(mask.mean(0) < 0.5)[0]
    in_rare = np.isin(ct_of, rare_ct)
    return {"unmeasured": unmeasured, "in_rare_ct": in_rare,
            "rare_cell_types": [CELL_TYPE_ORDER[c] for c in rare_ct]}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic)


def center_within_group(v: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Rank-centre a vector inside each diagnosis, so a pooled correlation is a WITHIN-group one.

    WITHOUT THIS THE POOLED COMPARATOR IS A MIXTURE ARTIFACT, and it was: pooling schizophrenia,
    vascular and tauopathy donors gave +0.0368 while all three members were individually NEGATIVE
    (-0.1169, -0.1823, -0.1599, n-weighted Fisher-z mean -0.1510). Groups with different centres
    reverse the sign of the pooled association, which is Simpson's paradox, and it turned an
    unresolved specificity into an apparently clean one. Centring inside each group first removes
    the between-group differences the question was never about.
    """
    out = np.asarray(v, dtype=float).copy()
    for g in np.unique(group):
        m = group == g
        if m.sum() > 1:
            out[m] = stats.rankdata(out[m]) / (m.sum() + 1.0)
            out[m] -= out[m].mean()
    return out


def pathology_interaction(pred: np.ndarray, y: np.ndarray, path: np.ndarray,
                          n_perm: int, seed: int) -> dict:
    """Does the prediction track the residual MORE where AD pathology is heavier?

    WHY THIS AND NOT THE DIAGNOSIS SPLIT. The specificity question is whether the signal depends on
    AD pathology being PRESENT. A diagnosis label is a coarse proxy for that; Braak stage measures it
    directly and is scored on all 762 donors. The categorical AD-against-comparator contrast resolves
    a Fisher z difference of 0.2959 and the observed gap was 0.2012, 68 percent of what it can see.
    This interaction on the full cohort resolves a standardized effect of 0.1013, **2.8 times
    smaller**, because it spends no donors on a split.

    THE NULL PERMUTES THE PATHOLOGY VARIABLE, not the outcome. Shuffling Braak across donors leaves
    the prediction-to-residual association intact and destroys only its dependence on pathology,
    which is exactly the hypothesis. Permuting the outcome instead would test whether ANY association
    exists, a question already answered.
    """
    z = lambda a: (a - a.mean()) / a.std()
    zp, zy = z(pred), z(y)

    def beta(zpath: np.ndarray) -> float:
        X = np.column_stack([np.ones(len(zp)), zp, zpath, zp * zpath])
        return float(np.linalg.lstsq(X, zy, rcond=None)[0][3])

    zpath = z(path)
    obs = beta(zpath)
    rng = np.random.default_rng(seed)
    draws = np.array([beta(rng.permutation(zpath)) for _ in range(n_perm)])
    se = draws.std()
    return {"n": int(len(zp)), "interaction_beta": round(obs, 4),
            "null_mean": round(float(draws.mean()), 4), "null_sd": round(float(se), 4),
            "z": round(float((obs - draws.mean()) / se), 3) if se > 0 else None,
            "p_two_sided": round(float((np.sum(np.abs(draws - draws.mean())
                                               >= abs(obs - draws.mean())) + 1) / (n_perm + 1)), 5),
            "n_perm": n_perm,
            "reading": "positive means the prediction tracks the residual MORE where AD pathology "
                       "is heavier, which is what an AD-specific signal predicts"}


def difference_null(pred: np.ndarray, y: np.ndarray, is_a: np.ndarray,
                    n_perm: int, seed: int) -> dict:
    """Permute the GROUP LABEL, holding predictions and residuals fixed.

    This is the null OF THE DIFFERENCE. Comparing one group's p-value with another's says nothing
    about whether the two correlations differ, which is the claim a specificity test makes.
    """
    obs_a, obs_b = spearman(pred[is_a], y[is_a]), spearman(pred[~is_a], y[~is_a])
    obs = float(np.arctanh(np.clip(obs_a, -0.999999, 0.999999))
                - np.arctanh(np.clip(obs_b, -0.999999, 0.999999)))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(is_a)
        za = np.arctanh(np.clip(spearman(pred[p], y[p]), -0.999999, 0.999999))
        zb = np.arctanh(np.clip(spearman(pred[~p], y[~p]), -0.999999, 0.999999))
        draws[i] = za - zb
    se = np.sqrt(1.0 / (is_a.sum() - 3) + 1.0 / ((~is_a).sum() - 3))
    return {"n_a": int(is_a.sum()), "n_b": int((~is_a).sum()),
            "spearman_a": round(obs_a, 4), "spearman_b": round(obs_b, 4),
            "fisher_z_difference": round(obs, 4),
            "null_mean": round(float(draws.mean()), 4),
            "null_sd": round(float(draws.std()), 4),
            "p_two_sided": round(float((np.sum(np.abs(draws) >= abs(obs)) + 1) / (n_perm + 1)), 5),
            "detectable_z_difference_80pct": round(
                float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se), 4),
            "n_perm": n_perm}


def build_inputs(fold: int = FOLD) -> dict:
    """The PsychAD query, the ROSMAP context and the deployed feature masks.

    Factored out so the context-scramble null runs against the same arrays the point estimates
    were taken on, rather than a second copy of this loading that is free to drift from it.

    `fold` selects which ROSMAP fold supplies the residual target and the top-k feature list. It
    defaults to the deployed fold 0, so both existing callers behave exactly as before; the argument
    exists because a FULL-STACK composite pairs each fold's encoder residual with that fold's base,
    and every per-fold input is already on disk (residual caches and top-2000 lists for folds 0 to
    4). Two module constants were the only thing standing between here and five folds.
    """
    # --- PsychAD query ---
    z = np.load(PSYCHAD_PB, allow_pickle=True)
    pb, pids, ct_mask = z["pseudobulk"], np.array([str(s) for s in z["subject_ids"]]), z["cell_type_mask"]
    meta = psychad_frame()
    keep = [i for i, s in enumerate(pids) if s in meta.index]
    pb, pids, ct_mask = pb[keep], pids[keep], ct_mask[keep]
    meta = meta.reindex(pids)
    log.info("PsychAD: %d donors with a pseudobulk AND a usable target", len(pids))

    # --- ROSMAP context ---
    splits = load_splits(str(_ROOT / "outputs/splits.json"))
    all_ids = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    feats = load_flat_features(_ROOT / "data/precomputed", all_ids)
    targs = load_targets(_ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids,
                         target_col="cogn_global")
    kept, _a, _b = filter_usable_subjects(all_ids, feats, targs)
    Xr = np.stack([feats[s] for s in kept]).astype(np.float32)
    cog = np.array([targs[s] for s in kept], dtype=np.float32)
    resid_path = RESID_DIR / f"residual_target_fold{int(fold)}.npz"
    if not resid_path.exists():
        raise FileNotFoundError(f"{resid_path} is missing; fold {fold} has no residual cache")
    rz = np.load(resid_path, allow_pickle=True)
    rmap = {str(s): float(v) for s, v in zip(rz["subject_ids"], rz["target"])}
    has_res = np.array([s in rmap and np.isfinite(rmap[s]) for s in kept])
    res = np.array([rmap.get(s, np.nan) for s in kept], dtype=np.float32)
    log.info("ROSMAP context: %d donors, %d with a finite residual", len(kept), int(has_res.sum()))

    idx = np.asarray(load_validated_top_k(
        top_k_filename(_ROOT / "data" / "canonical", TOP_K, int(fold), FEATURE_SET),
        Xr.shape[1], FEATURE_SET))
    m = feature_masks(pb, ct_mask, idx)
    Xq_full = pb.reshape(len(pids), N_CT * N_PANEL)

    variants = {
        "primary_drop_unmeasured": ~m["unmeasured"],
        "sensitivity_also_drop_rare_cell_types": ~(m["unmeasured"] | m["in_rare_ct"]),
    }
    log.info("top-%d features: %d unmeasured in PsychAD, %d in cell types under 50%% coverage",
             TOP_K, int(m["unmeasured"].sum()), int(m["in_rare_ct"].sum()))
    return {"pb": pb, "pids": pids, "meta": meta, "Xr": Xr, "cog": cog, "res": res,
            "has_res": has_res, "idx": idx, "m": m, "Xq_full": Xq_full, "variants": variants}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()
    resolve_tabpfn_cache_dir(default=TABPFN_CACHE)
    t0 = time.time()

    inp = build_inputs()
    pids, meta, Xr, cog, res, has_res = (inp["pids"], inp["meta"], inp["Xr"],
                                         inp["cog"], inp["res"], inp["has_res"])
    idx, m, Xq_full, variants = inp["idx"], inp["m"], inp["Xq_full"], inp["variants"]
    n_context = len(Xr)

    results = {}
    for vname, vmask in variants.items():
        sel = idx[vmask]
        Xc, Xq = select_top_k(Xr, sel), select_top_k(Xq_full, sel)
        if not np.isfinite(Xq).all():
            raise RuntimeError(f"{vname}: the query still holds non-finite values after masking")
        log.info("%s: %d features", vname, Xc.shape[1])

        for pairing, yc, cmask, yq in (
                ("residual_to_residual", res, has_res, meta["residual"].to_numpy(float)),
                ("cognition_to_cdr", cog, np.ones(n_context, bool),
                 meta["cdr_oriented"].to_numpy(float))):
            pred = np.asarray(transport_one_fold(
                Xc[cmask], yc[cmask].astype(np.float32), Xq,
                seed=SEED, bracket=BRACKET, device=DEVICE)[0]).reshape(-1)
            rho = stats.spearmanr(pred, yq)
            arm = {"n_context": int(cmask.sum()), "n_query": len(pids),
                   "n_features": int(Xc.shape[1]),
                   "spearman": round(float(rho.statistic), 4), "p": float(rho.pvalue)}

            dx = meta["Tier1_crossDis_dx"].astype(str).to_numpy()
            for cname, members in (("low_AD_pathology", LOW_AD_PATHOLOGY),
                                   ("any_non_AD", ANY_NON_AD)):
                sub = np.isin(dx, ["AD"] + members)
                if sub.sum() < 30:
                    continue
                is_ad = dx[sub] == "AD"
                pc = center_within_group(pred[sub], dx[sub])
                yc = center_within_group(yq[sub], dx[sub])
                arm[f"specificity_AD_vs_{cname}"] = difference_null(
                    pc, yc, is_ad, args.n_perm, SEED)
                arm[f"specificity_AD_vs_{cname}"]["centring"] = (
                    "prediction and target rank-centred WITHIN each diagnosis before pooling; "
                    "uncentred, the comparator was a mixture artifact that reversed sign")
            per_dx = {}
            for g in sorted(set(dx)):
                sel_g = dx == g
                if sel_g.sum() >= 5:
                    se = 1.0 / np.sqrt(sel_g.sum() - 3)
                    per_dx[g] = {"n": int(sel_g.sum()),
                                 "spearman": round(spearman(pred[sel_g], yq[sel_g]), 4),
                                 "resolves_only_at_or_above": round(
                                     float(np.tanh((stats.norm.ppf(0.975)
                                                    + stats.norm.ppf(0.80)) * se)), 4)}
            arm["per_diagnosis"] = per_dx

            # THE CONTINUOUS FORM OF THE SPECIFICITY QUESTION, on all donors rather than a split.
            for pname, pvar in (("braak", meta["braak_n"].to_numpy(float)),
                                ("cerad", meta["cerad_n"].to_numpy(float))):
                ok = np.isfinite(pvar) & np.isfinite(yq) & np.isfinite(pred)
                if ok.sum() > 50:
                    arm[f"pathology_interaction_{pname}"] = pathology_interaction(
                        pred[ok], yq[ok], pvar[ok], args.n_perm, SEED)
            arm["predictions"] = [round(float(v), 6) for v in pred]
            results[f"{vname}::{pairing}"] = arm
            log.info("  %s / %s: spearman %+.4f", vname, pairing, rho.statistic)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether a ROSMAP-fitted base reads cognitive resilience in PsychAD, and whether "
                    "what it reads is specific to Alzheimer pathology.",
        "cohort_independence": "all 762 usable PsychAD donors are Mount Sinai and none is "
                               "ROSMAP-sourced (EXP-344), so this is not a shared-donor comparison",
        "orientation": "PsychAD CDR and its residual are NEGATED so higher means better cognition and more resilience, matching ROSMAP; a POSITIVE correlation is agreement",
        "direction_only": "CDR takes seven levels and the residual 99 distinct values over 762 "
                          "donors, so every statistic here is a rank correlation and none is a "
                          "calibration claim",
        "feature_space": {
            "deployed": f"fold-{FOLD} top-{TOP_K} of feature set {FEATURE_SET}",
            "unmeasured_in_psychad": int(m["unmeasured"].sum()),
            "in_cell_types_under_half_coverage": int(m["in_rare_ct"].sum()),
            "rare_cell_types": m["rare_cell_types"],
            "why_dropped_not_zero_filled": "the pseudobulk is NaN where PsychAD's var lacks a panel "
                                           "gene, because a gene nobody measured is not a gene "
                                           "measured at zero",
            "why_rare_cell_types_are_KEPT_in_the_primary": "an all-zeros row for an absent cell "
                                                           "type is exactly how the deployed model "
                                                           "encodes a ROSMAP donor lacking it",
        },
        "specificity_null": "the DIAGNOSIS LABEL is permuted with predictions and residuals held "
                            "fixed, so the null is of the DIFFERENCE between two correlations",
        "donor_ids": [str(s) for s in pids],
        "braak": [float(v) for v in meta["braak_n"].to_numpy(float)],
        "diagnosis": [str(v) for v in meta["Tier1_crossDis_dx"].astype(str)],
        "arms": results,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    log.info("[WROTE] %s", OUT.relative_to(_ROOT))


if __name__ == "__main__":
    main()
