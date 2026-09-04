"""Does the residual-arm LOCO ordering hold on the donors where the Splatter row's identity holds?

WHY THIS EXISTS. The headline is that the Splatter row is in the top-3 of the residual-arm LOCO
ordering in 5 of 5 independently trained models and rank 1 in 3 of 5, and that count was computed
over all 516 donors. A separate measurement then established that the row does not denote the same
population in the two cohort components: on DLPFC-only donors it leads on SST, NPY and NOS1 in
about four fifths of donors at median rank 1, and on multiregion-only donors it leads on SST in
1.43 per cent at median rank 4.5, a difference of +81.1 points with a permutation p of 5e-05,
while the positive controls hold in both (CGE/VIP 97.3 against 97.1). So the headline was counted
across donors for whom the label denotes different populations. This re-scores the ordering
separately on each component.

WHAT IS RECOMPUTED AND WHAT IS NOT. Nothing is retrained and nothing is re-forwarded. The five
per-donor prediction caches written by `loco_rank_stability.py` already hold, per fold, the true
label, the canonical composite and the composite under each of the 31 cell-type occlusions, for
every donor. A stratum is therefore a re-scoring: the same predictions, a different scored donor
set. Each stratum gets its OWN canonical R2 on its OWN donors, so no delta is taken against a
baseline computed on a different subset.

WHAT THE OCCLUSION STILL SPANS. Zeroing a cell type zeroes it for EVERY donor in the batch, and
the head attends across donors, so a DLPFC donor's occluded prediction is still influenced by the
multiregion donors whose rows were zeroed alongside it. Restricting the SCORED set is the
deployed-behaviour question ("does the cohort-wide ablation still cost accuracy on these
donors?"). Restricting the OCCLUSION as well is a different and buildable measurement, and it is
named in the artifact's `not_measured_here` field rather than left implicit.

POWER IS MATCHED, NOT ASSUMED. A stratum of 405 donors has less power than 516, and a cell type
can leave the top-3 for that reason alone. Every stratum is therefore accompanied by a null of
random donor subsets drawn to the stratum's EXACT per-fold counts, so "the ordering moved" is
read against "the ordering moves this much when you drop to this n at random".

OUR LOCO IS NOT THE LITERATURE'S. It is zero-out ablation at inference with no refitting, which
is partial occlusion of a feature block, not leave-one-covariate-out with the model re-estimated.

NO GPU. Reads the five `loco_rank_stability_predictions*.npz` caches and the merged object's obs.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INTERP = ROOT / "outputs/canonical/interpretability"
COV = INTERP / "coverage_stratified_loco.json"
SURVIVAL = INTERP / "loco_top3_survival.json"
OUT = INTERP / "loco_ordering_by_cohort_component.json"
COMPONENT_SRC = ROOT / "scripts/audit/splatter_marker_identity_deployed.py"

# (artifact suffix, model label). The empty suffix is the seed-42 canonical run.
MODELS = (
    ("", "seed42"),
    ("__p5_canonical_seed21", "__p5_canonical_seed21"),
    ("__p5_canonical_seed67", "__p5_canonical_seed67"),
    ("__p5_canonical_seed426", "__p5_canonical_seed426"),
    ("__p5_canonical_seed2000", "__p5_canonical_seed2000"),
)
FOCUS = "Splatter"


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def r2(y, p) -> float:
    """Identical expression to `loco_rank_stability.r2`, so the precondition is a re-execution."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def deltas_loop(folds: dict, idx_by_fold: dict | None = None) -> np.ndarray:
    """Per-cell-type delta R2 (canonical minus occluded), averaged over folds.

    Byte-for-byte the expression `loco_rank_stability.deltas` uses, so passing
    ``idx_by_fold=None`` re-executes the recorded computation rather than approximating it.
    A fold contributing fewer than two scored donors gives an undefined R2; those folds are
    dropped by nanmean and counted, never silently averaged in as zero.
    """
    n_ct = next(iter(folds.values()))["occ"].shape[0]
    out = np.zeros(n_ct)
    for c in range(n_ct):
        vals = []
        for f, d in folds.items():
            i = idx_by_fold[f] if idx_by_fold is not None else np.arange(len(d["y"]))
            vals.append(r2(d["y"][i], d["canon"][i]) - r2(d["y"][i], d["occ"][c][i]))
        out[c] = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
    return out


def _fold_terms(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(diff, y, y2) for the vectorised path: diff[c] = (y-occ_c)^2 - (y-canon)^2, elementwise."""
    y = np.asarray(d["y"], float)
    e_can = (y - np.asarray(d["canon"], float)) ** 2
    e_occ = (y[None, :] - np.asarray(d["occ"], float)) ** 2
    return e_occ - e_can[None, :], y, y * y


def deltas_masked(terms: dict, masks: dict) -> np.ndarray:
    """Vectorised deltas for a BATCH of scored-donor masks. Returns [n_ct, B].

    Algebraically the same quantity as :func:`deltas_loop`
    (r2_canon - r2_occ = (SSE_occ - SSE_canon)/SST) but REASSOCIATED: it forms the numerator
    difference before dividing, where the loop forms two R2 values and subtracts. It is used only
    for the resampling nulls, and `--check-vectorised` asserts it tracks the loop on the reported
    strata to a stated tolerance rather than assuming the reassociation is inert.
    """
    acc = None
    n_folds = 0
    for f, (diff, y, y2) in terms.items():
        M = np.asarray(masks[f], float)              # [B, n_f]
        k = M.sum(axis=1)
        sy = M @ y
        sst = (M @ y2) - sy * sy / np.maximum(k, 1)
        num = diff @ M.T                              # [n_ct, B]
        val = np.where(k >= 2, num / np.where(sst > 0, sst, np.nan), np.nan)
        acc = val if acc is None else acc + val
        n_folds += 1
    return acc / n_folds


def ordering(delta: np.ndarray, present: np.ndarray, names: dict) -> list[str]:
    return [names[int(c)] for c in present[np.argsort(-delta[present])]]


def canonical_r2(folds: dict, idx_by_fold: dict) -> tuple[list[float], float]:
    """Per-fold and mean canonical composite R2 on a stratum's OWN donors.

    Reported beside every stratum because a delta is only an increment over a baseline that
    carries signal; a stratum whose canonical R2 has collapsed cannot support a ranking of what
    removing a cell type costs, however clean the ranking looks.
    """
    per_fold = [r2(d["y"][idx_by_fold[f]], d["canon"][idx_by_fold[f]]) for f, d in folds.items()]
    finite = [v for v in per_fold if np.isfinite(v)]
    return per_fold, (float(np.mean(finite)) if finite else float("nan"))


def occlusion_shift(folds: dict, idx_by_fold: dict, ct: int) -> dict:
    """Per-donor |canonical minus occluded| prediction shift for one cell type, pooled over folds.

    This is the raw quantity the delta R2 is built from, before any variance normalisation, so it
    separates "these donors' predictions do not move when the row is zeroed" from "they move but
    the movement does not improve or hurt the fit on this subset".
    """
    v = np.concatenate([np.abs(d["canon"][idx_by_fold[f]] - d["occ"][ct][idx_by_fold[f]])
                        for f, d in folds.items()])
    return {"n": int(v.size), "median": float(np.median(v)),
            "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
            "max": float(v.max())}


# --------------------------------------------------------------------------- #
# strata
# --------------------------------------------------------------------------- #
def load_components(deployed: set[str]) -> tuple[dict, dict]:
    spec = importlib.util.spec_from_file_location("_splatter_identity", COMPONENT_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assign, meta, _span, _pfc1 = mod.donor_components(deployed)
    missing = deployed - set(assign)
    if missing:
        raise SystemExit(
            f"{len(missing)} donors in the LOCO prediction cache carry no component label "
            f"(e.g. {sorted(missing)[:5]}); a stratum built from a partial map would be a "
            f"different donor set than the one named.")
    return assign, meta


def build_strata(assign: dict[str, str]) -> dict[str, tuple[set[str], str]]:
    dl_only = {d for d, v in assign.items() if v == "dlpfc_only"}
    mr_only = {d for d, v in assign.items() if v == "multiregion_only"}
    both = {d for d, v in assign.items() if v == "both"}
    return {
        "all_donors": (dl_only | mr_only | both,
                       "every donor with a deployed tensor; the set the recorded ordering was "
                       "computed over"),
        "dlpfc_component_any_cells": (dl_only | both,
                                      "donors contributing ANY DLPFC-component cell "
                                      "(dlpfc_only union both)"),
        "dlpfc_only": (dl_only,
                       "donors whose cells come ONLY from the DLPFC component; this is the set on "
                       "which the row leads on SST/NPY/NOS1"),
        "multiregion_component_any_cells": (mr_only | both,
                                            "donors contributing ANY multiregion-component cell; "
                                            "the exact complement of dlpfc_only"),
        "multiregion_only": (mr_only,
                             "donors whose cells come ONLY from the multiregion component"),
        "both": (both, "donors carrying cells from both components"),
    }


def fold_masks(folds: dict, keep: set[str]) -> tuple[dict, dict]:
    """(boolean mask per fold, scored-count per fold) for a donor set."""
    masks, counts = {}, {}
    for f, d in folds.items():
        m = np.array([str(s) in keep for s in d["sids"]], dtype=bool)
        masks[f], counts[f] = m, int(m.sum())
    return masks, counts


# --------------------------------------------------------------------------- #
# nulls
# --------------------------------------------------------------------------- #
def matched_subset_null(terms, folds, counts, present, rng, n_draw, focus_idx, full_delta):
    """Random donor subsets at the stratum's EXACT per-fold counts.

    Answers the power question directly: how far does the ordering move, and how often does the
    focus cell type keep its standing, when the scored set drops to this n for reasons that have
    nothing to do with the component label.
    """
    masks = {}
    for f, d in folds.items():
        n_f, k_f = len(d["y"]), counts[f]
        M = np.zeros((n_draw, n_f), dtype=np.int8)
        for b in range(n_draw):
            M[b, rng.choice(n_f, size=k_f, replace=False)] = 1
        masks[f] = M
    dv = deltas_masked(terms, masks)                       # [n_ct, B]
    sub = dv[present]                                      # [16, B]
    ok = np.isfinite(sub).all(axis=0)
    rhos, top3, rank1, ranks = [], 0, 0, []
    fp = full_delta[present]
    row = int(np.flatnonzero(present == focus_idx)[0])
    for b in np.flatnonzero(ok):
        v = sub[:, b]
        rhos.append(float(stats.spearmanr(fp, v).statistic))
        order = np.argsort(-v)
        r = int(np.flatnonzero(order == row)[0]) + 1
        ranks.append(r)
        top3 += r <= 3
        rank1 += r == 1
    n_ok = len(rhos)
    return {
        "n_draws": int(n_draw), "n_draws_scorable": n_ok,
        "spearman_vs_full_ordering": {
            "median": float(np.median(rhos)), "q25": float(np.percentile(rhos, 25)),
            "q75": float(np.percentile(rhos, 75))},
        f"p_{FOCUS}_top3": top3 / n_ok, f"p_{FOCUS}_rank1": rank1 / n_ok,
        f"median_{FOCUS}_rank": float(np.median(ranks)),
        "_rhos": np.asarray(rhos),
    }


def label_shuffle_difference(terms, folds, counts_a, counts_b, present, rng, n_perm, focus_idx):
    """Permutation null for the DIFFERENCE in the focus cell type's RANK between two strata.

    The component label is shuffled among donors WITHIN each fold, preserving both strata's
    per-fold sizes, so the null is "these donors are exchangeable between components", the
    hypothesis the comparison is actually making. The statistic is a RANK difference rather than a
    delta-R2 difference because each stratum's delta is taken against its own canonical R2:
    subtracting two deltas on different baselines would not be a difference in importance.
    """
    row = int(np.flatnonzero(present == focus_idx)[0])
    Ma, Mb = {}, {}
    for f, d in folds.items():
        n_f = len(d["y"])
        A = np.zeros((n_perm, n_f), dtype=np.int8)
        B = np.zeros((n_perm, n_f), dtype=np.int8)
        for p in range(n_perm):
            perm = rng.permutation(n_f)
            A[p, perm[: counts_a[f]]] = 1
            B[p, perm[counts_a[f]: counts_a[f] + counts_b[f]]] = 1
        Ma[f], Mb[f] = A, B
    da, db = deltas_masked(terms, Ma)[present], deltas_masked(terms, Mb)[present]

    def rank_of(v):
        return int(np.flatnonzero(np.argsort(-v) == row)[0]) + 1

    diffs = []
    for p in range(n_perm):
        if not (np.isfinite(da[:, p]).all() and np.isfinite(db[:, p]).all()):
            continue
        diffs.append(rank_of(da[:, p]) - rank_of(db[:, p]))
    return np.asarray(diffs, dtype=float)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3, help="top-k the survival is counted over")
    ap.add_argument("--n-draw", type=int, default=2000,
                    help="random subsets per stratum for the power-matched null")
    ap.add_argument("--n-perm", type=int, default=2000,
                    help="label shuffles for the between-component difference test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vectorised-tol", type=float, default=1e-9,
                    help="max |loop - vectorised| delta allowed on the reported strata")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = np.array([int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1])
    focus_idx = next(i for i, n in names.items() if n == FOCUS)
    if focus_idx not in set(present.tolist()):
        raise SystemExit(f"{FOCUS} is not in the present roster; the focus statistics would be "
                         f"computed over a cell type the ordering excludes.")

    # ---------------- load caches + PRECONDITION ----------------
    per_model, full_orderings, full_deltas = {}, {}, {}
    for suffix, label in MODELS:
        npz = INTERP / f"loco_rank_stability_predictions{suffix}.npz"
        js = INTERP / f"loco_rank_stability{suffix}.json"
        if not npz.exists() or not js.exists():
            raise SystemExit(f"missing {npz.name} or {js.name}; the comparison cannot be built "
                             f"from part of the model set.")
        z = np.load(npz, allow_pickle=True)
        folds = {int(k): z[k].item() for k in z.files if k != "pred_root"}
        stored = json.loads(js.read_text())
        full = deltas_loop(folds)
        order = ordering(full, present, names)
        if order != stored["full_ordering"]:
            raise SystemExit(
                f"{js.name}: the full-cohort ordering recomputed from the prediction cache does "
                f"NOT reproduce the recorded one. Recomputed {order[:4]}, recorded "
                f"{stored['full_ordering'][:4]}. Every stratified number below would be measured "
                f"against a record this cache does not produce.")
        worst = max(abs(stored["full_deltas"][names[int(c)]] - full[c]) for c in present)
        if worst != 0.0:
            raise SystemExit(
                f"{js.name}: recomputing the recorded deltas from the same cache with the same "
                f"expression gave a maximum difference of {worst:.3e}, not zero. This is a pure "
                f"re-execution, so any difference means the cache and the record disagree.")
        per_model[label] = {"folds": folds, "terms": {f: _fold_terms(d) for f, d in folds.items()}}
        full_orderings[label] = order
        full_deltas[label] = full

    recorded = json.loads(SURVIVAL.read_text())
    if recorded["orderings"] != full_orderings:
        raise SystemExit("the recomputed per-model orderings do not match loco_top3_survival.json; "
                         "the stratified counts would not be comparable to the recorded ones.")
    print(f"PRECONDITION PASSED: all {len(MODELS)} recorded orderings and every recorded per-cell-type "
          f"delta reproduce EXACTLY from the prediction caches.\n")

    deployed = {str(s) for m in per_model.values() for d in m["folds"].values() for s in d["sids"]}
    assign, part_meta = load_components(deployed)
    strata = build_strata(assign)

    # ---------------- per-stratum, per-model ----------------
    out_strata: dict = {}
    for sname, (keep, why) in strata.items():
        rows, orders, spearman_full, focus_rank = {}, {}, {}, {}
        canon_r2, focus_shift = {}, {}
        counts_ref = None
        vec_dev = 0.0
        for label, m in per_model.items():
            masks, counts = fold_masks(m["folds"], keep)
            counts_ref = counts
            idx = {f: np.flatnonzero(masks[f]) for f in masks}
            per_fold_r2, mean_r2 = canonical_r2(m["folds"], idx)
            canon_r2[label] = {"per_fold": per_fold_r2, "mean": mean_r2}
            focus_shift[label] = occlusion_shift(m["folds"], idx, focus_idx)
            dv = deltas_loop(m["folds"], idx)
            dv_vec = deltas_masked(m["terms"], {f: masks[f][None, :] for f in masks})[:, 0]
            vec_dev = max(vec_dev, float(np.nanmax(np.abs(dv[present] - dv_vec[present]))))
            o = ordering(dv, present, names)
            orders[label] = o
            rows[label] = {names[int(c)]: float(dv[c]) for c in present}
            spearman_full[label] = float(
                stats.spearmanr(full_deltas[label][present], dv[present]).statistic)
            focus_rank[label] = o.index(FOCUS) + 1
        if vec_dev > args.vectorised_tol:
            raise SystemExit(f"stratum {sname}: the vectorised delta path deviates from the loop "
                             f"path by {vec_dev:.3e}, above the stated {args.vectorised_tol:.0e}. "
                             f"The nulls are computed on the vectorised path and would not be "
                             f"measuring the same quantity as the reported strata.")

        n_models = len(orders)
        top_k = {names[int(c)]: sum(names[int(c)] in o[: args.k] for o in orders.values())
                 for c in present}
        rank1 = {names[int(c)]: sum(o[0] == names[int(c)] for o in orders.values())
                 for c in present}
        spans = {label: float(max(r.values()) - min(r.values())) for label, r in rows.items()}

        block = {
            "n_donors": len(keep), "n_scored_per_fold": counts_ref, "definition": why,
            "canonical_composite_r2": canon_r2,
            f"{FOCUS}_occlusion_prediction_shift": focus_shift,
            "orderings": orders,
            "delta_r2_canonical_minus_occluded": rows,
            "top_k_counts": {k: v for k, v in sorted(top_k.items())},
            "rank1_counts": {k: v for k, v in sorted(rank1.items())},
            "survivors_in_all_models": sorted(c for c, v in top_k.items() if v == n_models),
            "spearman_vs_full_cohort_ordering": spearman_full,
            f"{FOCUS}_rank_per_model": focus_rank,
            f"{FOCUS}_top3_in": sum(r <= args.k for r in focus_rank.values()),
            f"{FOCUS}_rank1_in": sum(r == 1 for r in focus_rank.values()),
            f"median_{FOCUS}_rank": float(np.median(list(focus_rank.values()))),
            "delta_span_over_present_roster": spans,
            "max_vectorised_deviation": vec_dev,
        }

        # power-matched null (skipped for the full cohort, where it is the identity)
        if sname != "all_donors":
            null = {}
            for label, m in per_model.items():
                _masks, counts = fold_masks(m["folds"], keep)
                res = matched_subset_null(m["terms"], m["folds"], counts, present, rng,
                                          args.n_draw, focus_idx, full_deltas[label])
                rhos = res.pop("_rhos")
                obs = spearman_full[label]
                res["observed_spearman_vs_full"] = obs
                res["add_one_p_observed_below_matched_null"] = float(
                    (1 + int((rhos <= obs).sum())) / (1 + rhos.size))
                null[label] = res
            block["power_matched_random_subset_null"] = null
            block["power_matched_note"] = (
                "Random donor subsets drawn to this stratum's EXACT per-fold scored counts, so n "
                "is matched exactly and only WHICH donors are scored differs. Read the stratum's "
                "Spearman and the focus cell type's standing against these, never against the "
                "516-donor numbers alone.")
        out_strata[sname] = block

    # ---------------- between-component difference test ----------------
    a_name, b_name = "dlpfc_only", "multiregion_component_any_cells"
    diff_block = {}
    for label, m in per_model.items():
        _, ca = fold_masks(m["folds"], strata[a_name][0])
        _, cb = fold_masks(m["folds"], strata[b_name][0])
        obs = (out_strata[a_name][f"{FOCUS}_rank_per_model"][label]
               - out_strata[b_name][f"{FOCUS}_rank_per_model"][label])
        nul = label_shuffle_difference(m["terms"], m["folds"], ca, cb, present, rng,
                                       args.n_perm, focus_idx)
        p = float((1 + int((np.abs(nul) >= abs(obs)).sum())) / (1 + nul.size))
        diff_block[label] = {
            "observed_rank_difference": int(obs), "n_perm_scorable": int(nul.size),
            "null_mean": float(nul.mean()), "null_sd": float(nul.std(ddof=1)), "p_perm_two_sided": p,
        }
    out_strata["_difference_test"] = {
        "group_a": a_name, "group_b": b_name, "statistic": f"{FOCUS} rank in a minus rank in b",
        "per_model": diff_block,
        "why_rank_and_not_delta": (
            "Each stratum's delta R2 is taken against that stratum's OWN canonical R2. Subtracting "
            "two deltas computed on different baselines would not be a difference in importance, "
            "so the tested statistic is the rank within each stratum's own 16-type ordering."),
        "null": ("The component label is shuffled among donors within each fold, preserving both "
                 "strata's per-fold sizes."),
    }

    payload = {
        "estimand": (
            f"For each cohort-component stratum and each of the {len(MODELS)} independently trained "
            f"models, the residual-arm LOCO ordering over the {len(present)} present cell types, "
            f"re-scored on that stratum's donors with that stratum's own canonical R2, plus the "
            f"top-{args.k} and rank-1 counts across models in the schema of loco_top3_survival.json."),
        "k": args.k, "n_models": len(MODELS), "n_present_cell_types": int(present.size),
        "recorded_full_cohort_reference": {
            "artifact": str(SURVIVAL.relative_to(ROOT)),
            "top_k_counts": recorded["top_k_counts"], "rank1_counts": recorded["rank1_counts"],
            "chance_any_exact": recorded["chance_any_exact"],
        },
        "cohort_partition": part_meta,
        "strata": out_strata,
        "what_was_recomputed": (
            "Nothing was retrained and nothing was re-forwarded. The per-donor canonical and "
            "per-occlusion composite predictions in the five loco_rank_stability_predictions*.npz "
            "caches were re-scored on each stratum. The precondition is that the full-cohort "
            "ordering and every per-cell-type delta reproduce EXACTLY from those caches, which "
            "they do for all five models."),
        "not_measured_here": (
            "The occlusion is cohort-wide: zeroing a cell type zeroes it for every donor in the "
            "batch and the head attends across donors, so a DLPFC donor's occluded prediction is "
            "still influenced by the multiregion rows zeroed alongside it. A stratum-restricted "
            "OCCLUSION, which would isolate a donor's own row from that cross-donor pathway, is a "
            "separate measurement that needs new forwards from the same five checkpoints (no "
            "retraining). Also not measured: what a model trained only on one component would "
            "rank, which does need retraining."),
        "bounds": (
            f"Our LOCO is zero-out ablation at inference with NO refitting, which is partial "
            f"occlusion of a feature block and not the literature's leave-one-covariate-out. "
            f"Effect sizes are small: on the full cohort the deltas span about 0.004 on a "
            f"canonical R2 near 0.455. Report the ORDER with effect sizes beside it, never "
            f"per-item significance, which this design cannot support. The "
            f"chance figure {recorded['chance_any_exact']:.5f} carried by loco_top3_survival.json "
            f"assumes the five orderings are independent uniform permutations; they are not, and "
            f"it is a LOWER BOUND ON SURPRISE, NOT A P-VALUE. Strata differ in n, so every "
            f"stratum carries a null of random subsets matched to its exact per-fold counts; a "
            f"cell type leaving the top-3 is only informative against that null."),
        "provenance": {
            "prediction_caches": [f"loco_rank_stability_predictions{s}.npz" for s, _ in MODELS],
            "component_source": part_meta["source"],
            "n_draw": args.n_draw, "n_perm": args.n_perm, "seed": args.seed,
            "vectorised_tol": args.vectorised_tol,
        },
    }
    args.out.write_text(json.dumps(payload, indent=2))

    # ---------------- console report ----------------
    for sname, b in out_strata.items():
        if sname.startswith("_"):
            continue
        print(f"== {sname}  n={b['n_donors']}  per-fold {list(b['n_scored_per_fold'].values())}")
        cr = [v["mean"] for v in b["canonical_composite_r2"].values()]
        sh = [v["median"] for v in b[f"{FOCUS}_occlusion_prediction_shift"].values()]
        print(f"   canonical composite R2 per model: {', '.join(f'{v:+.4f}' for v in cr)}")
        print(f"   median |prediction shift| under {FOCUS} occlusion: "
              f"{', '.join(f'{v:.5f}' for v in sh)}")
        print(f"   {FOCUS}: top-3 in {b[f'{FOCUS}_top3_in']}/{len(MODELS)}, rank-1 in "
              f"{b[f'{FOCUS}_rank1_in']}/{len(MODELS)}, median rank {b[f'median_{FOCUS}_rank']:.1f}")
        surv = b["survivors_in_all_models"]
        print(f"   in the top-{args.k} of ALL models: {surv or 'none'}")
        rho = list(b["spearman_vs_full_cohort_ordering"].values())
        print(f"   Spearman vs that model's full-cohort ordering: "
              f"{', '.join(f'{r:+.3f}' for r in rho)}")
        if "power_matched_random_subset_null" in b:
            for label, nb in b["power_matched_random_subset_null"].items():
                print(f"     matched null {label:<26} rho median "
                      f"{nb['spearman_vs_full_ordering']['median']:+.3f}  "
                      f"P({FOCUS} top3) {nb[f'p_{FOCUS}_top3']:.3f}  "
                      f"P(rank1) {nb[f'p_{FOCUS}_rank1']:.3f}  "
                      f"add-one p for observed {nb['add_one_p_observed_below_matched_null']:.4g}")
        print()
    print(f"difference test, {FOCUS} rank in dlpfc_only minus multiregion_component_any_cells:")
    for label, v in out_strata["_difference_test"]["per_model"].items():
        print(f"   {label:<28} obs {v['observed_rank_difference']:+d}  "
              f"null mean {v['null_mean']:+.2f} sd {v['null_sd']:.2f}  p {v['p_perm_two_sided']:.4g}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
