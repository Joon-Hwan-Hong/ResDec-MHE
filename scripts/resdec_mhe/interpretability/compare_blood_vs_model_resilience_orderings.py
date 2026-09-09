"""Does the tissue separate a BLOOD-defined resilience split the way it separates the model's own?

THE QUESTION. `run_distributional_resilience.py` and `run_de_resilience.py` split donors on a
`residual` column and characterise the two groups' pseudobulk. Point them at a score built from
serum instead of from the model and they answer which cell types and genes separate the donors that
BLOOD calls resilient. This reads the two orderings against each other.

THREE ARMS, one donor set, written by `build_blood_defined_resilience_score.py`: the blood
out-of-fold score, the deployed model residual, and the observed co-pathology resilience residual
that blood is predicting. The third arm separates the two ways blood and the model differ, the
modality and the estimand.

TWO ORDERINGS PER ARM. Cell types are ordered by the mean per-gene Wasserstein-1 distance between
the resilient and vulnerable expression distributions, which is the statistic the deployed producer
writes. Genes are ordered inside each cell type by the rank-biserial correlation between the two
groups, which is the effect size the deployed differential-expression producer reports. Both are
recomputed here and CHECKED against the producers' own artifacts before anything is read off them.

THE FLOOR IS OVERLAP MATCHED, and it has to be. Two splits of the same 253 donors share donors by
construction, and both statistics inherit the expression panel's abundance structure, so a pair of
meaningless splits already agrees. The null here draws pairs of splits carrying the SAME joint
contingency table as the observed pair, so it differs from the observed pair in one thing only:
whether the groups track a phenotype. An agreement is worth reading as the gap over that floor.

THE INTERVAL IS A DONOR BOOTSTRAP. Donors are resampled with replacement, both arms are re-split
inside the resample, both statistics are recomputed and the agreement is re-measured, so the
interval carries the sampling variability of the 253 donors the whole comparison rests on.

RUN: .venv/bin/python -u scripts/resdec_mhe/interpretability/compare_blood_vs_model_resilience_orderings.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.analysis.resilience_distributional import _vectorized_rank_biserial  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.utils.provenance import git_sha  # noqa: E402

BASE = ROOT / "outputs/canonical/blood_defined_resilience"
PRECOMPUTED = ROOT / "data/precomputed"
OUT = BASE / "ordering_agreement.json"

ARMS = {
    "blood": "blood_defined_residual_per_subject.csv",
    "model": "model_residual_same_donors.csv",
    "observed": "observed_resilience_residual_same_donors.csv",
    "blood_adj": "blood_defined_residual_yield_adjusted.csv",
    "model_adj": "model_residual_yield_adjusted.csv",
    "observed_adj": "observed_resilience_residual_yield_adjusted.csv",
}
# The adjusted family repeats the raw family exactly, so a difference between the two rows of a
# comparison is attributable to nuclei recovery and to nothing else.
PAIRS = [("blood", "model"), ("blood", "observed"), ("observed", "model"),
         ("blood_adj", "model_adj"), ("blood_adj", "observed_adj"), ("observed_adj", "model_adj")]
QUARTILE = 0.25
N_BOOT = 400
N_NULL = 400
SEED = 42

_PB: np.ndarray | None = None  # (n_donor, n_ct, n_gene), shared with forked workers


def quartile_split(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The producers' split rule verbatim: at or above the upper quartile, at or below the lower."""
    lo, hi = np.quantile(v, QUARTILE), np.quantile(v, 1 - QUARTILE)
    return np.flatnonzero(v >= hi), np.flatnonzero(v <= lo)


def balanced_split(v: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The top and bottom `k` by rank, used where a resample must keep the group sizes fixed."""
    order = np.argsort(v, kind="stable")
    return order[-k:], order[:k]


def ct_wasserstein(res: np.ndarray, vul: np.ndarray) -> np.ndarray:
    """Mean per-gene Wasserstein-1 per cell type, resilient against vulnerable.

    For two equal-sized samples with uniform weights the Wasserstein-1 distance is the mean absolute
    difference of the order statistics, which is what `scipy.stats.wasserstein_distance` computes and
    what lets this run vectorized across genes. `main` asserts the identity against the deployed
    producer's own artifact before any null or interval is drawn from it.
    """
    if len(res) != len(vul):
        raise ValueError(f"the vectorized distance needs equal groups, got {len(res)} and {len(vul)}")
    a = np.sort(_PB[res], axis=0)
    b = np.sort(_PB[vul], axis=0)
    return np.abs(a - b).mean(axis=0).mean(axis=1)


def ct_gene_rank_biserial(res: np.ndarray, vul: np.ndarray) -> np.ndarray:
    """Per-cell-type per-gene rank-biserial, the deployed differential-expression effect size."""
    n_ct = _PB.shape[1]
    return np.vstack([
        _vectorized_rank_biserial(_PB[res, ct, :], _PB[vul, ct, :])[None, :] for ct in range(n_ct)
    ])


def ct_gene_score_spearman(score: np.ndarray, panel: tuple | None = None) -> np.ndarray:
    """Per-(cell type, gene) Spearman of expression against the CONTINUOUS score, all donors.

    THE ESTIMAND THIS CHANGES. The quartile statistic asks how differently the top and bottom quarter
    express a gene, which spends half the donors to buy a clean contrast. This asks how a gene tracks
    the score across everyone, so all 253 enter and the answer is a monotone association rather than a
    group difference. The two are different questions about the same donors, which is why this runs
    beside the split arm instead of replacing it.

    A gene with no variation inside a cell type gets 0.0 rather than a NaN: its rank vector is
    constant, so it carries no association, and propagating a NaN would remove that gene from every
    downstream median instead of counting it as the null association it is.

    ``panel`` is the panel's centred ranks and their norms, which depend on the expression only. Six
    arms share one panel and a null draw leaves it untouched, so a caller in a loop computes it once
    and hands it in; ranking 37 million elements per arm per draw is the whole cost otherwise.
    """
    rs = stats.rankdata(score).astype(np.float64)
    rs -= rs.mean()
    rs_norm = np.sqrt((rs ** 2).sum())
    ranks, norms = panel_ranks() if panel is None else panel
    out = np.einsum("d,dcg->cg", rs, ranks)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = out / (rs_norm * norms)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


_NULL_PANEL: tuple[np.ndarray, np.ndarray] | None = None


def panel_ranks() -> tuple[np.ndarray, np.ndarray]:
    """The pseudobulk's donor-axis ranks, centred, with their norms."""
    ranks = stats.rankdata(_PB, axis=0).astype(np.float64)
    ranks -= ranks.mean(axis=0, keepdims=True)
    return ranks, np.sqrt((ranks ** 2).sum(axis=0))


def continuous_agreement(rho: dict[str, np.ndarray], keep_ct: np.ndarray) -> dict:
    """Cell-type and gene-level rank agreement between arms, from the continuous per-gene rho."""
    strength = {a: np.abs(v).mean(axis=1) for a, v in rho.items()}
    out = {}
    for a, b in PAIRS:
        gene = [spearman(rho[a][ct], rho[b][ct]) for ct in np.flatnonzero(keep_ct)]
        out[f"{a}_vs_{b}"] = {
            "celltype_spearman_present": spearman(strength[a][keep_ct], strength[b][keep_ct]),
            "celltype_spearman_all": spearman(strength[a], strength[b]),
            "gene_spearman_median_present": float(np.nanmedian(gene)),
            "gene_spearman_per_present_ct": [float(g) for g in gene],
        }
    return out


def _continuous_boot_draw(i: int, scores: dict[str, np.ndarray], keep_ct: np.ndarray) -> dict:
    """One donor resample, all arms drawn on the SAME donors so the pairing is preserved."""
    rng = np.random.default_rng(SEED + i)
    n = len(next(iter(scores.values())))
    idx = rng.integers(0, n, size=n)
    global _PB
    full = _PB
    try:
        _PB = full[idx]
        panel = panel_ranks()
        return continuous_agreement(
            {a: ct_gene_score_spearman(v[idx], panel) for a, v in scores.items()}, keep_ct,
        )
    finally:
        _PB = full


def _continuous_null_draw(i: int, scores: dict[str, np.ndarray], keep_ct: np.ndarray) -> dict:
    """The floor: each arm's score is permuted INDEPENDENTLY across donors.

    This holds the expression panel, every arm's own score marginal and the roster, and destroys the
    donor-to-score pairing in both arms at once. Two arms whose per-gene orderings agree only because
    the panel has its own structure will agree here too, which is what makes it a floor rather than a
    significance test.
    """
    global _NULL_PANEL
    rng = np.random.default_rng(SEED + 100_000 + i)
    if _NULL_PANEL is None:
        # A null draw permutes the SCORE and leaves the panel alone, so every draw in this worker
        # shares one ranking. The bootstrap path cannot use this because it resamples the panel.
        _NULL_PANEL = panel_ranks()
    panel = _NULL_PANEL
    return continuous_agreement(
        {a: ct_gene_score_spearman(rng.permutation(v), panel) for a, v in scores.items()}, keep_ct,
    )


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def agreement(splits: dict[str, tuple[np.ndarray, np.ndarray]], keep_ct: np.ndarray) -> dict:
    """Cell-type and gene-level rank agreement for every pair, from one set of splits."""
    w = {a: ct_wasserstein(*s) for a, s in splits.items()}
    rb = {a: ct_gene_rank_biserial(*s) for a, s in splits.items()}
    out = {}
    for a, b in PAIRS:
        gene = [spearman(rb[a][ct], rb[b][ct]) for ct in np.flatnonzero(keep_ct)]
        out[f"{a}_vs_{b}"] = {
            "celltype_spearman_present": spearman(w[a][keep_ct], w[b][keep_ct]),
            "celltype_spearman_all": spearman(w[a], w[b]),
            "gene_spearman_median_present": float(np.nanmedian(gene)),
            "gene_spearman_per_present_ct": [float(g) for g in gene],
        }
    return out


def _boot_draw(i: int, scores: dict[str, np.ndarray], keep_ct: np.ndarray, k: int) -> dict:
    rng = np.random.default_rng(SEED + i)
    idx = rng.integers(0, len(next(iter(scores.values()))), size=len(next(iter(scores.values()))))
    splits = {}
    for arm, v in scores.items():
        res, vul = balanced_split(v[idx], k)
        splits[arm] = (idx[res], idx[vul])
    return agreement(splits, keep_ct)


def _null_draw(i: int, table: np.ndarray, n: int, keep_ct: np.ndarray, pair: tuple[str, str]) -> dict:
    """One pair of splits carrying the observed pair's joint contingency table, donors at random."""
    rng = np.random.default_rng(SEED + 100_000 + i)
    perm = rng.permutation(n)
    groups_a = np.full(n, 2, dtype=int)
    groups_b = np.full(n, 2, dtype=int)
    cursor = 0
    for g in range(3):
        for h in range(3):
            take = int(table[g, h])
            block = perm[cursor:cursor + take]
            groups_a[block] = g
            groups_b[block] = h
            cursor += take
    splits = {
        pair[0]: (np.flatnonzero(groups_a == 0), np.flatnonzero(groups_a == 1)),
        pair[1]: (np.flatnonzero(groups_b == 0), np.flatnonzero(groups_b == 1)),
    }
    w = {a: ct_wasserstein(*s) for a, s in splits.items()}
    rb = {a: ct_gene_rank_biserial(*s) for a, s in splits.items()}
    gene = [spearman(rb[pair[0]][ct], rb[pair[1]][ct]) for ct in np.flatnonzero(keep_ct)]
    return {
        "celltype_spearman_present": spearman(w[pair[0]][keep_ct], w[pair[1]][keep_ct]),
        "gene_spearman_median_present": float(np.nanmedian(gene)),
    }


def separation(res: np.ndarray, vul: np.ndarray, keep_ct: np.ndarray) -> tuple[float, float]:
    """How strongly a split separates the tissue at all: mean effect size over present cell types.

    The rank agreement between two arms answers whether they order cell types alike, and at this
    donor count two arbitrary splits already order them alike, so it cannot say whether either
    split is read by the tissue. This one can. It is the mean |rank-biserial| over every gene of
    every present cell type, and the mean per-gene Wasserstein-1 over the same, each read against
    random balanced splits of the SAME donors.
    """
    rb = ct_gene_rank_biserial(res, vul)
    w = ct_wasserstein(res, vul)
    return float(np.abs(rb[keep_ct]).mean()), float(w[keep_ct].mean())


def _separation_null_draw(i: int, n: int, k: int, keep_ct: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED + 200_000 + i)
    perm = rng.permutation(n)
    return separation(perm[:k], perm[k:2 * k], keep_ct)


def _interval(values: list[float]) -> dict:
    v = np.array([x for x in values if np.isfinite(x)])
    return {"n_draws": int(v.size), "mean": round(float(v.mean()), 4),
            "ci_lo_2p5": round(float(np.quantile(v, 0.025)), 4),
            "ci_hi_97p5": round(float(np.quantile(v, 0.975)), 4)}


def main(args: argparse.Namespace) -> None:
    global _PB
    frames = {a: pd.read_csv(BASE / f) for a, f in ARMS.items()}
    ids = frames["blood"]["ROSMAP_IndividualID"].astype(str).tolist()
    for a, df in frames.items():
        if df["ROSMAP_IndividualID"].astype(str).tolist() != ids:
            raise RuntimeError(f"arm {a} carries a different donor order; the arms must be aligned")
    n = len(ids)
    scores = {a: frames[a]["residual"].to_numpy(float) for a in ARMS}
    print(f"three arms over the same {n} donors")

    _PB = load_pseudobulk_matrix(PRECOMPUTED, ids, log_every=0)
    counts = load_pseudobulk_matrix(PRECOMPUTED, ids, field="cell_counts", log_every=0)
    median_cells = np.median(counts, axis=0)
    keep_ct = median_cells > 0
    n_ct = _PB.shape[1]
    print(f"pseudobulk {_PB.shape}; {int(keep_ct.sum())} of {n_ct} cell types have a positive "
          f"median cell count across these donors, {int((~keep_ct).sum())} sit at median zero")
    if not np.isfinite(_PB).all():
        raise RuntimeError("the vectorized statistics assume a finite panel; this one is not")

    if args.arm == "continuous":
        run_continuous(scores, keep_ct, n_ct, median_cells, ids, args.workers)
        return

    splits = {a: quartile_split(scores[a]) for a in ARMS}
    for a, (res, vul) in splits.items():
        print(f"  {a:9s}: {len(res)} resilient / {len(vul)} vulnerable")
    sizes = {len(s[0]) for s in splits.values()} | {len(s[1]) for s in splits.values()}
    if len(sizes) != 1:
        raise RuntimeError(f"the arms split into different group sizes {sizes}; the vectorized "
                           f"distance and the overlap-matched null both assume one size")
    k = sizes.pop()

    # The recomputed statistic must BE the producers'. Checked against each arm's own artifact.
    for a in ARMS:
        art = json.loads((BASE / a / "distributional_resilience"
                          / "wasserstein_per_celltype_pseudobulk.json").read_text())
        theirs = np.array([r["wasserstein_per_gene_mean"] for r in art["per_cell_type"]])
        mine = ct_wasserstein(*splits[a])
        gap = float(np.nanmax(np.abs(theirs - mine)))
        if not (gap < 1e-6):
            raise RuntimeError(f"arm {a}: the vectorized Wasserstein departs from the producer's by "
                               f"{gap:.3e}; the null would then be drawn from a different statistic")
        print(f"  {a:9s}: recomputed Wasserstein matches the producer to {gap:.2e}")
    for a in ARMS:
        de = pd.read_csv(BASE / a / "de_resilient_vs_vulnerable" / "CT_00_de.csv")
        mine = ct_gene_rank_biserial(*splits[a])[0]
        gap = float(np.nanmax(np.abs(de["rank_biserial"].to_numpy(float) - mine)))
        if not (gap < 1e-6):
            raise RuntimeError(f"arm {a}: the vectorized rank-biserial departs from the producer's "
                               f"by {gap:.3e}")
        print(f"  {a:9s}: recomputed rank-biserial matches the producer to {gap:.2e}")

    w_obs = {a: ct_wasserstein(*splits[a]) for a in ARMS}
    observed = agreement(splits, keep_ct)
    for key, v in observed.items():
        print(f"{key:20s} cell types rho {v['celltype_spearman_present']:+.4f} on the "
              f"{int(keep_ct.sum())} present ({v['celltype_spearman_all']:+.4f} on all {n_ct}); "
              f"genes median rho {v['gene_spearman_median_present']:+.4f}")

    with Pool(8) as pool:
        sep_null = pool.map(partial(_separation_null_draw, n=n, k=k, keep_ct=keep_ct), range(N_NULL))
        boots = pool.map(partial(_boot_draw, scores=scores, keep_ct=keep_ct, k=k), range(N_BOOT))
        nulls = {}
        for a, b in PAIRS:
            ga = np.full(n, 2, dtype=int); ga[splits[a][0]] = 0; ga[splits[a][1]] = 1
            gb = np.full(n, 2, dtype=int); gb[splits[b][0]] = 0; gb[splits[b][1]] = 1
            table = np.array([[int(((ga == g) & (gb == h)).sum()) for h in range(3)] for g in range(3)])
            nulls[f"{a}_vs_{b}"] = (table, pool.map(
                partial(_null_draw, table=table, n=n, keep_ct=keep_ct, pair=(a, b)), range(N_NULL)))

    payload = {
        "what": "rank agreement between the cell-type and gene orderings that separate a "
                "blood-defined, a model-defined and an observed resilience split of the same donors",
        "n_donors": n,
        "n_resilient": k, "n_vulnerable": k, "quartile_fraction": QUARTILE,
        "n_cell_types": int(n_ct),
        "n_cell_types_present": int(keep_ct.sum()),
        "cell_types_present": [CELL_TYPE_ORDER[i] for i in np.flatnonzero(keep_ct)],
        "cell_types_median_zero": [CELL_TYPE_ORDER[i] for i in np.flatnonzero(~keep_ct)],
        "n_genes": int(_PB.shape[2]),
        "celltype_statistic": "mean per-gene Wasserstein-1, resilient against vulnerable",
        "gene_statistic": "rank-biserial correlation, resilient against vulnerable, inside a cell type",
        "celltype_wasserstein_per_arm": {
            CELL_TYPE_ORDER[i]: {
                "present": bool(keep_ct[i]), "median_cells": float(median_cells[i]),
                **{a: round(float(w_obs[a][i]), 5) for a in ARMS},
            } for i in range(n_ct)
        },
        "separation_vs_random_split": {},
        "pairs": {},
        "git_commit": git_sha(ROOT),
    }

    rb_null = np.array([s[0] for s in sep_null])
    w_null = np.array([s[1] for s in sep_null])
    print(f"\nseparation against {N_NULL} random balanced splits of the same {n} donors")
    for a in ARMS:
        rb_obs, w_obs_a = separation(*splits[a], keep_ct)
        entry = {}
        for label, obs, null in (("mean_abs_rank_biserial", rb_obs, rb_null),
                                 ("mean_wasserstein1", w_obs_a, w_null)):
            entry[label] = {
                "observed": round(obs, 5),
                "null_mean": round(float(null.mean()), 5),
                "null_sd": round(float(null.std(ddof=1)), 5),
                "null_ci_2p5_97p5": [round(float(np.quantile(null, 0.025)), 5),
                                     round(float(np.quantile(null, 0.975)), 5)],
                "z_over_null": round(float((obs - null.mean()) / null.std(ddof=1)), 2),
                "null_draws_at_or_above": int((null >= obs).sum()),
                "n_draws": int(null.size),
            }
        payload["separation_vs_random_split"][a] = entry
        e, f = entry["mean_abs_rank_biserial"], entry["mean_wasserstein1"]
        print(f"  {a:13s} mean |rank-biserial| {e['observed']:.5f} vs null {e['null_mean']:.5f} "
              f"(z {e['z_over_null']:+.2f}, {e['null_draws_at_or_above']}/{N_NULL} at or above) | "
              f"mean W1 {f['observed']:.5f} vs null {f['null_mean']:.5f} (z {f['z_over_null']:+.2f}, "
              f"{f['null_draws_at_or_above']}/{N_NULL} at or above)")
    for key, v in observed.items():
        table, null = nulls[key]
        ct_null = [d["celltype_spearman_present"] for d in null]
        gene_null = [d["gene_spearman_median_present"] for d in null]
        ct_boot = [d[key]["celltype_spearman_present"] for d in boots]
        gene_boot = [d[key]["gene_spearman_median_present"] for d in boots]
        ct_i, gene_i = _interval(ct_null), _interval(gene_null)
        payload["pairs"][key] = {
            "celltype_spearman_present": round(v["celltype_spearman_present"], 4),
            "celltype_spearman_all_31": round(v["celltype_spearman_all"], 4),
            "celltype_bootstrap": _interval(ct_boot),
            "celltype_overlap_matched_null": ct_i,
            "celltype_gap_over_null": round(v["celltype_spearman_present"] - ct_i["mean"], 4),
            "celltype_null_exceedances": int(sum(x >= v["celltype_spearman_present"] for x in ct_null)),
            "gene_spearman_median_present": round(v["gene_spearman_median_present"], 4),
            "gene_spearman_per_present_ct": [round(g, 4) for g in v["gene_spearman_per_present_ct"]],
            "gene_bootstrap": _interval(gene_boot),
            "gene_overlap_matched_null": gene_i,
            "gene_gap_over_null": round(v["gene_spearman_median_present"] - gene_i["mean"], 4),
            "gene_null_exceedances": int(sum(x >= v["gene_spearman_median_present"] for x in gene_null)),
            "joint_group_table_resilient_vulnerable_middle": table.tolist(),
        }
        p = payload["pairs"][key]
        print(f"\n{key}")
        print(f"  cell types  rho {p['celltype_spearman_present']:+.4f}  bootstrap "
              f"[{p['celltype_bootstrap']['ci_lo_2p5']:+.4f}, {p['celltype_bootstrap']['ci_hi_97p5']:+.4f}]"
              f"  overlap-matched null {ct_i['mean']:+.4f} "
              f"[{ct_i['ci_lo_2p5']:+.4f}, {ct_i['ci_hi_97p5']:+.4f}]"
              f"  gap {p['celltype_gap_over_null']:+.4f}  null draws at or above observed "
              f"{p['celltype_null_exceedances']}/{N_NULL}")
        print(f"  genes       rho {p['gene_spearman_median_present']:+.4f}  bootstrap "
              f"[{p['gene_bootstrap']['ci_lo_2p5']:+.4f}, {p['gene_bootstrap']['ci_hi_97p5']:+.4f}]"
              f"  overlap-matched null {gene_i['mean']:+.4f} "
              f"[{gene_i['ci_lo_2p5']:+.4f}, {gene_i['ci_hi_97p5']:+.4f}]"
              f"  gap {p['gene_gap_over_null']:+.4f}  null draws at or above observed "
              f"{p['gene_null_exceedances']}/{N_NULL}")

    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")

    if args.arm == "both":
        run_continuous(scores, keep_ct, n_ct, median_cells, ids, args.workers)


def run_continuous(scores: dict[str, np.ndarray], keep_ct: np.ndarray, n_ct: int,
                   median_cells: np.ndarray, ids: list[str], workers: int) -> None:
    """The same comparison on the CONTINUOUS score, spending every donor instead of half.

    Written beside the quartile arm rather than in place of it: a group difference and a monotone
    association are different questions, and the split arm is the one the deployed producers
    compute. What this buys is power, since the quartile arm discards 127 of 253 donors and its
    positive control sits at z +1.14.
    """
    n = len(ids)
    rho = {a: ct_gene_score_spearman(v) for a, v in scores.items()}
    observed = continuous_agreement(rho, keep_ct)
    strength = {a: np.abs(v).mean(axis=1) for a, v in rho.items()}
    print(f"\ncontinuous arm: per-(cell type, gene) Spearman against the score over all {n} donors")
    for a in ARMS:
        present = strength[a][keep_ct]
        print(f"  {a:9s}: mean |rho| over present cell types {present.mean():.5f}, "
              f"strongest {CELL_TYPE_ORDER[int(np.flatnonzero(keep_ct)[present.argmax()])]}")

    with Pool(workers) as pool:
        boots = pool.map(partial(_continuous_boot_draw, scores=scores, keep_ct=keep_ct),
                         range(N_BOOT))
        nulls = pool.map(partial(_continuous_null_draw, scores=scores, keep_ct=keep_ct),
                         range(N_NULL))

    payload = {
        "what": "the same blood-versus-model ordering agreement, taken against the CONTINUOUS "
                "resilience score over every donor rather than a quartile split",
        "estimand": "per-(cell type, gene) Spearman of pseudobulk expression against the arm's "
                    "score; arms are compared by the rank agreement of those per-gene vectors "
                    "inside each present cell type, and at the cell-type level by each type's "
                    "mean |rho|",
        "why_beside_the_split_arm": "a group difference and a monotone association are different "
                                    "questions about the same donors; the split arm discards 127 "
                                    "of 253 and its positive control sits at z +1.14",
        "floor": "each arm's score permuted INDEPENDENTLY across donors, which holds the expression "
                 "panel, every score's own marginal and the roster, and destroys only the "
                 "donor-to-score pairing",
        "n_donors": n, "n_cell_types": int(n_ct), "n_cell_types_present": int(keep_ct.sum()),
        "n_genes": int(_PB.shape[2]), "n_boot": N_BOOT, "n_null": N_NULL, "seed": SEED,
        "celltype_strength_per_arm": {
            CELL_TYPE_ORDER[i]: {
                "present": bool(keep_ct[i]), "median_cells": float(median_cells[i]),
                **{a: round(float(strength[a][i]), 5) for a in ARMS},
            } for i in range(n_ct)
        },
        "pairs": {},
        "git_commit": git_sha(ROOT),
    }
    for key, v in observed.items():
        ct_null = [d[key]["celltype_spearman_present"] for d in nulls]
        gene_null = [d[key]["gene_spearman_median_present"] for d in nulls]
        ct_i, gene_i = _interval(ct_null), _interval(gene_null)
        payload["pairs"][key] = {
            "celltype_spearman_present": round(v["celltype_spearman_present"], 4),
            "celltype_spearman_all_31": round(v["celltype_spearman_all"], 4),
            "celltype_bootstrap": _interval(
                [d[key]["celltype_spearman_present"] for d in boots]),
            "celltype_permuted_score_floor": ct_i,
            "celltype_gap_over_floor": round(v["celltype_spearman_present"] - ct_i["mean"], 4),
            "celltype_floor_exceedances": int(
                sum(x >= v["celltype_spearman_present"] for x in ct_null)),
            "gene_spearman_median_present": round(v["gene_spearman_median_present"], 4),
            "gene_spearman_per_present_ct": [
                round(g, 4) for g in v["gene_spearman_per_present_ct"]],
            "gene_bootstrap": _interval(
                [d[key]["gene_spearman_median_present"] for d in boots]),
            "gene_permuted_score_floor": gene_i,
            "gene_gap_over_floor": round(v["gene_spearman_median_present"] - gene_i["mean"], 4),
            "gene_floor_exceedances": int(
                sum(x >= v["gene_spearman_median_present"] for x in gene_null)),
        }
        q = payload["pairs"][key]
        print(f"\n{key}")
        print(f"  cell types  rho {q['celltype_spearman_present']:+.4f}  bootstrap "
              f"[{q['celltype_bootstrap']['ci_lo_2p5']:+.4f}, "
              f"{q['celltype_bootstrap']['ci_hi_97p5']:+.4f}]  permuted-score floor "
              f"{ct_i['mean']:+.4f} [{ct_i['ci_lo_2p5']:+.4f}, {ct_i['ci_hi_97p5']:+.4f}]  gap "
              f"{q['celltype_gap_over_floor']:+.4f}  floor draws at or above "
              f"{q['celltype_floor_exceedances']}/{N_NULL}")
        print(f"  genes       rho {q['gene_spearman_median_present']:+.4f}  bootstrap "
              f"[{q['gene_bootstrap']['ci_lo_2p5']:+.4f}, "
              f"{q['gene_bootstrap']['ci_hi_97p5']:+.4f}]  permuted-score floor "
              f"{gene_i['mean']:+.4f} [{gene_i['ci_lo_2p5']:+.4f}, {gene_i['ci_hi_97p5']:+.4f}]  "
              f"gap {q['gene_gap_over_floor']:+.4f}  floor draws at or above "
              f"{q['gene_floor_exceedances']}/{N_NULL}")

    # ONE ROUTE OR TWO, at the gene layer and paired inside each draw. If blood and the model are two
    # noisy readings of the SAME thing, and the observed residual is that thing, then blood-versus-
    # model is the PRODUCT of the two agreements that pass through it. The three terms come from ONE
    # resample, so the donors' own sampling variance cancels in the difference; reading three
    # separately drawn intervals against each other would not.
    payload["one_route_through_observed"] = {}
    for a, mid, b in (("blood", "observed", "model"),
                      ("blood_adj", "observed_adj", "model_adj")):
        direct, via = f"{a}_vs_{b}", (f"{a}_vs_{mid}", f"{mid}_vs_{b}")
        g = "gene_spearman_median_present"
        obs = observed[direct][g]
        pred = observed[via[0]][g] * observed[via[1]][g]
        gaps = np.array([d[direct][g] - d[via[0]][g] * d[via[1]][g] for d in boots])
        gaps = gaps[np.isfinite(gaps)]
        payload["one_route_through_observed"][direct] = {
            "observed": round(float(obs), 4),
            "one_route_prediction": round(float(pred), 4),
            "components": {via[0]: round(float(observed[via[0]][g]), 4),
                           via[1]: round(float(observed[via[1]][g]), 4)},
            "gap": round(float(obs - pred), 4),
            "gap_ci95": [round(float(np.percentile(gaps, 2.5)), 4),
                         round(float(np.percentile(gaps, 97.5)), 4)],
            "n_boot_usable": int(gaps.size),
            "reading": ("a gap whose interval covers zero means the gene layer cannot separate one "
                        "shared route from two at this n; it does not affirm one route"),
        }
        q = payload["one_route_through_observed"][direct]
        print(f"\nONE ROUTE OR TWO, {direct}: observed {q['observed']:+.4f}, one route through "
              f"{mid} predicts {q['one_route_prediction']:+.4f}, gap {q['gap']:+.4f} "
              f"CI {q['gap_ci95']} over {q['n_boot_usable']} draws")

    out = BASE / "ordering_agreement_continuous.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[WROTE] {out.relative_to(ROOT)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--arm", choices=("split", "continuous", "both"), default="split",
        help=(
            "Which estimand to run. 'split' is the deployed quartile contrast and the default, so "
            "a bare invocation reproduces the existing artifact. 'continuous' takes a per-gene "
            "Spearman against the score over every donor and writes its own file."
        ),
    )
    p.add_argument("--workers", type=int, default=8,
                   help="Pool size for the bootstrap and floor draws.")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
