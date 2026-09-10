"""Does the token arm gain in the folds where it actually attends to the blood?

WHY THIS EXISTS AS A FILE. The statistic it computes is the only thing either ante-mortem
architectural seam produced that is about MECHANISM rather than about whether an interval covers
zero, and until now it existed only as prose in the registry and in two results documents. A number
with no producer cannot be re-derived by a reader, cannot enter the manuscript's number ledger, and
cannot be checked when an input artifact changes.

WHAT IT READS, and it trains nothing. Per seed, `am_tokens_attention_mass_seed<S>.json` gives the
fraction of every cell type's softmax that each fold spends on the five blood tokens, and
`am_tokens_vs_shuffled_seed<S>.json` gives that fold's accuracy against the content-shuffled control
at the matched seed. Five folds by four seeds is twenty paired observations.

**WHY THE VALUES ARE RANK-CENTRED WITHIN SEED BEFORE POOLING.** The seeds differ in both means: arm
mass runs 0.0910 to 0.1563 across them and the deltas run -0.0090 to +0.0123. Pooling groups whose
centres differ has REVERSED a correlation's sign in this project before, so the raw and mean-centred
poolings are computed and reported beside the rank-centred one rather than hidden. On this statistic
the rank-centred pooled value is algebraically the mean of the four within-seed rank correlations.

**THE NULL PERMUTES FOLDS WITHIN SEED**, which holds each seed's five masses and five deltas and
destroys only their pairing. That is the exact conditional test for this statistic, and it treats the
effective unit as four seeds rather than twenty independent observations.

**THE FOLD-IDENTITY CONFOUND IS TESTED RATHER THAN ASSUMED.** If one fold were both the
highest-mass and the largest-gain fold at every seed, a shared fold effect would produce this
correlation with no per-fold relationship at all. The fold main effect is therefore removed from the
within-seed ranks and the statistic recomputed, against a null that permutes SEEDS within fold and so
preserves fold identity.

**TWO CHOICES HERE WERE NOT PRE-REGISTERED AND BOTH ARE REPORTED.** The pre-registration
(`am_tokens_preregistration.json`) fixes the OUTCOME, arm minus control dR2. It does not fix which of
the two pairwise attention operations supplies the mass, nor that the mass is the arm's rather than
the arm-minus-control difference. Both operations are computed here so the choice is visible.

**AND THE SEEDS WERE READ SEQUENTIALLY.** Seeds 42 and 21 ran first and their ten fold-seeds are
reported separately, because a p that moved after a data-dependent extension is not protected against
that extension. The two-seed value is printed beside the four-seed one for exactly that reason.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/score_token_attention_vs_gain.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

CANON = ROOT / "outputs/canonical"
SEEDS = (42, 21, 67, 2000)
OPS = ("hgt_from_ct", "ct_from_hgt")
N_PERM = 20_000
SEED = 0


def load(seed: int, op: str):
    """One seed's five per-fold masses and five per-fold deltas, in the same fold order."""
    am = json.loads((CANON / f"am_tokens_attention_mass_seed{seed}.json").read_text())
    sc = json.loads((CANON / f"am_tokens_vs_shuffled_seed{seed}.json").read_text())
    folds_am = [f["fold"] for f in am["per_fold"]]
    folds_sc = [f["fold"] for f in sc["per_fold"]]
    if folds_am != folds_sc:
        raise ValueError(f"seed {seed}: mass folds {folds_am} against score folds {folds_sc}; the "
                         "two artifacts must be paired fold by fold or the correlation is over "
                         "mismatched rows")
    mass = np.array([f[op]["mass_covered_mean"] for f in am["per_fold"]], float)
    delta = np.array([f["delta_r2"] for f in sc["per_fold"]], float)
    return mass, delta, folds_am


def rank_centre(v: np.ndarray) -> np.ndarray:
    r = stats.rankdata(v)
    return r - r.mean()


def pooled(masses, deltas, centre: str = "rank"):
    fn = {"rank": rank_centre,
          "raw": lambda v: v,
          "mean": lambda v: v - v.mean()}[centre]
    return (np.concatenate([fn(m) for m in masses]),
            np.concatenate([fn(d) for d in deltas]))


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def perm_p(masses, deltas, obs: float, n: int, seed: int) -> float:
    """Folds shuffled WITHIN seed, which is the pairing this statistic rests on."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        drawn = [d[rng.permutation(len(d))] for d in deltas]
        if abs(spearman(*pooled(masses, drawn))) >= abs(obs) - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def fold_effect_removed(masses, deltas):
    """The same statistic with each fold's mean rank subtracted, and a fold-preserving null.

    A shared fold effect, one fold being both highest-mass and largest-gain at every seed, would
    produce the pooled correlation with no per-fold relationship. Removing the fold main effect and
    permuting SEEDS within fold holds fold identity and asks whether anything survives it.
    """
    M = np.vstack([rank_centre(m) for m in masses])
    D = np.vstack([rank_centre(d) for d in deltas])
    M = M - M.mean(axis=0)
    D = D - D.mean(axis=0)
    obs = spearman(M.ravel(), D.ravel())
    rng = np.random.default_rng(SEED)
    hits = 0
    for _ in range(N_PERM):
        drawn = np.vstack([D[rng.permutation(D.shape[0]), j] for j in range(D.shape[1])]).T
        if abs(spearman(M.ravel(), drawn.ravel())) >= abs(obs) - 1e-12:
            hits += 1
    return obs, (hits + 1) / (N_PERM + 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--out", type=Path, default=CANON / "am_tokens_attention_vs_gain.json")
    args = ap.parse_args()

    report = {
        "what": ("whether the token arm's per-fold gain over its content-shuffled control tracks "
                 "how much attention that fold spends on the five blood tokens"),
        "why_rank_centred": ("the seeds differ in both means and pooling groups whose centres "
                             "differ has reversed a correlation's sign in this project before"),
        "the_null": ("folds permuted WITHIN seed, which holds each seed's five masses and five "
                     "deltas and destroys only their pairing, so the effective unit is four seeds"),
        "not_pre_registered": ("the pre-registration fixes the OUTCOME and not which pairwise "
                               "attention operation supplies the mass; both are reported"),
        "seeds_were_read_sequentially": ("42 and 21 ran first, so the ten-fold-seed value is "
                                         "reported beside the twenty and the p is not protected "
                                         "against the extension"),
        "n_perm": args.n_perm, "seed": SEED, "seeds": list(SEEDS), "operations": {},
    }

    for op in OPS:
        data = {s: load(s, op) for s in SEEDS}
        masses = [data[s][0] for s in SEEDS]
        deltas = [data[s][1] for s in SEEDS]
        obs = spearman(*pooled(masses, deltas))
        p = perm_p(masses, deltas, obs, args.n_perm, SEED)
        per_seed = [round(spearman(data[s][0], data[s][1]), 4) for s in SEEDS]
        two = [data[s] for s in SEEDS[:2]]
        obs2 = spearman(*pooled([t[0] for t in two], [t[1] for t in two]))
        p2 = perm_p([t[0] for t in two], [t[1] for t in two], obs2, args.n_perm, SEED)
        fe, fp = fold_effect_removed(masses, deltas)
        report["operations"][op] = {
            "n_fold_seeds": sum(len(d) for d in deltas),
            "rank_centred_pooled_spearman": round(obs, 4),
            "permutation_p": round(p, 4),
            "per_seed_spearman": dict(zip(map(str, SEEDS), per_seed)),
            "seeds_positive": int(sum(1 for v in per_seed if v > 0)),
            "first_two_seeds_only": {"n_fold_seeds": sum(len(t[1]) for t in two),
                                     "rank_centred_pooled_spearman": round(obs2, 4),
                                     "permutation_p": round(p2, 4)},
            "fold_effect_removed": {"rank_centred_pooled_spearman": round(fe, 4),
                                    "permutation_p_seeds_within_fold": round(fp, 4)},
            "pooled_without_rank_centring": {
                "raw": round(spearman(*pooled(masses, deltas, "raw")), 4),
                "mean_centred": round(spearman(*pooled(masses, deltas, "mean")), 4)},
        }
        o = report["operations"][op]
        print(f"{op}: rank-centred pooled rho {obs:+.4f}, permutation p {p:.4f}, "
              f"{o['seeds_positive']} of {len(SEEDS)} seeds positive {per_seed}")
        print(f"    first two seeds only: {obs2:+.4f} at p {p2:.4f}")
        print(f"    fold effect removed : {fe:+.4f} at p {fp:.4f} (seeds within fold)")
        print(f"    without rank-centring: raw {o['pooled_without_rank_centring']['raw']:+.4f}, "
              f"mean-centred {o['pooled_without_rank_centring']['mean_centred']:+.4f}\n")

    # The across-seed accuracy aggregate lives here too, because this is the only producer that
    # reads all four seeds' per-fold deltas. Its three interval constructions carry different
    # variance components and the half-widths differ by a factor of two, so the bound is quoted with
    # the construction that produced it and never as a settled figure.
    F = np.vstack([load(s, OPS[0])[1] for s in SEEDS])          # seeds x folds
    seed_means, fold_means, grand = F.mean(axis=1), F.mean(axis=0), F.mean()
    ns, nf = F.shape
    resid = F - seed_means[:, None] - fold_means[None, :] + grand
    ms_seed = nf * ((seed_means - grand) ** 2).sum() / (ns - 1)
    ms_fold = ns * ((fold_means - grand) ** 2).sum() / (nf - 1)
    ms_res = (resid ** 2).sum() / ((ns - 1) * (nf - 1))

    def interval(vals, df):
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        t = float(stats.t.ppf(0.975, df))
        return se, [round(float(np.mean(vals) - t * se), 4), round(float(np.mean(vals) + t * se), 4)]

    se_a, ci_a = interval(seed_means, ns - 1)
    se_b, ci_b = interval(fold_means, nf - 1)
    se_c = float(np.sqrt(max(ms_seed / (ns * nf) + ms_fold / (ns * nf), 0.0)))
    t_c = float(stats.t.ppf(0.975, ns - 1))
    ci_c = [round(float(grand) - t_c * se_c, 4), round(float(grand) + t_c * se_c, 4)]
    BAR = 0.4550
    report["accuracy_across_seeds"] = {
        "what": "arm minus content-shuffled control, dR2, per fold and per seed",
        "how_to_read": ("the relative column divides the interval's upper bound by the labelled "
                        "oracle ceiling; the three constructions carry different variance "
                        "components and the bound is quoted with the one that produced it"),
        "per_seed_mean": {str(s): round(float(v), 4) for s, v in zip(SEEDS, seed_means)},
        "four_seed_mean": round(float(grand), 4),
        "seeds_positive": int((seed_means > 0).sum()),
        "constructions": {
            "t3_on_the_four_seed_means": {
                "se": round(se_a, 4), "ci95": ci_a, "admits_relative": round(ci_a[1] / BAR, 4)},
            "t4_on_the_five_seed_averaged_fold_means": {
                "se": round(se_b, 4), "ci95": ci_b, "admits_relative": round(ci_b[1] / BAR, 4)},
            "two_way_seed_and_fold_components": {
                "se": round(se_c, 4), "ci95": ci_c, "admits_relative": round(ci_c[1] / BAR, 4),
                "ms_seed": round(float(ms_seed), 8), "ms_fold": round(float(ms_fold), 8),
                "ms_residual": round(float(ms_res), 8)}},
        "denominator": BAR,
    }
    a = report["accuracy_across_seeds"]
    print(f"four-seed mean dR2 {a['four_seed_mean']:+.4f}, {a['seeds_positive']} of 4 seeds positive")
    for k, v in a["constructions"].items():
        print(f"    {k:42s} {v['ci95']}  admits {v['admits_relative'] * 100:.2f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[WROTE] {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
