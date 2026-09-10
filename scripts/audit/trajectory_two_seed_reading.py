"""The trajectory arm across BOTH training seeds, beside its lag-permutation floor.

WHY A SECOND SEED IS THE THING THAT SEPARATES THE SUPERVISION FROM THE DRAW. One seed gives one
arm-to-floor gap, and a gap of that size at 516 donors can be a property of where one optimisation
landed rather than of what the per-visit loss supervises. Two seeds trained on the same targets,
the same folds and the same cached bases differ ONLY in the training draw, so what the two seeds
agree about is what the supervision carries and what they disagree about is the draw. The decline
arm this must be read beside is quoted across its two seeds the same way
(`scripts/resdec_mhe/resilience_ops/score_decline_arm_two_seeds.py`): per-seed per-fold values, the
count of positive fold-seed runs out of ten, and correlations combined through Fisher's z.

WHAT THIS ADDS OVER RUNNING THE GAP PRODUCER TWICE.

  * **The paired two-seed gap.** Both seeds score the SAME donors, so their gaps are not two
    independent estimates. One bootstrap draw resamples donors within fold ONCE and recomputes all
    four quantities (arm and floor at each seed) on that draw, so the two-seed interval respects
    the pairing instead of assuming it away.
  * **The cross-seed agreement of the per-donor outputs**, which is a different question from the
    gap: the gap asks whether the supervision beat a scrambled control, and this asks whether two
    draws of the same supervision ordered the donors the same way.
  * **The head's own contribution, separated from the shared base.** Both seeds and both arms
    compose the rate as ``base + head`` over the SAME cached tabular base, so a raw cross-seed rate
    correlation is inflated by a route both sides share. This project has already recorded reading
    a shared route as independence, and the arithmetic that catches it is the PRODUCT: if the base
    were the only thing the two seeds shared, their agreement would be about
    ``corr(rate_42, base) * corr(rate_21, base)``. Both that product and the base-free agreement of
    ``rate - base`` are reported beside the raw value.
  * **The floor as the control for the agreement itself.** The floor arms share the same base and
    the same cohort and carry no trajectory information, so their cross-seed agreement is what
    agreement looks like with the supervision removed. An arm agreement read without it would credit
    the supervision with whatever the base and the architecture already fix.

EVERY NUMBER IS PER FOLD BEFORE IT IS AGGREGATED, and the per-fold values are written out beside
each aggregate. A folds-up count alone hides a mean carried by one fold.

SCORING IS WITHIN FOLD because both pathology designs are refit per fold; the fold-mean is the
reading and the bootstrap resamples donors within fold. That is the same rule the single-seed gap
producer states and it is inherited here by importing its scoring functions rather than by writing
a second implementation of them.

RUN, after both seeds' readouts have re-inferred at each rule's epoch:
    ./py scripts/audit/trajectory_two_seed_reading.py --rule within_donor_r2
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[2]

# The single-seed gap producer is the pre-registered instrument. Its loaders and its two scorers are
# imported rather than reimplemented, so a two-seed number and a one-seed number cannot drift apart.
_spec = importlib.util.spec_from_file_location(
    "trajectory_floor_gap", Path(__file__).with_name("trajectory_floor_gap.py")
)
_gap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gap)

REFERENCE_POINTS = _gap.REFERENCE_POINTS

ARM_ROOT = _ROOT / "outputs/canonical/cogn_residual/trajectory_copath_all"
FLOOR_ROOT = _ROOT / "outputs/canonical/cogn_residual/trajectory_copath_all_lagfloor"
VISIT_CACHE = ARM_ROOT / "visit_cache"
RATE_BASE = ARM_ROOT / "rate_stacked_cache"
# The LEVEL base, which the deployed arm uses too. `_tabpfn_val_batch` reads `y_tabpfn` for
# `val_subject_ids` out of this directory, so the level output is `y_tabpfn + head` exactly as the
# rate output is `y_tabpfn(rate cache) + head`. Both bases are shared by all four runs.
LEVEL_BASE = _ROOT / "outputs/canonical/cogn_residual/copath_all/stacked_cache"


def _fisher_z(rs) -> float:
    rs = [float(r) for r in rs if np.isfinite(r)]
    if not rs:
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999)))))


def _base(base_dir: Path, n_folds: int) -> dict[str, float]:
    """The cached tabular base for each donor, from the fold that held them out.

    This is the exact quantity the module adds to the head's output, for either output: both
    `_load_rate_base_caches` and `_load_tabpfn_caches` read `y_tabpfn` for `val_subject_ids` out of
    their own directory. Subtracting it recovers what training itself contributed.
    """
    out: dict[str, float] = {}
    for f in range(n_folds):
        z = np.load(base_dir / f"tabpfn_outer_fold{f}.npz", allow_pickle=True)
        for sid, v in zip(z["val_subject_ids"], z["y_tabpfn"]):
            out.setdefault(str(sid), float(v))
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _composition(pred, base, by_fold, which: int) -> dict:
    """How much of one output is its cached base and how much the trained head put there.

    WHY THIS BELONGS BESIDE EVERY GAP. Both outputs are ``base + head`` and the epoch is chosen post
    hoc from twenty saved epochs, so a rule can select an epoch at which the head has barely moved.
    A gap of about zero then means the two arms agree because neither one has trained, which is a
    different statement from the supervision adding nothing, and the two are told apart by the size
    of the head beside the base rather than by the gap.
    """
    per = []
    for f, ids in by_fold.items():
        y = np.array([pred[s][which] for s in ids], float)
        b = np.array([base[s] for s in ids], float)
        h = y - b
        per.append({"fold": f, "n": len(ids),
                    "sd_base": round(float(b.std()), 4),
                    "sd_head": round(float(h.std()), 4),
                    "sd_head_over_sd_base": round(float(h.std() / b.std()), 4) if b.std() > 0 else None,
                    "output_vs_base_pearson": round(_pearson(y, b), 4)})
    return {
        "per_fold": per,
        "mean_sd_head_over_sd_base": round(
            float(np.mean([r["sd_head_over_sd_base"] for r in per])), 4),
        "fisher_z_output_vs_base_pearson": round(
            _fisher_z([r["output_vs_base_pearson"] for r in per]), 4),
        "how_to_read_it": "a head whose spread is a small fraction of the base's, and an output "
                          "correlating with its base at near 1, is an output that is mostly the "
                          "cached tabular prediction at the epoch the rule selected",
    }


def _agreement(pred_a, pred_b, base, by_fold, which: int) -> dict:
    """Cross-seed agreement of one output, per fold, raw and with the shared base removed.

    ``which`` indexes the tuple the gap producer's loader returns: 0 is the level, 1 is the rate.
    """
    per = []
    for f, ids in by_fold.items():
        x = np.array([pred_a[s][which] for s in ids], float)
        y = np.array([pred_b[s][which] for s in ids], float)
        row = {"fold": f, "n": len(ids),
               "pearson": round(_pearson(x, y), 4),
               "spearman": round(float(spearmanr(x, y).correlation), 4)}
        if base is not None:
            b = np.array([base[s] for s in ids], float)
            row["pearson_base_free"] = round(_pearson(x - b, y - b), 4)
            row["seed_a_vs_base"] = round(_pearson(x, b), 4)
            row["seed_b_vs_base"] = round(_pearson(y, b), 4)
            row["product_if_the_base_were_the_only_shared_route"] = round(
                row["seed_a_vs_base"] * row["seed_b_vs_base"], 4)
        per.append(row)
    out = {
        "per_fold": per,
        "fisher_z_pearson": round(_fisher_z([r["pearson"] for r in per]), 4),
        "fisher_z_spearman": round(_fisher_z([r["spearman"] for r in per]), 4),
    }
    if base is not None:
        out["fisher_z_pearson_base_free"] = round(
            _fisher_z([r["pearson_base_free"] for r in per]), 4)
        out["fisher_z_product_if_the_base_were_the_only_shared_route"] = round(
            _fisher_z([r["product_if_the_base_were_the_only_shared_route"] for r in per]), 4)
        out["how_to_read_the_product"] = (
            "if the cached base were the only route the two seeds shared, their agreement would be "
            "about the product of each seed's own correlation with the base. An observed agreement "
            "near that product is what one shared route predicts and is not evidence that the two "
            "draws found the same thing; the base-free value is the one that answers that."
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rule", choices=["within_donor_r2", "pearson_rate"], required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=[42, 21])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    npz = f"val_predictions_{args.rule}.npz"
    sa, sb = args.seeds
    arm = {s: _gap._load_arm(ARM_ROOT / f"p5_seed{s}", args.n_folds, npz) for s in (sa, sb)}
    floor = {s: _gap._load_arm(FLOOR_ROOT / f"p5_seed{s}", args.n_folds, npz) for s in (sa, sb)}
    fold_of = _gap._fold_of(arm[sa])
    visits = _gap._visits(VISIT_CACHE, args.n_folds, fold_of)
    rate_target = _gap._rate_targets(VISIT_CACHE, args.n_folds, fold_of)
    base = _base(RATE_BASE, args.n_folds)
    base_level = _base(LEVEL_BASE, args.n_folds)

    ids = sorted(set(arm[sa]) & set(arm[sb]) & set(floor[sa]) & set(floor[sb]) & set(visits))
    by_fold = {f: [s for s in ids if arm[sa][s][2] == f] for f in range(args.n_folds)}
    by_fold = {f: v for f, v in by_fold.items() if len(v) >= 5}
    # The fold a donor sits in is a property of the split, so it must be the same at both seeds; a
    # mismatch would mean the two seeds are not scoring the same held-out donors and every paired
    # number below would be comparing different people.
    mismatched = [s for s in ids if len({arm[sa][s][2], arm[sb][s][2],
                                         floor[sa][s][2], floor[sb][s][2]}) != 1]
    if mismatched:
        raise SystemExit(
            f"{len(mismatched)} donors sit in different folds across the four runs, e.g. "
            f"{mismatched[:3]}; the runs are not on the same splits and nothing here is paired"
        )

    def fold_mean(sets, which):
        return float(np.mean([_gap._score(v, which, visits) for v in sets.values()]))

    def fold_mean_corr(sets, which):
        return _fisher_z([_gap._rate_corr(v, which, rate_target) for v in sets.values()])

    point = {
        "arm": {s: fold_mean(by_fold, arm[s]) for s in (sa, sb)},
        "floor": {s: fold_mean(by_fold, floor[s]) for s in (sa, sb)},
    }
    point_corr = {
        "arm": {s: fold_mean_corr(by_fold, arm[s]) for s in (sa, sb)},
        "floor": {s: fold_mean_corr(by_fold, floor[s]) for s in (sa, sb)},
    }

    rng = np.random.default_rng(args.seed)
    boot = {k: {s: [] for s in (sa, sb)} for k in ("arm", "floor")}
    boot_c = {k: {s: [] for s in (sa, sb)} for k in ("arm", "floor")}
    for _ in range(args.n_boot):
        draw = {f: [v[j] for j in rng.choice(len(v), size=len(v), replace=True)]
                for f, v in by_fold.items()}
        for s in (sa, sb):
            boot["arm"][s].append(fold_mean(draw, arm[s]))
            boot["floor"][s].append(fold_mean(draw, floor[s]))
            boot_c["arm"][s].append(fold_mean_corr(draw, arm[s]))
            boot_c["floor"][s].append(fold_mean_corr(draw, floor[s]))
    boot = {k: {s: np.array(v, float) for s, v in d.items()} for k, d in boot.items()}
    boot_c = {k: {s: np.array(v, float) for s, v in d.items()} for k, d in boot_c.items()}

    def block(pt, bt, label) -> dict:
        per_seed = {}
        for s in (sa, sb):
            g = bt["arm"][s] - bt["floor"][s]
            lo, hi = np.percentile(g, [2.5, 97.5])
            se = float(g.std(ddof=1))
            est = pt["arm"][s] - pt["floor"][s]
            per_seed[str(s)] = {
                "arm": round(pt["arm"][s], 4),
                "arm_bootstrap_se": round(float(bt["arm"][s].std(ddof=1)), 4),
                "floor": round(pt["floor"][s], 4),
                "floor_bootstrap_se": round(float(bt["floor"][s].std(ddof=1)), 4),
                "gap": round(est, 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "bootstrap_se": round(se, 4),
                "separation_in_se_units": round(est / se, 2) if se > 0 else None,
                "excludes_zero": bool(lo > 0 or hi < 0),
            }
        # The two seeds score the SAME donors, so one draw feeds both and the mean gap is paired.
        gboth = 0.5 * ((bt["arm"][sa] - bt["floor"][sa]) + (bt["arm"][sb] - bt["floor"][sb]))
        lo, hi = np.percentile(gboth, [2.5, 97.5])
        se = float(gboth.std(ddof=1))
        est = 0.5 * ((pt["arm"][sa] - pt["floor"][sa]) + (pt["arm"][sb] - pt["floor"][sb]))
        # How far apart the two seeds' own gaps are, in SE units of their difference, which is the
        # question "do the seeds agree" asked of the gap itself rather than of the outputs.
        dboth = (bt["arm"][sa] - bt["floor"][sa]) - (bt["arm"][sb] - bt["floor"][sb])
        d_est = (pt["arm"][sa] - pt["floor"][sa]) - (pt["arm"][sb] - pt["floor"][sb])
        d_se = float(dboth.std(ddof=1))
        d_lo, d_hi = np.percentile(dboth, [2.5, 97.5])
        return {
            "what": label,
            "per_seed": per_seed,
            "two_seed_mean_gap": {
                "estimate": round(est, 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "bootstrap_se": round(se, 4),
                "separation_in_se_units": round(est / se, 2) if se > 0 else None,
                "excludes_zero": bool(lo > 0 or hi < 0),
                "pairing": "one bootstrap draw resamples donors within fold once and recomputes "
                           "all four quantities on it, because both seeds score the same donors",
            },
            "difference_between_the_two_seeds_gaps": {
                "estimate": round(d_est, 4),
                "ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
                "bootstrap_se": round(d_se, 4),
                "separation_in_se_units": round(d_est / d_se, 2) if d_se > 0 else None,
                "excludes_zero": bool(d_lo > 0 or d_hi < 0),
                "how_to_read_it": "an interval covering zero means the two seeds' gaps are the "
                                  "same estimate, which is what makes averaging them legitimate; "
                                  "an interval excluding zero means the gap is seed-dependent and "
                                  "the two values must be reported separately",
            },
        }

    per_fold_gaps = []
    for f, fold_ids in by_fold.items():
        row = {"fold": f, "n": len(fold_ids)}
        for s in (sa, sb):
            a = _gap._score(fold_ids, arm[s], visits)
            b = _gap._score(fold_ids, floor[s], visits)
            ca = _gap._rate_corr(fold_ids, arm[s], rate_target)
            cb = _gap._rate_corr(fold_ids, floor[s], rate_target)
            row[f"seed{s}"] = {
                "arm_within_donor_r2": round(a, 4), "floor_within_donor_r2": round(b, 4),
                "gap_within_donor_r2": round(a - b, 4),
                "arm_rate_pearson": round(ca, 4), "floor_rate_pearson": round(cb, 4),
                "gap_rate_pearson": round(ca - cb, 4),
            }
        per_fold_gaps.append(row)

    wd = [r[f"seed{s}"]["arm_within_donor_r2"] for r in per_fold_gaps for s in (sa, sb)]
    gaps = [r[f"seed{s}"]["gap_within_donor_r2"] for r in per_fold_gaps for s in (sa, sb)]
    cgaps = [r[f"seed{s}"]["gap_rate_pearson"] for r in per_fold_gaps for s in (sa, sb)]
    crate = [r[f"seed{s}"]["arm_rate_pearson"] for r in per_fold_gaps for s in (sa, sb)]

    report = {
        "selection_rule": args.rule,
        "predictions_read": npz,
        "seeds": [sa, sb],
        "n_donors": len(ids),
        "n_folds_scored": len(by_fold),
        "reference_points": REFERENCE_POINTS,
        "within_donor_gap": block(point, boot,
                                  "both arms' rate outputs against the REAL visit record, with the "
                                  "within-donor metric, which is a function of the rate output "
                                  "alone"),
        "rate_correlation_gap": block(
            point_corr, boot_c,
            "the rate output against the deployed decline arm's target, on the donors whose own "
            "slope exists; both arms and both seeds share the SAME cached rate base, so what the "
            "base already knew appears in all four and cancels in these differences"),
        "per_fold": per_fold_gaps,
        "fold_seed_runs": {
            "n": len(gaps),
            "within_donor_r2_positive": f"{sum(1 for x in wd if x > 0)} of {len(wd)}",
            "within_donor_r2_above_the_best_cohort_constant_rate":
                f"{sum(1 for x in wd if x > REFERENCE_POINTS['cohort_constant_rate_fitted_OUT_OF_FOLD_the_matched_bar'])} of {len(wd)}",
            "within_donor_r2_range": [round(min(wd), 4), round(max(wd), 4)],
            "gap_over_floor_positive": f"{sum(1 for x in gaps if x > 0)} of {len(gaps)}",
            "gap_over_floor_range": [round(min(gaps), 4), round(max(gaps), 4)],
            "rate_pearson_positive": f"{sum(1 for x in crate if x > 0)} of {len(crate)}",
            "rate_pearson_range": [round(min(crate), 4), round(max(crate), 4)],
            "rate_pearson_gap_positive": f"{sum(1 for x in cgaps if x > 0)} of {len(cgaps)}",
            "how_to_read_a_count": "a count of positive fold-seed runs is directional consistency "
                                   "and never a substitute for the per-fold values above, which "
                                   "show whether one fold carries the estimate",
        },
        "cross_seed_agreement": {
            "what": "how far the two training draws agree about the SAME held-out donors, which is "
                    "a different question from the gap: the gap asks whether the supervision beat "
                    "a scrambled control, this asks whether two draws of it ordered donors alike",
            "arm_rate": _agreement(arm[sa], arm[sb], base, by_fold, 1),
            "floor_rate": _agreement(floor[sa], floor[sb], base, by_fold, 1),
            "arm_level": _agreement(arm[sa], arm[sb], base_level, by_fold, 0),
            "floor_level": _agreement(floor[sa], floor[sb], base_level, by_fold, 0),
            "why_the_floor_is_here": "the floor shares the base, the cohort, the folds and the "
                                     "architecture and carries no trajectory information, so its "
                                     "cross-seed agreement is what agreement looks like with the "
                                     "supervision removed",
        },
        "output_composition": {
            "what": "the size of the trained head beside its cached base, at the epoch this rule "
                    "selected, which is what tells a gap of about zero from a pair of arms "
                    "neither of which has trained",
            "rate": {f"seed{s}": {"arm": _composition(arm[s], base, by_fold, 1),
                                  "floor": _composition(floor[s], base, by_fold, 1)}
                     for s in (sa, sb)},
            "level": {f"seed{s}": {"arm": _composition(arm[s], base_level, by_fold, 0),
                                   "floor": _composition(floor[s], base_level, by_fold, 0)}
                      for s in (sa, sb)},
        },
        "how_to_read_it": (
            "Lead with the effect size and the directional consistency across the ten fold-seed "
            "runs; the interval is context beside it. An interval covering zero is UNRESOLVED at "
            "this cohort size, which is a measurement about the design and never a demonstration "
            "that the rate output reads only the level. Read every within-donor value against the "
            "four reference points and never against 1.0."
        ),
    }
    print(json.dumps(report, indent=1))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[WROTE] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
