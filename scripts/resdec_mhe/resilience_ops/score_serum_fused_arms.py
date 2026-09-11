"""Read the three serum-base arms together and answer whether serum CONTENT is doing anything.

THE QUESTION THIS EXISTS FOR. The fused base beat the deployed tissue-only base at fold 0, and the
donors whose eight serum columns are entirely NaN gained at least as much as the donors carrying real
values. Widening an in-context design reshapes the fit for every query donor at once, so a gain over
the deployed arm is not by itself evidence that the panel's contents reached the prediction. The
shuffled arm holds the columns, the missingness pattern and every column's marginal and destroys only
the donor-to-serum pairing, so:

    (fused minus deployed) minus (shuffled minus deployed)  ==  fused minus shuffled

is the part of the movement that is serum content. The two forms are equal on every resample because
the deployed term is common to both, and this producer computes the left-hand form and asserts the
identity rather than assuming it.

ONE RESAMPLE SERVES EVERY ARM. The arms are paired by construction: same donors, same target,
same folds, same 2000 tissue columns. Drawing a separate bootstrap per arm and reading the intervals
against each other would answer a question nobody asked and would inflate the spread by the target's
own sampling variance, which cancels inside a paired draw.

THE SECOND FAMILY OF ARMS CHANGES THE CONTEXT SET RATHER THAN THE DESIGN. `--retrieval-am-dir` and
its three controls fit each query donor against a restricted set of training donors chosen by a key,
and they are read against `--full-context-dir`, the same tissue-only design with every training
donor in the context. `retrieval_random` is the same context-size change with no retrieval in it,
`retrieval_tissue` is the similarity the model can already compute for itself, and
`retrieval_scrambled_key` is the ante-mortem key permuted across donors so the coverage pattern
lands on different people. They ride the same paired bootstrap, which is the whole reason the
difference between two of them is readable.

CORRELATIONS ARE COMBINED THROUGH FISHER'S Z, NEVER AVERAGED RAW. A mean of correlations is not a
correlation. Per-fold rho goes through atanh, the folds are averaged there, and only a reported
aggregate correlation comes back through tanh; differences of correlations stay on the z scale, where
they are additive. R2 is not a correlation and is averaged as the fold mean, which is the convention
the margins in this project already use.

WHAT THE SUBSETS CONTAIN. `covered_donors` are the held-out donors the signature actually populates,
and `uncovered_donors` those whose ante-mortem columns are entirely NaN. Coverage is whatever the
signature in use spans: 253 donors under the metabolome-only file, 346 under the five-platform one. The second group is not a control for the
first: their design changed too, because the context they are predicted from gained the same columns.
That split is what exposed the confound, so every arm is reported over all three.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import r2_score

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.cluster_bootstrap import (  # noqa: E402
    cluster_aggregate_paired,
)
from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (  # noqa: E402
    donor_subsets,
    load_serum_signature,
    serum_block,
)
from src.data.splits import load_splits  # noqa: E402

ARMS = ("deployed", "fused", "shuffled")
# The coverage-scrambled arm is optional because it needs its own base tree, which only the
# multi-assay signature has. It moves WHICH donors carry an assay while holding the content, so it
# separates a gain from the panel from a gain from who was sampled.
OPTIONAL_ARM = "scrambled"
# The retrieval family. These arms leave the design alone and change WHICH training donors each
# query donor is fitted against, so they are read against `full_context` rather than against
# `fused`: `full_context` is the same 2000-column design with every training donor in the context,
# which is the one thing they alter.
RETRIEVAL_ARMS = ("full_context", "full_context_cpu", "retrieval_am", "retrieval_random",
                  "retrieval_tissue", "retrieval_scrambled_key", "retrieval_matched")
# Every contrast is `minus`-oriented so a positive value always means the first arm scored higher.
BASE_CONTRASTS = (
    ("fused", "deployed"),
    ("shuffled", "deployed"),
    ("fused", "shuffled"),
)
SCRAMBLED_CONTRASTS = (
    ("scrambled", "deployed"),
    ("fused", "scrambled"),
    # Both of these arms have the donor-to-content pairing destroyed, the first within each
    # platform's covered donors and the second by moving whole rows, so what separates them is
    # where the coverage pattern sits.
    ("shuffled", "scrambled"),
)
RETRIEVAL_CONTRASTS = (
    # THE DEVICE PRICE, and it is first because it bounds how much of everything below could be
    # the machine. The two arms are the same design, the same context, the same code path and the
    # same seed, differing only in which processor ran the forward pass. A device difference larger
    # than a retrieval contrast would mean nothing below is readable.
    ("full_context", "full_context_cpu"),
    # What retrieval does at all: the context stops being every training donor.
    ("retrieval_am", "full_context"),
    # The same context-size change with no retrieval in it. Without this a gain reads as "a smaller
    # context fits better", which is a property of k and not of the blood.
    ("retrieval_random", "full_context"),
    ("retrieval_am", "retrieval_random"),
    # Whether ante-mortem similarity beats the similarity the model can already compute for itself.
    ("retrieval_tissue", "full_context"),
    ("retrieval_am", "retrieval_tissue"),
    # Whether the key is the blood or who was assayed.
    ("retrieval_scrambled_key", "full_context"),
    ("retrieval_am", "retrieval_scrambled_key"),
    # The same isolation applied to the other two keys. Without these the arm's own key is the only
    # one read against the context-size change, and a table where one arm is controlled and the
    # others are not invites the reader to compare a controlled number with an uncontrolled one.
    ("retrieval_tissue", "retrieval_random"),
    ("retrieval_scrambled_key", "retrieval_random"),
    # THE ONE THAT MAKES A POSITIVE RESULT READABLE. The arm's key is a supervised projection onto
    # the target, and so is this control, matched on how well it sorts donors by outcome and
    # carrying no blood. The arm beating random while this control beats random equally says a
    # target-sorting key retrieves well; the arm beating THIS is the only outcome that says blood
    # similarity is doing the work.
    ("retrieval_matched", "full_context"),
    ("retrieval_matched", "retrieval_random"),
    ("retrieval_am", "retrieval_matched"),
)
SERUM_CONTENT_CONTRAST = "fused_minus_shuffled"
_MIN_SCORABLE = 3


def _name(a: str, b: str) -> str:
    return f"{a}_minus_{b}"


def contrasts_for(arms: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """The contrast list for the arms actually present.

    Retrieval contrasts are added only when both of their arms were passed, so a run that scores
    the ante-mortem arm against its random control alone does not silently report contrasts against
    arms that were never built.
    """
    out = BASE_CONTRASTS if all(a in arms for a in ARMS) else ()
    return out + tuple(
        (a, b) for a, b in SCRAMBLED_CONTRASTS + RETRIEVAL_CONTRASTS
        if a in arms and b in arms
    )


def load_arm(
    base_dir: Path, fold: int, val_ids: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Gather one arm's fold (prediction, target) BY DONOR ID, in the caller's donor order."""
    path = Path(base_dir) / f"tabpfn_outer_fold{fold}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"fold {fold} predictions not found at {path}. Build the arm first with "
            "scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py."
        )
    d = np.load(path, allow_pickle=True)
    pos = {str(s): i for i, s in enumerate(d["val_subject_ids"])}
    missing = [s for s in val_ids if s not in pos]
    if missing:
        raise KeyError(
            f"fold {fold}: {len(missing)} donor(s) absent from {path}, e.g. {missing[:5]}. "
            "Every arm must cover the same donors or the comparison is not paired."
        )
    take = np.array([pos[s] for s in val_ids])
    return np.asarray(d["y_tabpfn"])[take].astype(np.float64), \
        np.asarray(d["y_true"])[take].astype(np.float64)


def _rho_r2(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    return float(stats.spearmanr(pred, y).statistic), float(r2_score(y, pred))


def _scorable(y: np.ndarray) -> bool:
    return len(y) >= _MIN_SCORABLE and np.unique(y).size >= _MIN_SCORABLE


def fold_subset_scores(y: np.ndarray, preds: dict[str, np.ndarray]) -> dict:
    """Point estimates for every arm on one fold-and-subset."""
    if not _scorable(y):
        return {a: {"n": int(len(y)), "spearman": None, "r2": None} for a in preds}
    out = {}
    for arm, pred in preds.items():
        rho, r2 = _rho_r2(y, pred)
        out[arm] = {"n": int(len(y)), "spearman": round(rho, 4), "r2": round(r2, 4)}
    return out


def paired_draws(
    y: np.ndarray, preds: dict[str, np.ndarray], n_boot: int, seed: int
) -> dict[str, np.ndarray]:
    """Bootstrap all arms on ONE common resample per draw, returning per-arm z and R2 draws.

    Returns ``{f"{arm}_z": [B], f"{arm}_r2": [B]}``. Contrasts are formed from these afterwards, so
    every contrast is differenced inside a draw and the target's own sampling variance cancels.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    keep_z = {a: [] for a in preds}
    keep_r2 = {a: [] for a in preds}
    if not _scorable(y):
        return {**{f"{a}_z": np.array([]) for a in preds},
                **{f"{a}_r2": np.array([]) for a in preds}}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.unique(yb).size < _MIN_SCORABLE:
            continue
        vals = {a: _rho_r2(yb, p[idx]) for a, p in preds.items()}
        if not all(np.isfinite(v[0]) for v in vals.values()):
            continue
        for a, (rho, r2) in vals.items():
            # atanh saturates at |rho| == 1, which a small resample can produce; clipping keeps a
            # single degenerate draw from sending the whole interval to infinity.
            keep_z[a].append(float(np.arctanh(np.clip(rho, -0.999999, 0.999999))))
            keep_r2[a].append(float(r2))
    return {**{f"{a}_z": np.array(keep_z[a]) for a in preds},
            **{f"{a}_r2": np.array(keep_r2[a]) for a in preds}}


def _ci95(draws: np.ndarray) -> list[float] | None:
    if draws.size == 0:
        return None
    return [round(float(np.percentile(draws, 2.5)), 4),
            round(float(np.percentile(draws, 97.5)), 4)]


def contrast_block(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    draws: dict[str, np.ndarray],
    contrasts: tuple[tuple[str, str], ...],
) -> dict:
    """Every pairwise contrast, on the raw scale for R2 and the Fisher-z scale for correlation."""
    if not _scorable(y):
        return {_name(a, b): {"n": int(len(y)), "d_spearman": None, "dz_spearman": None,
                             "dz_spearman_ci95": None, "d_r2": None, "d_r2_ci95": None,
                             "n_boot_used": 0}
                for a, b in contrasts}
    point = {a: _rho_r2(y, p) for a, p in preds.items()}
    out = {}
    for a, b in contrasts:
        dz = draws[f"{a}_z"] - draws[f"{b}_z"]
        dr2 = draws[f"{a}_r2"] - draws[f"{b}_r2"]
        za = float(np.arctanh(np.clip(point[a][0], -0.999999, 0.999999)))
        zb = float(np.arctanh(np.clip(point[b][0], -0.999999, 0.999999)))
        out[_name(a, b)] = {
            "n": int(len(y)),
            "d_spearman": round(point[a][0] - point[b][0], 4),
            "dz_spearman": round(za - zb, 4),
            "dz_spearman_ci95": _ci95(dz),
            "d_r2": round(point[a][1] - point[b][1], 4),
            "d_r2_ci95": _ci95(dr2),
            "n_boot_used": int(dz.size),
        }
    return out


def difference_of_differences(y: np.ndarray, draws: dict[str, np.ndarray]) -> dict | None:
    """(fused minus deployed) minus (shuffled minus deployed), formed inside each draw.

    Computed in the two-term form the question is asked in, then checked against the one-term form
    it reduces to. The identity holds exactly because the deployed term is the same number in both
    differences within a draw; asserting it is how a future arm-ordering bug announces itself.

    Returns None when the three arms it is built from were not all scored, which is the case for a
    retrieval run: those arms change the context set and not the design block, so the serum-content
    difference of differences is not a quantity they have.
    """
    if not all(f"{a}_z" in draws for a in ARMS):
        return None
    if draws["fused_z"].size == 0:
        return {"n": int(len(y)), "dod_z_spearman_ci95": None, "dod_r2_ci95": None,
                "n_boot_used": 0, "equals_fused_minus_shuffled": None}
    dod_z = (draws["fused_z"] - draws["deployed_z"]) - (draws["shuffled_z"] - draws["deployed_z"])
    dod_r2 = (draws["fused_r2"] - draws["deployed_r2"]) - (
        draws["shuffled_r2"] - draws["deployed_r2"])
    direct_z = draws["fused_z"] - draws["shuffled_z"]
    direct_r2 = draws["fused_r2"] - draws["shuffled_r2"]
    return {
        "n": int(len(y)),
        "dod_z_spearman_ci95": _ci95(dod_z),
        "dod_r2_ci95": _ci95(dod_r2),
        "n_boot_used": int(dod_z.size),
        "equals_fused_minus_shuffled": bool(
            np.allclose(dod_z, direct_z) and np.allclose(dod_r2, direct_r2)
        ),
    }


def aggregate(
    per_fold_draws: list[dict[str, np.ndarray]],
    point_by_fold: list[dict],
    arms: tuple[str, ...],
    contrasts: tuple[tuple[str, str], ...],
    cluster_rng: np.random.Generator,
) -> dict:
    """Combine folds: correlations on the Fisher-z scale, R2 as the fold mean.

    A draw is aggregated ACROSS folds before any contrast is read, so the interval describes the
    fold-mean quantity that is reported, not a single fold's. Folds are drawn WITH REPLACEMENT and a
    donor resample read within each, through one pattern shared by every arm, so a contrast still
    differences inside a draw while the interval carries between-fold variance.
    """
    probe = f"{arms[0]}_z"
    # A fold whose subset was too small or too degenerate to score carries None in its point row and
    # an empty draw array. Both lists are filtered by one predicate so a fold never contributes a
    # point without its draws, which is how a 487-of-516 signature reached `np.clip(None)`.
    keep = [
        i for i, d in enumerate(per_fold_draws)
        if d[probe].size > 0
        and all(point_by_fold[i][a]["spearman"] is not None
                and point_by_fold[i][a]["r2"] is not None for a in arms)
    ]
    if not keep:
        return {"n_folds": 0}
    usable = [per_fold_draws[i] for i in keep]
    point_by_fold = [point_by_fold[i] for i in keep]
    width = min(d[probe].size for d in usable)
    keys = [f"{arm}_{stat}" for arm in arms for stat in ("z", "r2")]
    agg_draws = cluster_aggregate_paired(
        [{k: d[k] for k in keys} for d in usable], cluster_rng, width)
    within_draws = {
        k: np.mean(np.stack([d[k][:width] for d in usable]), axis=0) for k in keys
    }
    point_z = {arm: float(np.mean([
        np.arctanh(np.clip(p[arm]["spearman"], -0.999999, 0.999999)) for p in point_by_fold
    ])) for arm in arms}
    point_r2 = {arm: float(np.mean([p[arm]["r2"] for p in point_by_fold])) for arm in arms}

    out = {
        "n_folds": len(point_by_fold),
        "n_folds_offered": len(per_fold_draws),
        "n_boot_used": int(width),
        "interval_instrument": (
            "a two-stage cluster bootstrap: folds drawn with replacement and a donor resample read "
            "within each, through one pattern shared by every arm. The donors-only interval every "
            "earlier report quoted sits beside each contrast as within_fold_only_ci95."),
        "arms": {
            arm: {
                # tanh of the mean z, which is the correlation the folds combine to. The raw mean of
                # the five rho is deliberately absent: a mean of correlations is not a correlation.
                "spearman_fisher_z_combined": round(float(np.tanh(point_z[arm])), 4),
                "mean_z": round(point_z[arm], 4),
                "mean_r2": round(point_r2[arm], 4),
                "per_fold_spearman": [p[arm]["spearman"] for p in point_by_fold],
                "per_fold_r2": [p[arm]["r2"] for p in point_by_fold],
            }
            for arm in arms
        },
        "contrasts": {},
    }
    for a, b in contrasts:
        dz = agg_draws[f"{a}_z"] - agg_draws[f"{b}_z"]
        dr2 = agg_draws[f"{a}_r2"] - agg_draws[f"{b}_r2"]
        per_fold_dz = [
            float(np.arctanh(np.clip(p[a]["spearman"], -0.999999, 0.999999))
                  - np.arctanh(np.clip(p[b]["spearman"], -0.999999, 0.999999)))
            for p in point_by_fold
        ]
        per_fold_dr2 = [float(p[a]["r2"] - p[b]["r2"]) for p in point_by_fold]
        out["contrasts"][_name(a, b)] = {
            "mean_dz_spearman": round(point_z[a] - point_z[b], 4),
            "mean_dz_spearman_ci95": _ci95(dz),
            "mean_d_r2": round(point_r2[a] - point_r2[b], 4),
            "mean_d_r2_ci95": _ci95(dr2),
            "within_fold_only_ci95": {
                "mean_dz_spearman": _ci95(
                    within_draws[f"{a}_z"] - within_draws[f"{b}_z"]),
                "mean_d_r2": _ci95(within_draws[f"{a}_r2"] - within_draws[f"{b}_r2"]),
            },
            "folds_positive_dz": f"{sum(v > 0 for v in per_fold_dz)}/{len(per_fold_dz)}",
            "folds_positive_d_r2": f"{sum(v > 0 for v in per_fold_dr2)}/{len(per_fold_dr2)}",
            "per_fold_dz_spearman": [round(v, 4) for v in per_fold_dz],
            "per_fold_d_r2": [round(v, 4) for v in per_fold_dr2],
        }
    if all(a in arms for a in ARMS):
        dod_z = (agg_draws["fused_z"] - agg_draws["deployed_z"]) - (
            agg_draws["shuffled_z"] - agg_draws["deployed_z"])
        dod_r2 = (agg_draws["fused_r2"] - agg_draws["deployed_r2"]) - (
            agg_draws["shuffled_r2"] - agg_draws["deployed_r2"])
        out["difference_of_differences"] = {
            "what": "(fused minus deployed) minus (shuffled minus deployed), the serum-content "
                    "effect",
            "mean_dz_spearman": round(point_z["fused"] - point_z["shuffled"], 4),
            "mean_dz_spearman_ci95": _ci95(dod_z),
            "mean_d_r2": round(point_r2["fused"] - point_r2["shuffled"], 4),
            "mean_d_r2_ci95": _ci95(dod_r2),
            "n_boot_used": int(width),
            "equals_fused_minus_shuffled": bool(
                np.allclose(dod_z, agg_draws["fused_z"] - agg_draws["shuffled_z"])
                and np.allclose(dod_r2, agg_draws["fused_r2"] - agg_draws["shuffled_r2"])
            ),
        }
    return out


def main(args) -> None:
    splits = load_splits(args.splits_path)
    serum = load_serum_signature(Path(args.serum_npz))
    dirs = {"deployed": Path(args.deployed_dir)}
    for arm, value in (
        ("fused", args.fused_dir),
        ("shuffled", args.shuffled_dir),
        (OPTIONAL_ARM, args.scrambled_dir),
        ("full_context", args.full_context_dir),
        ("full_context_cpu", args.full_context_cpu_dir),
        ("retrieval_am", args.retrieval_am_dir),
        ("retrieval_random", args.retrieval_random_dir),
        ("retrieval_tissue", args.retrieval_tissue_dir),
        ("retrieval_scrambled_key", args.retrieval_scrambled_key_dir),
        ("retrieval_matched", args.retrieval_matched_dir),
    ):
        if value:
            dirs[arm] = Path(value)
    arms = tuple(dirs)
    contrasts = contrasts_for(arms)
    folds = args.folds
    per_fold_rows, by_subset = [], {}
    for subset in ("all_donors", "covered_donors", "uncovered_donors"):
        by_subset[subset] = {"draws": [], "points": []}

    scored_donors = []
    for fold in folds:
        val_ids = list(splits["folds"][fold]["val"])
        scored_donors.extend(val_ids)
        preds, truths = {}, {}
        for arm, d in dirs.items():
            preds[arm], truths[arm] = load_arm(d, fold, val_ids)
        y = truths["deployed"]
        for arm, yt in truths.items():
            if not np.allclose(yt, y, rtol=0, atol=1e-5):
                raise ValueError(
                    f"fold {fold}: arm {arm!r} stores a different target than the deployed arm. "
                    "A difference between arms scored on different targets is partly a relabelling."
                )
        _, val_has = serum_block(val_ids, serum, fold)
        row = {"fold": fold, "n_val": len(val_ids), "n_val_with_serum": int(val_has.sum())}
        for subset, sel in donor_subsets(val_has).items():
            ys = y[sel]
            ps = {a: p[sel] for a, p in preds.items()}
            point = fold_subset_scores(ys, ps)
            draws = paired_draws(ys, ps, args.n_boot, args.seed + fold)
            row[subset] = {
                "arms": point,
                "contrasts": contrast_block(ys, ps, draws, contrasts),
                "difference_of_differences": difference_of_differences(ys, draws),
            }
            by_subset[subset]["draws"].append(draws)
            by_subset[subset]["points"].append(point)
        per_fold_rows.append(row)
        rhos = ", ".join(
            f"{a} {row['all_donors']['arms'][a]['spearman']:+.4f}" for a in arms
        )
        print(f"  fold {fold}: n={len(val_ids)} ({int(val_has.sum())} covered) rho {rhos}",
              flush=True)

    report = {
        "what": "the deployed tissue-only base, the serum-fused base and its controls, scored on "
                "the same donors and the same target across every fold",
        "arms_scored": list(arms),
        "coverage_scramble_control": (
            "whole donor rows permuted across every donor, so the content and the number covered "
            "are held and only WHICH donors carry an assay is destroyed; it separates a gain from "
            "the ante-mortem panel from a gain from who was sampled"
            if OPTIONAL_ARM in arms else "not run in this report"
        ),
        "serum_content_effect": (
            "the difference of differences, which reduces exactly to "
            f"{SERUM_CONTENT_CONTRAST}: the shuffled arm holds the columns, the "
            "missingness pattern and every column's marginal and destroys only "
            "the donor-to-serum pairing"
            if all(a in arms for a in ARMS) else
            "not run in this report; the retrieval arms change the context set and not the design "
            "block, so the serum-content difference of differences is not a quantity they have"
        ),
        "device_price": (
            "full_context_minus_full_context_cpu is the same design, context, code path and seed "
            "on two processors, so it bounds how much of any retrieval contrast could be the "
            "machine; it is the only CPU-against-GPU contrast here and every retrieval contrast is "
            "within-device"
            if "full_context_cpu" in arms else "not run in this report"
        ),
        "retrieval_family": (
            "the retrieval arms leave the design alone and change which training donors each query "
            "donor is fitted against, so they are read against full_context: the same tissue-only "
            "design with every training donor in the context. retrieval_random is the same "
            "context-size change with no retrieval in it, retrieval_tissue is the similarity the "
            "model can already compute for itself, and retrieval_scrambled_key is the ante-mortem "
            "key permuted across donors so coverage lands on different people"
            if any(a in arms for a in RETRIEVAL_ARMS) else "not run in this report"
        ),
        "combination": "correlations through Fisher's z, never averaged raw; R2 as the fold mean",
        "pairing": "one common bootstrap resample serves EVERY arm within a draw, so the "
                   "target's own sampling variance cancels inside every contrast",
        "subset_meaning": {
            "all_donors": "every held-out donor in the fold",
            "covered_donors": "held-out donors the signature populates, carrying at least one assay",
            "uncovered_donors": "held-out donors whose ante-mortem columns are entirely NaN; not a control "
                               "for the other group, since the context they are predicted from "
                               "gained the same columns",
        },
        "arm_dirs": {a: str(d) for a, d in dirs.items()},
        "folds_scored": list(folds),
        "n_donors_scored": len(scored_donors),
        "n_distinct_donors_scored": len(set(scored_donors)),
        "n_boot_per_fold": args.n_boot,
        "per_fold": per_fold_rows,
        "aggregate": {
            subset: aggregate(v["draws"], v["points"], arms, contrasts,
                              np.random.default_rng(args.seed + 9001))
            for subset, v in by_subset.items()
        },
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {out}")

    for subset in ("all_donors", "covered_donors", "uncovered_donors"):
        agg = report["aggregate"][subset]
        if not agg.get("n_folds"):
            continue
        dod = agg.get("difference_of_differences")
        r2s = ", ".join(f"{a} {agg['arms'][a]['mean_r2']:+.4f}" for a in arms)
        print(f"\n{subset}: fold-mean R2 {r2s}")
        for a, b in contrasts:
            c = agg["contrasts"][_name(a, b)]
            print(f"  {_name(a, b):38s} dR2 {c['mean_d_r2']:+.4f} {c['mean_d_r2_ci95']} "
                  f"({c['folds_positive_d_r2']} folds up)  "
                  f"dz {c['mean_dz_spearman']:+.4f} {c['mean_dz_spearman_ci95']} "
                  f"({c['folds_positive_dz']} folds up)")
        if dod is not None:
            print(f"  serum-content effect dR2 {dod['mean_d_r2']:+.4f} {dod['mean_d_r2_ci95']}, "
                  f"dz {dod['mean_dz_spearman']:+.4f} {dod['mean_dz_spearman_ci95']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--splits-path", default=str(_ROOT / "outputs/splits.json"))
    p.add_argument(
        "--serum-npz", default=str(_ROOT / "outputs/canonical/serum_signature_per_fold.npz"),
    )
    p.add_argument("--deployed-dir", default=str(_ROOT / "data/canonical"))
    p.add_argument(
        "--fused-dir", default=str(_ROOT / "outputs/canonical/serum_fused_base/raw"),
    )
    p.add_argument(
        "--no-fused", dest="fused_dir", action="store_const", const=None,
        help="Leave the fused arm out, for a run that only scores the retrieval family.",
    )
    p.add_argument(
        "--shuffled-dir",
        default=str(_ROOT / "outputs/canonical/serum_fused_base_shuffled/raw"),
    )
    p.add_argument(
        "--no-shuffled", dest="shuffled_dir", action="store_const", const=None,
        help="Leave the content-shuffled control out; it controls the design block, not the key.",
    )
    p.add_argument(
        "--full-context-dir", default=None,
        help=(
            "The tissue-only base with every training donor in the context, built by this "
            "producer's own code path. It is what the retrieval arms are read against, because it "
            "differs from them in the context set alone."
        ),
    )
    p.add_argument(
        "--full-context-cpu-dir", default=None,
        help=(
            "The same full-context tissue-only arm built on CPU. Scored on the same paired "
            "bootstrap purely to price the device: it is the only CPU-against-GPU contrast in the "
            "report, and every retrieval contrast is within-device."
        ),
    )
    p.add_argument(
        "--retrieval-am-dir", default=None,
        help="The arm: each query donor fitted against its nearest training donors in the "
             "five-platform ante-mortem signature space.",
    )
    p.add_argument(
        "--retrieval-random-dir", default=None,
        help="Control: contexts of the same size drawn at random, which isolates the retrieval "
             "from the context-size change.",
    )
    p.add_argument(
        "--retrieval-tissue-dir", default=None,
        help="Control: contexts of the same size retrieved in the fold's tissue columns, which "
             "asks whether ante-mortem similarity beats the similarity the model already has.",
    )
    p.add_argument(
        "--retrieval-scrambled-key-dir", default=None,
        help="Control: contexts retrieved with the ante-mortem key permuted across donors, which "
             "separates the blood from who was assayed.",
    )
    p.add_argument(
        "--scrambled-dir", default=None,
        help=(
            "Optional fourth arm: the coverage-scrambled base, whose donor rows were permuted "
            "across every donor so the ante-mortem coverage pattern lands on different people. "
            "Scored on the same bootstrap as the others."
        ),
    )
    p.add_argument(
        "--retrieval-matched-dir", default=None,
        help=(
            "Control: contexts retrieved with a tissue-derived supervised key carrying no blood, "
            "matched to the arm's key on how well it sorts training donors by outcome. It is what "
            "separates 'blood is a good retrieval key' from 'a target-sorting key is'."
        ),
    )
    p.add_argument(
        "--report", default=str(_ROOT / "outputs/canonical/serum_fused_arms_scores.json"),
    )
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
