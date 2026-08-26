"""Score ANY counterfactual artifact directory on the instrument the parked sweep used.

WHY A NEW SCRIPT RATHER THAN A NEW ROW IN `four_reduction_comparison.py`. That file reads one
hardcoded artifact and asks which REDUCTION of a fixed delta array is least confounded. Five
reduction-layer fixes have now been tried; the arm this scores changes the SEARCH instead (a
MAD-weighted L1 distance, Wachter et al. 2017's own recommendation, in place of the deployed
squared L2), so it produces a DIFFERENT delta array and needs an artifact path as an argument.

WHAT MAKES THE NUMBERS COMPARABLE RATHER THAN MERELY SIMILAR. The four reductions and all three
instruments are the same code and the same estimators as `four_reduction_comparison.py` and
`reduction_identifiability.py`:
  1. abundance confound   mean |rho| against each SEA-AD region's own per-cell-type abundance.
                          Lower is better ONLY if 2 also passes: a near-constant score vector is
                          uncorrelated with everything, so a low (1) is what pure noise produces.
  2. identifiability      implied true between-CT variance = observed between-CT variance minus
                          mean estimation variance, the subject axis (n=20) as the replicate
                          dimension. Comparable in FORM to the EXP-123/126 subsampling
                          decomposition, not in magnitude: different estimator, far smaller n.
  3. what it RANKS        the five moderation-substrate cell types' positions. A reduction that
                          cannot speak about them cannot arbitrate the paper's crux.
The deployed run's four rows are carried inline as a reference table so both arms print together.

TWO READOUTS THE REDUCTION-LAYER SCORER HAS NO REASON TO CARRY, and they are the point of an L1
distance. SPARSITY: an L2 solution is dense by construction, an L1 solution should not be.
REACH: how many cell types the largest single features touch at all, which is what a sparse
solution can plausibly change and a dense one cannot report.

SPARSITY IS NOT INTERPRETABLE WITHOUT THE RUN'S OWN EXCLUSION COUNT. A feature the MAD weighting
excluded (zero MAD, therefore no admissible unit of distance) and a feature the search simply
declined to move BOTH read as exactly 0.0 in the delta array. Without
`n_features_excluded_zero_mad` the two are not separable and the fraction would report the
weighting scheme rather than the solution, so this script refuses to print it.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import json
import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROFILE = ROOT / "outputs/canonical/interpretability/whole_model/data_profile_transport/data_profile_transport.json"

SUBSTRATE = [
    "Deep-layer intratelencephalic",
    "MGE interneuron",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
    "CGE interneuron",
]

# Reference row per reduction, measured on the deployed squared-L2 artifact
# (`counterfactuals/rosmap_topk`, ROSMAP fold 0, n=20 subjects, 31 cell types, k=100,
# 10 SEA-AD regions). Order: meanAbsRho, sprd/err, impliedVar, separated pairs of 465,
# substrate ranks of 31. Scoring that same directory must reproduce these.
BASELINE = {
    "deployed SUM|d|": (0.8334, 2.117, 9.481e01, 200, [31, 28, 27, 30, 29]),
    "TOPK MEAN": (0.8275, 2.113, 4.456e-05, 199, [31, 28, 27, 30, 29]),
    "GINI within block": (0.3748, 2.837, 3.883e-06, 223, [19, 25, 4, 14, 7]),
    "MEDIAN / MAX": (0.2819, 2.694, 5.240e-05, 199, [6, 1, 20, 8, 2]),
}
BASELINE_K = 100
BASELINE_N_CT = 31

# Fixed for the REACH readout so the count means the same thing in every arm, independent of
# whatever `top_k_per_subject` a given run happened to record.
REACH_TOP_K = 50
# Measured on the deployed squared-L2 artifact with REACH_TOP_K = 50.
BASELINE_REACH_TOUCHED = 20
BASELINE_REACH_NEVER = 11

# Fields a MAD-weighted L1 run records and the deployed squared-L2 run predates.
PROVENANCE_FIELDS = ("distance", "n_features_perturbable", "n_features_excluded_zero_mad")
SPARSITY_GATE_FIELD = "n_features_excluded_zero_mad"

MISSING = object()


def _per_subject(delta: np.ndarray, n_ct: int, n_genes: int, k: int) -> dict[str, np.ndarray]:
    """``[n_subj, n_ct]`` scores per reduction, kept PRE-subject-average.

    The subject axis is the replicate dimension the identifiability instrument needs, so
    averaging it away first (as the producers do) makes the estimation error unmeasurable.
    """
    d = np.abs(delta.reshape(delta.shape[0], n_ct, n_genes))
    s = np.sort(d, axis=-1)
    n = s.shape[-1]
    idx = np.arange(1, n + 1)
    gini = (2.0 * (s * idx).sum(axis=-1)) / (n * np.clip(s.sum(axis=-1), 1e-30, None)) - (n + 1) / n
    # `_per_ct_topk_mean` verbatim: mean of the k LARGEST per block, so `s` sorted ascending
    # means the last k columns. Same k for every cell type, which is the whole point.
    topk_mean = s[..., -k:].mean(axis=-1)
    return {
        "deployed SUM|d|": d.sum(axis=-1),
        "TOPK MEAN": topk_mean,
        "GINI within block": gini,
        "MEDIAN / MAX": np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None),
    }


def _instruments(per_subj: np.ndarray, cts: list[str], prof: dict, regions: list[str]) -> tuple:
    """The three instruments for one reduction's ``[n_subj, n_ct]`` score array."""
    n_subj, n_ct = per_subj.shape
    mean_ct = per_subj.mean(axis=0)
    se_ct = per_subj.std(axis=0, ddof=1) / np.sqrt(n_subj)

    rhos = [spearmanr(mean_ct, [prof[r][c] for c in cts]).statistic for r in regions]
    mean_abs_rho = float(np.mean(np.abs(rhos)))

    between_var = float(mean_ct.var(ddof=1))
    implied = between_var - float((se_ct ** 2).mean())
    spread_over_err = float(np.sqrt(between_var) / se_ct.mean())

    diff = mean_ct[:, None] - mean_ct[None, :]
    pooled = np.sqrt(se_ct[:, None] ** 2 + se_ct[None, :] ** 2)
    n_pairs = int((np.abs(diff) > 1.96 * pooled)[np.triu_indices(n_ct, k=1)].sum())

    order = list(np.argsort(-mean_ct))
    # A substrate name the run's roster does not carry has no rank. Printing 0 or the roster
    # length would both read as a rank, so it prints as absent.
    ranks = [order.index(cts.index(c)) + 1 if c in cts else "n/a" for c in SUBSTRATE]
    return mean_abs_rho, spread_over_err, implied, n_pairs, ranks


def _row(label: str, arm: str, vals: tuple) -> str:
    rho, spread, implied, pairs, ranks = vals
    return (f"{label:<20}{arm:<10}{rho:>12.4f}{spread:>10.3f}{implied:>13.3e}{pairs:>11}"
            f"   {', '.join(str(r) for r in ranks)}")


def _resolve(art: pathlib.Path, fold: int | None) -> tuple[pathlib.Path, pathlib.Path, int]:
    """Locate the (npz, json, fold) triple inside an artifact directory."""
    if not art.exists():
        raise SystemExit(
            f"ARTIFACT DIRECTORY DOES NOT EXIST: {art}\n"
            "  Nothing was scored. This script does not create or infer artifacts; point it at\n"
            "  a directory a counterfactual run has already written."
        )
    if not art.is_dir():
        raise SystemExit(f"NOT A DIRECTORY: {art}\n  Pass the run's output DIRECTORY, not a file.")

    found = sorted(art.glob("counterfactual_perturbations_fold*.npz"))
    if not found:
        listing = sorted(p.name for p in art.iterdir())
        raise SystemExit(
            f"NO PRE-REDUCTION SIDECAR IN: {art}\n"
            "  Expected counterfactual_perturbations_fold<N>.npz, which carries the delta array\n"
            "  every reduction and both new readouts are computed from. The per-cell-type\n"
            "  quantities CANNOT be rebuilt from the json alone.\n"
            f"  Directory contains: {', '.join(listing) if listing else '(empty)'}"
        )
    if fold is None:
        if len(found) > 1:
            names = ", ".join(p.name for p in found)
            raise SystemExit(
                f"MULTIPLE FOLDS PRESENT in {art}: {names}\n  Disambiguate with --fold <N>."
            )
        npz = found[0]
        fold = int(npz.stem.rsplit("fold", 1)[1])
    else:
        npz = art / f"counterfactual_perturbations_fold{fold}.npz"
        if not npz.exists():
            names = ", ".join(p.name for p in found)
            raise SystemExit(f"FOLD {fold} NOT IN {art}\n  Present: {names}")

    summary = art / f"counterfactuals_fold{fold}.json"
    if not summary.exists():
        raise SystemExit(
            f"MISSING RUN SUMMARY: {summary}\n"
            "  The cell-type roster, the k behind the bounded reduction and every provenance\n"
            "  field live in this file. Scoring without it would mean assuming them."
        )
    return npz, summary, fold


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score a counterfactual artifact directory against the deployed run's own "
                    "instrument, plus sparsity and reach.",
    )
    ap.add_argument(
        "artifact_dir",
        type=pathlib.Path,
        help="Directory a counterfactual run wrote (holds counterfactuals_fold<N>.json and "
             "counterfactual_perturbations_fold<N>.npz). Required, no default.",
    )
    ap.add_argument(
        "--fold", type=int, default=None,
        help="Fold to score. Default: the only fold present, and an error if several are.",
    )
    args = ap.parse_args()

    npz_path, summary_path, fold = _resolve(args.artifact_dir.resolve(), args.fold)
    if not PROFILE.exists():
        raise SystemExit(
            f"MISSING ABUNDANCE PROFILE: {PROFILE}\n"
            "  Instrument 1 correlates against each SEA-AD region's per-cell-type abundance and\n"
            "  has no substitute for it."
        )

    summary = json.loads(summary_path.read_text())
    cts = summary["cell_types"]
    with np.load(npz_path, allow_pickle=True) as z:
        delta = np.asarray(z["delta"], dtype=np.float64)
        k = int(z["per_ct_top_k"])
        n_ct = int(z["n_cell_types"])

    n_subj, n_feat = delta.shape
    if n_feat % n_ct:
        raise SystemExit(
            f"BLOCKING MISALIGNED: {n_feat} features do not divide into {n_ct} cell types."
        )
    n_genes = n_feat // n_ct
    if len(cts) != n_ct:
        raise SystemExit(
            f"ROSTER MISMATCH: npz says {n_ct} cell types, json lists {len(cts)} names."
        )
    # The producer rejects k outside [1, n_genes]. Silently clamping instead would turn the
    # bounded reduction into the plain within-block mean and still label it TOPK MEAN.
    if not 1 <= k <= n_genes:
        raise SystemExit(
            f"K OUT OF RANGE: the artifact records per_ct_top_k = {k} against {n_genes} genes per "
            f"block.\n  The bounded reduction is only defined for k in [1, {n_genes}]."
        )

    prof_doc = json.loads(PROFILE.read_text())
    prof = prof_doc["results"]["cell_abundance"]["region_profiles"]
    regions = prof_doc["regions"]
    unprofiled = sorted({c for r in regions for c in cts if c not in prof[r]})
    if unprofiled:
        raise SystemExit(
            f"{len(unprofiled)} of {len(cts)} cell types have no SEA-AD abundance entry: "
            f"{', '.join(unprofiled)}\n"
            "  Instrument 1 would then be correlating against a roster that is not the run's own."
        )

    print(f"\nARTIFACT   {npz_path.parent}")
    print(f"  fold {fold}, n = {n_subj} SUBJECTS, {n_ct} CELL TYPES, {n_genes} genes/block, "
          f"{n_feat} features/subject")
    print(f"  k behind the bounded reduction, read from the artifact = {k} genes/block; "
          f"{len(regions)} SEA-AD regions for instrument 1")

    print("\nPROVENANCE (read from the run's own json, not assumed)")
    prov = {f: summary.get(f, MISSING) for f in PROVENANCE_FIELDS}
    for field, val in prov.items():
        if val is MISSING:
            print(f"  {field:<32} ABSENT from {summary_path.name}")
        else:
            print(f"  {field:<32} {val}")
    absent = [f for f, v in prov.items() if v is MISSING]
    if absent:
        print(f"  {len(absent)} of {len(PROVENANCE_FIELDS)} field(s) absent ({', '.join(absent)}). "
              "Absent means the run recorded\n  nothing, which is not the same as a recorded zero, "
              "so nothing below stands in for them.")
    for field in ("method", "loss", "nonnegative", "top_k_per_subject"):
        if field in summary:
            print(f"  {field:<32} {summary[field]}   (existing run-identity field)")

    # ANCHOR: the topk_mean computed here must reproduce the value the PRODUCER wrote into the
    # json, or this is scoring a reimplementation rather than the real field. Compared as a
    # RANKING and as values.
    reds = _per_subject(delta, n_ct, n_genes, k)
    dep = summary.get("results") or []
    print()
    if dep and "per_ct_topk_mean" in dep[0]:
        produced = np.array([r["per_ct_topk_mean"] for r in dep], dtype=float).mean(axis=0)
        mine = reds["TOPK MEAN"].mean(axis=0)
        if produced.shape != mine.shape:
            print(f"  ANCHOR FAILED: the producer's per_ct_topk_mean is length {produced.shape[-1]} "
                  f"against {mine.shape[-1]} cell types in\n  the sidecar. The json and the npz "
                  "in this directory describe different rosters, so nothing\n  below is anchored "
                  "to the producer.")
        else:
            print(f"  ANCHOR vs the producer's own per_ct_topk_mean field ({len(dep)} subject "
                  f"records): rho = {spearmanr(produced, mine).statistic:+.6f}, "
                  f"max|diff| = {np.abs(produced - mine).max():.3e} score units")
    else:
        print("  ANCHOR UNAVAILABLE: this json carries no per_ct_topk_mean field. The bounded row "
              "below is\n  this file's own computation, matching the producer's definition but not "
              "anchored to it.")

    missing_substrate = [c for c in SUBSTRATE if c not in cts]
    if missing_substrate:
        print(f"  {len(missing_substrate)} of {len(SUBSTRATE)} moderation-substrate cell types are "
              f"absent from this run's roster\n  ({', '.join(missing_substrate)}), so instrument 3 "
              "cannot speak about them and their rank columns print as n/a.")

    print("\nTHREE INSTRUMENTS, this run beside the deployed squared-L2 run")
    print(f"{'reduction':<20}{'arm':<10}{'meanAbsRho':>12}{'sprd/err':>10}{'impliedVar':>13}"
          f"{'pairs/' + str(n_ct * (n_ct - 1) // 2):>11}   substrate ranks of {n_ct}")
    matches = []
    for name, per_subj in reds.items():
        vals = _instruments(per_subj, cts, prof, regions)
        base = BASELINE[name]
        label = f"{name} (k={k})" if name == "TOPK MEAN" else name
        print(_row(label[:20], "deployed", base))
        print(_row("", "this run", vals))
        matches.append((
            name,
            round(vals[0], 4) == base[0] and round(vals[1], 3) == base[1]
            and float(f"{vals[2]:.3e}") == base[2] and vals[3] == base[3] and vals[4] == base[4],
        ))

    n_match = sum(1 for _, ok in matches if ok)
    if n_match == len(matches):
        print(f"\n  REPRODUCTION: all {len(matches)} of {len(matches)} reduction rows equal the "
              "deployed reference to the printed\n  precision, so this run IS the deployed run "
              "and the instrument is confirmed unchanged.")
    else:
        agree = ", ".join(n for n, ok in matches if ok) or "none"
        print(f"\n  REPRODUCTION: {n_match} of {len(matches)} reduction rows equal the deployed "
              f"reference to the printed precision\n  ({agree}). Expected when scoring a different "
              "search, a DEFECT when scoring the deployed artifact\n  itself.")
    if n_ct != BASELINE_N_CT:
        print(f"  ROSTER DIFFERS: {n_ct} cell types here against {BASELINE_N_CT} behind the "
              "reference rows, so the ranks and\n  the pair denominator are not on the same scale.")
    if k != BASELINE_K:
        print(f"  K DIFFERS: bounded row is k={k} genes/block here against k={BASELINE_K} behind "
              "the reference row, so\n  those two rows are different reductions and not comparable "
              "as a pair.")

    print("\nSPARSITY (the point of an L1 distance: the squared-L2 solution is dense)")
    excluded = prov[SPARSITY_GATE_FIELD]
    zeros_per_subj = (delta == 0.0).sum(axis=1)
    if excluded is MISSING or excluded is None:
        # MISSING and None are DIFFERENT states and the message says which, because the schema
        # emits the key unconditionally: absent means the artifact predates the field, null means
        # the run recorded that it does not apply (every l2sq run). Both refuse the figure, for
        # the same reason, but conflating them in the OUTPUT would undo the distinction the
        # producer emits the key to preserve.
        why = ("is absent from" if excluded is MISSING else
               "is null (this run recorded that it does not apply) in")
        print(f"  REFUSED. {SPARSITY_GATE_FIELD} {why} {summary_path.name}.")
        print("  A feature excluded by the weighting (zero MAD, no admissible unit of distance) "
              "and a feature\n  the search declined to move both read as exactly 0.0 in the delta "
              "array. Without the excluded\n  count the two are not separable, so a zero fraction "
              "would report the weighting scheme rather\n  than the solution. No figure is printed "
              "instead of an uninterpretable one.")
        print(f"  (for reference, not a sparsity claim: {int((delta == 0.0).sum())} of "
              f"{n_subj * n_feat} cells are exactly 0.0)")
    else:
        n_excl = int(excluded)
        declined = zeros_per_subj - n_excl
        print(f"  exact zeros, pooled          {int(zeros_per_subj.sum())} of "
              f"{n_subj * n_feat} subject-feature cells "
              f"({zeros_per_subj.sum() / (n_subj * n_feat):.4%})")
        print(f"  exact zeros, per subject     min {int(zeros_per_subj.min())}, median "
              f"{np.median(zeros_per_subj):.1f}, max {int(zeros_per_subj.max())} "
              f"of {n_feat} features (n={n_subj} subjects)")
        print(f"  of which excluded by MAD     {n_excl} of {n_feat} features "
              f"({n_excl / n_feat:.4%}), identical for every subject")
        print(f"  DECLINED BY THE SEARCH       min {int(declined.min())}, median "
              f"{np.median(declined):.1f}, max {int(declined.max())} of "
              f"{n_feat - n_excl} perturbable features "
              f"(pooled {declined.sum() / (n_subj * max(n_feat - n_excl, 1)):.4%})")
        if (declined < 0).any():
            print("  INCONSISTENT: some subjects show fewer exact zeros than the run's own "
                  "excluded count, so\n  the two numbers do not describe the same feature axis.")

    print(f"\nREACH (cell types the {REACH_TOP_K} largest single features touch, "
          f"position // {n_genes})")
    if "top_k_per_subject" in summary and int(summary["top_k_per_subject"]) != REACH_TOP_K:
        print(f"  note: this run records top_k_per_subject = {summary['top_k_per_subject']}; "
              f"reach is computed at a fixed\n  {REACH_TOP_K} features so the count means the same "
              "thing in every arm.")
    top_idx = np.argsort(-np.abs(delta), axis=1)[:, :REACH_TOP_K]
    ct_of_top = top_idx // n_genes
    per_subj_touched = np.array([len(np.unique(row)) for row in ct_of_top])
    union = np.unique(ct_of_top)
    never = [cts[i] for i in range(n_ct) if i not in set(union.tolist())]
    print(f"  union over subjects          {len(union)} of {n_ct} cell types touched "
          f"(n={n_subj} subjects x {REACH_TOP_K} features)")
    print(f"  per subject                  min {int(per_subj_touched.min())}, median "
          f"{np.median(per_subj_touched):.1f}, max {int(per_subj_touched.max())} of {n_ct} "
          "cell types")
    print(f"  never touched by any subject {len(never)} of {n_ct} cell types")
    if never:
        print(f"    {', '.join(never)}")
    print(f"  deployed squared-L2 reference: {BASELINE_REACH_TOUCHED} of {BASELINE_N_CT} touched, "
          f"{BASELINE_REACH_NEVER} never touched")

    print(f"\n  substrate order in the rank columns: {', '.join(SUBSTRATE)}")
    print("  meanAbsRho is a dimensionless Spearman rho, |.| averaged over "
          f"{len(regions)} SEA-AD regions; lower is better\n  ONLY when impliedVar > 0, since a "
          "near-constant score vector is uncorrelated with everything.")
    print("  impliedVar is in the reduction's own units SQUARED, so it is comparable DOWN a "
          "reduction's two\n  arms and not ACROSS reductions. sprd/err is dimensionless.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
