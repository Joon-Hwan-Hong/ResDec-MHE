"""Abundance-preserving floor for the four-method moderation consensus.

WHY THIS EXISTS. The moderation-only consensus ranks the 31 cell types by how many genes
reach RRA Storey q < 0.10 in that cell type, and that ranking is the project's headline
substrate result. A count at a threshold inherits POWER: a cell type sampled at more cells
per donor has a quieter pseudobulk and therefore supports more detections at the same
effect size. Measured against median cells per donor over the 16 cell types present in the
tissue, the count correlates at Spearman +0.7314 (p 0.0013). Every sibling per-cell-type
ordering in this project has been put through an abundance control; this one had not been.

The confound does NOT retire the arm. The question a control has to answer is whether the
ORDERING survives when abundance is held constant and the biology is removed.

THE ARM x VARIABLE TABLE. Written before any code, because a floor is only a floor if it
differs from its arm in the variables the claim rests on and in no others.

    variable                                          arm          floor        held?
    --------------------------------------------------------------------------------
    cells per donor per cell type (abundance)         real         real         HELD
    per-(CT, gene) pseudobulk mean and sd over donors real         real         HELD
    per-CT donor-level covariance, gene-gene covar    real         real         HELD
    cross-cell-type dependence between channels       real         real         HELD
    zero / absent-donor pattern count per cell type   real         real         HELD
    method coverage (which pairs each method fits)    real         real         HELD
    gene panel, cell-type roster, test count 148,335  real         real         HELD
    pathology-to-cognition relation in the cohort     real         real         HELD
    global Storey q calibration over all rows         real         real         HELD
    ALIGNMENT of expression with (gpath, cogn_global) real         DESTROYED    varied
    cross-method gene-level agreement                 real         DESTROYED    consequence

THE FLOOR. One permutation of the DONOR axis of the (516, 31, 4785) pseudobulk array,
shared across every cell type and gene, with the cohort table left alone. Donor i's whole
expression profile moves to donor j's covariate row. Every column's multiset of values is
unchanged, so each cell type keeps its own noise level, its own zero fraction and its own
coverage exactly; the (gpath, cogn_global) pair stays welded together, so the pathology-to-
cognition relation the moderation is measured inside is untouched. What dies is the
alignment between expression and the two outcome variables, which is the entire estimand.
A shared permutation rather than a per-cell-type one, because independent permutations
would also destroy the dependence BETWEEN cell types and so change the global Storey q
calibration for a reason that has nothing to do with abundance.

WHAT IS RE-RUN, AND WHY IT HAS TO BE. The consensus is a pure function of a
(148335, 4) p-matrix, so a floor built by shuffling that matrix is cheap. It is also the
wrong floor: shuffling p-values inside a cell type preserves that cell type's per-method
p-value marginal, which is where the signal lives, so it varies the wrong variable. The
only floor that holds abundance and destroys biology is one that re-runs the four
moderation methods on permuted data. Each draw costs a full pass of gcm_independence,
formal_mediation, interaction_term_de and quantile_regression.

FIDELITY. The four methods are dispatched through ``run_cohort_inference._run_one_method``,
the same entry point that produced the canonical inputs, with the same seed, q threshold and
quantile SE method. The p-matrix is assembled by ``run_moderation_only_consensus``'s own
loader reading the per-draw CSVs, and the consensus by its own ``build_per_gene_consensus``
and ``build_per_ct_localization``. Nothing is reimplemented here; mediation runs its
stacked bootstrap (``batched_bootstrap``), which keeps the reference resamples and rule.

COVARIATES. ``--covariates meta_review_20261008`` adds the donor-level adjustment set
(age at death, sex, education, post-mortem interval with a missingness indicator, input
source) and each population's log1p nucleus count as main effects in all four methods.
Reassignment still permutes only the expression donor axis and leaves the clinical table,
donor-level covariates included, where it is. The nucleus count is the exception: it is a
property of the expression profile (how many nuclei were averaged into that row), so it
moves with the expression it describes. Holding it fixed would pair donor i's expression
with donor j's sampling depth and make the floor differ from the arm in a second variable.

DRAW 0 IS THE IDENTITY. It applies the identity permutation and therefore has to reproduce
the stored per-cell-type table. It is the guard that the re-run path is the same
measurement as the arm; without it a floor computed by a different code path is not
comparable to the arm it is supposed to bound.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.run_cohort_inference import (  # noqa: E402
    _DEFAULT_OUTCOME_COL,
    _DEFAULT_PATHOLOGY_COL,
    _load_inputs,
    _run_one_method,
)
from scripts.resdec_mhe.resilience_ops.run_moderation_only_consensus import (  # noqa: E402
    MODERATION_METHODS,
    build_per_ct_localization,
    build_per_gene_consensus,
    load_moderation_p_matrix,
)

OUT_DIR = ROOT / "outputs/canonical/interpretability/moderation_abundance_floor"

# Canonical run settings, read off the four provenance.json files under
# cohort_inference/. Any drift here makes the floor a different measurement
# from the arm, so they are named rather than defaulted.
CANONICAL_SEED = 42
CANONICAL_Q_THRESHOLD = 0.10
CANONICAL_QUANT_SE = "analytic"
CANONICAL_STABILITY_BOOTSTRAP = 0  # the OUTER loop; 0 in every stored provenance

# A draw keeps only `p` and `effect_sign`, which the mediation jackknife (BCa
# endpoints only) never touches, so it is skipped. The bootstrap runs as stacked
# arrays: same resamples and acceptance rule, equal to the reference to rounding.
HELPER_OVERRIDES = {"formal_mediation": {"bca_ci": False, "batched_bootstrap": True}}

# Permutation seed base. Draw k uses default_rng(PERM_SEED_BASE + k).
PERM_SEED_BASE = 20260827


def _parse_draws(spec: str) -> list[int]:
    """Expand a draw spec such as ``0-10`` or ``0,3,7`` into a sorted index list."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def donor_permutation(n_subj: int, draw: int) -> np.ndarray:
    """Donor-axis permutation for draw ``draw``; draw 0 is the identity.

    Draw 0 returning ``arange`` is load-bearing: it makes draw 0 a reproduction of
    the arm through the floor's own code path, not merely a similar computation.
    """
    if draw == 0:
        return np.arange(n_subj)
    rng = np.random.default_rng(PERM_SEED_BASE + draw)
    return rng.permutation(n_subj)


def run_draw(
    *,
    draw: int,
    pseudobulk: np.ndarray,
    cohort_df,
    cell_type_names: list[str],
    gene_names: list[str],
    out_dir: Path,
    n_jobs: int,
    outcome_col: str = _DEFAULT_OUTCOME_COL,
    pathology_col: str = _DEFAULT_PATHOLOGY_COL,
    covariate_cols: tuple[str, ...] | list[str] = (),
    ct_covariate_cols: dict[str, list[str]] | None = None,
) -> dict:
    """Run the four methods on one permuted pseudobulk and build the consensus.

    Writes the four per-(CT, gene) CSVs under ``out_dir/draw_XXX/<method>/`` so the
    canonical loader can read them unchanged, then the per-draw summary JSON.

    ``covariate_cols`` stay with the clinical row. The columns named in
    ``ct_covariate_cols`` describe the expression profile, so their rows are permuted
    with the same donor permutation as the pseudobulk.
    """
    draw_dir = out_dir / f"draw_{draw:03d}"
    draw_dir.mkdir(parents=True, exist_ok=True)

    perm = donor_permutation(pseudobulk.shape[0], draw)
    pb = pseudobulk[perm]
    n_fixed = int((perm == np.arange(len(perm))).sum())
    expression_bound = sorted({c for cols in (ct_covariate_cols or {}).values() for c in cols})
    if expression_bound:
        cohort_df = cohort_df.copy()
        cohort_df[expression_bound] = cohort_df[expression_bound].to_numpy()[perm]

    runtimes: dict[str, float] = {}
    for method in MODERATION_METHODS:
        csv_path = draw_dir / method / "per_ct_gene.csv"
        if csv_path.is_file():
            print(f"  [draw {draw}] {method}: present, skipping", flush=True)
            continue
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        result, _per_ct_native, _rt = _run_one_method(
            method=method,
            pseudobulk=pb,
            cohort_df=cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            n_bootstrap=CANONICAL_STABILITY_BOOTSTRAP,
            q_threshold=CANONICAL_Q_THRESHOLD,
            n_jobs=n_jobs,
            seed=CANONICAL_SEED,
            quant_se_method=CANONICAL_QUANT_SE,
            outcome_col=outcome_col,
            pathology_col=pathology_col,
            covariate_cols=covariate_cols,
            ct_covariate_cols=ct_covariate_cols,
            helper_overrides=HELPER_OVERRIDES.get(method),
        )
        main = result["main"]
        # Only the columns the canonical loader reads. _resolve_p_column takes `p`
        # and _resolve_effect_sign takes `effect_sign`, so this subset produces the
        # identical p / sign matrix a full CSV would.
        main[["cell_type", "gene", "p", "effect_sign"]].to_csv(csv_path, index=False)
        runtimes[method] = time.time() - t0
        print(
            f"  [draw {draw}] {method}: {runtimes[method]:.1f}s -> {csv_path}",
            flush=True,
        )

    key_df, p_matrix, _sign_matrix, method_names = load_moderation_p_matrix(
        cohort_dir=draw_dir
    )
    consensus = build_per_gene_consensus(key_df, p_matrix, method_names)
    per_ct = build_per_ct_localization(consensus)

    payload = {
        "draw": draw,
        "is_identity": draw == 0,
        "perm_seed": None if draw == 0 else PERM_SEED_BASE + draw,
        "n_donors": int(pseudobulk.shape[0]),
        "n_donors_left_in_place_by_the_permutation": n_fixed,
        "n_rows": int(len(consensus)),
        "n_cell_types": int(per_ct["cell_type"].nunique()),
        "methods": list(method_names),
        "covariate_cols": list(covariate_cols),
        "expression_bound_covariate_cols": expression_bound,
        "runtimes_sec": runtimes,
        "helper_overrides": {m: HELPER_OVERRIDES[m] for m in runtimes if m in HELPER_OVERRIDES},
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "per_cell_type": [
            {
                "cell_type": r["cell_type"],
                "n_sig_rra_q": int(r["n_sig_rra_q"]),
                "n_sig_cct_q": int(r["n_sig_cct_q"]),
                "min_rra_p": float(r["min_rra_p"]),
                "min_cct_p": float(r["min_cct_p"]),
                "rra_rank": int(r["rra_rank"]),
            }
            for _, r in per_ct.iterrows()
        ],
    }
    (draw_dir / "summary.json").write_text(json.dumps(payload, indent=2))
    print(
        f"  [draw {draw}] total sig genes {int(per_ct['n_sig_rra_q'].sum())}; "
        f"wrote {draw_dir / 'summary.json'}",
        flush=True,
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--draws", default="0-20",
        help="Draw indices to run, e.g. '0-20' or '0,1,5'. Draw 0 is the identity "
             "reproduction check. Completed draws are skipped.",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="joblib workers handed to each method. Default -1 (all cores).",
    )
    parser.add_argument(
        "--load-jobs", type=int, default=None,
        help="Threads for the per-subject pseudobulk loader.",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    # The arm is three values, and they were hardwired. A floor for the decline consensus needs the
    # decline cohort table and its outcome column, which every function below already accepts.
    parser.add_argument(
        "--cohort-parquet", type=Path,
        default=ROOT / "cache/metadata_cohort_filtered.parquet",
        help="Cohort table. The decline arm uses cache/metadata_cohort_decline_slope.parquet.",
    )
    parser.add_argument("--outcome-col", default=_DEFAULT_OUTCOME_COL)
    parser.add_argument("--pathology-col", default=_DEFAULT_PATHOLOGY_COL)
    parser.add_argument(
        "--covariates", choices=("none", "meta_review_20261008"), default="none",
        help="Adjustment set added as main effects to all four methods. "
             "'meta_review_20261008' = age at death, sex, education, post-mortem interval "
             "(median-imputed, with a missingness indicator), input source, and the "
             "population's log1p nucleus count. Requires a non-default --out-dir.",
    )
    parser.add_argument(
        "--component-map", type=Path,
        default=ROOT / "outputs/canonical/interpretability/loco_donor_component_map.json",
        help="Per-donor input-source labels (key 'assign'); read only with --covariates.",
    )
    args = parser.parse_args()

    draws = _parse_draws(args.draws)
    if args.covariates != "none" and args.out_dir.resolve() == OUT_DIR.resolve():
        # The unadjusted draws live there, and completed draws are skipped, so an adjusted
        # run into the same tree would silently return the unadjusted floor.
        parser.error("--covariates needs its own --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pseudobulk, cohort_df, cell_type_names, gene_names = _load_inputs(
        cohort_parquet=Path(args.cohort_parquet),
        precomputed_dir=ROOT / "data/precomputed",
        gene_names_npy=ROOT / "data/precomputed/gene_names.npy",
        n_jobs=args.load_jobs,
        outcome_col=args.outcome_col,
        pathology_col=args.pathology_col,
    )
    covariate_cols: list[str] = []
    ct_covariate_cols: dict[str, list[str]] | None = None
    if args.covariates == "meta_review_20261008":
        from src.analysis.cohort_inference.donor_covariates import (
            build_donor_covariates,
            load_component_assign,
        )
        from src.analysis.pseudobulk_io import load_pseudobulk_matrix

        cell_counts = load_pseudobulk_matrix(
            precomputed_dir=ROOT / "data/precomputed",
            subject_ids=cohort_df["ROSMAP_IndividualID"].astype(str).tolist(),
            field="cell_counts", n_jobs=args.load_jobs, log_every=0,
        )
        cohort_df, covariate_cols, ct_covariate_cols, definitions = build_donor_covariates(
            cohort_df,
            component_assign=load_component_assign(args.component_map),
            cell_counts=cell_counts,
            cell_type_names=cell_type_names,
        )
        (args.out_dir / "covariates.json").write_text(json.dumps({
            "covariate_set": args.covariates,
            "covariate_cols": covariate_cols,
            "ct_covariate_cols": ct_covariate_cols,
            "reassignment": "expression donor axis permuted; clinical table and donor-level "
                            "covariates fixed; nucleus-count covariate permuted with expression",
            "definitions": definitions,
        }, indent=2, default=str))
    print(
        f"pseudobulk {pseudobulk.shape}; running draws {draws}; "
        f"covariates {args.covariates}",
        flush=True,
    )

    for draw in draws:
        done = args.out_dir / f"draw_{draw:03d}" / "summary.json"
        if done.is_file():
            print(f"draw {draw}: already complete, skipping", flush=True)
            continue
        t0 = time.time()
        run_draw(
            draw=draw,
            pseudobulk=pseudobulk,
            cohort_df=cohort_df,
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            out_dir=args.out_dir,
            n_jobs=args.n_jobs,
            outcome_col=args.outcome_col,
            pathology_col=args.pathology_col,
            covariate_cols=covariate_cols,
            ct_covariate_cols=ct_covariate_cols,
        )
        print(f"draw {draw}: {time.time() - t0:.1f}s wall", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
