"""Pathway (GSEA) driver over the per-gene attribution layer (Task 2.4, P2 primary unit).

Reads the Task-2.3 per-gene importance json (``per_gene_importance.json``), ranks the HVG
panel per target, and runs the pinned ``gsea_from_captum`` recipe (Enrichr
over-representation vs Hallmark / Reactome / KEGG with the HVG background, plus the
AD-GWAS hypergeometric) on each of the THREE targets ``base`` / ``residual`` /
``composite``.

RANKING RULE. The per-gene importance is already mean over subjects of ``|Delta_g|``, the
same statistic the Captum-IG pathway layer ranks on, so the queried list is the top-K
genes by DESCENDING importance mapped through ``gene_names.npy`` (panel order, stable
ties). The per-gene layer has no cell-type axis, so only the global scope exists.

BACKGROUND. The Enrichr background and the AD-GWAS universe are BOTH the full HVG panel
the model actually saw. Supplying a background makes gseapy use its LOCAL hypergeometric
over-representation path; that is the deployed behaviour of ``gsea_from_captum`` and is
preserved here.

Cohort seam (identical to run_per_gene_faithfulness / run_occlusion):
  * ``rosmap`` (default) -- reads
    ``outputs/canonical/interpretability/whole_model/per_gene/per_gene_importance.json``,
    writes ``outputs/canonical/interpretability/whole_model/pathway/pathway_gsea.json``.
  * ``seaad`` (``--region <R>``) -- reads
    ``outputs/replication/seaad/whole_model/per_gene/<R>/per_gene_importance.json``,
    writes ``outputs/replication/seaad/whole_model/pathway/<R>/pathway_gsea.json``.

This driver is CPU-only and does no model inference; its only external dependency is the
Enrichr network call, which ``--skip-enrichr`` disables (AD-GWAS overlap still runs).

Outputs:
  * ``pathway_gsea.json``            -- the 3-target gene lists, top-N terms per database,
    ``n_terms_total``, the AD-GWAS overlap, the P9 support counts + caveat, provenance.
  * ``gsea_<database>_<target>.csv`` -- the FULL post-``min_overlap`` term table per
    (target, database), mirroring the reference. Enrichr libraries are versioned
    server-side, so terms below the top-N are not recoverable on a later rerun.

Usage (ROSMAP):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_pathway_gsea.py --cohort rosmap
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.pathway import (
    DEFAULT_DATABASES,
    DEFAULT_MIN_OVERLAP,
    DEFAULT_TOP_K_GLOBAL,
    DEFAULT_TOP_TERMS_PER_DB,
    pathway_enrichment,
    top_k_gene_list,
)
from src.analysis.whole_model.brackets import BRACKETS, RAW, bracket_out_dir
from src.utils.provenance import git_sha

from scripts.resdec_mhe.interpretability.gsea_from_captum import _safe_list_name

logger = logging.getLogger("run_pathway_gsea")

_TARGETS = ("base", "residual", "composite")

_ROSMAP_PER_GENE = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/per_gene"
)
_SEAAD_PER_GENE_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/per_gene"
)
_ROSMAP_OUT = _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/pathway"
_SEAAD_OUT_ROOT = _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/pathway"

_SCORING = (
    "Pathway (P2 primary unit) over the per-gene layer. Gene list = the top-K genes by "
    "DESCENDING per-gene importance (already mean over subjects of |Delta_g|, the same "
    "statistic the Captum-IG global scope ranks on), mapped through the gene_names.npy "
    "HVG panel order with stable tie-breaking (equal importance keeps panel order). "
    "Enrichment = gseapy Enrichr over-representation per database with background = the "
    "FULL HVG panel the model saw, which switches gseapy to its LOCAL hypergeometric "
    "over-representation path (deliberate: the HVG panel, not the global 20k Enrichr "
    "background, is the universe the model actually saw). Terms are filtered at "
    "min_overlap and the top terms per database by adjusted p are kept. The AD-GWAS "
    "overlap is a one-sided hypergeometric against the curated Bellenguez-2022 + "
    "Wightman-2021 reference restricted to the same HVG universe. The per-gene layer has "
    "no cell-type axis, so only the global scope applies. The FULL post-min_overlap term "
    "table per (target, database) is written alongside as gsea_<database>_<target>.csv; "
    "n_terms_total records its pre-truncation row count."
)

# The P9 support asymmetry of the BASE target, stamped in every output json.
_BASE_SUPPORT_CAVEAT = (
    "Base-target support asymmetry (P9): the base per-gene delta is EXACTLY zero for every "
    "gene the fold top-2000 feature selection cannot reach, so the base target's ranking is "
    "drawn from a RESTRICTED gene support (n_nonzero_importance below) while the "
    "over-representation background is the FULL HVG panel, which the pinned recipe requires "
    "and which is NOT changed here. The excluded genes are not a random subset (they are the "
    "genes the selection dropped), so the enrichment null over-states how many genes the "
    "base top-K could have been drawn from and the base-target enrichment p-values are "
    "ANTI-CONSERVATIVE relative to the residual target, whose per-gene importance has "
    "full-panel support. Compare targets on rank/overlap, not on p-value magnitude. "
    "The AD-GWAS hypergeometric shares the same universe and the same caveat. "
    "COMPOSITE IS NOT AN INDEPENDENT COMPARATOR: it correlates with base at Spearman "
    "0.9714 and shares 197 of its top 200 genes, so comparing base against composite "
    "compares base against a near-copy of itself. Only the residual target is "
    "independent (46 of its top 200 are base-zero genes; top-200 overlap with base "
    "12/200). "
    "AND THE ANTI-CONSERVATIVE ARM IS THE ONE THAT SHOWS ENRICHMENT, so this caveat is "
    "load-bearing rather than a formality: it must be discharged before any base-target "
    "enrichment is reported, not noted beside it. "
    "SEPARATELY, THE RANKING ITSELF IS DILUTED. Base per-gene importance averages "
    "|delta| over ALL subjects while a gene reachable in only one fold is nonzero for "
    "roughly 1/n_folds of them, so importance rises with feature-selection STABILITY: "
    "Spearman(importance, folds reaching the gene) = +0.8238 on ROSMAP (n=4785), with "
    "mean importance climbing 13.4x from 1-fold to 5-fold genes. Recomputing over only "
    "the reaching folds changes the ROSMAP top-200 by 70 genes. The convention is "
    "defensible (out-of-fold, an unreachable gene does not move that donor's "
    "prediction) but it makes the ranking partly a ranking of XGBoost selection "
    "stability, which is a property of the PIPELINE and therefore recurs in every "
    "cohort the pipeline is run on. Cross-cohort recurrence of a term is NOT evidence "
    "against this artifact, because the artifact predicts it."
)


# Power bound for the AD-GWAS hypergeometric, stamped so a null is not read as a negative.
_AD_GWAS_POWER_NOTE = (
    "AD-GWAS POWER: with 38 curated GWAS genes present in the 4785-gene universe and a "
    "top-K sample of 200, the expected overlap under the null is 200*38/4785 = 1.59, and "
    "n_overlap >= 5 is required to reach p < 0.05. An observed overlap of 1 or 2 is the "
    "NULL EXPECTATION and must be reported as UNDERPOWERED, never as evidence of absence."
)


def _load_per_gene_importance(path: Path) -> dict:
    """Read the Task-2.3 per-gene importance json and validate the 3 target vectors."""
    if not path.is_file():
        raise ValueError(
            f"per-gene importance json not found at {path}; run "
            "run_per_gene_faithfulness.py for this cohort/region first."
        )
    summary = json.loads(path.read_text())
    per_gene = summary.get("per_gene_importance")
    if not isinstance(per_gene, dict):
        raise ValueError(
            f"{path} has no 'per_gene_importance' mapping; it is not a Task-2.3 per-gene "
            "output."
        )
    missing = [t for t in _TARGETS if t not in per_gene]
    if missing:
        raise ValueError(
            f"{path} is missing per-gene importance for target(s) {missing}; all of "
            f"{list(_TARGETS)} are required (P2 reports all three targets)."
        )
    return summary


def _resolve_per_gene_json(args: argparse.Namespace) -> Path:
    """The per-gene layer this pathway run reads, RESPECTING the bracket.

    Without a bracket seam here the default always pointed at the RAW per-gene output, so
    a scale-align pathway run required the operator to hand-pass both `--per-gene-json`
    and `--out-dir`, and getting either wrong silently produced a scale-align enrichment
    computed from raw importances, or clobbered the raw arm at the same filename. The
    sibling producer (`run_per_gene_faithfulness.py`) has had this seam all along.
    """
    if getattr(args, "per_gene_json", None) is not None:
        return Path(args.per_gene_json)
    base = (
        _SEAAD_PER_GENE_ROOT / args.region if args.cohort == "seaad" else _ROSMAP_PER_GENE
    )
    return bracket_out_dir(base, getattr(args, "bracket", RAW)) / "per_gene_importance.json"


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "out_dir", None) is not None:
        return Path(args.out_dir)
    base = _SEAAD_OUT_ROOT / args.region if args.cohort == "seaad" else _ROSMAP_OUT
    # raw keeps the pre-bracket path; a bracket arm gets its own subdirectory, so the two
    # cannot share a filename.
    return bracket_out_dir(base, getattr(args, "bracket", RAW))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort whose per-gene layer to enrich. 'seaad' requires --region.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC). Required when --cohort=seaad.",
    )
    p.add_argument(
        "--per-gene-json", type=Path, default=None,
        help="Task-2.3 per_gene_importance.json to enrich. Default: the cohort/region "
             "per_gene output dir.",
    )
    p.add_argument(
        "--gene-names-npy", type=Path,
        default=_WORKTREE_ROOT / "data/precomputed/gene_names.npy",
        help="HVG panel symbols, positionally aligned with the per-gene importance "
             "vectors. Doubles as the Enrichr background and the AD-GWAS universe.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir. Default: outputs/canonical/interpretability/whole_model/pathway "
             "for rosmap; outputs/replication/seaad/whole_model/pathway/<region> for seaad.",
    )
    p.add_argument(
        "--top-k-global", type=int, default=DEFAULT_TOP_K_GLOBAL,
        help="Top-K genes per target's gene list (gsea_from_captum default 200).",
    )
    p.add_argument(
        "--databases", nargs="+", default=list(DEFAULT_DATABASES),
        help="Enrichr library names (gsea_from_captum defaults).",
    )
    p.add_argument(
        "--min-overlap", type=int, default=DEFAULT_MIN_OVERLAP,
        help="Minimum gene overlap for a term to be reported.",
    )
    p.add_argument(
        "--top-terms-per-db", type=int, default=DEFAULT_TOP_TERMS_PER_DB,
        help="Terms kept per database, by adjusted p.",
    )
    p.add_argument(
        "--skip-enrichr", action="store_true",
        help="Skip the Enrichr network calls; run the AD-GWAS overlap only (offline).",
    )
    p.add_argument(
        "--bracket", choices=list(BRACKETS), default=RAW,
        help=(
            "Which per-gene arm to read and where to write. Mirrors the seam on "
            "run_per_gene_faithfulness.py. `raw` (default) keeps the pre-bracket paths; "
            "`scale-align` reads the scale-aligned per-gene layer and writes to its own "
            "subdirectory, so the two arms can neither be confused nor overwrite each "
            "other at a shared filename."
        ),
    )
    return p


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region whose per-gene "
            "layer to enrich, e.g. DFC/MTG/MEC); got --region=None."
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    t_start = time.time()

    per_gene_json = _resolve_per_gene_json(args)
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = _load_per_gene_importance(per_gene_json)
    gene_names = [str(g) for g in np.load(args.gene_names_npy, allow_pickle=True)]
    # The AD-GWAS universe is the DEDUPLICATED panel, so universe_size is reported from the
    # same object the hypergeometric uses (one definition of the name, not two).
    universe_size = len(frozenset(gene_names))
    logger.info(
        "per-gene source %s | HVG panel %d genes (%d unique) | targets %s",
        per_gene_json, len(gene_names), universe_size, list(_TARGETS),
    )

    # --skip-enrichr is expressed as an EMPTY database list: the AD-GWAS hypergeometric
    # (no network) still runs for every target, and no Enrichr call is made at all.
    databases = [] if args.skip_enrichr else list(args.databases)
    if args.skip_enrichr:
        logger.warning("skipping Enrichr per --skip-enrichr (AD-GWAS overlap only)")

    per_target: dict[str, dict] = {}
    for target in _TARGETS:
        importance = np.asarray(
            summary["per_gene_importance"][target], dtype=np.float64
        )
        gene_list = top_k_gene_list(importance, gene_names, top_k=args.top_k_global)

        def _write_full_frame(database: str, df, _target: str = target) -> None:
            """Persist the FULL post-min_overlap term table (mirrors the reference)."""
            csv_path = out_dir / f"gsea_{_safe_list_name(database)}_{_target}.csv"
            df.to_csv(csv_path, index=False)
            logger.info("wrote %s (%d terms)", csv_path.name, len(df))

        result = pathway_enrichment(
            gene_list=gene_list,
            background=gene_names,
            databases=databases,
            min_overlap=args.min_overlap,
            top_terms_per_db=args.top_terms_per_db,
            on_frame=_write_full_frame,
        )
        n_nonzero = int(np.count_nonzero(importance))
        per_target[target] = {
            "gene_list": gene_list,
            "enrichment": result["enrichment"],
            "n_terms_total": result["n_terms_total"],
            "ad_gwas_overlap": result["ad_gwas_overlap"],
            # P9 support: the base target's importance is exactly zero off the fold
            # top-2000-reachable gene set, so its drawable support is smaller than the
            # background it is tested against (see _BASE_SUPPORT_CAVEAT).
            "n_nonzero_importance": n_nonzero,
            "n_zero_importance": int(importance.shape[0] - n_nonzero),
        }
        logger.info(
            "target %s: %d genes queried (support %d/%d nonzero), AD-GWAS overlap %d "
            "(p=%.3g), terms per db %s",
            target, len(gene_list), n_nonzero, importance.shape[0],
            result["ad_gwas_overlap"]["n_overlap"],
            result["ad_gwas_overlap"]["p_hypergeometric"],
            result["n_terms_total"],
        )

    # run_enrichr_for_gene_list swallows network/HTTP errors into an EMPTY frame, so a
    # total outage is shaped exactly like a genuine null. An all-zero term count across
    # EVERY target and database is far more likely the former, and it must not be written
    # out as a well-formed "no enriched pathways" result for the P2 primary unit.
    if not args.skip_enrichr and all(
        n == 0 for t in _TARGETS for n in per_target[t]["n_terms_total"].values()
    ):
        raise ValueError(
            "every Enrichr call returned 0 terms across all targets and databases; "
            "run_enrichr_for_gene_list swallows network/HTTP errors into an empty frame, "
            "so this is a probable network failure, not a null result. Re-run, or pass "
            "--skip-enrichr to record an AD-GWAS-only output deliberately."
        )

    payload = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "targets": list(_TARGETS),
        "top_k_global": int(args.top_k_global),
        "databases": databases,
        "per_target": per_target,
        "scoring": _SCORING,
        "caveat": _BASE_SUPPORT_CAVEAT,
        "ad_gwas_power_note": _AD_GWAS_POWER_NOTE,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "source_per_gene_json": str(per_gene_json),
            "gene_names_npy": str(args.gene_names_npy),
            "universe_size": universe_size,
            "bracket": getattr(args, "bracket", RAW),
            "min_overlap": int(args.min_overlap),
            "top_terms_per_db": int(args.top_terms_per_db),
            "enrichr_skipped": bool(args.skip_enrichr),
            "selected_primitive": summary.get("selected_primitive"),
            "n_subjects": summary.get("n_subjects"),
            "per_gene_region": summary.get("region"),
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        },
    }
    out_path = out_dir / "pathway_gsea.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("wrote %s (%d targets)", out_path, len(per_target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
