"""Distributional resilience analyses on raw per-subject pseudobulk.

Complement to ``run_resilience_analyses.py`` (which operates on Captum
attributions). Here raw pseudobulk is the signal and the question is: does
resilient vs. vulnerable expression differ distributionally (Wasserstein) or
is any gene reproducibly selected across subject resamples (stability
selection)?

These are MODEL-DEFINED probes. The resilient / vulnerable split is a
quantile split of the MODEL's signed error (``target - prediction``), so what
they characterise is the structure of the model's own errors on raw
expression, not a property of the data alone.

Subcommands (each writes a JSON to ``--out-dir``):

    wasserstein  — per cell type, per gene Wasserstein-1 distance between
                   resilient and vulnerable raw expression distributions.

    stability    — per cell type stability selection (|rank-biserial| ≥
                   threshold in ≥ pi_threshold of resamples).

Cohorts
-------
``--cohort rosmap`` (default) is the deployed path: the canonical residual
CSV, ``data/precomputed`` pseudobulk, the canonical output dir.

``--cohort seaad`` requires ``--region`` and swaps ONLY the input SOURCES for
that region's SEA-AD substrate: the pinned per-region residual CSV under
``outputs/replication/seaad/whole_model/composite_predictions``, the region's
pseudobulk ``.pt`` directory, and the shared SEA-AD gene panel. The split
rule, the statistic and the per-cell-type reduction are identical on both
cohorts, and the split is quantile-based, hence rank-based: SEA-AD's
``prediction`` column is on the ROSMAP cognition scale while its ``target``
is SEA-AD's harmonized composite, and only the RANK ordering of that
difference transports.

Cell-type names come from :data:`src.data.constants.CELL_TYPE_ORDER` —
this is the same CT-index convention used everywhere else in the
codebase (pseudobulk loader, model forward, Captum orchestrator).

Provenance JSON lists input paths, quartile config, n_resilient /
n_vulnerable, seed, and git SHA, plus the flat cohort / region / arm stamps
:func:`src.analysis.whole_model.inputs.stamp_provenance` writes.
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

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.analysis.resilience_distributional import (
    stability_selection,
    wasserstein_per_celltype,
)
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    stamp_provenance,
)
from src.data.constants import CELL_TYPE_ORDER
from src.utils.provenance import git_sha

logger = logging.getLogger(__name__)

# ROSMAP input / output defaults, resolved in :func:`_resolve_cohort_paths` rather
# than as argparse defaults so the cohort branch can supply its own without losing
# the ability to tell an explicit flag from an untouched default.
_ROSMAP_RESIDUAL_CSV = "outputs/canonical/interpretability/residual_per_subject.csv"
_ROSMAP_PRECOMPUTED_DIR = "data/precomputed"
_ROSMAP_GENE_NAMES_NPY = "data/precomputed/gene_names.npy"
_ROSMAP_OUT_DIR = "outputs/canonical/interpretability/distributional_resilience"

# SEA-AD substrate roots, relative to the repo-root cwd this script is run from.
# The residual CSV is the PINNED per-region collapse of the composite predictions
# (columns ``subject_id, target, prediction, residual``), the same file the
# counterfactual driver selects SEA-AD subjects from.
_SEAAD_RESIDUAL_ROOT = "outputs/replication/seaad/whole_model/composite_predictions"
_SEAAD_PSEUDOBULK_ROOT = "outputs/replication/seaad/pseudobulk"
_SEAAD_INTERP_ROOT = "outputs/replication/seaad/interpretability"

# Estimand stamps: what the per-cell-type payload of each subcommand IS.
_ESTIMAND_WASSERSTEIN = "wasserstein1_resilient_vs_vulnerable"
_ESTIMAND_STABILITY = "selection_frequency_over_resamples"

# The one property of the SEA-AD label that changes how its numbers are read.
# Stated once, on the seaad path only.
_SEAAD_LABEL_SCALE_NOTE = (
    "SEA-AD 'prediction' is on the ROSMAP cognition scale while 'target' is "
    "SEA-AD's harmonized composite; the frozen base rank-transfers but its "
    "absolute scale does not. This split is quantile-based, hence rank-based, "
    "and is well defined under that property."
)


def _load_cell_type_names(n_ct: int) -> list[str]:
    """Return axis-aligned cell-type names of length ``n_ct``.

    Uses the authoritative :data:`src.data.constants.CELL_TYPE_ORDER` —
    the same CT-index convention used everywhere else in the codebase
    (pseudobulk loader, model forward, Captum orchestrator).
    """
    if n_ct != len(CELL_TYPE_ORDER):
        logger.warning(
            "n_ct=%d != len(CELL_TYPE_ORDER)=%d; truncating/padding",
            n_ct, len(CELL_TYPE_ORDER),
        )
    return list(CELL_TYPE_ORDER[:n_ct])


def _split_resilient_vs_vulnerable(
    residual_csv: Path, quartile_fraction: float,
) -> tuple[list[str], np.ndarray, int, int]:
    df = pd.read_csv(residual_csv)
    id_col = (
        "ROSMAP_IndividualID"
        if "ROSMAP_IndividualID" in df.columns
        else df.columns[0]
    )
    df = df.rename(columns={id_col: "subject_id"})
    finite = np.isfinite(df["residual"])
    q_lo = df.loc[finite, "residual"].quantile(quartile_fraction)
    q_hi = df.loc[finite, "residual"].quantile(1 - quartile_fraction)
    df["group"] = "middle"
    df.loc[df["residual"] >= q_hi, "group"] = "resilient"
    df.loc[df["residual"] <= q_lo, "group"] = "vulnerable"
    keep = df[df["group"].isin(("resilient", "vulnerable"))].copy()
    ids = keep["subject_id"].astype(str).tolist()
    is_resilient = (keep["group"] == "resilient").to_numpy()
    return ids, is_resilient, int(is_resilient.sum()), int((~is_resilient).sum())


def _resolve_cohort_paths(args: argparse.Namespace) -> None:
    """Fill the four input / output paths IN PLACE for ``args.cohort``.

    An explicitly passed flag always wins, on either cohort. Only the untouched
    ``None`` defaults are resolved here, which is what lets one flag override a
    single SEA-AD path without reverting the other three to ROSMAP's.

    Raises
    ------
    ValueError
        If ``--cohort seaad`` was passed without ``--region``, or with a region
        outside the SEA-AD roster. A mistyped region would otherwise resolve to a
        directory that does not exist and fail as a bare loader error.
    """
    if args.cohort == "seaad":
        if args.region is None:
            raise ValueError(
                "--region is required when --cohort=seaad (the SEA-AD region to "
                f"analyse, one of {', '.join(SEAAD_REGIONS)}); got --region=None."
            )
        if args.region not in SEAAD_REGIONS:
            raise ValueError(
                f"unknown SEA-AD region {args.region!r}; expected one of "
                f"{', '.join(SEAAD_REGIONS)}."
            )
        defaults = {
            "residual_csv": f"{_SEAAD_RESIDUAL_ROOT}/{args.region}/residual_per_subject.csv",
            "precomputed_dir": f"{_SEAAD_PSEUDOBULK_ROOT}/{args.region}",
            "gene_names_npy": f"{_SEAAD_PSEUDOBULK_ROOT}/gene_names.npy",
            "out_dir": f"{_SEAAD_INTERP_ROOT}/{args.region}/distributional_resilience",
        }
    else:
        defaults = {
            "residual_csv": _ROSMAP_RESIDUAL_CSV,
            "precomputed_dir": _ROSMAP_PRECOMPUTED_DIR,
            "gene_names_npy": _ROSMAP_GENE_NAMES_NPY,
            "out_dir": _ROSMAP_OUT_DIR,
        }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def _stamp(result: dict, args: argparse.Namespace, estimand: str) -> None:
    """Write the flat cohort / region / arm stamps into ``result``.

    ``input_shuffle`` is stamped ``"none"`` unconditionally: these methods have no
    structural-floor arm, and a summary carrying no arm stamp cannot have its arm
    established by a consumer at all.
    """
    stamp_provenance(
        result,
        cohort=args.cohort,
        region=args.region,
        smoke=False,
        estimand=estimand,
        input_shuffle=INPUT_SHUFFLE_NONE,
    )
    if args.cohort == "seaad":
        result["provenance"]["label_scale"] = _SEAAD_LABEL_SCALE_NOTE


def _run_wasserstein(args: argparse.Namespace) -> dict:
    ids, is_resilient, n_res, n_vul = _split_resilient_vs_vulnerable(
        Path(args.residual_csv), args.quartile_fraction,
    )
    logger.info(
        "wasserstein split: %d resilient + %d vulnerable", n_res, n_vul,
    )
    pb = load_pseudobulk_matrix(Path(args.precomputed_dir), ids)
    _, n_ct, n_gene = pb.shape
    logger.info("pseudobulk loaded: %s", pb.shape)
    gene_names = list(np.load(args.gene_names_npy, allow_pickle=True))
    if len(gene_names) != n_gene:
        logger.warning(
            "gene_names length %d != n_gene %d; using placeholders",
            len(gene_names), n_gene,
        )
        gene_names = [f"gene_{j}" for j in range(n_gene)]
    ct_names = _load_cell_type_names(n_ct)
    t0 = time.time()
    result = wasserstein_per_celltype(
        pb, is_resilient,
        cell_type_names=ct_names, gene_names=gene_names,
    )
    result["provenance"] = {
        "analysis": "wasserstein",
        "source": "pseudobulk",
        "quartile_fraction": args.quartile_fraction,
        "n_resilient": n_res,
        "n_vulnerable": n_vul,
        "n_cell_types": int(n_ct),
        "n_genes": int(n_gene),
        "precomputed_dir": str(args.precomputed_dir),
        "elapsed_s": round(time.time() - t0, 1),
        "git_commit": git_sha(_WORKTREE_ROOT),
    }
    _stamp(result, args, _ESTIMAND_WASSERSTEIN)
    return result


def _run_stability(args: argparse.Namespace) -> dict:
    ids, is_resilient, n_res, n_vul = _split_resilient_vs_vulnerable(
        Path(args.residual_csv), args.quartile_fraction,
    )
    logger.info(
        "stability split: %d resilient + %d vulnerable", n_res, n_vul,
    )
    pb = load_pseudobulk_matrix(Path(args.precomputed_dir), ids)
    _, n_ct, n_gene = pb.shape
    logger.info("pseudobulk loaded: %s", pb.shape)
    gene_names = list(np.load(args.gene_names_npy, allow_pickle=True))
    if len(gene_names) != n_gene:
        logger.warning(
            "gene_names length %d != n_gene %d; using placeholders",
            len(gene_names), n_gene,
        )
        gene_names = [f"gene_{j}" for j in range(n_gene)]
    ct_names = _load_cell_type_names(n_ct)
    t0 = time.time()
    per_ct: list[dict] = []
    for ct in range(n_ct):
        expr = pb[:, ct, :]
        ok = np.isfinite(expr).all(axis=1)
        if ok.sum() < 8:
            logger.warning("CT %d: too few finite rows; skipping", ct)
            continue
        expr_ok = expr[ok]
        is_res_ok = is_resilient[ok]
        if is_res_ok.sum() < 3 or (~is_res_ok).sum() < 3:
            continue
        res = stability_selection(
            expr_ok, is_res_ok,
            n_bootstrap=args.n_bootstrap,
            subsample_frac=args.subsample_frac,
            rb_threshold=args.rb_threshold,
            pi_threshold=args.pi_threshold,
            seed=args.seed,
            gene_names=gene_names,
        )
        per_ct.append({
            "cell_type_index": ct,
            "cell_type": str(ct_names[ct]),
            "n_stable": len(res["stable_indices"]),
            "stable_genes": res["stable_genes"],
        })
    result = {
        "per_cell_type": per_ct,
        "provenance": {
            "analysis": "stability_selection",
            "source": "pseudobulk",
            "quartile_fraction": args.quartile_fraction,
            "n_resilient": n_res,
            "n_vulnerable": n_vul,
            "n_cell_types": int(n_ct),
            "n_genes": int(n_gene),
            "n_bootstrap": args.n_bootstrap,
            "subsample_frac": args.subsample_frac,
            "rb_threshold": args.rb_threshold,
            "pi_threshold": args.pi_threshold,
            "seed": args.seed,
            "elapsed_s": round(time.time() - t0, 1),
            "git_commit": git_sha(_WORKTREE_ROOT),
        },
    }
    _stamp(result, args, _ESTIMAND_STABILITY)
    return result


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Split out of ``main`` so the cohort-dependent path defaults can be exercised
    through the REAL parser. Every path argument defaults to ``None`` here and is
    resolved by :func:`_resolve_cohort_paths`; a concrete default on any of them
    would silently pin one cohort's path onto the other.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "subcommand", choices=["wasserstein", "stability"],
        help="Which analysis to run.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to analyse. 'rosmap' (default) is the deployed path. 'seaad' "
             "(requires --region) swaps the residual CSV, the pseudobulk directory, "
             "the gene panel and the output dir for that region's SEA-AD substrate; "
             "the split rule and the statistic are identical on both cohorts.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/LEC). Required when --cohort=seaad; "
             "ignored for --cohort=rosmap.",
    )
    p.add_argument("--residual-csv", default=None)
    p.add_argument("--precomputed-dir", default=None)
    p.add_argument("--gene-names-npy", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--quartile-fraction", type=float, default=0.25)
    # stability-specific:
    p.add_argument("--n-bootstrap", type=int, default=100)
    p.add_argument("--subsample-frac", type=float, default=0.5)
    p.add_argument("--rb-threshold", type=float, default=0.2)
    p.add_argument("--pi-threshold", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    args = build_parser().parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    _resolve_cohort_paths(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.subcommand == "wasserstein":
        result = _run_wasserstein(args)
        out_path = out_dir / "wasserstein_per_celltype_pseudobulk.json"
    else:
        result = _run_stability(args)
        out_path = out_dir / "stability_selection_pseudobulk.json"
    out_path.write_text(json.dumps(result, indent=2))
    logger.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
