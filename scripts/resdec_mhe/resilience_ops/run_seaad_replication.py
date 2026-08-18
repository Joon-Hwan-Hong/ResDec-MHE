"""Task 5.1: Run the OBSERVED moderation-replication statistic on SEA-AD.

Phase 5 (Analysis 1) driver. For one SEA-AD region, re-fits the DEPLOYED
interaction estimand on the frozen ROSMAP substrate's ``(cell_type, gene)`` pairs
across the 2x2 cognition x pathology matrix and measures SIGN concordance vs the
frozen ROSMAP signs (the primary replication metric).

Matrix cells (6): outcome in {harmonized_composite (PRIMARY), casi, mmse} x
pathology in {neuropath_gpath_mirror (PRIMARY), cps}. The PRIMARY cell is
harmonized_composite x neuropath_gpath_mirror.

Per cell: the cognition + pathology series are read from the ``SeaadCohort``
adapter and aligned to the pseudobulk row order, ``fit_frozen_pairs`` fits the
frozen pairs, and ``sign_concordance`` counts agreement with the frozen ROSMAP
signs. RAW inputs (the estimand does no standardization; sign concordance is
invariant to centering/scaling, so raw inputs mirror the frozen substrate that
was itself fit on raw ROSMAP inputs).

Outputs (under ``--out-dir``):
- ``signs_<region>_<outcome>_<pathology>.csv`` : per-pair SEA-AD fits per cell.
- ``replication_observed_<region>.json`` : the 6 cells' concordance dicts plus
  per-cell n_subj and non-NaN outcome/pathology counts.

The composition-matched cognition-label null (Task 5.2) and pooling/reporting
(Phases 6-7) are SEPARATE later tasks; this driver emits only the observed
counts.

BUILD-ONLY: defaults point at the real config + frozen substrate; run it in the
execution session, not here.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.replication.sign_concordance import (
    fit_frozen_pairs,
    sign_concordance,
)
from src.data.cohorts.seaad import SeaadCohort

logger = logging.getLogger("run_seaad_replication")

_ROOT = Path(__file__).resolve().parents[3]

# The 2x2 (really 3x2 = 6-cell) matrix. First entry of each is the PRIMARY.
OUTCOMES = ["harmonized_composite", "casi", "mmse"]
PATHOLOGIES = ["neuropath_gpath_mirror", "cps"]
PRIMARY_CELL = (OUTCOMES[0], PATHOLOGIES[0])

DEFAULT_CONFIG = _ROOT / "configs" / "cohorts" / "seaad.yaml"
DEFAULT_FROZEN = _ROOT / "outputs" / "replication" / "frozen_substrate.csv"
DEFAULT_OUT_DIR = _ROOT / "outputs" / "replication" / "seaad"


def run_replication(
    cohort: SeaadCohort,
    frozen_df: pd.DataFrame,
    *,
    region: str,
    out_dir: Path,
    n_jobs: int = -1,
    outcomes: list[str] | None = None,
    primary_cell: tuple[str, str] | None = None,
) -> dict:
    """Fit the frozen pairs + score sign concordance across the matrix cells.

    ``cohort`` supplies the pseudobulk (already CT/gene-labeled) and the per-cell
    outcome/pathology series. Writes one signs CSV per cell and returns the
    summary dict (also serialized to the region JSON by ``main``).
    """
    pseudobulk, subject_ids, cell_types, genes = cohort.pseudobulk()
    frozen_pairs = frozen_df[["cell_type", "gene"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    outcomes = list(outcomes) if outcomes else list(OUTCOMES)
    primary_cell = primary_cell or PRIMARY_CELL
    cells: list[dict] = []
    for outcome in outcomes:
        for pathology in PATHOLOGIES:
            # Adapter series are indexed by subject id; reindex to the pseudobulk
            # row order so cogn[i]/path[i] align with pseudobulk[i] (a missing
            # construct becomes NaN, dropped per-pair inside the estimand).
            cogn = cohort.outcome(outcome).reindex(subject_ids).to_numpy(dtype=float)
            path = (
                cohort.pathology(pathology).reindex(subject_ids).to_numpy(dtype=float)
            )
            seaad_df = fit_frozen_pairs(
                pseudobulk, cell_types, genes, cogn, path, frozen_pairs, n_jobs=n_jobs
            )
            signs_path = out_dir / f"signs_{region}_{outcome}_{pathology}.csv"
            seaad_df.to_csv(signs_path, index=False)

            concordance = sign_concordance(seaad_df, frozen_df)
            is_primary = (outcome, pathology) == primary_cell
            cell = {
                "outcome": outcome,
                "pathology": pathology,
                "is_primary": is_primary,
                "n_subj": int(len(subject_ids)),
                "n_outcome_nonnan": int(np.isfinite(cogn).sum()),
                "n_pathology_nonnan": int(np.isfinite(path).sum()),
                "signs_csv": str(signs_path),
                "concordance": concordance,
            }
            cells.append(cell)
            logger.info(
                "[%s] %-22s x %-22s%s  n=%d  eval=%d conc=%d (%.3f)  "
                "interp eval=%d conc=%d (%.3f)  seaad_nan=%d",
                region,
                outcome,
                pathology,
                " *PRIMARY*" if is_primary else "",
                cell["n_subj"],
                concordance["n_evaluable_all"],
                concordance["n_concordant_all"],
                concordance["concordance_all"],
                concordance["n_evaluable_interp"],
                concordance["n_concordant_interp"],
                concordance["concordance_interp"],
                concordance["n_seaad_nan"],
            )

    return {
        "region": region,
        "n_subj": int(len(subject_ids)),
        "n_frozen_pairs": int(len(frozen_df)),
        "primary_cell": {"outcome": primary_cell[0], "pathology": primary_cell[1]},
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--region", choices=["DFC", "MTG", "MEC"], default="DFC"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    # --outcomes exists so the co-pathology-corrected outcome can be run WITHOUT widening the
    # shipped 3x2 matrix. make_replication_report.py documents and consumes a 6-cell matrix;
    # appending a fourth outcome to the module-level OUTCOMES would silently hand it 8 cells.
    # The corrected arm therefore runs with its own --outcomes into its own --out-dir, leaving
    # every existing artifact and consumer untouched.
    parser.add_argument(
        "--outcomes", nargs="+", default=None,
        help="Override the outcome list (default: the shipped 3-cell "
             f"{OUTCOMES}). Each name must be served by SeaadCohort.outcome().",
    )
    args = parser.parse_args(argv)
    outcomes = list(args.outcomes) if args.outcomes else list(OUTCOMES)
    primary = (outcomes[0], PATHOLOGIES[0])

    cohort = SeaadCohort.from_config(args.config, region=args.region)
    frozen_df = pd.read_csv(args.frozen)
    logger.info(
        "Loaded frozen substrate: %d pairs <- %s", len(frozen_df), args.frozen
    )

    summary = run_replication(
        cohort,
        frozen_df,
        region=args.region,
        out_dir=args.out_dir,
        n_jobs=args.n_jobs,
        outcomes=outcomes,
        primary_cell=primary,
    )

    # out_dir already created inside run_replication (before the signs CSVs).
    summary_path = args.out_dir / f"replication_observed_{args.region}.json"
    # allow_nan=True (json default, made explicit): an empty-denominator
    # concordance fraction is NaN, and Python's json round-trips the non-strict
    # `NaN` token back to float('nan'), so we accept it.
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    logger.info("Wrote observed-replication summary -> %s", summary_path)
    return summary


if __name__ == "__main__":
    main()
