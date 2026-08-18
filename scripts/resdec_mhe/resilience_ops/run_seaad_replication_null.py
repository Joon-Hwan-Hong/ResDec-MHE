"""Task 5.3: composition-matched cognition-label null for SEA-AD replication.

Phase 5 (Analysis 1) driver. Companion to ``run_seaad_replication.py`` (the
OBSERVED sign-concordance driver): where that driver emits the observed
substrate concordance counts, this driver CALIBRATES those counts against the
composition-matched cognition-label null
(:func:`src.analysis.cohort_inference.composition_matched_null.composition_matched_null`)
and emits the per-cell p-values.

The null permutes the cognition outcome WITHIN pathology-matched strata, which
preserves the pathology distribution and the composition/depth structure that
correlates with pathology while breaking the genuine cognition-moderation link.
This calibration is what makes the observed concordance interpretable: the frozen
ROSMAP substrate is heavily one-signed, so a shared marginal sign bias between
the two cohorts inflates raw concordance, and only the null quantifies how much.

Matrix cells (6): outcome in {harmonized_composite (PRIMARY), casi, mmse} x
pathology in {neuropath_gpath_mirror (PRIMARY), cps}. The PRIMARY cell is
harmonized_composite x neuropath_gpath_mirror.

Per cell the cognition + pathology series are read from the ``SeaadCohort``
adapter and REINDEXED to the pseudobulk row order (exactly as
``run_seaad_replication.py`` aligns them), then ``composition_matched_null``
recomputes the substrate sign-concordance count over 1000 within-stratum
permutations via the fixed per-pair OLS projection (byte-equal to a full refit)
and returns add-one one-sided p-values for both the all-valid and the frozen
``sign_interpretable`` (PRIMARY) subsets.

Output (under ``--out-dir``):
- ``replication_null_<region>.json`` : ``region``, ``n_perm``, ``n_strata``,
  ``seed``, ``n_subj``, and a ``cells`` map keyed by ``"<outcome>__<pathology>"``
  -> the ``composition_matched_null`` dict plus an ``is_primary`` flag.

Negative controls and cross-region pooling (later tasks) are SEPARATE; this
driver emits only the per-cell null calibration.

BUILD-ONLY: defaults point at the real config + frozen substrate; run it in the
execution session, not here.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.analysis.cohort_inference.composition_matched_null import (
    composition_matched_null,
)
from src.data.cohorts.seaad import SeaadCohort

logger = logging.getLogger("run_seaad_replication_null")

_ROOT = Path(__file__).resolve().parents[3]

# The 2x2 (really 3x2 = 6-cell) matrix. First entry of each is the PRIMARY.
OUTCOMES = ["harmonized_composite", "casi", "mmse"]
PATHOLOGIES = ["neuropath_gpath_mirror", "cps"]
PRIMARY_CELL = (OUTCOMES[0], PATHOLOGIES[0])

DEFAULT_CONFIG = _ROOT / "configs" / "cohorts" / "seaad.yaml"
DEFAULT_FROZEN = _ROOT / "outputs" / "replication" / "frozen_substrate.csv"
DEFAULT_OUT_DIR = _ROOT / "outputs" / "replication" / "seaad"


def run_replication_null(
    cohort: SeaadCohort,
    frozen_df: pd.DataFrame,
    *,
    region: str,
    n_perm: int,
    n_strata: int,
    seed: int,
    outcomes: list[str] | None = None,
    primary_cell: tuple[str, str] | None = None,
) -> dict:
    """Run the composition-matched null across the matrix cells.

    ``cohort`` supplies the pseudobulk (already CT/gene-labeled) and the per-cell
    outcome/pathology series. Returns the summary dict (also serialized to the
    region JSON by ``main``). No per-cell CSV is written; the whole calibration
    lives in the returned/serialized dict.
    """
    pseudobulk, subject_ids, cell_types, genes = cohort.pseudobulk()

    cells: dict[str, dict] = {}
    outcomes = list(outcomes) if outcomes else list(OUTCOMES)
    # Mirrors run_seaad_replication.py. Deriving this from the module constant instead
    # leaves NO cell flagged primary whenever --outcomes overrides the list, with every
    # value in the file still correct, so the omission is invisible until a consumer
    # selects the primary cell by flag rather than by key.
    primary_cell = primary_cell or PRIMARY_CELL
    for outcome in outcomes:
        for pathology in PATHOLOGIES:
            # Adapter series are indexed by subject id; reindex to the pseudobulk
            # row order so cogn[i]/path[i] align with pseudobulk[i] (a missing
            # construct becomes NaN, dropped inside the null's included mask).
            cogn = cohort.outcome(outcome).reindex(subject_ids).to_numpy(dtype=float)
            path = (
                cohort.pathology(pathology).reindex(subject_ids).to_numpy(dtype=float)
            )
            null_dict = composition_matched_null(
                pseudobulk,
                cell_types,
                genes,
                cogn,
                path,
                frozen_df,
                n_perm=n_perm,
                n_strata=n_strata,
                seed=seed,
            )
            is_primary = (outcome, pathology) == primary_cell
            cell = dict(null_dict)
            cell["is_primary"] = is_primary
            cells[f"{outcome}__{pathology}"] = cell

            logger.info(
                "[%s] %-22s x %-22s%s  obs_conc_interp=%.3f (%d/%d)  "
                "null_q50=%.1f q95=%.1f  p_interp=%.4f",
                region,
                outcome,
                pathology,
                " *PRIMARY*" if is_primary else "",
                cell["obs_concordance_interp"],
                cell["obs_count_interp"],
                cell["n_valid_interp"],
                cell["null_q50"],
                cell["null_q95"],
                cell["p_interp"],
            )

    return {
        "region": region,
        "n_perm": int(n_perm),
        "n_strata": int(n_strata),
        "seed": int(seed),
        "n_subj": int(len(subject_ids)),
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=["DFC", "MTG", "MEC"], default="DFC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--n-strata", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    # Mirrors run_seaad_replication.py's --outcomes. The null MUST cover the same cells as
    # the observed arm: a concordance read against a null computed on a DIFFERENT outcome is
    # not a p-value, it is two unrelated numbers divided.
    parser.add_argument(
        "--outcomes", nargs="+", default=None,
        help=f"Override the outcome list (default: {OUTCOMES}).",
    )
    args = parser.parse_args(argv)
    outcomes = list(args.outcomes) if args.outcomes else list(OUTCOMES)
    primary = (outcomes[0], PATHOLOGIES[0])

    cohort = SeaadCohort.from_config(args.config, region=args.region)
    frozen_df = pd.read_csv(args.frozen)
    logger.info(
        "Loaded frozen substrate: %d pairs <- %s", len(frozen_df), args.frozen
    )

    summary = run_replication_null(
        cohort,
        frozen_df,
        region=args.region,
        n_perm=args.n_perm,
        n_strata=args.n_strata,
        seed=args.seed,
        outcomes=outcomes,
        primary_cell=primary,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"replication_null_{args.region}.json"
    # allow_nan=True (json default, made explicit): an empty-denominator observed
    # concordance fraction is NaN, and Python's json round-trips the non-strict
    # `NaN` token back to float('nan'), so we accept it.
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    logger.info("Wrote null-replication summary -> %s", summary_path)
    return summary


if __name__ == "__main__":
    main()
