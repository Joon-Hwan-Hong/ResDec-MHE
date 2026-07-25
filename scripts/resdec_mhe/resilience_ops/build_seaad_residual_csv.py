"""Per-donor SEA-AD residual CSV, built from the predict-only composite pass.

Collapses ``run_composite_predictions.py``'s per-fold predictions to one row per donor
and writes the ROSMAP residual schema, so the counterfactual driver's subject selection
reads the two cohorts through one loader and the two CF arms stay comparable:

    subject_id, target, prediction, residual        residual = target - prediction

``prediction`` is the per-donor MEAN over the ROSMAP-trained folds. The folds partition
ROSMAP, not SEA-AD, so each of them scores the whole SEA-AD roster and the fold axis is
a multiplicity to reduce rather than a held-out split (D12a, the EXP-074 ensembling
convention). ``target`` is the donor's SEA-AD cognition, which every fold reports
identically because it is one cohort construct; a disagreement means a mis-wired roster
and raises rather than being averaged over. Donors with no cognitive label keep their
row with a NaN residual, so the CSV carries the whole roster and the consumer's finite
filter is what drops them.

The prediction is a ROSMAP-scale ``cogn_global`` value while the target is SEA-AD's
harmonized composite, and EXP-074 established that the absolute scale does NOT transport
(zero-shot R2 -1.8 to -2.5) even though the ranking does. The residual therefore carries
an assay-and-construct shift in both LOCATION and SCALE. Writing it as ``y - (a*q + b)``,
a location shift ``b`` leaves the top-N ranking untouched, but a scale difference
``a != 1`` reorders it, and an R2 that negative is evidence of scale mismatch and not
only offset. So the selected donors are conditioned on the transported scale, and no
absolute residual value should be quoted. What the residual is (a MODEL residual, not the
RADC cognition-versus-pathology one) is stamped into every counterfactual summary as
``regime_definition``, where a reader meets the word "resilient".
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.fold_ensemble import average_over_folds

logger = logging.getLogger("build_seaad_residual_csv")

_DEFAULT_PREDICTIONS_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/composite_predictions"
)
_CSV_NAME = "residual_per_subject.csv"
_PROVENANCE_NAME = "provenance.json"

# The ROSMAP schema this mirrors, in the order the CF loader depends on: it takes the
# FIRST column as the id column whenever ``ROSMAP_IndividualID`` is absent.
_COLUMNS = ("subject_id", "target", "prediction", "residual")


def read_predictions_provenance(
    predictions_dir: Path, n_folds: int, region: str | None
) -> dict:
    """The composite pass's sidecar, checked against what this build expects.

    Without it the builder cannot detect a MIX of fresh and stale fold files: a
    ``--n-folds 2`` build over a directory still holding ``predictions_fold2..4.npz``
    from an earlier 5-fold run passes the roster and outcome checks, because stale files
    carry the same roster and the same ``y_true``, and the stale predictions are then
    averaged into the residual that drives the counterfactual selection. The sidecar is
    the one artifact that records how many folds the directory was written for.

    Raises
    ------
    FileNotFoundError
        If the sidecar is absent. It is written before the fold loop, so even an
        interrupted pass leaves one; a directory without one was not produced by the
        composite pass and its fold count cannot be verified.
    ValueError
        If its ``n_folds`` or ``region`` disagrees with this build.
    """
    path = Path(predictions_dir) / _PROVENANCE_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is absent, so the fold count of {predictions_dir} cannot be "
            "verified and stale fold files could not be told from fresh ones. "
            "run_composite_predictions.py writes it before its fold loop."
        )
    provenance = json.loads(path.read_text())
    written = provenance.get("n_folds")
    if written is not None and int(written) != int(n_folds):
        raise ValueError(
            f"{path} records n_folds={written} but this build asked for {n_folds}; "
            "the directory holds a different run's fold set."
        )
    stamped_region = provenance.get("region")
    if region is not None and stamped_region is not None and stamped_region != region:
        raise ValueError(
            f"{path} records region={stamped_region!r} but this build asked for "
            f"{region!r}."
        )
    return provenance


def load_fold_predictions(
    predictions_dir: Path, n_folds: int, region: str | None = None
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, float]]:
    """Read ``predictions_fold{f}.npz`` for every fold.

    Returns ``(per_fold_pred, target)`` where ``per_fold_pred`` is the
    ``{fold: {donor: [y_pred]}}`` shape :func:`average_over_folds` consumes (a length-1
    vector per donor, since that reduction rejects 0-d scores) and ``target`` is the
    per-donor outcome, checked identical across folds.

    Raises
    ------
    FileNotFoundError
        If the sidecar or any fold's npz is absent. A short fold set still averages
        cleanly, so a partially completed pass would otherwise be indistinguishable
        from a whole one.
    ValueError
        If the sidecar disagrees with this build, or a fold's roster or outcome
        disagrees with fold 0.
    """
    read_predictions_provenance(predictions_dir, n_folds, region)
    per_fold: dict[int, dict[str, np.ndarray]] = {}
    target: dict[str, float] = {}
    for fold in range(int(n_folds)):
        path = Path(predictions_dir) / f"predictions_fold{fold}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is absent: expected {n_folds} fold(s) of composite "
                "predictions (run_composite_predictions.py)"
            )
        with np.load(path, allow_pickle=True) as npz:
            sids = [str(s) for s in npz["subject_ids"]]
            y_true = np.asarray(npz["y_true"], dtype=np.float64)
            y_pred = np.asarray(npz["y_pred"], dtype=np.float64)
        per_fold[fold] = {sid: np.array([p]) for sid, p in zip(sids, y_pred)}
        fold_target = dict(zip(sids, y_true))
        # Keyed on the fold index, not on ``target`` being empty: an empty first fold
        # would otherwise silently promote the second fold to reference.
        if fold == 0:
            target = fold_target
            continue
        if set(fold_target) != set(target):
            only_here = sorted(set(fold_target) - set(target))
            only_ref = sorted(set(target) - set(fold_target))
            raise ValueError(
                f"fold {fold} scored a different roster than fold 0 in {path.parent}: "
                f"{len(only_here)} donor(s) only in fold {fold} ({only_here[:10]}), "
                f"{len(only_ref)} only in fold 0 ({only_ref[:10]})"
            )
        if not all(
            np.array_equal(fold_target[s], target[s], equal_nan=True) for s in target
        ):
            raise ValueError(
                f"fold {fold} y_true disagrees with fold 0 in {path.parent}: the "
                "outcome is one cohort construct, so a per-fold difference means the "
                "folds carry a different construct"
            )
    return per_fold, target


def build_residual_frame(
    per_fold: dict[int, dict[str, np.ndarray]],
    target: dict[str, float],
    n_folds: int,
) -> pd.DataFrame:
    """The per-donor residual frame in the ROSMAP column order."""
    averaged = average_over_folds(per_fold, expected_n_folds=int(n_folds))
    donors = sorted(averaged)
    prediction = np.array([float(averaged[d][0]) for d in donors], dtype=np.float64)
    observed = np.array([float(target[d]) for d in donors], dtype=np.float64)
    frame = pd.DataFrame(
        {
            "subject_id": donors,
            "target": observed,
            "prediction": prediction,
            "residual": observed - prediction,
        }
    )
    # Checked rather than imposed with ``columns=``: that form silently fabricates an
    # all-NaN column for a key that does not match, which is the failure this schema can
    # least afford (the consumer reads the FIRST column as its subject id). A tripwire
    # against a future edit to the dict literal above, not covered behaviour: no test can
    # reach it without editing that literal, which is exactly the edit it guards.
    if tuple(frame.columns) != _COLUMNS:
        raise ValueError(
            f"residual frame columns {tuple(frame.columns)} != the ROSMAP schema "
            f"{_COLUMNS}"
        )
    return frame


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC). Required unless both "
             "--predictions-dir and --out-csv are given.",
    )
    p.add_argument(
        "--predictions-dir", type=Path, default=None,
        help="Directory of the composite pass output (predictions_fold{f}.npz). "
             "Default: outputs/replication/seaad/whole_model/composite_predictions/"
             "<region>.",
    )
    p.add_argument(
        "--out-csv", type=Path, default=None,
        help=f"Output CSV. Default: <predictions-dir>/{_CSV_NAME}.",
    )
    p.add_argument("--n-folds", type=int, default=5)
    return p


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    predictions_dir = args.predictions_dir
    if predictions_dir is None:
        if args.region is None:
            raise ValueError(
                "--region is required to resolve the default --predictions-dir; "
                "pass one or the other."
            )
        predictions_dir = _DEFAULT_PREDICTIONS_ROOT / args.region
    predictions_dir = Path(predictions_dir)
    out_csv = Path(args.out_csv) if args.out_csv is not None else predictions_dir / _CSV_NAME

    per_fold, target = load_fold_predictions(
        predictions_dir, args.n_folds, args.region,
    )
    frame = build_residual_frame(per_fold, target, args.n_folds)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    n_finite = int(np.isfinite(frame["residual"]).sum())
    logger.info(
        "wrote %s: %d donor(s), %d with a finite residual, ensembled over %d fold(s)",
        out_csv, len(frame), n_finite, int(args.n_folds),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
