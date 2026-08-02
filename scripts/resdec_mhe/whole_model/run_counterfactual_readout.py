"""Counterfactual arm readout: continuous movement plus the per-CT input-driven signal.

THE ESTIMAND (D176). No pass/fail. Two quantities, each reported for the observed arm
and for every structural-floor arm on the same donors:

  * MOVEMENT -- how far the residual moved and how far the input had to move to do it,
    in raw units and normalized by this context's own span and sd.
  * PER-CELL-TYPE -- the mean over donors of each cell type's total absolute
    perturbation, and ``input_driven = observed - floor`` on that vector.

WHY THERE IS NO SUCCESS RATE. The search optimizes the RESIDUAL head alone, and that
scale is not a fixed quantity: its span varies 5.5x across folds of one model, 3.0x
between two training runs of one config whose composite accuracies differ by 0.0018, and
a single donor's residual shifts by up to 0.209 depending only on which donors share its
inference batch. A rate against a fixed absolute target reports the scale, not the model.

WHAT MAY AND MAY NOT BE COMPARED. The observed and floor arms run on the SAME selected
donors, so they share a batch context and their RAW numbers are directly comparable; that
is what makes ``observed - floor`` meaningful here. Two regions do NOT share donors, so
only the normalized figures may be compared across them, which is why the normalizations
are computed per arm rather than against a single global scale.

The floor arms are read from the SIBLING directories the producer writes
(``<out-dir>_shuffle_<kind>``), and an arm's own ``input_shuffle`` stamp is checked
against the directory it was found in, so a summary copied into the wrong place is
refused rather than silently scored as the arm the path claims.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS  # noqa: E402
from src.analysis.whole_model.transport_concordance import (  # noqa: E402
    counterfactual_movement,
    counterfactual_per_ct_scores,
)
from src.utils.provenance import git_sha  # noqa: E402

logger = logging.getLogger(__name__)

OBSERVED = "none"


def load_arm(observed_dir: Path, kind: str, fold: int) -> dict:
    """One arm's summary, with its self-stamp checked against the path it came from.

    A floor summary and an observed summary are structurally identical, so a copied file
    is invisible to any check that trusts the directory name. The producer stamps
    ``input_shuffle`` for exactly this reason and it is verified here rather than
    assumed.
    """
    arm_dir = observed_dir if kind == OBSERVED else Path(
        f"{observed_dir}_shuffle_{kind}"
    )
    path = arm_dir / f"counterfactuals_fold{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(f"arm {kind!r} is absent: {path}")
    payload = json.loads(path.read_text())
    stamped = payload.get("input_shuffle")
    if stamped != kind:
        raise ValueError(
            f"{path} stamps input_shuffle={stamped!r} but sits in the directory for "
            f"{kind!r}; refusing to score it as the arm its path claims"
        )
    return payload


def input_driven_per_ct(observed: dict[str, float], floor: dict[str, float]) -> dict:
    """``observed - floor`` per cell type, over the cell types BOTH arms scored.

    A cell type absent from either side is reported by NAME rather than filled with a
    zero. The two arms run on the same donors and differ only in the shuffle, so an
    asymmetry means one arm failed to score a cell type, which is a wiring fact worth
    surfacing and not a measurement of no difference.
    """
    shared = sorted(set(observed) & set(floor))
    return {
        "input_driven": {ct: observed[ct] - floor[ct] for ct in shared},
        "n_shared_cell_types": len(shared),
        "only_in_observed": sorted(set(observed) - set(floor)),
        "only_in_floor": sorted(set(floor) - set(observed)),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--observed-dir", type=Path,
        default=_WORKTREE_ROOT
        / "outputs/canonical/interpretability/whole_model/counterfactuals/rosmap",
        help="The OBSERVED arm's directory. Floor arms are read from its "
             "<dir>_shuffle_<kind> siblings.",
    )
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Default: <observed-dir>/readout")
    return p


def main(args) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    observed_dir = Path(args.observed_dir)
    out_dir = Path(args.out_dir) if args.out_dir else observed_dir / "readout"
    out_dir.mkdir(parents=True, exist_ok=True)

    obs = load_arm(observed_dir, OBSERVED, args.fold)
    obs_ct = counterfactual_per_ct_scores(obs)
    arms: dict[str, dict] = {
        OBSERVED: {
            "movement": counterfactual_movement(obs),
            "per_ct": obs_ct,
            "n_donors": len(obs["results"]),
        }
    }
    for kind in SHUFFLE_KINDS:
        try:
            payload = load_arm(observed_dir, kind, args.fold)
        except FileNotFoundError as exc:
            # Recorded, never silently skipped: an absent floor means the arm was not
            # run, which is a different statement from a floor that came out at zero.
            arms[kind] = {"status": f"MISSING ({exc})"}
            logger.warning("floor arm %s missing: %s", kind, exc)
            continue
        floor_ct = counterfactual_per_ct_scores(payload)
        arms[kind] = {
            "movement": counterfactual_movement(payload),
            "per_ct": floor_ct,
            "n_donors": len(payload["results"]),
            **input_driven_per_ct(obs_ct, floor_ct),
        }
        logger.info(
            "arm %s: residual movement median raw %.5f (observed %.5f), %d cell types",
            kind, arms[kind]["movement"]["residual_movement"]["raw"]["median"],
            arms[OBSERVED]["movement"]["residual_movement"]["raw"]["median"],
            arms[kind]["n_shared_cell_types"],
        )

    payload = {
        "estimand": (
            "Continuous counterfactual readout (D176): residual movement and input "
            "movement per arm, normalized by that arm's own y_init span and sd, plus "
            "observed-minus-floor on the per-cell-type perturbation vector. No "
            "pass/fail rate is computed; the search's success flag is not read."
        ),
        "fold": args.fold,
        "observed_dir": str(observed_dir),
        "arms": arms,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "producer_config_sha256": obs.get("config_sha256"),
            "producer_ckpt": obs.get("ckpt"),
            "region_slot_perturbed": obs.get("region_slot_perturbed"),
            "region_slot_support": obs.get("region_slot_support"),
        },
    }
    path = out_dir / f"counterfactual_readout_fold{args.fold}.json"
    path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
