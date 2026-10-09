"""A graded count statistic for the abundance floor, calibrated once on the arm.

WHY A SECOND STATISTIC, AND WHY IT IS DECLARED BEFORE THE FLOOR IS READ. The deployed
per-cell-type statistic is the number of genes at RRA Storey q < 0.10. Storey's q is a GLOBAL
calibration over all 148,335 rows, so under a null draw it estimates pi0 near one and the
whole roster can collapse to zero significant genes at once. A statistic that is zero for
every cell type has no ordering, and "the floor produced no ordering" cannot be compared with
"the arm's ordering is such and such" on the same footing.

The fix is to hold the DECISION RULE fixed instead of the error rate. The arm's q < 0.10 cut
corresponds to one realized absolute RRA p threshold: the largest RRA p among the arm's
significant genes. Applying that same absolute threshold to every floor draw asks the
question the ordering claim actually needs, which is whether the same rule applied to
signal-free data of identical abundance reproduces the same per-cell-type counts.

This is an ADDITION for readability under a degenerate floor, not a replacement. The deployed
q-based count remains the primary statistic and is reported beside it. The threshold is
computed from the arm alone and is fixed before any floor draw is read, which is why this
module exists separately and is run first.

WHAT IT WRITES. ``arm_aux.json`` beside the draws directory, and one ``aux.json`` per draw
directory, each carrying per-cell-type counts at the arm-calibrated absolute threshold plus
the per-cell-type 10th-smallest RRA p (a strength statistic less noisy than a single minimum
and defined whatever the counts do).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.run_moderation_only_consensus import (  # noqa: E402
    _MODERATE_Q,
    build_per_gene_consensus,
    load_moderation_p_matrix,
)

ARM_CONSENSUS_DIR = (
    ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus"
)
DRAWS_DIR = ROOT / "outputs/canonical/interpretability/moderation_abundance_floor"
ARM_AUX = DRAWS_DIR / "arm_aux.json"

# Rank of the per-cell-type order statistic used as the strength summary. The single minimum
# is one gene and moves on one fit; the 10th smallest is still deep in the tail and is a
# property of the cell type rather than of one row.
STRENGTH_RANK = 10

# Relative tolerance on the absolute-threshold comparison. Re-running the four methods and
# round-tripping their p-values through CSV is a REASSOCIATION, not a method change: measured
# over all 148,335 rows of the identity draw, RRA p moves by at most 1.110e-16 absolute and
# 8.873e-13 relative. Without a tolerance the single gene sitting exactly ON the cut
# (CCDC155 in deep-layer intratelencephalic) falls out and the identity draw returns 909 of
# the arm's 910, which reads as a discrepancy in the measurement rather than a boundary tie.
# 1e-9 is three orders above the measured drift; the expected number of extra rows it admits
# on a null draw, at the local density of ~148,335 p-values per unit p, is about 1e-7.
THRESHOLD_RTOL = 1e-9


def per_ct_aux(consensus: pd.DataFrame, threshold: float) -> dict[str, dict]:
    """Per-cell-type counts at a FIXED absolute RRA p threshold, plus the strength summary."""
    out: dict[str, dict] = {}
    for ct, sub in consensus.groupby("cell_type"):
        p = np.sort(sub["rra_p"].to_numpy(dtype=float))
        out[str(ct)] = {
            "n_genes": int(len(sub)),
            "n_rra_p_below_arm_threshold": int((p <= threshold * (1 + THRESHOLD_RTOL)).sum()),
            "rra_p_10th_smallest": float(p[STRENGTH_RANK - 1]) if p.size >= STRENGTH_RANK else None,
        }
    return out


def arm_threshold_and_aux(arm_per_gene: Path = ARM_CONSENSUS_DIR / "per_gene_consensus.csv") -> dict:
    """Calibrate the absolute RRA p threshold on the arm, and score the arm with it.

    The threshold is the LARGEST RRA p among the arm's genes at Storey q < 0.10, which is the
    absolute cut the deployed rule realized on the observed data. Counted at ``<=`` and with
    :data:`THRESHOLD_RTOL`, because the boundary gene IS one of the arm's significant genes
    and a strict comparison drops it on float drift alone.
    """
    per_gene = pd.read_csv(
        arm_per_gene,
        usecols=["cell_type", "gene", "rra_p", "rra_q_storey"],
    )
    sig = per_gene[per_gene["rra_q_storey"] < _MODERATE_Q]
    if sig.empty:
        raise SystemExit("the arm has no genes at q < 0.10; nothing to calibrate against")
    threshold = float(sig["rra_p"].max())
    return {
        "arm_realized_rra_p_threshold": threshold,
        "q_threshold": _MODERATE_Q,
        "n_arm_genes_at_q": int(len(sig)),
        "strength_rank": STRENGTH_RANK,
        "per_cell_type": per_ct_aux(per_gene, threshold),
    }


def draw_aux(draw_dir: Path, threshold: float) -> dict:
    """Rebuild one draw's consensus from its cached per-method CSVs and score it."""
    key_df, p_matrix, _sign, names = load_moderation_p_matrix(cohort_dir=draw_dir)
    consensus = build_per_gene_consensus(key_df, p_matrix, names)
    return {
        "arm_realized_rra_p_threshold": threshold,
        "strength_rank": STRENGTH_RANK,
        "per_cell_type": per_ct_aux(consensus, threshold),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws-dir", type=Path, default=DRAWS_DIR)
    parser.add_argument(
        "--force", action="store_true", help="recompute aux files that already exist"
    )
    parser.add_argument("--arm-per-gene", type=Path, default=ARM_CONSENSUS_DIR / "per_gene_consensus.csv",
                        help="observed-arm per-gene consensus the threshold is calibrated on")
    args = parser.parse_args()

    arm_aux_path = args.draws_dir / ARM_AUX.name
    if args.force or not arm_aux_path.is_file():
        arm = arm_threshold_and_aux(args.arm_per_gene)
        args.draws_dir.mkdir(parents=True, exist_ok=True)
        arm_aux_path.write_text(json.dumps(arm, indent=2))
        print(f"arm threshold {arm['arm_realized_rra_p_threshold']:.6e} "
              f"from {arm['n_arm_genes_at_q']} genes at q < {arm['q_threshold']}")
    else:
        arm = json.loads(arm_aux_path.read_text())
        print(f"arm threshold {arm['arm_realized_rra_p_threshold']:.6e} (cached)")
    threshold = float(arm["arm_realized_rra_p_threshold"])

    for draw_dir in sorted(args.draws_dir.glob("draw_*")):
        if not (draw_dir / "summary.json").is_file():
            continue  # draw still in flight
        aux_path = draw_dir / "aux.json"
        if aux_path.is_file() and not args.force:
            continue
        payload = draw_aux(draw_dir, threshold)
        aux_path.write_text(json.dumps(payload, indent=2))
        total = sum(
            r["n_rra_p_below_arm_threshold"] for r in payload["per_cell_type"].values()
        )
        print(f"{draw_dir.name}: {total} genes below the arm threshold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
