"""Spearman between the in silico ablation ordering and the moderation-consensus ordering.

The manuscript's Introduction contracts a comparison of the two rankings and no producer
computed it. Both orderings already exist over the same 16 present cell types, so this reads
them and correlates them.

Sign convention: `loco_rank_stability.json` stores `full_deltas` already negated against the
deployed record (`precondition_spearman_vs_record` is -1.0), so a LARGER value here is a
LARGER cost of removal. The moderation statistics are counts and -log10 p, larger meaning
stronger, so a positive Spearman would mean the two rankings agree.

Arm: the ablation figures are the RESIDUAL arm, which is the arm every ordering claim in the
Results uses. The whole-model arm runs opposite to it and is not read here.
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ABLATION = ROOT / "outputs/canonical/interpretability/loco_rank_stability.json"
MODERATION = ROOT / "outputs/canonical/interpretability/moderation_consensus_vs_abundance.json"
OUT = ROOT / "outputs/canonical/interpretability/ablation_vs_moderation_ordering.json"

MODERATION_STATS = ("n_sig_rra_q", "neglog10_min_rra_p")


def _neglog10_min_p(row: dict) -> float:
    from math import log10

    return -log10(row["min_rra_p"])


def _partial(r_xy: float, r_xz: float, r_yz: float) -> float:
    """First-order partial correlation of x and y given z, on the rank scale."""
    from math import sqrt

    denom = sqrt((1.0 - r_xz**2) * (1.0 - r_yz**2))
    return float((r_xy - r_xz * r_yz) / denom)


def _detectable_r(n: int, n_controlled: int = 1, power: float = 0.80, alpha: float = 0.05) -> float:
    """Smallest correlation this many cell types resolve, by the Fisher z approximation.

    A partial correlation controlling `n_controlled` variables loses that many degrees of
    freedom, so the effective n is n - n_controlled.
    """
    from math import sqrt, tanh

    from scipy.stats import norm

    se = 1.0 / sqrt(n - n_controlled - 3)
    z = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se
    return float(tanh(z))


def main() -> None:
    ablation = json.loads(ABLATION.read_text())
    moderation = json.loads(MODERATION.read_text())

    # Reproduce a stored anchor before computing anything derived.
    anchor = moderation["anchor_check"]
    assert anchor["reproduces"], "moderation anchor does not reproduce"
    assert ablation["precondition_spearman_vs_record"] == -1.0, (
        "ablation artifact no longer negates the deployed record; the sign convention above "
        "would be wrong"
    )
    assert ablation["n_present"] == moderation["n_present"] == 16

    deltas = ablation["full_deltas"]
    per_ct = moderation["per_cell_type"]
    shared = sorted(set(deltas) & set(per_ct))

    result = {
        "estimand": (
            "Spearman between the in silico ablation cost ordering (residual arm) and each "
            "moderation-consensus per-cell-type statistic, over the cell types present in both."
        ),
        "n_shared": len(shared),
        "cell_types": shared,
        "ablation_only": sorted(set(deltas) - set(per_ct)),
        "moderation_only": sorted(set(per_ct) - set(deltas)),
        "detectable_r_80pct": {
            "raw": _detectable_r(len(shared), n_controlled=0),
            "partial_given_abundance": _detectable_r(len(shared), n_controlled=1),
        },
        "correlations": {},
    }

    x = [deltas[ct] for ct in shared]
    cells = [per_ct[ct]["median_cells"] for ct in shared]

    # Both orderings are known to carry abundance, and in opposite directions, so an
    # anti-correlation between them could be that one confound read twice. Rank-partial
    # correlation holds median nuclei per donor constant and says what is left.
    rho_ab, p_ab = spearmanr(x, cells)
    result["ablation_vs_abundance"] = {"spearman": float(rho_ab), "p": float(p_ab), "n": len(shared)}

    for stat in MODERATION_STATS:
        if stat == "neglog10_min_rra_p":
            y = [_neglog10_min_p(per_ct[ct]) for ct in shared]
        else:
            y = [per_ct[ct][stat] for ct in shared]
        rho, p = spearmanr(x, y)
        rho_mc, _ = spearmanr(y, cells)
        result["correlations"][stat] = {
            "spearman": float(rho),
            "p": float(p),
            "n": len(shared),
            "moderation_vs_abundance": float(rho_mc),
            "partial_given_abundance": _partial(rho, rho_ab, rho_mc),
        }

    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"n shared cell types {len(shared)}")
    if result["ablation_only"] or result["moderation_only"]:
        print(f"  ablation only   {result['ablation_only']}")
        print(f"  moderation only {result['moderation_only']}")
    det = result["detectable_r_80pct"]
    print(f"  detectable |rho| at 80% power: raw {det['raw']:.4f}, partial {det['partial_given_abundance']:.4f}")
    rab = result["ablation_vs_abundance"]
    print(f"  {'ablation vs abundance':<22} rho {rab['spearman']:+.4f}  p {rab['p']:.4f}")
    for stat, r in result["correlations"].items():
        print(
            f"  {stat:<22} rho {r['spearman']:+.4f}  p {r['p']:.4f}  n {r['n']}"
            f"   [moderation vs abundance {r['moderation_vs_abundance']:+.4f};"
            f" partial {r['partial_given_abundance']:+.4f}]"
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
