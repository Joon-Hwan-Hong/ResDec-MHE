"""Test whether the cross-method consensus ranks cell types by ABUNDANCE.

The 11-method consensus turns each method's per-cell-type score into a rank and
counts top-5 membership. Larger cell populations plausibly carry more real signal,
so some correlation with abundance is expected; the question is whether abundance
is the WHOLE story, in which case the headline cell types would be an artifact of
the data profile rather than a property of the model.

The comparison quantity is the model-free per-cell-type data profile, reduced from
raw per-subject pseudobulk alone with no model, prediction, residual, outcome or
pathology entering it. Three readouts, because a single correlation cannot separate
"the consensus tracks abundance" from "abundant cell types are genuinely ranked
higher":

1. FULL-ROSTER correlation. Computed over every cell type, NOT over the selected
   heatmap rows. ``top5_counts`` in ``consensus_heatmap_data.json`` is computed on
   the retained rows only, so correlating it against a profile conditions on
   selection. On this substrate that inversion is not hypothetical: the selected
   subset gives a strong NEGATIVE abundance correlation and the full roster gives a
   positive one, so the selected-subset reading has the wrong sign.

2. WHERE THE HEADLINE CELL TYPES SIT in the abundance ordering, against where the
   most abundant cell types sit in the attribution ordering. A consensus that were
   merely an abundance readout would put the most abundant types at the top.

3. PARTIAL correlation of each method against the consensus, removing abundance on
   ranks. If the methods agree only because they all track abundance, the partial
   correlation collapses.

Reads existing artifacts only and writes one JSON summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))
_INTERP_SCRIPTS = _WORKTREE_ROOT / "scripts" / "resdec_mhe" / "interpretability"
if str(_INTERP_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_INTERP_SCRIPTS))

logger = logging.getLogger(__name__)

_DEFAULT_PROFILE = (
    "outputs/canonical/interpretability/whole_model/data_profile_transport/"
    "data_profile_transport.json"
)
_DEFAULT_OUT = (
    "outputs/canonical/interpretability/whole_model/abundance_confound/"
    "abundance_confound.json"
)
_REDUCTIONS = ("cell_abundance", "mean_expression", "gene_variance")
_TOP_N = 5


def load_profiles(path: Path) -> dict[str, dict[str, float]]:
    """Return ``{reduction: {cell_type: value}}`` for the ROSMAP data profile."""
    payload = json.loads(path.read_text())
    results = payload.get("results")
    if not isinstance(results, dict):
        raise ValueError(f"{path} has no 'results' block; keys are {sorted(payload)}")
    out: dict[str, dict[str, float]] = {}
    for reduction in _REDUCTIONS:
        block = results.get(reduction)
        if not isinstance(block, dict):
            continue
        profile = block.get("rosmap_profile")
        if not isinstance(profile, dict):
            raise ValueError(
                f"{path} results/{reduction} carries no 'rosmap_profile' mapping, so "
                "the model-free per-cell-type vector cannot be read; available keys "
                f"are {sorted(block)}"
            )
        out[reduction] = {str(k): float(v) for k, v in profile.items()}
    if not out:
        raise ValueError(
            f"{path} carries none of the expected reductions {_REDUCTIONS}"
        )
    return out


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman of x and y with z removed, i.e. Pearson on rank residuals."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    design = np.vstack([np.ones_like(rz), rz]).T

    def residual(v: np.ndarray) -> np.ndarray:
        beta, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ beta

    ex, ey = residual(rx), residual(ry)
    return float(np.corrcoef(ex, ey)[0, 1])


def assess(profile_path: Path, cohort: str = "rosmap", region: str | None = None) -> dict:
    """Run the three readouts. Returns a summary dict."""
    # Both of these now come from the registry rather than from a matplotlib-importing
    # figure script. This function used to import the figure module INSIDE the body
    # specifically to dodge that cost, which was the clearest sign the dependency ran
    # backwards: an analysis module should not reach into a plotting script for its data
    # definitions.
    from src.analysis.whole_model.method_registry import (
        RANK_CONSENSUS_METHODS,
        _load_all_rankings,
        resolve_method_json_paths,
    )

    profiles = load_profiles(profile_path)
    paths = resolve_method_json_paths(cohort, region)
    rankings = _load_all_rankings(paths, cohort, region)

    roster = sorted({ct for r in rankings.values() for ct in r})
    # One vote per RANKING method, over the FULL roster. The loaded rankings cover
    # every displayed method, which is a wider set: a method whose per-cell-type
    # ordering is not identifiable would otherwise cast a vote into the very vector
    # this check correlates against abundance, and the abundance question is only
    # meaningful about the consensus the figures actually report.
    voting = {m: r for m, r in rankings.items() if m in RANK_CONSENSUS_METHODS}
    missing = set(RANK_CONSENSUS_METHODS) - set(voting)
    if missing:
        raise KeyError(
            f"the loaded rankings are missing {sorted(missing)}, so the consensus "
            "vector would be counted over fewer methods than the figures report"
        )
    n_methods = len(voting)
    counts = {
        ct: sum(1 for r in voting.values() if r.get(ct, len(roster) + 1) <= _TOP_N)
        for ct in roster
    }

    summary: dict = {
        "cohort": cohort,
        "region": region,
        "profile_artifact": str(profile_path),
        "n_methods": n_methods,
        "n_cell_types_full_roster": len(roster),
        "top_n": _TOP_N,
        "selection_note": (
            "top-N membership is counted over the FULL roster, not over the "
            "consensus figure's retained rows; counting on the retained rows "
            "conditions on selection and inverts the sign of the abundance "
            "correlation on this substrate"
        ),
        "top_n_counts_full_roster": counts,
    }

    # Readout 1: full-roster correlations, plus profile collinearity.
    shared_all = [ct for ct in roster if all(ct in p for p in profiles.values())]
    cons_vec = np.array([counts[ct] for ct in shared_all], dtype=float)
    corr: dict[str, dict] = {}
    for reduction, profile in profiles.items():
        vec = np.array([profile[ct] for ct in shared_all], dtype=float)
        r = spearmanr(cons_vec, vec)
        corr[reduction] = {
            "spearman": float(r.statistic),
            "p_value": float(r.pvalue),
            "n_cell_types": len(shared_all),
        }
    summary["consensus_vs_profile"] = corr

    collinear: dict[str, dict] = {}
    keys = sorted(profiles)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = np.array([profiles[keys[i]][ct] for ct in shared_all], dtype=float)
            b = np.array([profiles[keys[j]][ct] for ct in shared_all], dtype=float)
            r = spearmanr(a, b)
            collinear[f"{keys[i]}__vs__{keys[j]}"] = {
                "spearman": float(r.statistic), "p_value": float(r.pvalue),
            }
    summary["profile_collinearity"] = collinear

    # Readout 2: positions in the two orderings.
    if "cell_abundance" in profiles:
        abundance = profiles["cell_abundance"]
        order = sorted(shared_all, key=lambda ct: -abundance[ct])
        abundance_rank = {ct: i + 1 for i, ct in enumerate(order)}
        summary["positions"] = {
            "headline_cell_types": [
                {
                    "cell_type": ct,
                    "top_n_count": counts[ct],
                    "abundance_rank": abundance_rank[ct],
                    "n_cell_types": len(shared_all),
                }
                for ct in sorted(shared_all, key=lambda c: -counts[c])[:8]
            ],
            "most_abundant_cell_types": [
                {
                    "cell_type": ct,
                    "top_n_count": counts[ct],
                    "abundance_rank": abundance_rank[ct],
                    "n_cell_types": len(shared_all),
                }
                for ct in order[:5]
            ],
        }

        # Readout 3: per-method, raw and abundance-removed.
        abundance_vec = np.array([abundance[ct] for ct in shared_all], dtype=float)
        per_method: dict[str, dict] = {}
        for method, rank in rankings.items():
            # rank 1 = most important, so negate for "higher = more important"
            score = np.array(
                [-rank.get(ct, len(roster) + 1) for ct in shared_all], dtype=float
            )
            per_method[method] = {
                "spearman_vs_abundance": float(spearmanr(score, abundance_vec).statistic),
                "p_vs_abundance": float(spearmanr(score, abundance_vec).pvalue),
                "spearman_vs_consensus": float(spearmanr(score, cons_vec).statistic),
                "partial_vs_consensus_given_abundance": _partial_spearman(
                    score, cons_vec, abundance_vec
                ),
            }
        summary["per_method"] = per_method

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default=_DEFAULT_PROFILE)
    p.add_argument("--cohort", choices=["rosmap", "seaad"], default="rosmap")
    p.add_argument("--region", default=None)
    p.add_argument("--out-path", default=_DEFAULT_OUT)
    return p


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_parser().parse_args()
    summary = assess(Path(args.profile), args.cohort, args.region)

    out = Path(args.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    logger.info(
        "%d methods over %d cell types (full roster)",
        summary["n_methods"], summary["n_cell_types_full_roster"],
    )
    for reduction, block in sorted(summary["consensus_vs_profile"].items()):
        logger.info(
            "  consensus vs %-16s rho %+.4f (p %.4g)",
            reduction, block["spearman"], block["p_value"],
        )
    pos = summary.get("positions", {})
    for row in pos.get("headline_cell_types", [])[:3]:
        logger.info(
            "  headline %-40s %d/%d top-%d, abundance rank %d/%d",
            row["cell_type"], row["top_n_count"], summary["n_methods"],
            summary["top_n"], row["abundance_rank"], row["n_cell_types"],
        )
    for row in pos.get("most_abundant_cell_types", [])[:2]:
        logger.info(
            "  most abundant %-35s %d/%d top-%d, abundance rank %d/%d",
            row["cell_type"], row["top_n_count"], summary["n_methods"],
            summary["top_n"], row["abundance_rank"], row["n_cell_types"],
        )
    logger.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
