"""Which of the four moderation methods the consensus ranking actually rests on.

WHY THIS EXISTS. The moderation-only consensus aggregates four methods by rank and reports a
per-cell-type ordering plus a gene count. A reader cannot tell from that output whether all four
contribute or whether one carries it, and the answer turned out to matter: dropping either
`gcm_independence` or `formal_mediation` takes the count to zero, while dropping either of the other
two leaves it at 941 and 591. The ORDERING is far more robust than the count, and saying so needs a
number rather than an assurance.

WHAT IT MEASURES. The consensus is rebuilt once per left-out method, entirely in memory, and each
rebuild is reported by its significant-gene count, its minimum aggregate q, and the Spearman of its
per-cell-type ordering against the all-methods ordering. Nothing canonical is written or touched.

READING THE ZEROS. A configuration returning no genes is not evidence that the dropped method was
fabricating them. Rank aggregation recalibrates when a list is removed, so a zero says the remaining
three do not concentrate their ranks tightly enough to clear the threshold, which is a statement
about the aggregate and not about any one method's evidence.

RUN: .venv/bin/python -u scripts/audit/moderation_consensus_leave_one_out.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops.run_moderation_only_consensus import (  # noqa: E402
    MODERATION_METHODS,
    build_per_ct_localization,
    build_per_gene_consensus,
    load_moderation_p_matrix,
)
from src.utils.provenance import git_sha  # noqa: E402


def localization(methods: tuple[str, ...], cohort_dir: Path):
    """The per-cell-type localization table for one set of methods."""
    frame, p_matrix, _signs, names = load_moderation_p_matrix(
        methods=methods, cohort_dir=cohort_dir,
    )
    return build_per_ct_localization(build_per_gene_consensus(frame, p_matrix, names))


def main(args) -> None:
    cohort_dir = Path(args.cohort_dir)
    full = tuple(MODERATION_METHODS)
    ref = localization(full, cohort_dir).set_index("cell_type")
    ref_counts = ref["n_sig_rra_q"]
    rows = []
    print(f"{'dropped':24s} {'k':>2s} {'genes':>7s} {'min q':>8s} {'rho vs all':>11s} "
          f"{'top-3 kept':>11s}")
    for dropped in (None,) + full:
        methods = full if dropped is None else tuple(m for m in full if m != dropped)
        loc = localization(methods, cohort_dir).set_index("cell_type")
        counts = loc["n_sig_rra_q"]
        common = ref_counts.index.intersection(counts.index)
        # A configuration with no genes has a constant zero vector and no defined ordering, which is
        # reported as such rather than as a correlation of zero.
        rho = (None if counts.sum() == 0 or ref_counts.sum() == 0
               else round(float(stats.spearmanr(ref_counts[common], counts[common]).statistic), 4))
        top_ref = list(ref_counts.sort_values(ascending=False).index[:3])
        top_now = list(counts.sort_values(ascending=False).index[:3])
        shared = len(set(top_ref) & set(top_now)) if rho is not None else None
        rows.append({
            "dropped": dropped, "n_methods": len(methods),
            "n_sig_rra_genes": int(counts.sum()),
            "min_rra_q_storey": round(float(loc["min_rra_q_storey"].min()), 4),
            "celltype_ordering_spearman_vs_all_methods": rho,
            "top3_shared_with_all_methods": shared,
            "top3": top_now if rho is not None else None,
        })
        r = rows[-1]
        print(f"{str(dropped or '(none, all methods)'):24s} {r['n_methods']:>2d} "
              f"{r['n_sig_rra_genes']:>7d} {r['min_rra_q_storey']:>8.4f} "
              f"{'undefined' if rho is None else f'{rho:>+11.4f}'} "
              f"{'-' if shared is None else f'{shared}/3':>11s}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "what": "the moderation-only consensus rebuilt once per left-out method, to show which "
                "methods the reported per-cell-type ordering and gene count rest on",
        "why": "a rank aggregation over four methods hides whether all four contribute; here two of "
               "the four are load-bearing for the COUNT while the ORDERING survives dropping either "
               "of the other two",
        "reading_the_zeros": "a configuration returning no genes says the remaining lists do not "
                             "concentrate ranks tightly enough to clear the threshold, which is a "
                             "statement about the aggregate rather than about the dropped method",
        "cohort_dir": str(cohort_dir),
        "methods": list(full),
        "top3_all_methods": list(ref_counts.sort_values(ascending=False).index[:3]),
        "leave_one_out": rows,
        "git_commit": git_sha(ROOT),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--cohort-dir",
        default=str(ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
                          / "cohort_inference"),
        help="The arm's cohort_inference directory. Defaults to the level arm the manuscript reports.",
    )
    p.add_argument(
        "--out",
        default=str(ROOT / "outputs/canonical/interpretability/moderation_consensus_leave_one_out.json"),
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
