"""Do the moderation methods rank cell types the same way for DECLINE as for LEVEL?

WHY THIS EXISTS AS A PRODUCER. The three agreements this reports were computed once by hand and
written into a registry entry, where nothing could re-derive them. A number that lives only as a
line of prose has no source. This recomputes them from each method's own `per_ct_gene.csv` and
writes them where the ledger and the next reader can reach them.

WHAT IT MEASURES. For each method and each arm, the number of genes reaching Storey q below the
threshold inside each cell type, which is the moderation consensus's own ranking substrate. Two arms
are then compared by the Spearman between those per-cell-type counts.

READ THE PRESENT ROSTER. Fifteen of the 31 names have a median of zero cells in the sampled tissue,
so both arms sit near zero on all of them and rank together for want of anything to rank. The
16-present figure is the like-for-like one and the all-31 figure is reported beside it so the gap is
visible rather than hidden.

A COUNT AT A THRESHOLD INHERITS POWER, which is why this also reports each arm's agreement with
median cells per donor. An ordering that tracks sampling depth is not a biological ordering, and the
abundance-preserving floor that would settle it is a separate run.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/moderation_decline_vs_level_orderings.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402
from src.utils.provenance import git_sha  # noqa: E402


def per_ct_counts(csv: Path, q_threshold: float, q_col: str) -> dict[str, int]:
    """Genes reaching ``q_col`` below the threshold, per cell type."""
    df = pd.read_csv(csv, usecols=["cell_type", q_col])
    hit = df[pd.to_numeric(df[q_col], errors="coerce") < q_threshold]
    return hit.groupby("cell_type").size().to_dict()


def vector(counts: dict[str, int], names: list[str]) -> np.ndarray:
    """The counts in a fixed cell-type order, absent names counted as zero rather than dropped."""
    return np.array([float(counts.get(n, 0)) for n in names])


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return round(float(stats.spearmanr(a, b).statistic), 4)


def main(args) -> None:
    arms = {"level": Path(args.level), "decline": Path(args.decline)}
    if args.compare_to:
        arms["compare_to"] = Path(args.compare_to)
    ids = all_subject_ids(load_splits(args.splits_path))
    counts = load_pseudobulk_matrix(Path(args.precomputed_dir), ids, field="cell_counts",
                                    log_every=0)
    median_cells = np.median(counts, axis=0)
    keep = median_cells > 0
    present = [CELL_TYPE_ORDER[i] for i in np.flatnonzero(keep)]
    print(f"{int(keep.sum())} of {len(CELL_TYPE_ORDER)} cell types have a positive median cell "
          f"count; {int((~keep).sum())} sit at median zero\n")

    # An arm's methods sit either directly under its base or under a `cohort_inference` tier,
    # depending on what --out-base the run was given. Read which, rather than assume one.
    arms = {k: (v / "cohort_inference" if (v / "cohort_inference").is_dir() else v)
            for k, v in arms.items()}
    for k, v in arms.items():
        if not v.is_dir():
            raise FileNotFoundError(f"arm {k!r} has no method directories under {v}")
    methods = sorted({p.name for a in arms.values() for p in a.iterdir()
                      if p.is_dir() and (p / "per_ct_gene.csv").is_file()})
    rows = {}
    print(f"{'method':22s} {'arm':12s} {'genes':>7s}   agreement with level: "
          f"{'16 present':>11s} {'all 31':>8s} {'vs abundance':>13s}")
    for m in methods:
        per_arm = {}
        for arm, base in arms.items():
            csv = base / m / "per_ct_gene.csv"
            per_arm[arm] = per_ct_counts(csv, args.q_threshold, args.q_col) if csv.is_file() else None
        if per_arm.get("level") is None:
            continue
        ref31 = vector(per_arm["level"], CELL_TYPE_ORDER)
        ref16 = vector(per_arm["level"], present)
        rows[m] = {}
        for arm, c in per_arm.items():
            if c is None:
                rows[m][arm] = {"status": "not run"}
                print(f"{m:22s} {arm:12s} {'-':>7s}   not run")
                continue
            v31, v16 = vector(c, CELL_TYPE_ORDER), vector(c, present)
            entry = {
                "n_genes_total": int(sum(c.values())),
                "counts_present": {n: int(c.get(n, 0)) for n in present},
                "spearman_vs_level_present_16": None if arm == "level" else spearman(v16, ref16),
                "spearman_vs_level_all_31": None if arm == "level" else spearman(v31, ref31),
                "spearman_vs_abundance_present_16": spearman(v16, median_cells[keep]),
            }
            rows[m][arm] = entry
            def fmt(v, w, ref=False):
                if v is None:
                    return f"{'(reference)' if ref else 'unresolved':>{w}s}"
                return f"{v:>+{w}.4f}"
            print(f"{m:22s} {arm:12s} {entry['n_genes_total']:>7d}   "
                  f"{fmt(entry['spearman_vs_level_present_16'], 11, arm == 'level')} "
                  f"{fmt(entry['spearman_vs_level_all_31'], 8, arm == 'level')} "
                  f"{fmt(entry['spearman_vs_abundance_present_16'], 13)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "what": "per-cell-type gene counts at a q threshold for each moderation method, and the "
                "rank agreement between the arms those counts produce",
        "substrate": f"genes with {args.q_col} < {args.q_threshold} inside a cell type",
        "roster": "15 of 31 names have a median of zero cells in the sampled tissue; the 16-present "
                  "figure is the like-for-like reading and the all-31 figure is reported beside it",
        "power_caveat": "a count at a threshold inherits power, so each arm's agreement with median "
                        "cells per donor is reported; the abundance-preserving floor is a separate "
                        "run and until it exists an agreement is reported and not interpreted",
        "arms": {k: str(v) for k, v in arms.items()},
        "q_threshold": args.q_threshold, "q_col": args.q_col,
        "n_cell_types": len(CELL_TYPE_ORDER), "n_present": int(keep.sum()),
        "cell_types_present": present,
        "median_cells_present": {n: float(median_cells[i])
                                 for i, n in zip(np.flatnonzero(keep), present)},
        "methods": rows,
        "git_commit": git_sha(_ROOT),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    b = _ROOT / "outputs/canonical/cogn_residual"
    p.add_argument("--level", default=str(b / "resilience_operationalization"))
    p.add_argument("--decline", default=str(b / "resilience_operationalization_decline"))
    p.add_argument("--compare-to", default=None,
                   help="A third arm read against the same level reference, for a sensitivity.")
    p.add_argument("--splits-path", default=str(_ROOT / "outputs/splits.json"))
    p.add_argument("--precomputed-dir", default=str(_ROOT / "data/precomputed"))
    p.add_argument("--q-threshold", type=float, default=0.10)
    p.add_argument("--q-col", default="q_storey")
    p.add_argument("--out",
                   default=str(_ROOT / "outputs/canonical/moderation_decline_vs_level_orderings.json"))
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
