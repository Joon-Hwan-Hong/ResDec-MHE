"""Assemble the residual-variant stacked-vs-TabPFN-base per-fold summary.

Emits ``p5_rf_stacked_vs_canonical_summary.json`` for a residual-cognition
variant (default: gpath_only). The file is consumed by fig_f1, fig_s2, and
build_supp_table_s4, which each read two per-fold R-squared arrays:

  stacked_avg_base   The variant stacked model (deep encoder residual on the
                     TabPFN residual base) per-fold held-out R-squared. Source:
                     the variant's ``p5_seed42/best_vs_tabpfn_summary.json``
                     ``per_fold[].ours.r2`` (the reinfered best-epoch model on
                     the residual target).

  tabpfn_only_base   The residual-only TabPFN base per-fold held-out R-squared:
                     R-squared of the TabPFN prediction against the residual
                     target on each outer fold's validation subjects. Source:
                     the variant's ``tabpfn_cache/tabpfn_outer_fold{f}.npz``
                     (``y_tabpfn`` vs ``y_true``, both the residual target, NOT
                     the composite cognition target).

This is a pure file-read aggregation: no model, no GPU, no recompute. Both
arrays are held-out (outer-fold validation) R-squared on the SAME residual
target, so they are directly comparable. The consumers verify that
``stacked_avg_base`` matches the best-summary ``ours.r2`` element-wise, so this
producer keeps the two in the same fold order (0..4).

Y-target note (see feedback_verify_y_semantics): the variant tabpfn_cache is
built by build_tabpfn_cache_cogn_residual.py on the per-fold residualized
target, so ``y_true`` in tabpfn_outer_fold{f}.npz is the residual, not the raw
composite. The variant's own best_vs_tabpfn_summary.json ``tab_ge`` column is
NOT used here: its ``tabpfn_dir`` is data/canonical (the composite base), which
is a different quantity.

USAGE
-----
uv run python scripts/resdec_mhe/cogn_residual/build_rf_stacked_vs_canonical_summary.py \\
    --variant-dir outputs/canonical/cogn_residual/gpath_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _stacked_per_fold(best_summary: Path, folds: list[int]) -> list[float]:
    """Per-fold stacked-model R-squared from best_vs_tabpfn_summary.json ours.r2."""
    summary = json.loads(best_summary.read_text())
    by_fold = {int(rec["fold"]): rec for rec in summary["per_fold"]}
    out: list[float] = []
    for f in folds:
        if f not in by_fold:
            raise KeyError(f"{best_summary}: no per_fold entry for fold {f}")
        out.append(float(by_fold[f]["ours"]["r2"]))
    return out


def _tabpfn_base_per_fold(tabpfn_cache: Path, folds: list[int]) -> list[float]:
    """Per-fold residual-target TabPFN base R-squared from the outer caches."""
    out: list[float] = []
    for f in folds:
        npz_path = tabpfn_cache / f"tabpfn_outer_fold{f}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"missing outer cache: {npz_path}")
        with np.load(npz_path, allow_pickle=True) as data:
            y_true = np.asarray(data["y_true"], dtype=np.float64)
            y_tabpfn = np.asarray(data["y_tabpfn"], dtype=np.float64)
        if y_true.shape != y_tabpfn.shape or y_true.ndim != 1:
            raise ValueError(
                f"{npz_path}: unexpected y_true/y_tabpfn shapes "
                f"{y_true.shape} / {y_tabpfn.shape}"
            )
        out.append(float(r2_score(y_true, y_tabpfn)))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--variant-dir",
        type=Path,
        default=_ROOT / "outputs/canonical/cogn_residual/gpath_only",
        help="Variant output root (holds p5_seed42/ and tabpfn_cache/).",
    )
    p.add_argument(
        "--best-summary",
        type=Path,
        default=None,
        help="Override path to the stacked best_vs_tabpfn_summary.json "
             "(default: <variant-dir>/p5_seed42/best_vs_tabpfn_summary.json).",
    )
    p.add_argument(
        "--tabpfn-cache",
        type=Path,
        default=None,
        help="Override the residual TabPFN cache dir "
             "(default: <variant-dir>/tabpfn_cache).",
    )
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path "
             "(default: <variant-dir>/p5_rf_stacked_vs_canonical_summary.json).",
    )
    args = p.parse_args()

    variant_dir = args.variant_dir
    best_summary = args.best_summary or (
        variant_dir / "p5_seed42" / "best_vs_tabpfn_summary.json"
    )
    tabpfn_cache = args.tabpfn_cache or (variant_dir / "tabpfn_cache")
    out_path = args.out or (
        variant_dir / "p5_rf_stacked_vs_canonical_summary.json"
    )

    stacked = _stacked_per_fold(best_summary, args.folds)
    tabpfn_base = _tabpfn_base_per_fold(tabpfn_cache, args.folds)

    summary = {
        "variant_dir": str(variant_dir.relative_to(_ROOT))
        if variant_dir.is_absolute() and _ROOT in variant_dir.parents
        else str(variant_dir),
        "folds": list(args.folds),
        "stacked_avg_base": stacked,
        "tabpfn_only_base": tabpfn_base,
        "stacked_avg_base_source": str(best_summary.relative_to(_ROOT))
        if best_summary.is_absolute() and _ROOT in best_summary.parents
        else str(best_summary),
        "tabpfn_only_base_source": (
            str(tabpfn_cache.relative_to(_ROOT))
            if tabpfn_cache.is_absolute() and _ROOT in tabpfn_cache.parents
            else str(tabpfn_cache)
        )
        + "/tabpfn_outer_fold{f}.npz (r2 of y_tabpfn vs residual y_true)",
        "note": (
            "stacked_avg_base = variant stacked model per-fold held-out R2 "
            "(best_vs_tabpfn_summary.json ours.r2). tabpfn_only_base = residual "
            "TabPFN base per-fold held-out R2 (outer cache y_tabpfn vs residual "
            "y_true). Both on the residual target; pure file-read aggregation."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"wrote {out_path}")
    print(f"  stacked_avg_base = {[round(x, 4) for x in stacked]} "
          f"(mean {np.mean(stacked):.4f})")
    print(f"  tabpfn_only_base = {[round(x, 4) for x in tabpfn_base]} "
          f"(mean {np.mean(tabpfn_base):.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
