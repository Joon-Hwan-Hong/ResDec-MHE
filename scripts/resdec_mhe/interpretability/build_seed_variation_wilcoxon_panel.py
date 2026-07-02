#!/usr/bin/env python
"""Build the EXP-003 seed-variation Wilcoxon/Stouffer baseline panel.

Rebuilds ``outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json``
from the current on-disk predictions (the v8 TabPFN base + the 5-seed
ResDec-MHE re-validation runs). For each of the 22 baselines it reports:

- the baseline's per-fold and mean R^2 (seed-invariant: the baseline is a
  fixed reference, only ResDec-MHE varies across seeds);
- a per-seed paired Wilcoxon signed-rank test (over the 5 outer folds,
  one-sided ``greater``) of ResDec-MHE against the baseline, plus the
  per-seed mean fold-wise difference and win count;
- the equal-weight Stouffer combination of the 5 per-seed Wilcoxon p-values;
- an across-seed sign test (one-sided binomial on the number of seeds whose
  mean fold-wise difference is positive).

Statistics (held exact, reverse-engineered to machine precision against the
historic 2026-04-23 artifact):

- per-seed Wilcoxon: ``scipy.stats.wilcoxon(ours_folds, base_folds,
  alternative="greater")`` over the 5 FOLDS; W = ``.statistic``, p = ``.pvalue``.
- Stouffer: ``z = sum(norm.ppf(1 - p_i)) / sqrt(k)``; ``p = norm.sf(z)``
  (equal weight across the 5 seeds).
- across-seed sign test: ``scipy.stats.binomtest(n_wins, 5, 0.5,
  alternative="greater").pvalue``.

Inputs (all on disk under the worktree root):

- ResDec-MHE per-seed per-fold R^2:
  ``outputs/canonical/p5_canonical_seed{42,67,21,2000,426}/fold{0..4}/val_predictions_best.npz``
  -> ``r2_score(targets, predictions)``.
- TabPFN base per-fold R^2 RECOMPUTED from
  ``data/canonical/tabpfn_outer_fold{0..4}.npz`` -> ``r2_score(y_true, y_tabpfn)``
  (not read from any CSV).
- 15 classical baselines from ``outputs/pipeline/baseline_results_classical.csv``
  (per-fold ``r2`` column; ``feature_set`` C/A/A+C+E mapped to the ``[...]``
  bracket suffix).
- 6 neural baselines from
  ``outputs/baselines/{mixmil,scphase,cloudpred,cloudpred_pertype,gpio,perceiver_io}/results.csv``
  (per-fold ``r2`` column; fold index is 1-based in these files).

Usage
-----
    PYTHONPATH=<worktree-root> uv run python \\
        scripts/resdec_mhe/interpretability/build_seed_variation_wilcoxon_panel.py \\
        --out-path outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import binomtest, norm, wilcoxon
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]

# Fixed metadata (emitted verbatim; downstream FDR + figure consumers depend
# on this exact wording, the seed list, and the baseline key set/order).
DESCRIPTION = (
    "Per-seed paired Wilcoxon signed-rank tests (n=5 folds, one-sided greater) "
    "of ResDec-MHE vs each baseline, plus per-baseline Stouffer-combined p "
    "across 5 seeds."
)
SEEDS: tuple[int, ...] = (42, 67, 21, 2000, 426)
N_SEEDS = len(SEEDS)
N_FOLDS = 5

# Classical baselines: (display name, model column, feature_set column),
# in the exact historic emit order.
_CLASSICAL: tuple[tuple[str, str, str], ...] = (
    ("ElasticNet [A]", "ElasticNet", "A"),
    ("ElasticNet [A+C+E]", "ElasticNet", "A+C+E"),
    ("ElasticNet [C]", "ElasticNet", "C"),
    ("PLS [A]", "PLS", "A"),
    ("PLS [A+C+E]", "PLS", "A+C+E"),
    ("PLS [C]", "PLS", "C"),
    ("RandomForest [A]", "RandomForest", "A"),
    ("RandomForest [A+C+E]", "RandomForest", "A+C+E"),
    ("RandomForest [C]", "RandomForest", "C"),
    ("Ridge [A]", "Ridge", "A"),
    ("Ridge [A+C+E]", "Ridge", "A+C+E"),
    ("Ridge [C]", "Ridge", "C"),
    ("XGBoost [A]", "XGBoost", "A"),
    ("XGBoost [A+C+E]", "XGBoost", "A+C+E"),
    ("XGBoost [C]", "XGBoost", "C"),
)

# Neural baselines: (display name, subdirectory under outputs/baselines/),
# in the exact historic emit order.
_NEURAL: tuple[tuple[str, str], ...] = (
    ("MixMIL", "mixmil"),
    ("scPhase", "scphase"),
    ("CloudPred", "cloudpred"),
    ("CloudPred (per-type)", "cloudpred_pertype"),
    ("GPIO", "gpio"),
    ("Perceiver-IO", "perceiver_io"),
)


# ===========================================================================
# Statistic helpers (pure; unit-tested in isolation)
# ===========================================================================


def stouffer_combine(p_values: Sequence[float]) -> tuple[float, float]:
    """Equal-weight one-sided Stouffer combination of p-values.

    Returns ``(z, p)`` where ``z = sum(Phi^{-1}(1 - p_i)) / sqrt(k)`` and
    ``p = sf(z)`` (one-sided, upper tail). No continuity correction, no
    weighting.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"p_values must be a non-empty 1-D sequence, got {p.shape}")
    z = float(np.sum(norm.ppf(1.0 - p)) / np.sqrt(p.size))
    return z, float(norm.sf(z))


def per_seed_wilcoxon(
    ours_folds: np.ndarray, baseline_folds: np.ndarray
) -> dict[str, float | int]:
    """Per-seed paired Wilcoxon over the folds (one-sided greater).

    ``ours_folds`` / ``baseline_folds`` are the per-fold R^2 vectors for one
    seed. Reports ``mean_diff`` (mean fold-wise difference), ``n_wins_of_5``
    (folds where ours strictly exceeds the baseline), ``wilcoxon_W`` (the test
    statistic), and ``wilcoxon_p_one_sided_greater``.
    """
    ours = np.asarray(ours_folds, dtype=np.float64)
    base = np.asarray(baseline_folds, dtype=np.float64)
    if ours.shape != base.shape:
        raise ValueError(
            f"shape mismatch: ours {ours.shape} vs baseline {base.shape}"
        )
    # Exact all-tie short-circuit: scipy.stats.wilcoxon raises when every paired
    # difference is zero. The one-sided "greater" p for an all-zero diff is 1.0.
    if np.all(ours - base == 0.0):
        return {
            "mean_diff": 0.0,
            "n_wins_of_5": 0,
            "wilcoxon_W": 0.0,
            "wilcoxon_p_one_sided_greater": 1.0,
        }
    res = wilcoxon(ours, base, alternative="greater")
    return {
        "mean_diff": float(np.mean(ours - base)),
        "n_wins_of_5": int(np.sum(ours > base)),
        "wilcoxon_W": float(res.statistic),
        "wilcoxon_p_one_sided_greater": float(res.pvalue),
    }


def across_seed_sign_p(n_wins: int, n: int = N_SEEDS) -> float:
    """One-sided sign-test p: ``binomtest(n_wins, n, 0.5, 'greater').pvalue``.

    The sign test is over the ``N_SEEDS`` seeds (n_wins = number of seeds whose
    mean fold-wise difference is positive), not the folds.
    """
    return float(binomtest(int(n_wins), int(n), 0.5, alternative="greater").pvalue)


# ===========================================================================
# Input loaders
# ===========================================================================


def _load_ours_per_seed(root: Path) -> dict[int, np.ndarray]:
    """ResDec-MHE per-seed per-fold R^2 from the 5-seed val-prediction npz."""
    out: dict[int, np.ndarray] = {}
    for seed in SEEDS:
        folds = []
        for f in range(N_FOLDS):
            npz_path = (
                root
                / f"outputs/canonical/p5_canonical_seed{seed}"
                / f"fold{f}"
                / "val_predictions_best.npz"
            )
            d = np.load(npz_path, allow_pickle=True)
            folds.append(float(r2_score(d["targets"], d["predictions"])))
        out[seed] = np.asarray(folds, dtype=np.float64)
    return out


def _load_tabpfn_per_fold(root: Path) -> np.ndarray:
    """TabPFN base per-fold R^2 recomputed from the outer-fold npz files."""
    folds = []
    for f in range(N_FOLDS):
        npz_path = root / f"data/canonical/tabpfn_outer_fold{f}.npz"
        d = np.load(npz_path, allow_pickle=True)
        folds.append(float(r2_score(d["y_true"], d["y_tabpfn"])))
    return np.asarray(folds, dtype=np.float64)


def _load_classical_per_fold(root: Path) -> dict[tuple[str, str], np.ndarray]:
    """Classical per-fold R^2 keyed by ``(model, feature_set)``."""
    csv_path = root / "outputs/pipeline/baseline_results_classical.csv"
    by_key: dict[tuple[str, str], dict[int, float]] = {}
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            key = (row["model"], row["feature_set"])
            by_key.setdefault(key, {})[int(row["fold"])] = float(row["r2"])
    out: dict[tuple[str, str], np.ndarray] = {}
    for key, fold_map in by_key.items():
        out[key] = np.asarray([fold_map[f] for f in range(N_FOLDS)], dtype=np.float64)
    return out


def _load_neural_per_fold(root: Path, subdir: str) -> np.ndarray:
    """Neural baseline per-fold R^2 (fold index is 1-based in these files)."""
    csv_path = root / "outputs/baselines" / subdir / "results.csv"
    fold_map: dict[int, float] = {}
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            fold_map[int(row["fold"])] = float(row["r2"])
    return np.asarray([fold_map[f] for f in range(1, N_FOLDS + 1)], dtype=np.float64)


# ===========================================================================
# Panel builder
# ===========================================================================


def _build_baseline_block(
    baseline_folds: np.ndarray, ours_per_seed: dict[int, np.ndarray]
) -> dict:
    """Assemble one baseline's block (per-seed Wilcoxon + Stouffer + sign)."""
    per_seed: dict[str, dict] = {}
    per_seed_p: list[float] = []
    for seed in SEEDS:
        cell = per_seed_wilcoxon(ours_per_seed[seed], baseline_folds)
        per_seed[str(seed)] = cell
        per_seed_p.append(cell["wilcoxon_p_one_sided_greater"])

    stouffer_z, stouffer_p = stouffer_combine(per_seed_p)
    n_wins_across = int(
        sum(per_seed[str(s)]["mean_diff"] > 0 for s in SEEDS)
    )
    return {
        "baseline_per_fold_r2": [float(x) for x in baseline_folds],
        "baseline_mean_r2": float(np.mean(baseline_folds)),
        "per_seed": per_seed,
        "stouffer_z": stouffer_z,
        "stouffer_p_one_sided": stouffer_p,
        "across_seed_n_wins_of_5": n_wins_across,
        "across_seed_sign_p_one_sided": across_seed_sign_p(n_wins_across),
    }


def build_panel(root: Path = _WORKTREE_ROOT) -> dict:
    """Build the full 22-baseline seed-variation Wilcoxon/Stouffer panel."""
    root = Path(root)
    ours_per_seed = _load_ours_per_seed(root)

    per_baseline: dict[str, dict] = {}

    # 1. TabPFN base (recomputed from npz).
    per_baseline["TabPFN-2.6"] = _build_baseline_block(
        _load_tabpfn_per_fold(root), ours_per_seed
    )

    # 2. Classical baselines (15).
    classical = _load_classical_per_fold(root)
    for display, model, fset in _CLASSICAL:
        per_baseline[display] = _build_baseline_block(
            classical[(model, fset)], ours_per_seed
        )

    # 3. Neural baselines (6).
    for display, subdir in _NEURAL:
        per_baseline[display] = _build_baseline_block(
            _load_neural_per_fold(root, subdir), ours_per_seed
        )

    return {
        "description": DESCRIPTION,
        "seeds": list(SEEDS),
        "per_baseline": per_baseline,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=_WORKTREE_ROOT,
        help="Worktree root used to resolve all input/output paths.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=_WORKTREE_ROOT
        / "outputs/canonical/interpretability/seed_variation_wilcoxon_all_baselines.json",
        help="Destination JSON path.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    panel = build_panel(root=Path(args.root))
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(panel, indent=2))

    tab = panel["per_baseline"]["TabPFN-2.6"]
    n_stouffer_sig = sum(
        1
        for b in panel["per_baseline"].values()
        if b["stouffer_p_one_sided"] < 0.05
    )
    logger.info(
        "Wrote %s | %d baselines | TabPFN Stouffer z=%.4f p=%.3e | "
        "%d/%d baselines Stouffer p<0.05",
        out_path,
        len(panel["per_baseline"]),
        tab["stouffer_z"],
        tab["stouffer_p_one_sided"],
        n_stouffer_sig,
        len(panel["per_baseline"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
