"""Compute the TabPFN-2.6 verify-reproduce noise floor.

Compares freshly regenerated TabPFN-2.6 caches (under a scratch directory) against
the archived reference caches, and the reproduced downstream composite R2 against
the documented canonical headline. Writes a single ``noise_floor.json``.

Headline definitions (authoritative, per docs/MASTER-INFO.md EXP-001):
  - Canonical composite R2 = MEAN-OF-FOLDS r2_score(y_true, y_composite) = 0.4436.
    (The pooled-over-concatenated value is 0.4493; both are reported here.)
  - TabPFN-2.6 standalone R2 = MEAN-OF-FOLDS r2_score(y_true, y_tabpfn) = 0.3994
    over feature-set-A outer caches (no feature-set suffix).

This script is read-only with respect to the archived reference and the live
canonical outputs. It writes ONLY the ``--out`` JSON (default under
outputs/verify_repro_2.6/).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

# Documented headline anchors (docs/MASTER-INFO.md EXP-001 / README.md).
CANONICAL_MEAN_R2 = 0.4436
TABPFN_STANDALONE_MEAN_R2 = 0.3994
N_FOLDS = 5


def _load_outer(path: Path) -> dict[str, np.ndarray]:
    """Load an outer-fold npz (val_subject_ids, y_true, y_tabpfn, sigma_tabpfn)."""
    d = np.load(path, allow_pickle=True)
    return {
        "val_subject_ids": d["val_subject_ids"].astype(str),
        "y_true": d["y_true"].astype(np.float64),
        "y_tabpfn": d["y_tabpfn"].astype(np.float64),
        "sigma_tabpfn": d["sigma_tabpfn"].astype(np.float64),
    }


def _aligned_delta(
    new: dict[str, np.ndarray], ref: dict[str, np.ndarray], fold: int,
) -> tuple[float, float]:
    """Return (max|delta y_tabpfn|, pearson corr) aligning subjects by id.

    Subject order in the two caches must be identical for the run to be a
    faithful reproduction; this asserts it rather than silently re-sorting,
    so a cache mismatch surfaces as an error instead of an inflated corr.
    """
    if list(new["val_subject_ids"]) != list(ref["val_subject_ids"]):
        raise ValueError(
            f"fold {fold}: regenerated and archived outer caches have different "
            f"subject id order/content; refusing to compare. "
            f"new n={len(new['val_subject_ids'])}, ref n={len(ref['val_subject_ids'])}."
        )
    a = new["y_tabpfn"]
    b = ref["y_tabpfn"]
    max_abs_delta = float(np.max(np.abs(a - b)))
    # corr is undefined if either vector is constant; guard to NaN.
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(a, b)[0, 1])
    return max_abs_delta, corr


def main(args: argparse.Namespace) -> None:
    new_dir = Path(args.new_caches_dir)
    ref_dir = Path(args.ref_caches_dir)
    run_root = Path(args.run_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1) Per-fold cache deltas: regenerated outer vs archived outer.      #
    # ------------------------------------------------------------------ #
    per_fold_cache: list[dict] = []
    new_outer_all_true: list[np.ndarray] = []
    new_outer_all_tab: list[np.ndarray] = []
    new_outer_fold_r2: list[float] = []
    for f in range(N_FOLDS):
        new = _load_outer(new_dir / f"tabpfn_outer_fold{f}.npz")
        ref = _load_outer(ref_dir / f"tabpfn_outer_fold{f}.npz")
        max_abs_delta, corr = _aligned_delta(new, ref, f)
        fold_r2_new = float(r2_score(new["y_true"], new["y_tabpfn"]))
        fold_r2_ref = float(r2_score(ref["y_true"], ref["y_tabpfn"]))
        per_fold_cache.append({
            "fold": f,
            "n_val": int(len(new["val_subject_ids"])),
            "max_abs_delta_y_tabpfn": max_abs_delta,
            "corr_y_tabpfn": corr,
            "standalone_r2_new": fold_r2_new,
            "standalone_r2_ref": fold_r2_ref,
        })
        new_outer_all_true.append(new["y_true"])
        new_outer_all_tab.append(new["y_tabpfn"])
        new_outer_fold_r2.append(fold_r2_new)

    pooled_true = np.concatenate(new_outer_all_true)
    pooled_tab = np.concatenate(new_outer_all_tab)

    # Pooled cache delta (concatenate all folds, in fold then within-fold order).
    pooled_max_abs_delta = max(d["max_abs_delta_y_tabpfn"] for d in per_fold_cache)
    # Pooled corr across the concatenation of all regenerated vs archived y_tabpfn.
    ref_all_tab = np.concatenate([
        _load_outer(ref_dir / f"tabpfn_outer_fold{f}.npz")["y_tabpfn"]
        for f in range(N_FOLDS)
    ])
    pooled_corr = float(np.corrcoef(pooled_tab, ref_all_tab)[0, 1])

    # ------------------------------------------------------------------ #
    # 2) Standalone TabPFN-2.6 reproduced R2 (regenerated outer caches).  #
    # ------------------------------------------------------------------ #
    standalone_mean_r2 = float(np.mean(new_outer_fold_r2))
    standalone_pooled_r2 = float(r2_score(pooled_true, pooled_tab))

    # ------------------------------------------------------------------ #
    # 3) Reproduced composite R2 from the scratch deep-model run.         #
    #    val_predictions_best.npz keys: subject_ids, predictions, targets. #
    # ------------------------------------------------------------------ #
    comp_fold_r2: list[float] = []
    comp_all_true: list[np.ndarray] = []
    comp_all_pred: list[np.ndarray] = []
    comp_missing: list[int] = []
    for f in range(N_FOLDS):
        best = run_root / f"fold{f}" / "val_predictions_best.npz"
        if not best.exists():
            comp_missing.append(f)
            continue
        d = np.load(best, allow_pickle=True)
        t = d["targets"].astype(np.float64)
        p = d["predictions"].astype(np.float64)
        comp_fold_r2.append(float(r2_score(t, p)))
        comp_all_true.append(t)
        comp_all_pred.append(p)

    composite = {"available": len(comp_missing) == 0, "missing_folds": comp_missing}
    if comp_all_true:
        c_true = np.concatenate(comp_all_true)
        c_pred = np.concatenate(comp_all_pred)
        composite["mean_of_folds_r2"] = float(np.mean(comp_fold_r2))
        composite["pooled_r2"] = float(r2_score(c_true, c_pred))
        composite["per_fold_r2"] = [float(x) for x in comp_fold_r2]
        composite["abs_delta_vs_headline_mean_0.4436"] = float(
            abs(composite["mean_of_folds_r2"] - CANONICAL_MEAN_R2)
        )

    # ------------------------------------------------------------------ #
    # 4) Assemble the noise floor.                                        #
    # ------------------------------------------------------------------ #
    result = {
        "definitions": {
            "canonical_composite_r2": "mean-of-folds r2_score(y_true, y_composite); headline=0.4436 (pooled=0.4493)",
            "tabpfn_standalone_r2": "mean-of-folds r2_score(y_true, y_tabpfn) over feature-set-A outer caches; headline=0.3994",
            "delta_definition": "max|y_tabpfn_new - y_tabpfn_archived| and pearson corr, per fold and pooled",
        },
        "anchors": {
            "canonical_mean_r2": CANONICAL_MEAN_R2,
            "tabpfn_standalone_mean_r2": TABPFN_STANDALONE_MEAN_R2,
        },
        "paths": {
            "new_caches_dir": str(new_dir),
            "ref_caches_dir": str(ref_dir),
            "run_root": str(run_root),
        },
        "cache_noise_floor": {
            "per_fold": per_fold_cache,
            "pooled_max_abs_delta_y_tabpfn": pooled_max_abs_delta,
            "pooled_corr_y_tabpfn": pooled_corr,
        },
        "tabpfn_standalone_reproduced": {
            "mean_of_folds_r2": standalone_mean_r2,
            "pooled_r2": standalone_pooled_r2,
            "per_fold_r2": [float(x) for x in new_outer_fold_r2],
            "abs_delta_vs_headline_mean_0.3994": float(
                abs(standalone_mean_r2 - TABPFN_STANDALONE_MEAN_R2)
            ),
        },
        "composite_reproduced": composite,
    }

    out_path.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")
    # Console summary for the launch log.
    print("---- noise floor summary ----")
    print(f"cache pooled max|delta y_tabpfn| = {pooled_max_abs_delta:.3e}")
    print(f"cache pooled corr y_tabpfn       = {pooled_corr:.8f}")
    print(
        f"standalone TabPFN mean-of-folds R2 = {standalone_mean_r2:.4f} "
        f"(|delta vs 0.3994| = {abs(standalone_mean_r2 - TABPFN_STANDALONE_MEAN_R2):.4f})"
    )
    if composite.get("available"):
        print(
            f"composite mean-of-folds R2 = {composite['mean_of_folds_r2']:.4f} "
            f"(|delta vs 0.4436| = {composite['abs_delta_vs_headline_mean_0.4436']:.4f}); "
            f"pooled = {composite['pooled_r2']:.4f}"
        )
    else:
        print(f"composite UNAVAILABLE; missing folds = {composite['missing_folds']}")


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--new-caches-dir",
        default=str(REPO_ROOT / "outputs/verify_repro_2.6/caches"),
        help="Directory holding the freshly regenerated tabpfn_outer_fold{0..4}.npz.",
    )
    p.add_argument(
        "--ref-caches-dir",
        default="/host/milan/tank/Joon/__ARCHIVE/frozen-pre-tabpfn3-2026-06-25/data/canonical",
        help="Archived reference caches to compare against (read-only).",
    )
    p.add_argument(
        "--run-root",
        default=str(REPO_ROOT / "outputs/verify_repro_2.6/run"),
        help="Scratch deep-model run root holding fold{N}/val_predictions_best.npz.",
    )
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "outputs/verify_repro_2.6/noise_floor.json"),
        help="Output JSON path.",
    )
    main(p.parse_args())
