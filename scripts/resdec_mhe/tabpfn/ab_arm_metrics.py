"""Assemble ``arm_metrics.json`` for one TabPFN A/B arm.

Reads the arm's regenerated TabPFN outer caches and the deep-model reinfer
predictions, computes the composite and standalone metrics (per-fold,
mean-of-folds, and pooled), resolves the on-disk ckpt filename actually loaded
for the arm's ``--model-version``, and records peak VRAM if a stage wrote it.

Metric definitions match ``verify_repro_noise_floor.py`` so the arm numbers are
directly comparable to the noise floor:
  - composite R2/RMSE: from ``fold{N}/val_predictions_best.npz`` keys
    ``predictions`` / ``targets``. mean-of-folds = mean of per-fold r2_score;
    pooled = r2_score over the concatenation of all folds.
  - standalone TabPFN R2/RMSE: from ``tabpfn_outer_fold{N}.npz`` keys
    ``y_tabpfn`` / ``y_true``, same mean-of-folds and pooled definitions.

This script is read-only with respect to its inputs; it writes ONLY the
``--out`` JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from scripts.resdec_mhe.tabpfn._helpers import outer_output_filename

N_FOLDS = 5

# On-disk ckpt filename per model version in TABPFN_MODEL_CACHE_DIR. The arm
# producers load via TabPFNRegressor.create_default_for_version, which resolves
# to these default-weight files; recording the resolved name pins the exact
# weights used by the arm.
_CKPT_BY_VERSION = {
    "V2_6": "tabpfn-v2.6-regressor-v2.6_default.ckpt",
    "V3": "tabpfn-v3-regressor-v3_default.ckpt",
}


def _r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return (r2, rmse) for one aligned (true, pred) pair."""
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return r2, rmse


def _collect_composite(run_root: Path) -> dict:
    """Per-fold + mean-of-folds + pooled composite R2/RMSE from the deep run."""
    per_fold: list[dict] = []
    fold_r2: list[float] = []
    fold_rmse: list[float] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    missing: list[int] = []
    for f in range(N_FOLDS):
        best = run_root / f"fold{f}" / "val_predictions_best.npz"
        if not best.exists():
            missing.append(f)
            continue
        d = np.load(best, allow_pickle=True)
        t = d["targets"].astype(np.float64)
        p = d["predictions"].astype(np.float64)
        r2, rmse = _r2_rmse(t, p)
        per_fold.append({"fold": f, "n_val": int(len(t)), "r2": r2, "rmse": rmse})
        fold_r2.append(r2)
        fold_rmse.append(rmse)
        all_true.append(t)
        all_pred.append(p)

    out: dict = {"available": len(missing) == 0, "missing_folds": missing,
                 "per_fold": per_fold}
    if all_true:
        c_true = np.concatenate(all_true)
        c_pred = np.concatenate(all_pred)
        pooled_r2, pooled_rmse = _r2_rmse(c_true, c_pred)
        out["mean_of_folds_r2"] = float(np.mean(fold_r2))
        out["mean_of_folds_rmse"] = float(np.mean(fold_rmse))
        out["pooled_r2"] = pooled_r2
        out["pooled_rmse"] = pooled_rmse
    return out


def _collect_standalone(caches_dir: Path, feature_set: str) -> dict:
    """Per-fold + mean-of-folds + pooled standalone TabPFN R2/RMSE.

    The outer-cache filename is resolved via the shared
    ``outer_output_filename`` helper (the same function ``compute_outer.py``
    uses to NAME its output), so the recorded ``feature_set`` and the file
    actually read cannot diverge.
    """
    per_fold: list[dict] = []
    fold_r2: list[float] = []
    fold_rmse: list[float] = []
    all_true: list[np.ndarray] = []
    all_tab: list[np.ndarray] = []
    missing: list[int] = []
    for f in range(N_FOLDS):
        outer = outer_output_filename(caches_dir, f, feature_set)
        if not outer.exists():
            missing.append(f)
            continue
        d = np.load(outer, allow_pickle=True)
        t = d["y_true"].astype(np.float64)
        y = d["y_tabpfn"].astype(np.float64)
        r2, rmse = _r2_rmse(t, y)
        per_fold.append({"fold": f, "n_val": int(len(t)), "r2": r2, "rmse": rmse})
        fold_r2.append(r2)
        fold_rmse.append(rmse)
        all_true.append(t)
        all_tab.append(y)

    out: dict = {"available": len(missing) == 0, "missing_folds": missing,
                 "per_fold": per_fold}
    if all_true:
        c_true = np.concatenate(all_true)
        c_tab = np.concatenate(all_tab)
        pooled_r2, pooled_rmse = _r2_rmse(c_true, c_tab)
        out["mean_of_folds_r2"] = float(np.mean(fold_r2))
        out["mean_of_folds_rmse"] = float(np.mean(fold_rmse))
        out["pooled_r2"] = pooled_r2
        out["pooled_rmse"] = pooled_rmse
    return out


def _resolve_ckpt(tabpfn_cache_dir: Path, model_version: str) -> dict:
    """Resolve the on-disk ckpt filename for the arm's model version.

    Records the expected default-weight filename and whether it is present in
    the cache dir (the producers download/load it via
    create_default_for_version). If the expected name is absent, falls back to
    a glob over the cache dir so the actual file is still recorded.
    """
    expected = _CKPT_BY_VERSION.get(model_version)
    info: dict = {"model_version": model_version, "expected_filename": expected}
    if expected is not None and (tabpfn_cache_dir / expected).is_file():
        info["filename"] = expected
        info["present"] = True
        return info
    # Fallback: glob for a ckpt that mentions the version tag.
    tag = "v2.6" if model_version == "V2_6" else "v3"
    hits = sorted(
        p.name for p in tabpfn_cache_dir.glob("*.ckpt") if tag in p.name.lower()
    )
    info["filename"] = hits[0] if hits else None
    info["present"] = bool(hits)
    info["glob_hits"] = hits
    return info


def _peak_vram(out_root: Path) -> dict:
    """Return peak-VRAM info, populated only if a stage recorded it.

    Capturing the deep-model training process's peak VRAM cheaply is not
    possible without instrumenting train.py (which would alter the held-fixed
    pipeline), and sampling nvidia-smi across the both-GPU multi-process run is
    racy. If a future stage writes ``<out-root>/peak_vram_mib.txt`` (a single
    integer MiB), it is reported here; otherwise the value is null with the
    reason recorded, so the field is honest rather than misleading.
    """
    marker = out_root / "peak_vram_mib.txt"
    if marker.is_file():
        try:
            return {"peak_vram_mib": int(marker.read_text().strip()),
                    "source": str(marker)}
        except ValueError:
            return {"peak_vram_mib": None,
                    "reason": f"could not parse integer from {marker}"}
    return {
        "peak_vram_mib": None,
        "reason": (
            "not captured: cheap capture would require instrumenting train.py "
            "(alters the held-fixed pipeline) or racy nvidia-smi sampling across "
            "the both-GPU run; write <out-root>/peak_vram_mib.txt to populate."
        ),
    }


def _resolved_path(value: str | None) -> str | None:
    """Resolve an input path to an absolute path for the provenance record."""
    if value is None:
        return None
    return str(Path(value).resolve())


def _provenance(args: argparse.Namespace) -> dict:
    """Record the resolved inputs the arm actually consumed.

    Captures the absolute precomputed / splits / top-k-dir paths plus
    model_version / top_k / seed so ``ab_compare.py`` can warn when two paired
    arms were not produced from identical inputs (a same-statistic comparison
    assumes identical inputs).
    """
    return {
        "model_version": args.model_version,
        "top_k": int(args.top_k),
        "feature_set": args.feature_set,
        "seed": int(args.seed) if args.seed is not None else None,
        "top_k_dir": _resolved_path(args.top_k_dir),
        "precomputed_dir": _resolved_path(args.precomputed_dir),
        "splits_path": _resolved_path(args.splits_path),
    }


def main(args: argparse.Namespace) -> None:
    caches_dir = Path(args.caches_dir)
    run_root = Path(args.run_root)
    tabpfn_cache_dir = Path(args.tabpfn_cache_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    composite = _collect_composite(run_root)
    standalone = _collect_standalone(caches_dir, args.feature_set)
    ckpt = _resolve_ckpt(tabpfn_cache_dir, args.model_version)
    vram = _peak_vram(out_path.parent)
    provenance = _provenance(args)

    result = {
        "arm": {
            "model_version": args.model_version,
            "top_k": int(args.top_k),
            "feature_set": args.feature_set,
        },
        "definitions": {
            "composite": (
                "deep-model composite from fold{N}/val_predictions_best.npz "
                "(predictions vs targets); mean_of_folds = mean per-fold "
                "r2_score/RMSE, pooled = over concatenated folds."
            ),
            "standalone": (
                "TabPFN outer baseline from tabpfn_outer_fold{N}.npz "
                "(y_tabpfn vs y_true); same mean_of_folds / pooled definitions."
            ),
        },
        "composite": composite,
        "standalone_tabpfn": standalone,
        "ckpt": ckpt,
        "peak_vram": vram,
        "provenance": provenance,
        "paths": {
            "caches_dir": str(caches_dir),
            "run_root": str(run_root),
            "tabpfn_cache_dir": str(tabpfn_cache_dir),
        },
    }
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")
    # Console summary for the launch log.
    print("---- arm metrics summary ----")
    print(f"arm: model_version={args.model_version} top_k={args.top_k} "
          f"feature_set={args.feature_set}")
    print(f"ckpt: {ckpt.get('filename')} (present={ckpt.get('present')})")
    if composite.get("available"):
        print(
            f"composite mean-of-folds R2={composite['mean_of_folds_r2']:.4f} "
            f"RMSE={composite['mean_of_folds_rmse']:.4f}; "
            f"pooled R2={composite['pooled_r2']:.4f} RMSE={composite['pooled_rmse']:.4f}"
        )
    else:
        print(f"composite UNAVAILABLE; missing folds = {composite['missing_folds']}")
    if standalone.get("available"):
        print(
            f"standalone mean-of-folds R2={standalone['mean_of_folds_r2']:.4f} "
            f"RMSE={standalone['mean_of_folds_rmse']:.4f}; "
            f"pooled R2={standalone['pooled_r2']:.4f} RMSE={standalone['pooled_rmse']:.4f}"
        )
    else:
        print(f"standalone UNAVAILABLE; missing folds = {standalone['missing_folds']}")


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--caches-dir", required=True,
        help="Arm scratch caches dir holding tabpfn_outer_fold{0..4}.npz.",
    )
    p.add_argument(
        "--run-root", required=True,
        help="Arm deep-model run root holding fold{N}/val_predictions_best.npz.",
    )
    p.add_argument("--model-version", required=True, choices=["V2_6", "V3"])
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--feature-set", default="A")
    p.add_argument(
        "--tabpfn-cache-dir",
        default="/host/milan/tank/Joon/__external_programs/tabpfn",
        help="Weights cache dir (to resolve the loaded ckpt filename).",
    )
    # Provenance inputs (recorded under the result's `provenance` block so
    # ab_compare.py can warn when two paired arms used non-identical inputs).
    p.add_argument(
        "--seed", type=int, default=None,
        help="Seed the arm ran with (recorded in provenance).",
    )
    p.add_argument(
        "--top-k-dir", default=None,
        help="Frozen top-k JSON dir the arm consumed (recorded in provenance).",
    )
    p.add_argument(
        "--precomputed-dir", default=None,
        help="Precomputed input dir the arm consumed (recorded in provenance).",
    )
    p.add_argument(
        "--splits-path", default=None,
        help="Splits JSON the arm consumed (recorded in provenance).",
    )
    p.add_argument("--out", required=True, help="Output arm_metrics.json path.")
    main(p.parse_args())
