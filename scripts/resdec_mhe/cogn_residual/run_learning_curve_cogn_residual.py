"""Variant learning-curve orchestrator: ResDec-MHE on residualized cognition R^2 vs N.

For each (seed, sub-N) pair in the cross-product of ``--rng-seeds`` x ``--N-values``:
  1. Write a per-(seed, N) splits.json with each fold's TRAIN list subsampled to
     N subjects (val set preserved unchanged for fair comparison). This single
     subsampled splits file is threaded into every step below, so the OLS fit,
     the selected features, the base predictions, and the model all train on the
     same N subjects per fold.
  2. Re-fit per-fold OLS residualization on the sub-N training set via
     compute_residual_target.py (it reads the subsampled fold train list).
  3. Re-run XGBoost top-k feature selection on the subsampled train set.
  4. Re-build TabPFN-2.6 OOF + outer caches on the subsampled residualized target.
  5. Re-build RF cache on the subsampled residualized target.
  6. Build stacked (TabPFN+RF average) cache.
  7. Write a temp variant YAML config that points at sub-N caches and run
     run_5fold_parallel.sh for 5-fold ResDec-MHE training on 2 GPUs (the
     subsampled splits path is passed through so the model trains on the same
     subsampled fold train sets).
  8. Read each fold's best-epoch val_predictions_best.npz (run_5fold_parallel.sh
     runs reinfer when RUN_REINFER=1) + aggregate 5-fold R^2 against the sub-N
     residualized target, matching the best-epoch N=516 anchor.

Because every cache (residual OLS, top-K, TabPFN, RF) is built on the subsampled
train set, all caches are legitimately N-dependent. Do NOT add a "build once and
reuse across N" shortcut: it would reintroduce the N-invariance bug this design
fixes.

N = full (516) is NOT re-run here; the variant canonical at full N is at
``outputs/canonical/cogn_residual/<variant>/p5_seed{42,67,21,2000,426}/`` and is
the reference anchor (Phase 1 fills in the 4 non-42 seeds).

Outputs:
  <output-base>/seed{seed}/N_{N}/{splits.json,residual_cache,top_k,tabpfn_cache,
                                  rf_cache,stacked_cache,folds,run.log,config.yaml}
  <output-base>/learning_curve_results.json   - aggregate {(N, seed) -> 5-fold R^2}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import r2_score

from scripts.resdec_mhe.training.subsample_splits import write_subsampled_splits

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TARGET = "cogn_global"
TOP_K = 2000
# OMP threads per combo when running 2 combos concurrently: keeps the two
# parallel XGBoost selectors from oversubscribing a 64-core host (32 each).
COMBO_OMP_THREADS = 32


def run_step(cmd: list, log_handle, step_name: str) -> float:
    log_handle.write(f"\n=== {step_name} === @ {time.strftime('%H:%M:%S')}\n")
    log_handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
    log_handle.flush()
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str(_ROOT)}
    try:
        subprocess.run(
            cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env, check=True,
        )
    except subprocess.CalledProcessError as exc:
        elapsed = time.time() - t0
        log_handle.write(
            f"=== {step_name} FAILED in {elapsed:.1f}s, exit {exc.returncode} ===\n"
        )
        log_handle.flush()
        raise RuntimeError(f"{step_name} failed (see log); cmd: {cmd}") from exc
    elapsed = time.time() - t0
    log_handle.write(f"=== {step_name} done in {elapsed:.1f}s ===\n")
    log_handle.flush()
    return elapsed


def _visible_gpu_list() -> str:
    """Return the logical GPU index list run_5fold_parallel.sh should use.

    run_5fold_parallel.sh sizes its GPU pool from ``nvidia-smi -L``, which
    IGNORES ``CUDA_VISIBLE_DEVICES`` (it reports the physical device count). When
    a --parallel-combos child is pinned to ONE physical GPU via
    CUDA_VISIBLE_DEVICES, that child must still see exactly one GPU or it would
    re-dispatch its folds across both physical GPUs (CVD is absolute in a fresh
    subprocess) and collide with the other concurrent combo. We therefore derive
    the count of VISIBLE devices from CUDA_VISIBLE_DEVICES and hand back the
    matching logical indices ("0" for a 1-GPU-pinned child, "0,1" for two). When
    CUDA_VISIBLE_DEVICES is unset we report both logical GPUs (serial path:
    folds parallel across the 2 GPUs on mate).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or cvd.strip() == "":
        n_visible = 2
    else:
        n_visible = len([d for d in cvd.split(",") if d.strip() != ""])
        n_visible = max(n_visible, 1)
    return ",".join(str(i) for i in range(n_visible))


def run_train_5fold(
    config_path: Path, output_dir: Path, seed: int, log_handle,
    metadata_dir: Path, precomputed_dir: Path, splits_path: Path,
) -> float:
    """Wrap run_5fold_parallel.sh; expects we're in tmux already.

    ``splits_path`` is the per-(seed, N) subsampled splits file, forwarded as
    ``SPLITS_PATH`` so train.py (and reinfer) read the same subsampled fold
    train/val sets the caches were built on. ``GPU_LIST`` is pinned to the
    VISIBLE GPUs (see ``_visible_gpu_list``) so a --parallel-combos child that is
    CUDA_VISIBLE_DEVICES-pinned to one GPU does not grab both physical GPUs.
    """
    log_handle.write(
        f"\n=== train 5-fold (config={config_path}, seed={seed}) === "
        f"@ {time.strftime('%H:%M:%S')}\n"
    )
    log_handle.flush()
    t0 = time.time()
    env = {
        **os.environ,
        "PYTHONPATH": str(_ROOT),
        "CONFIG": str(config_path.relative_to(_ROOT)) if str(config_path).startswith(str(_ROOT)) else str(config_path),
        "OUTROOT": str(output_dir.relative_to(_ROOT)) if str(output_dir).startswith(str(_ROOT)) else str(output_dir),
        "SEED": str(seed),
        "RUN_REINFER": "1",
        "METADATA_PATH": str(metadata_dir.relative_to(_ROOT)) if str(metadata_dir).startswith(str(_ROOT)) else str(metadata_dir),
        "PRECOMPUTED_DIR": str(precomputed_dir.relative_to(_ROOT)) if str(precomputed_dir).startswith(str(_ROOT)) else str(precomputed_dir),
        "SPLITS_PATH": str(splits_path.relative_to(_ROOT)) if str(splits_path).startswith(str(_ROOT)) else str(splits_path),
        # Pin the child 5-fold driver to the VISIBLE GPUs (CUDA_VISIBLE_DEVICES,
        # which nvidia-smi -L ignores) so a 1-GPU-pinned parallel-combos child
        # does not re-dispatch folds across both physical GPUs.
        "GPU_LIST": _visible_gpu_list(),
    }
    try:
        subprocess.run(
            ["bash", str(_ROOT / "scripts/resdec_mhe/training/run_5fold_parallel.sh")],
            stdout=log_handle, stderr=subprocess.STDOUT, env=env, cwd=str(_ROOT),
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        elapsed = time.time() - t0
        log_handle.write(
            f"=== train 5-fold FAILED in {elapsed:.1f}s, exit {exc.returncode} ===\n"
        )
        log_handle.flush()
        raise RuntimeError(f"train 5-fold failed (see log)") from exc
    elapsed = time.time() - t0
    log_handle.write(f"=== train 5-fold done in {elapsed:.1f}s ===\n")
    log_handle.flush()
    return elapsed


def write_subN_variant_config(
    base_config_path: Path,
    residual_cache_dir: Path,
    stacked_cache_dir: Path,
    out_config_path: Path,
) -> None:
    """Write a temp variant YAML pointing at sub-N caches."""
    cfg = OmegaConf.load(base_config_path)
    cfg.data.residualize_against.cache_dir = str(residual_cache_dir)
    cfg.data.tabpfn_oof_dir = str(stacked_cache_dir)
    cfg.data.tabpfn_outer_dir = str(stacked_cache_dir)
    out_config_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_config_path)


def aggregate_per_fold_r2(
    folds_dir: Path,
    residual_cache_dir: Path,
    splits_path: Path,
) -> dict:
    """Compute per-fold R^2 of model predictions vs sub-N residualized target.

    Reads the BEST-epoch reinfer dump (``val_predictions_best.npz``) so every
    learning-curve point is on the same footing as the N=516 anchor and the
    headline canonical R² (both best-epoch). Falls back to the final-epoch dump
    only if reinfer did not produce the best-epoch file (e.g. RUN_REINFER=0).
    """
    splits = json.loads(splits_path.read_text())
    fold_list = splits.get("folds", splits.get("splits", []))
    per_fold_r2 = []
    per_fold_n = []
    for f in range(5):
        fold_dir = folds_dir / f"fold{f}"
        npz_best = fold_dir / "val_predictions_best.npz"
        npz_pred = npz_best if npz_best.is_file() else fold_dir / "val_predictions_final.npz"
        npz_target = residual_cache_dir / f"residual_target_fold{f}.npz"
        if not npz_pred.is_file():
            return {"error": f"missing {npz_pred}"}
        if not npz_target.is_file():
            return {"error": f"missing {npz_target}"}
        d_pred = np.load(npz_pred, allow_pickle=True)
        d_tgt = np.load(npz_target, allow_pickle=True)
        pred_subj = [str(s) for s in d_pred["subject_ids"]]
        tgt_map = dict(zip(
            [str(s) for s in d_tgt["subject_ids"]],
            np.asarray(d_tgt["target"], dtype=np.float64),
        ))
        preds = np.asarray(d_pred["predictions"], dtype=np.float64)
        true_y = np.array([tgt_map[s] for s in pred_subj], dtype=np.float64)
        finite = np.isfinite(true_y) & np.isfinite(preds)
        if finite.sum() < 5:
            return {"error": f"fold {f}: <5 finite (true_y, pred) pairs"}
        r2 = float(r2_score(true_y[finite], preds[finite]))
        per_fold_r2.append(r2)
        per_fold_n.append(int(finite.sum()))
    return {
        "per_fold_r2": per_fold_r2,
        "per_fold_n": per_fold_n,
        "mean_r2": float(np.mean(per_fold_r2)),
        "std_r2": float(np.std(per_fold_r2, ddof=1)),
    }


def run_one_seed_N(
    seed: int, N: int, output_base: Path,
    base_metadata_csv: Path, splits_path: Path, precomputed_dir: Path,
    base_variant_config: Path, axes: list[str],
    target_col: str,
) -> dict:
    seed_dir = output_base / f"seed{seed}" / f"N_{N}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    log_path = seed_dir / "run.log"
    log = log_path.open("w")
    t_total = time.time()

    try:
        # Step 1: per-(seed, N) subsampled splits (each fold's train -> N; val
        # untouched). Threaded into every step so the OLS fit, top-K, TabPFN,
        # RF, and the model all train on the same N subjects per fold. The
        # unchanged base metadata.csv is used directly (targets come from the
        # residual cache; FiLM reads the base metadata).
        sub_splits_path = seed_dir / "splits.json"
        sub_splits = write_subsampled_splits(
            N=N, seed=seed, base_splits_path=splits_path,
            out_splits_path=sub_splits_path,
        )
        per_fold_info = {
            fi: {"train_kept": len(f["train"]), "val": len(f["val"])}
            for fi, f in enumerate(sub_splits.get("folds", sub_splits.get("splits", [])))
        }
        subsample_info = {"N_requested": N, "seed": seed, "per_fold": per_fold_info}
        base_metadata_dir = base_metadata_csv.parent
        log.write(f"subsampled splits -> {sub_splits_path}\n")
        log.write(f"subsample_info: {json.dumps(subsample_info, indent=2)}\n")

        # Step 2: residualization on sub-N training subjects (reads the
        # subsampled fold train list).
        residual_cache_dir = seed_dir / "residual_cache"
        run_step([
            "uv", "run", "python",
            str(_ROOT / "scripts/resdec_mhe/cogn_residual/compute_residual_target.py"),
            "--variant-name", base_variant_config.stem,
            "--axes", *axes,
            "--target", target_col,
            "--metadata-path", str(base_metadata_dir),
            "--splits-path", str(sub_splits_path),
            "--out-dir", str(residual_cache_dir),
        ], log, "residualization")

        # Step 3: top-k features (XGBoost selector on cogn_global; selector is
        # target-agnostic at the CLI layer — compute_top_k_features.py reads
        # the metadata.csv we pass and uses its hard-coded 'cogn_global' column,
        # which matches the variant pipeline's convention of cogn_global-driven
        # feature selection followed by residualized-target downstream training).
        topk_dir = seed_dir / "top_k"
        run_step([
            "uv", "run", "python",
            str(_ROOT / "scripts/resdec_mhe/tabpfn/compute_top_k_features.py"),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--metadata-csv", str(base_metadata_csv),
            "--output-dir", str(topk_dir),
            "--top-k", str(TOP_K),
            "--feature-set", "A",
        ], log, "top-k features")

        # Step 4: TabPFN cache build on sub-N residualized target
        tabpfn_cache_dir = seed_dir / "tabpfn_cache"
        run_step([
            "uv", "run", "python",
            str(_ROOT / "scripts/resdec_mhe/cogn_residual/build_tabpfn_cache_cogn_residual.py"),
            "--variant-name", base_variant_config.stem,
            "--residual-cache-dir", str(residual_cache_dir),
            "--out-dir", str(tabpfn_cache_dir),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--metadata-csv", str(base_metadata_csv),
            "--top-k-dir", str(topk_dir),
            "--top-k", str(TOP_K),
            "--feature-set", "A",
        ], log, "tabpfn cache build")

        # Step 5: RF cache build
        rf_cache_dir = seed_dir / "rf_cache"
        run_step([
            "uv", "run", "python",
            str(_ROOT / "scripts/resdec_mhe/cogn_residual/build_rf_cache_cogn_residual.py"),
            "--residual-cache-dir", str(residual_cache_dir),
            "--out-dir", str(rf_cache_dir),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--top-k-dir", str(topk_dir),
            "--top-k", str(TOP_K),
        ], log, "rf cache build")

        # Step 6: stacked cache (avg of TabPFN + RF)
        stacked_cache_dir = seed_dir / "stacked_cache"
        run_step([
            "uv", "run", "python",
            str(_ROOT / "scripts/resdec_mhe/cogn_residual/build_stacked_cache_cogn_residual.py"),
            "--tabpfn-cache-dir", str(tabpfn_cache_dir),
            "--rf-cache-dir", str(rf_cache_dir),
            "--out-dir", str(stacked_cache_dir),
        ], log, "stacked cache build")

        # Step 7: write temp variant config + train 5-fold (subsampled splits
        # passed through so the model trains on the same N subjects per fold).
        sub_config_path = seed_dir / "config.yaml"
        write_subN_variant_config(
            base_variant_config, residual_cache_dir, stacked_cache_dir,
            sub_config_path,
        )
        folds_dir = seed_dir / "folds"
        folds_dir.mkdir(parents=True, exist_ok=True)
        run_train_5fold(
            sub_config_path, folds_dir, seed, log,
            metadata_dir=base_metadata_dir, precomputed_dir=precomputed_dir,
            splits_path=sub_splits_path,
        )

        # Step 8: aggregate R^2 vs sub-N residualized target
        agg = aggregate_per_fold_r2(folds_dir, residual_cache_dir, sub_splits_path)
        if "error" in agg:
            log.write(f"aggregation error: {agg['error']}\n")
            return {"seed": seed, "N": N, "error": agg["error"],
                    "elapsed_min": (time.time() - t_total) / 60}

        elapsed_total = time.time() - t_total
        log.write(
            f"\n=== seed={seed} N={N} done in {elapsed_total / 60:.2f} min, "
            f"mean R^2 = {agg['mean_r2']:+.4f} ± {agg['std_r2']:.3f} ===\n"
        )
        log.close()
        return {
            "seed": seed, "N": N,
            "subsample_info": subsample_info,
            **agg,
            "elapsed_min": elapsed_total / 60,
        }
    except Exception as exc:
        log.write(f"\n!!! seed={seed} N={N} FAILED: {exc}\n")
        log.close()
        return {"seed": seed, "N": N, "error": str(exc),
                "elapsed_min": (time.time() - t_total) / 60}


def _run_combos_parallel(
    pending: list[tuple[int, int]],
    args: argparse.Namespace,
    base_variant_config: Path,
    axes: list[str],
) -> list[dict]:
    """Dispatch (seed, N) combos len(gpus) at a time, one child per GPU.

    Each child is this script invoked with ``--single-combo-result-json`` for a
    single (seed, N), pinned to one physical GPU via CUDA_VISIBLE_DEVICES and
    capped to ``COMBO_OMP_THREADS``. The child's 5-fold train passes an explicit
    ``GPU_LIST`` derived from CUDA_VISIBLE_DEVICES (run_5fold_parallel.sh sizes
    its pool from nvidia-smi -L, which ignores that mask), so the 1-GPU-pinned
    child takes the single-GPU branch and runs its folds serially on the pinned
    GPU rather than grabbing both. ``PYTHONPATH`` is pinned to the worktree root
    so a worktree-only checkout imports its own ``src`` / ``scripts`` (see
    feedback_subprocess_pythonpath_leak). Each child writes its result to a
    private ``seed{seed}/N_{N}/combo_result.json``.
    """
    results: list[dict] = []
    idx = 0
    while idx < len(pending):
        procs = []
        for g in args.gpus:
            if idx >= len(pending):
                break
            seed, N = pending[idx]
            seed_dir = args.output_base / f"seed{seed}" / f"N_{N}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            result_json = seed_dir / "combo_result.json"
            cmd = [
                "uv", "run", "python",
                str(_ROOT / "scripts/resdec_mhe/cogn_residual/run_learning_curve_cogn_residual.py"),
                "--variant-name", args.variant_name,
                "--N-values", str(N),
                "--rng-seeds", str(seed),
                "--output-base", str(args.output_base),
                "--base-metadata-csv", str(args.base_metadata_csv),
                "--splits-path", str(args.splits_path),
                "--precomputed-dir", str(args.precomputed_dir),
                "--target-col", str(args.target_col),
                "--variant-config", str(base_variant_config),
                "--axes", *axes,
                "--single-combo-result-json", str(result_json),
            ]
            env = {
                **os.environ,
                "PYTHONPATH": str(_ROOT),
                "CUDA_VISIBLE_DEVICES": str(g),
                "OMP_NUM_THREADS": str(COMBO_OMP_THREADS),
                "OPENBLAS_NUM_THREADS": str(COMBO_OMP_THREADS),
            }
            print(f"[{time.strftime('%H:%M:%S')}] dispatch seed={seed} N={N} "
                  f"-> GPU {g}", flush=True)
            p = subprocess.Popen(cmd, env=env, cwd=str(_ROOT))
            procs.append((p, seed, N, result_json))
            idx += 1
        for p, seed, N, result_json in procs:
            ret = p.wait()
            if ret != 0 or not result_json.exists():
                results.append({
                    "seed": seed, "N": N,
                    "error": f"child exited {ret} or no combo_result.json",
                })
                print(f"[{time.strftime('%H:%M:%S')}] FAILED seed={seed} N={N} "
                      f"(exit {ret})", flush=True)
                continue
            r = json.loads(result_json.read_text())
            results.append(r)
            tag = r.get("error") or f"mean R^2 = {r.get('mean_r2', float('nan')):+.4f}"
            print(f"[{time.strftime('%H:%M:%S')}] seed={seed} N={N}: {tag}",
                  flush=True)
    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant-name", default="gpath_only",
                   choices=["gpath_only", "multi_axis"])
    p.add_argument("--N-values", type=int, nargs="+",
                   default=[100, 200, 300, 400])
    p.add_argument("--rng-seeds", type=int, nargs="+",
                   default=[42, 67, 21, 2000, 426])
    p.add_argument("--output-base", type=Path,
                   default=_ROOT / "outputs/canonical/cogn_residual/gpath_only/learning_curve_k5")
    p.add_argument("--base-metadata-csv", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--precomputed-dir", type=Path,
                   default=_ROOT / "data/precomputed")
    p.add_argument("--target-col", default=DEFAULT_TARGET)
    p.add_argument("--variant-config", type=Path, default=None,
                   help="Path to variant YAML; default <variant_name>.yaml.")
    p.add_argument("--axes", nargs="+", default=None,
                   help="Pathology axes for residualization; default per variant.")
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1],
                   help="Physical GPU ids available for --parallel-combos.")
    p.add_argument(
        "--parallel-combos", action="store_true",
        help=(
            "Run independent (seed, N) combos concurrently, one per GPU in "
            "--gpus (requires >1 GPU). Each combo is a child process pinned to "
            "one physical GPU via CUDA_VISIBLE_DEVICES with "
            f"OMP_NUM_THREADS={COMBO_OMP_THREADS}; the child's 5-fold train then "
            "sees a single GPU and runs its folds serially on it. Pure "
            "scheduling: results are identical to the serial path."
        ),
    )
    p.add_argument(
        "--single-combo-result-json", type=Path, default=None,
        help=argparse.SUPPRESS,  # internal: child writes its one result here.
    )
    args = p.parse_args()

    args.output_base.mkdir(parents=True, exist_ok=True)
    aggregate_path = args.output_base / "learning_curve_results.json"

    base_variant_config = args.variant_config or (
        _ROOT / "configs/resdec_mhe/cogn_residual" / f"{args.variant_name}.yaml"
    )
    if args.axes is None:
        if args.variant_name == "gpath_only":
            axes = ["gpath"]
        elif args.variant_name == "multi_axis":
            axes = ["gpath", "tangsqrt", "amylsqrt"]
        else:
            raise ValueError(f"unknown variant {args.variant_name}; pass --axes")
    else:
        axes = list(args.axes)

    def _run_combo(seed: int, N: int) -> dict:
        return run_one_seed_N(
            seed=seed, N=N,
            output_base=args.output_base,
            base_metadata_csv=args.base_metadata_csv,
            splits_path=args.splits_path,
            precomputed_dir=args.precomputed_dir,
            base_variant_config=base_variant_config,
            axes=axes,
            target_col=args.target_col,
        )

    # Child single-combo mode: run exactly one (seed, N) on the one visible GPU
    # and write the result dict to the path the parent supplied, then exit.
    if args.single_combo_result_json is not None:
        seed = args.rng_seeds[0]
        N = args.N_values[0]
        result = _run_combo(seed, N)
        args.single_combo_result_json.write_text(json.dumps(result, indent=2))
        return 0

    results = (
        json.loads(aggregate_path.read_text())
        if aggregate_path.exists() else []
    )

    pending = [
        (seed, N)
        for seed in args.rng_seeds
        for N in args.N_values
        if not any(
            r.get("N") == N and r.get("seed") == seed
            and "mean_r2" in r and "error" not in r
            for r in results
        )
    ]

    if args.parallel_combos and len(args.gpus) > 1:
        new_results = _run_combos_parallel(pending, args, base_variant_config, axes)
        results.extend(new_results)
        aggregate_path.write_text(json.dumps(results, indent=2))
    else:
        for seed, N in pending:
            print(f"\n=== seed={seed} N={N} starting @ {time.strftime('%H:%M:%S')} ===",
                  flush=True)
            result = _run_combo(seed, N)
            results.append(result)
            aggregate_path.write_text(json.dumps(results, indent=2))
            if "error" in result:
                print(f"  seed={seed} N={N} FAILED: {result['error']}", flush=True)
            else:
                print(
                    f"  seed={seed} N={N}: mean R^2 = {result['mean_r2']:+.4f} ± "
                    f"{result['std_r2']:.3f} ({result['elapsed_min']:.1f} min)",
                    flush=True,
                )

    print(f"\nwrote {aggregate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
