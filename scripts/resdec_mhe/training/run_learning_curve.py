"""Learning-curve orchestrator: ResDec-MHE R² vs training-set size N.

For each N ∈ ``--N-values`` (default 100, 200, 300, 400):
  1. Write a per-(seed, N) splits.json with each fold's TRAIN list subsampled to
     N subjects (validation set preserved unchanged for fair comparison). This
     single subsampled splits file is threaded into every step, so feature
     selection, the TabPFN base, and the model all train on the same N subjects
     per fold.
  2. Re-run XGBoost top-k feature selection on the subsampled train set.
  3. Re-run TabPFN-2.6 OOF on subsampled train.
  4. Re-run TabPFN-2.6 outer on subsampled train → full val.
  5. Train ResDec-MHE 5 folds on subsampled train, then reinfer the best-epoch
     checkpoint per fold (val_predictions_best.npz) so every curve point matches
     the best-epoch N=516 anchor.
  6. Read each fold's val_predictions_best.npz + aggregate 5-fold R²
     against the TRUE cogn_global from the unchanged metadata.

Because the top-K and TabPFN caches are built on the subsampled train set, they
are legitimately N-dependent. Do NOT add a "build once and reuse across N"
shortcut: it would reintroduce the N-invariance bug this design fixes.

The 20 (seed, N) combos are independent. ``--parallel-combos`` runs them two at
a time, each pinned to one GPU via CUDA_VISIBLE_DEVICES with OMP_NUM_THREADS
capped so the two concurrent XGBoost fits do not oversubscribe the host cores.

N = canonical (516) is NOT re-run here — it already exists at
``outputs/canonical/p5_canonical_seed42/``. The learning-curve aggregate
reads the canonical result for the top data point.

Outputs:
  <output-base>/N_<k>/{splits.json,top_k,tabpfn,folds,run.log}
  <output-base>/learning_curve_results.json   — aggregate {N → 5-fold R²}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from scripts.resdec_mhe.training.subsample_splits import write_subsampled_splits

# Repo root. ``parents[3]`` resolves to the worktree root from
# ``scripts/resdec_mhe/training/run_learning_curve.py``: the four parents are
# (training, resdec_mhe, scripts, <worktree-root>). Mirrors the same pattern
# in run_permutation_test.py + run_clinical_baseline.py:54.
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TARGET = "cogn_global"
DEFAULT_ID_COL = "ROSMAP_IndividualID"
# Top-K feature count used by compute_top_k_features.py + downstream TabPFN
# OOF / outer compute. Mirrors the same constant in run_permutation_test.py.
TOP_K = 2000
# OMP threads per combo when running 2 combos concurrently: keeps the two
# parallel XGBoost selectors from oversubscribing a 64-core host (32 each).
COMBO_OMP_THREADS = 32


def run_step(cmd: list, log_handle, step_name: str) -> float:
    """Run cmd as subprocess; tee output to log_handle; return elapsed seconds.

    Mirrors the run_step contract in run_permutation_test.py: uses
    ``subprocess.run(check=True)`` + ``CalledProcessError`` rather than the
    earlier ``returncode != 0`` branch — equivalent behavior, single style.
    """
    log_handle.write(f"\n=== {step_name} === @ {time.strftime('%H:%M:%S')}\n")
    log_handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
    log_handle.flush()
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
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


def extract_canonical_per_fold_r2(canon_data: dict) -> list[float]:
    """Pull the per-fold N=516 anchor R² out of a best_vs_tabpfn_summary.json.

    Honors three shapes, in order:
      1. ``per_fold_composite_r2`` (legacy explicit composite list)
      2. ``per_fold_r2`` (legacy explicit list)
      3. ``per_fold`` = list of ``{fold, n, ours: {r2, ...}, ...}`` — the actual
         shape reinfer_best_ckpt's summary writer emits (the deployed anchor),
         from which the per-fold ``ours.r2`` values are taken.

    Returns ``[]`` when no usable key is present (caller warns + drops the
    anchor rather than silently carrying a missing top point).
    """
    explicit = canon_data.get("per_fold_composite_r2") or canon_data.get("per_fold_r2")
    if explicit:
        return [float(x) for x in explicit]
    per_fold = canon_data.get("per_fold")
    if per_fold:
        r2s = [
            f["ours"]["r2"]
            for f in per_fold
            if isinstance(f.get("ours"), dict) and "r2" in f["ours"]
        ]
        if r2s:
            return [float(x) for x in r2s]
    return []


def run_train_folds_parallel(
    folds: list[int], gpus: list[int], base_args: list, log_handle,
) -> float:
    t0 = time.time()
    idx = 0
    while idx < len(folds):
        procs = []
        for g in gpus:
            if idx >= len(folds):
                break
            f = folds[idx]
            cmd = [
                "uv", "run", "python",
                str(ROOT / "scripts/resdec_mhe/training/train.py"),
                "--fold", str(f),
            ] + base_args
            log_handle.write(
                f"\n=== train fold {f} on GPU {g} === @ {time.strftime('%H:%M:%S')}\n"
            )
            log_handle.flush()
            # Fixes B-LC1: CUDA_VISIBLE_DEVICES is ABSOLUTE in a fresh
            # subprocess.Popen — overrides any parent mask. In shard mode
            # (parent has e.g. CUDA_VISIBLE_DEVICES=1 to pin a single physical
            # GPU, len(gpus)==1), setting it to "0" in the child would force
            # the child onto physical GPU 0, fighting whatever else is
            # running there. Only override when len(gpus) > 1. Mirrors the
            # guard in run_permutation_test.py:119-121 added in commit
            # 9a45b5d after N=50 perm null lost 27/50 perms to this bug.
            env = {**os.environ, "PYTHONPATH": str(ROOT)}
            if len(gpus) > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            p = subprocess.Popen(
                cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env,
            )
            procs.append((p, f, g))
            idx += 1
        for p, f, g in procs:
            ret = p.wait()
            log_handle.write(f"=== train fold {f} GPU {g} done, exit {ret} ===\n")
            log_handle.flush()
            if ret != 0:
                raise RuntimeError(f"train fold {f} failed")
    return time.time() - t0


def run_reinfer_folds_parallel(
    folds: list[int], gpus: list[int], base_args: list, log_handle,
) -> float:
    """Re-infer best-by-val/r2 checkpoints per fold, writing val_predictions_best.npz.

    The sub-N curve points must be on the SAME best-epoch footing as the N=516
    anchor (whose best_vs_tabpfn_summary.json is built from reinfer's best-epoch
    dump) and the headline canonical R². ``train.py`` only dumps the FINAL-epoch
    ``val_predictions_final.npz``, so without this step the curve would compare
    final-epoch sub-N points against a best-epoch anchor. Mirrors the GPU-pin
    guard of ``run_train_folds_parallel`` (CUDA_VISIBLE_DEVICES override only
    when >1 GPU, else inherit the parent's pinned mask).
    """
    t0 = time.time()
    idx = 0
    while idx < len(folds):
        procs = []
        for g in gpus:
            if idx >= len(folds):
                break
            f = folds[idx]
            cmd = [
                "uv", "run", "python",
                str(ROOT / "scripts/resdec_mhe/training/reinfer_best_ckpt.py"),
                "--fold", str(f),
            ] + base_args
            log_handle.write(
                f"\n=== reinfer fold {f} on GPU {g} === @ {time.strftime('%H:%M:%S')}\n"
            )
            log_handle.flush()
            env = {**os.environ, "PYTHONPATH": str(ROOT)}
            if len(gpus) > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            p = subprocess.Popen(
                cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env,
            )
            procs.append((p, f, g))
            idx += 1
        for p, f, g in procs:
            ret = p.wait()
            log_handle.write(f"=== reinfer fold {f} GPU {g} done, exit {ret} ===\n")
            log_handle.flush()
            if ret != 0:
                raise RuntimeError(f"reinfer fold {f} failed")
    return time.time() - t0


def run_one_N(
    N: int, rng_seed: int, output_base: Path,
    base_metadata_csv: Path, splits_path: Path, precomputed_dir: Path,
    target_col: str, id_col: str, gpus: list[int],
    per_seed_dirs: bool = False,
) -> dict:
    # When per_seed_dirs=True (multi-seed K-seed runs), append _seed{rng_seed}
    # to the N directory so parallel seeds don't collide.
    N_dir = (
        output_base / f"N_{N}_seed{rng_seed}" if per_seed_dirs
        else output_base / f"N_{N}"
    )
    N_dir.mkdir(parents=True, exist_ok=True)
    log_path = N_dir / "run.log"
    log = log_path.open("w")
    t_N = time.time()

    try:
        # Per-(seed, N) subsampled splits: each fold's train -> N, val untouched.
        # Threaded into every step so top-K, TabPFN, and the model all train on
        # the same N subjects per fold. The unchanged base metadata.csv is used
        # directly (the model reads the TRUE cogn_global target from it; the
        # subsample lives entirely in the splits file).
        sub_splits_path = N_dir / "splits.json"
        sub_splits = write_subsampled_splits(
            N=N, seed=rng_seed, base_splits_path=splits_path,
            out_splits_path=sub_splits_path,
        )
        subsample_info = {
            "N_requested": N,
            "rng_seed": rng_seed,
            "per_fold": {
                fi: {"train_kept": len(f["train"]), "val": len(f["val"])}
                for fi, f in enumerate(sub_splits["folds"])
            },
        }
        log.write(f"subsampled splits → {sub_splits_path}\n")
        log.write(f"subsample_info: {json.dumps(subsample_info, indent=2)}\n")

        topk_dir = N_dir / "top_k"
        run_step([
            "uv", "run", "python",
            str(ROOT / "scripts/resdec_mhe/tabpfn/compute_top_k_features.py"),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--metadata-csv", str(base_metadata_csv),
            "--output-dir", str(topk_dir),
            "--top-k", str(TOP_K),
            "--feature-set", "A",
        ], log, "top-k features")

        tabpfn_dir = N_dir / "tabpfn"
        run_step([
            "uv", "run", "python",
            str(ROOT / "scripts/resdec_mhe/tabpfn/compute_oof.py"),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--metadata-csv", str(base_metadata_csv),
            "--top-k-dir", str(topk_dir),
            "--output-dir", str(tabpfn_dir),
            "--top-k", str(TOP_K),
        ], log, "tabpfn OOF")

        run_step([
            "uv", "run", "python",
            str(ROOT / "scripts/resdec_mhe/tabpfn/compute_outer.py"),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--metadata-csv", str(base_metadata_csv),
            "--top-k-dir", str(topk_dir),
            "--output-dir", str(tabpfn_dir),
            "--top-k", str(TOP_K),
            "--feature-set", "A",
        ], log, "tabpfn outer")

        folds_dir = N_dir / "folds"
        folds_dir.mkdir(parents=True, exist_ok=True)
        train_args = [
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--output-dir", str(folds_dir),
            "--metadata-path", str(base_metadata_csv.parent),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--tabpfn-oof-dir", str(tabpfn_dir),
            "--tabpfn-outer-dir", str(tabpfn_dir),
        ]
        train_elapsed = run_train_folds_parallel(
            folds=[0, 1, 2, 3, 4], gpus=gpus,
            base_args=train_args, log_handle=log,
        )
        log.write(f"\n=== train all folds done in {train_elapsed:.1f}s ===\n")

        # Best-epoch reinfer so the sub-N points match the best-epoch N=516
        # anchor + headline canonical R². train.py only writes the final-epoch
        # dump; reinfer writes val_predictions_best.npz from the best-by-val/r2
        # checkpoint. The reinfer CLI accepts the same config/splits/cache args
        # as train (minus --tabpfn-* OOF, which reinfer also reads).
        reinfer_args = [
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--output-dir", str(folds_dir),
            "--metadata-path", str(base_metadata_csv.parent),
            "--splits-path", str(sub_splits_path),
            "--precomputed-dir", str(precomputed_dir),
            "--tabpfn-oof-dir", str(tabpfn_dir),
            "--tabpfn-outer-dir", str(tabpfn_dir),
        ]
        reinfer_elapsed = run_reinfer_folds_parallel(
            folds=[0, 1, 2, 3, 4], gpus=gpus,
            base_args=reinfer_args, log_handle=log,
        )
        log.write(f"\n=== reinfer all folds done in {reinfer_elapsed:.1f}s ===\n")

        base_meta = pd.read_csv(base_metadata_csv)
        true_y_map = dict(zip(
            base_meta[id_col].astype(str),
            base_meta[target_col].astype(float),
        ))
        per_fold_r2 = []
        per_fold_n = []
        for f in range(5):
            fold_dir = folds_dir / f"fold{f}"
            npz_best = fold_dir / "val_predictions_best.npz"
            # Best-epoch dump (matches the anchor); fall back to final only if
            # reinfer did not produce it.
            npz_path = npz_best if npz_best.is_file() else fold_dir / "val_predictions_final.npz"
            npz = np.load(npz_path, allow_pickle=True)
            subj_ids = [str(s) for s in npz["subject_ids"]]
            preds = np.asarray(npz["predictions"], dtype=np.float64)
            true_y = np.array([true_y_map[s] for s in subj_ids], dtype=np.float64)
            r2 = float(r2_score(true_y, preds))
            per_fold_r2.append(r2)
            per_fold_n.append(len(subj_ids))
            log.write(f"fold {f}: R² (vs TRUE, {npz_path.name}) = {r2:+.4f}, n={len(subj_ids)}\n")

        elapsed_total = time.time() - t_N
        log.write(
            f"\n=== N={N} TOTAL: {elapsed_total / 60:.2f} min ===\n"
        )
        log.write(f"mean R² = {float(np.mean(per_fold_r2)):+.4f}\n")
        log.close()

        return {
            "N": N,
            "rng_seed": rng_seed,
            "subsample_info": subsample_info,
            "per_fold_r2": per_fold_r2,
            "per_fold_n": per_fold_n,
            "mean_r2": float(np.mean(per_fold_r2)),
            "std_r2": float(np.std(per_fold_r2, ddof=1)),
            "elapsed_min": elapsed_total / 60,
        }
    except Exception as exc:
        log.write(f"\n!!! N={N} FAILED: {exc}\n")
        log.close()
        raise


def _run_combos_parallel(
    pending: list[tuple[int, int]],
    args: argparse.Namespace,
    output_base: Path,
    multi_seed: bool,
) -> list[dict]:
    """Dispatch (seed, N) combos len(gpus) at a time, one child per GPU.

    Each child is ``run_learning_curve.py --single-combo-result-json <f>`` for a
    single (seed, N), pinned to one physical GPU via CUDA_VISIBLE_DEVICES and
    capped to ``COMBO_OMP_THREADS`` so two concurrent XGBoost selectors do not
    oversubscribe the host. ``PYTHONPATH`` is pinned to the worktree root so a
    worktree-only checkout imports its own ``src`` / ``scripts`` rather than
    falling through to the parent repo (see feedback_subprocess_pythonpath_leak).
    Each combo's ``CUDA_VISIBLE_DEVICES`` masks the host to exactly one GPU, so
    the child sees it as logical 0 and is invoked with ``--gpus 0``.

    Returns the collected per-combo result dicts (each child writes its result to
    a private ``<N_dir>/combo_result.json`` the parent reads back).
    """
    gpus = args.gpus
    results: list[dict] = []
    idx = 0
    while idx < len(pending):
        procs = []
        for g in gpus:
            if idx >= len(pending):
                break
            seed, N = pending[idx]
            dir_name = f"N_{N}_seed{seed}" if multi_seed else f"N_{N}"
            n_dir = output_base / dir_name
            n_dir.mkdir(parents=True, exist_ok=True)
            result_json = n_dir / "combo_result.json"
            cmd = [
                "uv", "run", "python",
                str(ROOT / "scripts/resdec_mhe/training/run_learning_curve.py"),
                "--N-values", str(N),
                "--output-base", str(output_base),
                "--base-metadata-csv", str(args.base_metadata_csv),
                "--splits-path", str(args.splits_path),
                "--precomputed-dir", str(args.precomputed_dir),
                "--target-col", str(args.target_col),
                "--id-col", str(args.id_col),
                "--gpus", "0",
                "--single-combo-result-json", str(result_json),
            ]
            # Match the parent's seed-mode so per-combo dir names + result keys
            # agree (multi-seed -> --rng-seeds; single -> --rng-seed).
            if multi_seed:
                cmd += ["--rng-seeds", str(seed)]
            else:
                cmd += ["--rng-seed", str(seed)]
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "CUDA_VISIBLE_DEVICES": str(g),
                "OMP_NUM_THREADS": str(COMBO_OMP_THREADS),
                "OPENBLAS_NUM_THREADS": str(COMBO_OMP_THREADS),
            }
            print(f"[{time.strftime('%H:%M:%S')}] dispatch seed={seed} N={N} "
                  f"-> GPU {g}", flush=True)
            p = subprocess.Popen(cmd, env=env)
            procs.append((p, seed, N, result_json))
            idx += 1
        for p, seed, N, result_json in procs:
            ret = p.wait()
            if ret != 0 or not result_json.exists():
                results.append({
                    "N": N, "rng_seed": seed,
                    "error": f"child exited {ret} or no result.json",
                })
                print(f"[{time.strftime('%H:%M:%S')}] FAILED seed={seed} N={N} "
                      f"(exit {ret})", flush=True)
                continue
            r = json.loads(result_json.read_text())
            results.append(r)
            if "error" in r:
                print(f"[{time.strftime('%H:%M:%S')}] seed={seed} N={N} ERROR: "
                      f"{r['error']}", flush=True)
            else:
                print(f"[{time.strftime('%H:%M:%S')}] seed={seed} N={N}: "
                      f"mean R² = {r.get('mean_r2', float('nan')):+.4f}", flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--N-values", type=int, nargs="+",
                   default=[100, 200, 300, 400],
                   help="Training-set sizes to evaluate (canonical 516 not re-run).")
    p.add_argument("--output-base",
                   default="outputs/canonical/learning_curve")
    p.add_argument("--base-metadata-csv",
                   default="data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--precomputed-dir", default="data/precomputed")
    p.add_argument("--target-col", default=DEFAULT_TARGET)
    p.add_argument("--id-col", default=DEFAULT_ID_COL)
    p.add_argument("--rng-seed", type=int, default=42,
                   help="Single-seed default for backward compat.")
    p.add_argument(
        "--rng-seeds", type=int, nargs="+", default=None,
        help=(
            "Multi-seed K-seed run. When provided, overrides --rng-seed "
            "and iterates over all seeds × N-values. Each seed gets its "
            "own per-N subdirectory (N_{N}_seed{seed})."
        ),
    )
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    p.add_argument(
        "--parallel-combos", action="store_true",
        help=(
            "Run independent (seed, N) combos concurrently, one per GPU in "
            "--gpus (requires >1 GPU). Each combo is a child process pinned to "
            "one physical GPU via CUDA_VISIBLE_DEVICES with "
            f"OMP_NUM_THREADS={COMBO_OMP_THREADS} to avoid oversubscribing the "
            "host on the two parallel XGBoost selectors. Pure scheduling: "
            "results are identical to the serial path."
        ),
    )
    p.add_argument(
        "--single-combo-result-json", default=None,
        help=argparse.SUPPRESS,  # internal: child writes its one result here.
    )
    p.add_argument("--canonical-r2-json",
                   default="outputs/canonical/p5_canonical_seed42/best_vs_tabpfn_summary.json",
                   help="Existing canonical 5-fold summary (N=516 reference point).")
    args = p.parse_args()

    # Child single-combo mode: run exactly one (seed, N) on the one visible GPU
    # and write the result dict to the path the parent supplied, then exit.
    # This is the unit dispatched by --parallel-combos.
    if args.single_combo_result_json is not None:
        seed = args.rng_seeds[0] if args.rng_seeds else args.rng_seed
        N = args.N_values[0]
        multi_seed = args.rng_seeds is not None
        t0 = time.time()
        try:
            result = run_one_N(
                N=N, rng_seed=seed,
                output_base=Path(args.output_base),
                base_metadata_csv=Path(args.base_metadata_csv),
                splits_path=Path(args.splits_path),
                precomputed_dir=Path(args.precomputed_dir),
                target_col=args.target_col, id_col=args.id_col,
                gpus=args.gpus,
                per_seed_dirs=multi_seed,
            )
        except Exception as exc:
            result = {
                "N": N, "rng_seed": seed, "error": str(exc),
                "elapsed_min": (time.time() - t0) / 60,
            }
        Path(args.single_combo_result_json).write_text(json.dumps(result, indent=2))
        return

    output_base = Path(args.output_base)
    output_base.mkdir(parents=True, exist_ok=True)
    aggregate_path = output_base / "learning_curve_results.json"

    results = (
        json.loads(aggregate_path.read_text())
        if aggregate_path.exists() else []
    )

    # Reference: canonical N=516 result. The anchor file (best_vs_tabpfn_summary
    # .json) carries per-fold best-epoch R² under ``per_fold[*].ours.r2``; the
    # sub-N points below are also read from the best-epoch reinfer dump so every
    # curve point is on the same (best-epoch) footing.
    canon_path = Path(args.canonical_r2_json)
    if not canon_path.exists():
        print(
            f"WARNING: --canonical-r2-json {canon_path} not found. The "
            "learning-curve aggregate will lack the N=516 anchor point. "
            "Pass --canonical-r2-json explicitly or rerun the canonical "
            "pipeline to populate the default path.",
            flush=True,
        )
    else:
        canon_data = json.loads(canon_path.read_text())
        canon_r2 = extract_canonical_per_fold_r2(canon_data)
        if not canon_r2:
            print(
                f"WARNING: --canonical-r2-json {canon_path} has no readable "
                "per-fold R² (expected per_fold_composite_r2, per_fold_r2, or "
                "per_fold[*].ours.r2). The N=516 anchor point will be dropped.",
                flush=True,
            )
        elif not any(r.get("N") == 516 for r in results):
            results.append({
                "N": 516,
                "rng_seed": 42,
                "per_fold_r2": canon_r2,
                "mean_r2": float(np.mean(canon_r2)),
                "std_r2": float(np.std(canon_r2, ddof=1)),
                "source": "canonical (pre-existing, best-epoch)",
            })

    # Resolve seed list: --rng-seeds (multi) overrides --rng-seed (single).
    multi_seed = args.rng_seeds is not None
    seeds = args.rng_seeds if multi_seed else [args.rng_seed]

    # Pending combos (skipping any already in the aggregate).
    pending: list[tuple[int, int]] = []
    for seed in seeds:
        for N in args.N_values:
            already_done = any(
                r.get("N") == N and "mean_r2" in r
                and (not multi_seed or r.get("rng_seed") == seed)
                for r in results
            )
            if already_done:
                print(f"N={N} seed={seed} already done; skipping")
                continue
            pending.append((seed, N))

    if args.parallel_combos and len(args.gpus) > 1:
        # Independent-combo parallelism: run len(gpus) combos at once, each
        # child pinned to ONE physical GPU. Pure scheduling — identical results
        # to the serial path (each combo's subsampling + training is unchanged).
        new_results = _run_combos_parallel(
            pending, args, output_base, multi_seed,
        )
        results.extend(new_results)
        aggregate_path.write_text(json.dumps(results, indent=2))
    else:
        for seed, N in pending:
            print(f"\n=== N={N} seed={seed} starting @ {time.strftime('%H:%M:%S')} ===",
                  flush=True)
            t0 = time.time()
            try:
                result = run_one_N(
                    N=N, rng_seed=seed,
                    output_base=output_base,
                    base_metadata_csv=Path(args.base_metadata_csv),
                    splits_path=Path(args.splits_path),
                    precomputed_dir=Path(args.precomputed_dir),
                    target_col=args.target_col, id_col=args.id_col,
                    gpus=args.gpus,
                    per_seed_dirs=multi_seed,
                )
            except Exception as exc:
                print(f"  N={N} seed={seed} FAILED: {exc}", flush=True)
                results.append({
                    "N": N, "rng_seed": seed, "error": str(exc),
                    "elapsed_min": (time.time() - t0) / 60,
                })
                aggregate_path.write_text(json.dumps(results, indent=2))
                continue

            results.append(result)
            aggregate_path.write_text(json.dumps(results, indent=2))
            print(
                f"  N={N} seed={seed}: mean R² = {result['mean_r2']:+.4f} ± "
                f"{result['std_r2']:.3f}, took {result['elapsed_min']:.1f} min",
                flush=True,
            )

    print(f"\nwrote {aggregate_path}")


if __name__ == "__main__":
    main()
