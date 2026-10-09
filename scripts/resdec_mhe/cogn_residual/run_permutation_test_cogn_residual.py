"""Variant cogn-residual perm null.

For each permutation seed, shuffles each fold's residualized cognition target
(NaN-preserving), rebuilds the SAME residual base as the observed model on the
shuffled per-fold targets, trains a variant ResDec-MHE model 5-fold using a per-perm
temp config that points at the perm-shuffled caches, and recomputes R² against the
TRUE per-fold residualized target. Mirrors run_permutation_test.py for the variant
pipeline:
  - Reuses canonical top-k features (no per-perm XGBoost re-selection)
  - Rebuilds the base the observed config names (``data.tabpfn_oof_dir``):
      stacked_cache -> build_tabpfn_cache + build_rf_cache + build_stacked_cache
                       ((TabPFN + RF) / 2, sigma = max), the observed chain's steps 2-4
      tabpfn_cache  -> build_tabpfn_cache only
      rf_cache      -> build_rf_cache only
    each with the builders' default settings, which are the ones the observed caches
    were built with (_launch_variant_chain.sh passes none).
  - Reuses run_5fold_parallel.sh through subprocess for the 5-fold training
  - Per-fold residual target shuffle (within finite mask) replaces the canonical
    metadata.csv cogn_global shuffle.

The null's base must be the observed model's base. Until 2026-10-09 this script rebuilt
only the TabPFN cache while every observed cogn-residual model it was compared with ran
on the stacked cache, so each null tested a different tabular base than its observed
model. ``_observed_base_kind`` now reads the base from the observed config, so the two
cannot diverge silently.

Training path (``PERMNULL_TRAIN_PATH``, recorded in every result row and perm.log):
  deployed (default)  run_5fold_parallel.sh -> train.py, exactly as before.
  perf                the same builders and the same five train.py runs, with three throughput
                      changes and nothing else: the TabPFN and RF builds of a stacked base run
                      concurrently (independent inputs and outputs; the stacking step waits for
                      both); folds are launched one after another from here on the single pinned
                      GPU, as run_5fold_parallel.sh does with one GPU; and each fold runs
                      training/train_perf.py, which is train.py with perf_patches installed (the
                      HGT relation-weight gradient as a one-hot fp32 GEMM, a REASSOCIATING change,
                      and the prefetcher shutdown stall removed, an INERT one). Validation against
                      the deployed path: review_cycle_20261009/perf/PERF.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import r2_score

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))


def _shuffle_fold_residual_target(
    base_npz_path: Path, perm_seed: int, fold: int, out_npz_path: Path,
) -> None:
    """Shuffle the finite values of the per-fold residual target NPZ, NaN-safe."""
    d = np.load(base_npz_path, allow_pickle=True)
    target = d["target"].astype(float)
    finite_mask = np.isfinite(target)
    rng = np.random.default_rng(perm_seed * 100 + fold)
    permuted = target.copy()
    permuted[finite_mask] = rng.permutation(target[finite_mask])

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {
        "fold": int(d["fold"]),
        "subject_ids": d["subject_ids"],
        "target": permuted.astype(np.float32),
        "alpha": float(d["alpha"]),
    }
    for k in d.files:
        if k.startswith("beta_"):
            save_kwargs[k] = float(d[k])
    np.savez(out_npz_path, **save_kwargs)


def _write_perm_cache_summary(
    base_residual_cache_dir: Path, perm_residual_cache_dir: Path, perm_seed: int,
) -> None:
    """Give the permuted cache the same provenance record as the cache it was derived from.

    The permutation shuffles TARGET VALUES only; the residualization axes are by construction
    identical to the parent's, so declaring the parent's axes here is truthful rather than a
    convenience. Without this file the permuted cache has no provenance at all, and
    ``load_residualized_targets(expected_axes=...)`` refuses it: the datamodule passes the config's
    declared axes on every run, including the per-permutation runs.

    **This is why it exists, and it is worth stating.** Adding that guard broke every permutation of
    the co-pathology run (20 of 20 perms exited 1 with FileNotFoundError) while 64 consumer tests
    stayed green, because no test constructs a residual cache AT RUNTIME the way this script does.
    A new keyword on a producer reaches consumers that no test file mentions.

    The record is marked as permuted so nobody can mistake this directory for a real target.
    """
    src = base_residual_cache_dir / "summary.json"
    if not src.is_file():
        return
    summary = json.loads(src.read_text())
    summary["PERMUTED"] = True
    summary["permutation_seed"] = int(perm_seed)
    summary["derived_from"] = str(base_residual_cache_dir)
    summary["note"] = (
        "Target values are SHUFFLED. Axes are inherited unchanged from derived_from because a "
        "permutation does not change which variables were residualized out. This cache is a null "
        "and must never be read as a resilience target."
    )
    perm_residual_cache_dir.mkdir(parents=True, exist_ok=True)
    (perm_residual_cache_dir / "summary.json").write_text(json.dumps(summary, indent=2))


_BASE_KIND_BY_DIRNAME = {
    "stacked_cache": "stacked",
    "tabpfn_cache": "tabpfn",
    "rf_cache": "rf",
}


def _observed_base_kind(variant_config: Path) -> str:
    """Which residual base the OBSERVED model was trained on, read from its config.

    The cogn-residual chain writes each base to a fixed directory name
    (_launch_variant_chain.sh: tabpfn_cache, rf_cache, stacked_cache), and the config's
    ``data.tabpfn_oof_dir`` names the one the model consumed. An unrecognised name raises
    rather than defaulting, because a default is how the null came to test a different base.
    """
    cfg = OmegaConf.load(variant_config)
    oof = Path(str(cfg.data.tabpfn_oof_dir))
    outer = Path(str(cfg.data.tabpfn_outer_dir))
    if oof != outer:
        raise ValueError(
            f"{variant_config}: tabpfn_oof_dir {oof} != tabpfn_outer_dir {outer}; the null "
            "rebuilds one base and cannot reproduce a split pair."
        )
    kind = _BASE_KIND_BY_DIRNAME.get(oof.name)
    if kind is None:
        raise ValueError(
            f"{variant_config}: base directory {oof.name!r} is not one of "
            f"{sorted(_BASE_KIND_BY_DIRNAME)}; cannot tell which base to rebuild per permutation."
        )
    return kind


def _verify_observed_stacked_base(stacked_dir: Path, folds=range(5)) -> None:
    """Refuse to rebuild a 'stacked' base unless the observed one IS (TabPFN + RF) / 2.

    The null rebuilds the stacked base from its two sibling caches' builders, so the observed
    stacked cache must be exactly the build_stacked_cache combination of the sibling
    tabpfn_cache and rf_cache: mean in float32, sigma the element-wise max.
    """
    tab_dir = stacked_dir.parent / "tabpfn_cache"
    rf_dir = stacked_dir.parent / "rf_cache"
    for f in folds:
        for kind, sids_key, y_key, sigma_key in (
            ("oof", "subject_ids", "y_tabpfn_oof", "sigma_tabpfn_oof"),
            ("outer", "val_subject_ids", "y_tabpfn", "sigma_tabpfn"),
        ):
            name = f"tabpfn_{kind}_fold{f}.npz"
            st = np.load(stacked_dir / name, allow_pickle=True)
            tab = np.load(tab_dir / name, allow_pickle=True)
            rf = np.load(rf_dir / name, allow_pickle=True)
            st_ids = [str(x) for x in st[sids_key]]
            tab_ids = [str(x) for x in tab[sids_key]]
            rf_pos = {str(x): i for i, x in enumerate(rf[sids_key])}
            if st_ids != tab_ids or set(rf_pos) != set(st_ids):
                raise ValueError(f"{stacked_dir / name}: subjects differ from its sibling caches")
            order = np.array([rf_pos[x] for x in st_ids])
            y = ((tab[y_key].astype(np.float32) + rf[y_key][order].astype(np.float32)) / 2.0
                 ).astype(np.float32)
            sigma = np.maximum(tab[sigma_key].astype(np.float32),
                               rf[sigma_key][order].astype(np.float32))
            if not (np.array_equal(y, st[y_key]) and np.array_equal(sigma, st[sigma_key])):
                raise ValueError(
                    f"{stacked_dir / name} is not (TabPFN + RF) / 2 of {tab_dir} and {rf_dir}; "
                    "rebuilding it that way per permutation would test a different base."
                )


def _perm_base_steps(
    base_kind: str,
    perm_dir: Path,
    perm_residual_cache_dir: Path,
    precomputed_dir: Path,
    metadata_path: Path,
    splits_path: Path,
    perm_seed: int,
) -> tuple[list[tuple[str, list[str], str]], Path]:
    """The builder commands that rebuild the observed base on the permuted target.

    Returns ``(steps, base_dir)``; each step is ``(name, argv, resource)`` with resource
    ``"gpu"`` (TabPFN) or ``"cpu"`` (RF, stacking). The commands carry no hyperparameter
    overrides, so each builder runs at the defaults the observed caches were built with.
    """
    scripts = _ROOT / "scripts/resdec_mhe/cogn_residual"
    tabpfn_dir = perm_dir / "tabpfn_cache"
    rf_dir = perm_dir / "rf_cache"
    stacked_dir = perm_dir / "stacked_cache"
    folds = ["--folds", "0", "1", "2", "3", "4"]
    tabpfn_step = ("build TabPFN cache", [
        "uv", "run", "python", str(scripts / "build_tabpfn_cache_cogn_residual.py"),
        "--variant-name", f"perm_{perm_seed}",
        "--residual-cache-dir", str(perm_residual_cache_dir),
        "--out-dir", str(tabpfn_dir),
        *folds,
        "--precomputed-dir", str(precomputed_dir),
        "--metadata-csv", str(metadata_path / "metadata.csv"),
        "--splits-path", str(splits_path),
    ], "gpu")
    rf_step = ("build RF cache", [
        "uv", "run", "python", str(scripts / "build_rf_cache_cogn_residual.py"),
        "--residual-cache-dir", str(perm_residual_cache_dir),
        "--out-dir", str(rf_dir),
        *folds,
        "--precomputed-dir", str(precomputed_dir),
        "--splits-path", str(splits_path),
    ], "cpu")
    stack_step = ("build stacked cache", [
        "uv", "run", "python", str(scripts / "build_stacked_cache_cogn_residual.py"),
        "--tabpfn-cache-dir", str(tabpfn_dir),
        "--rf-cache-dir", str(rf_dir),
        "--out-dir", str(stacked_dir),
        *folds,
    ], "cpu")
    if base_kind == "stacked":
        return [tabpfn_step, rf_step, stack_step], stacked_dir
    if base_kind == "tabpfn":
        return [tabpfn_step], tabpfn_dir
    if base_kind == "rf":
        return [rf_step], rf_dir
    raise ValueError(f"unknown base kind {base_kind!r}")


def _write_variant_perm_config(
    base_config_path: Path,
    perm_residual_cache_dir: Path,
    perm_base_cache_dir: Path,
    out_config_path: Path,
) -> None:
    """Write a temp variant YAML that points at per-perm shuffled caches."""
    cfg = OmegaConf.load(base_config_path)
    cfg.data.residualize_against.cache_dir = str(perm_residual_cache_dir)
    cfg.data.tabpfn_oof_dir = str(perm_base_cache_dir)
    cfg.data.tabpfn_outer_dir = str(perm_base_cache_dir)
    out_config_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_config_path)


def _run_step(cmd: list, log_handle, step_name: str) -> None:
    log_handle.write(f"\n--- {step_name} ---\n")
    log_handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
    log_handle.flush()
    res = subprocess.run(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    log_handle.flush()
    if res.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit {res.returncode}")


_TRAIN_PATHS = ("deployed", "perf")


def _train_path_from_env() -> str:
    tp = os.environ.get("PERMNULL_TRAIN_PATH", "deployed").strip() or "deployed"
    if tp not in _TRAIN_PATHS:
        raise ValueError(f"PERMNULL_TRAIN_PATH={tp!r} is not one of {_TRAIN_PATHS}")
    return tp


def _run_steps_concurrently(steps: list, log_handle, perm_dir: Path) -> None:
    """Run independent builder steps at once; each writes its own log, appended to perm.log after.

    ``steps`` holds ``(name, argv, env)``. Every step is waited for before any failure is raised,
    so no builder is left running behind a failed one.
    """
    procs = []
    for name, cmd, env in steps:
        slug = name.replace(" ", "_")
        lp = perm_dir / f"{slug}.log"
        lf = lp.open("w")
        log_handle.write(f"\n--- {name} (concurrent; own log {lp.name}) ---\n")
        log_handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
        log_handle.flush()
        procs.append((name, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), lf, lp))
    failed = []
    for name, proc, lf, lp in procs:
        rc = proc.wait()
        lf.close()
        log_handle.write(f"\n--- {name} output (rc={rc}) ---\n{lp.read_text()}")
        log_handle.flush()
        if rc != 0:
            failed.append(f"{name} failed with exit {rc}")
    if failed:
        raise RuntimeError("; ".join(failed))


def _train_folds_perf(
    perm_config_path: Path, train_outroot: Path, metadata_path: Path, precomputed_dir: Path,
    env: dict, log_handle, seed: int = 42, folds=range(5),
) -> None:
    """The single-GPU branch of run_5fold_parallel.sh, with train_perf.py as the entry point.

    Same per-fold arguments as the driver gives train.py (--config --output-dir --seed
    --metadata-path --precomputed-dir [--splits-path from SPLITS_PATH], plus the fold), same
    skip-on-existing-summary resume and per-fold log path (both inside train_perf.py), on the
    inherited CUDA_VISIBLE_DEVICES, and a failure in any fold reported after all were attempted.
    RUN_REINFER=0 there, so no reinfer here. The folds run in-process in one train_perf.py worker
    (imports and CUDA context paid once per permutation), or, with PERMNULL_FOLD_WORKERS=N > 1, in N
    workers on the same GPU at once, folds dealt round-robin.
    """
    entry = _ROOT / "scripts/resdec_mhe/training/train_perf.py"
    splits = env.get("SPLITS_PATH", "")
    # A training process does its arithmetic on the GPU; its CPU work is copies (collation) and
    # 100-element metric reductions below any parallel grain, so the thread count is inert. Uncapped,
    # torch/OpenMP start one thread per core (64) per process, which pushed the account toward its
    # 4,096-thread limit on 2026-10-09 (a fold died with "can't start new thread").
    n_thr = env.get("PERMNULL_TRAIN_THREADS", "8")
    env = {**env, "OMP_NUM_THREADS": n_thr, "MKL_NUM_THREADS": n_thr, "OPENBLAS_NUM_THREADS": n_thr}
    n_workers = max(1, int(env.get("PERMNULL_FOLD_WORKERS", "1")))
    if n_workers > 1:
        # Sharing a card: expandable segments keep each allocator's reserve near its allocation, and
        # a per-process fraction stops one worker's cache from starving another. Neither changes
        # what is computed.
        env = {**env, "PYTORCH_CUDA_ALLOC_CONF": env.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True",
               "PERMNULL_GPU_MEM_FRACTION": env.get("PERMNULL_GPU_MEM_FRACTION") or f"{0.96 / n_workers:.3f}"}
    folds = list(folds)
    groups = [folds[w::n_workers] for w in range(n_workers) if folds[w::n_workers]]
    cmds = []
    for g in groups:
        cmd = ["uv", "run", "python", str(entry), "--config", str(perm_config_path),
               "--folds", *[str(f) for f in g],
               "--output-dir", str(train_outroot), "--seed", str(seed),
               "--metadata-path", str(metadata_path), "--precomputed-dir", str(precomputed_dir)]
        if splits:
            cmd += ["--splits-path", splits]
        cmds.append(cmd)
    log_handle.write(f"[{time.strftime('%H:%M:%S')}] folds {groups} -> {len(cmds)} perf worker(s)\n")
    for cmd in cmds:
        log_handle.write(f"$ {' '.join(cmd)}\n")
    log_handle.flush()
    if len(cmds) == 1:
        rcs = [subprocess.run(cmds[0], stdout=log_handle, stderr=subprocess.STDOUT, env=env).returncode]
    else:
        procs = [subprocess.Popen(c, stdout=log_handle, stderr=subprocess.STDOUT, env=env) for c in cmds]
        rcs = [p.wait() for p in procs]
    log_handle.write(f"[{time.strftime('%H:%M:%S')}] perf workers rc={rcs}\n")
    log_handle.flush()
    missing = [f for f in folds if not (train_outroot / f"fold{f}" / "val_predictions_final.npz").is_file()]
    if any(rcs) or missing:
        raise RuntimeError(f"train 5 folds failed: worker rc={rcs}, folds without predictions {missing}")


def run_one_perm(
    perm_seed: int,
    output_base: Path,
    base_residual_cache_dir: Path,
    base_variant_config: Path,
    metadata_path: Path,
    precomputed_dir: Path,
    splits_path: Path,
    gpus: list[int],
    base_kind: str = "stacked",
    train_path: str = "deployed",
) -> dict:
    perm_dir = output_base / f"perm_{perm_seed}"
    perm_dir.mkdir(parents=True, exist_ok=True)
    log_path = perm_dir / "perm.log"
    log = log_path.open("w")
    t_perm = time.time()

    try:
        # 1. Shuffle per-fold residual targets
        perm_residual_cache_dir = perm_dir / "residual_cache"
        for f in range(5):
            _shuffle_fold_residual_target(
                base_residual_cache_dir / f"residual_target_fold{f}.npz",
                perm_seed=perm_seed, fold=f,
                out_npz_path=perm_residual_cache_dir / f"residual_target_fold{f}.npz",
            )
        _write_perm_cache_summary(
            base_residual_cache_dir, perm_residual_cache_dir, perm_seed,
        )
        log.write(f"shuffled per-fold residual targets -> {perm_residual_cache_dir}\n")

        # 2. Rebuild the observed model's residual base on the shuffled per-fold targets
        env_inherit = {**os.environ, "PYTHONPATH": str(_ROOT)}
        # CUDA_VISIBLE_DEVICES set in subprocess.Popen env is ABSOLUTE, not
        # relative to the parent's mask. When len(gpus)==1 the parent has
        # already pinned a physical GPU; setting it again would force GPU 0.
        if len(gpus) > 1:
            gpu_env = {**env_inherit, "CUDA_VISIBLE_DEVICES": str(gpus[0])}
        else:
            gpu_env = env_inherit
        # RF_KWARGS sets n_jobs=-1; cap it as the observed chain did (RF_MAX_CORES, default 16).
        # random_state is fixed and the trees are independent, so the cap changes scheduling only.
        rf_cores = os.environ.get("RF_MAX_CORES", "16")
        cpu_env = {**env_inherit, "LOKY_MAX_CPU_COUNT": rf_cores, "OMP_NUM_THREADS": rf_cores}
        steps, perm_base_cache_dir = _perm_base_steps(
            base_kind, perm_dir, perm_residual_cache_dir,
            precomputed_dir, metadata_path, splits_path, perm_seed,
        )
        log.write(f"base kind = {base_kind} -> {perm_base_cache_dir}\n")
        log.write(f"train path = {train_path}\n")
        if train_path == "perf" and base_kind == "stacked":
            # TabPFN (GPU) and RF (CPU) read the same permuted target and write separate caches;
            # only the stacking step needs both.
            by_name = {name: (cmd, res) for name, cmd, res in steps}
            _run_steps_concurrently(
                [(name, by_name[name][0], gpu_env if by_name[name][1] == "gpu" else cpu_env)
                 for name in ("build TabPFN cache", "build RF cache")],
                log, perm_dir)
            cmd, res = by_name["build stacked cache"]
            _run_step_env(cmd, log, "build stacked cache", cpu_env)
        else:
            for step_name, cmd, resource in steps:
                _run_step_env(cmd, log, step_name, gpu_env if resource == "gpu" else cpu_env)

        # 3. Write per-perm variant config pointing at perm caches
        perm_config_path = perm_dir / "variant_perm.yaml"
        _write_variant_perm_config(
            base_variant_config,
            perm_residual_cache_dir, perm_base_cache_dir,
            perm_config_path,
        )
        log.write(f"wrote perm variant config -> {perm_config_path}\n")

        # 4. Train 5 folds via run_5fold_parallel.sh (in subshell to set TMUX-bypass)
        train_outroot = perm_dir / "training"
        train_outroot.mkdir(parents=True, exist_ok=True)
        # Bypass tmux preflight by setting TMUX in env (caller is in tmux already
        # for the wrapping shard launcher; this also handles the perm-internal
        # subshell which inherits TMUX from the parent tmux session).
        gpu_list_str = ",".join(str(g) for g in gpus)
        train_env = {
            **env_inherit,
            "CONFIG": str(perm_config_path),
            "OUTROOT": str(train_outroot),
            "SEED": "42",
            "GPU_LIST": gpu_list_str,
            "RUN_REINFER": "0",
            "METADATA_PATH": str(metadata_path),
            "PRECOMPUTED_DIR": str(precomputed_dir),
            # Keep TMUX from parent so the launcher's preflight passes.
            "TMUX": os.environ.get("TMUX", "perm_subshell"),
        }
        if train_path == "perf":
            if len(gpus) != 1:
                raise ValueError("the perf training path runs folds on one pinned GPU (perm-shard mode)")
            log.write("\n--- train 5 folds (perf path) ---\n")
            _train_folds_perf(perm_config_path, train_outroot, metadata_path, precomputed_dir,
                              env_inherit, log)
        else:
            train_cmd = [
                "bash", str(_ROOT / "scripts/resdec_mhe/training/run_5fold_parallel.sh"),
            ]
            _run_step_env(train_cmd, log, "train 5 folds", train_env)

        # 5. Eval per-fold predictions against TRUE residual target
        per_fold_r2 = []
        per_fold_n = []
        for f in range(5):
            true_npz = np.load(
                base_residual_cache_dir / f"residual_target_fold{f}.npz",
                allow_pickle=True,
            )
            true_sids = [str(s) for s in true_npz["subject_ids"]]
            true_target = true_npz["target"].astype(np.float64)
            true_map = dict(zip(true_sids, true_target))

            preds_npz = np.load(
                train_outroot / f"fold{f}/val_predictions_final.npz",
                allow_pickle=True,
            )
            pred_sids = [str(s) for s in preds_npz["subject_ids"]]
            preds = np.asarray(preds_npz["predictions"], dtype=np.float64)
            true_y = np.array([true_map[s] for s in pred_sids], dtype=np.float64)

            mask = np.isfinite(true_y) & np.isfinite(preds)
            r2 = float(r2_score(true_y[mask], preds[mask]))
            per_fold_r2.append(r2)
            per_fold_n.append(int(mask.sum()))
            log.write(f"fold {f}: R² (vs TRUE residualized target) = {r2:+.4f}, n={int(mask.sum())}\n")

        elapsed = time.time() - t_perm
        log.write(f"\n=== perm {perm_seed} TOTAL: {elapsed / 60:.2f} min ===\n")
        log.write(f"per_fold_r2 = {per_fold_r2}\n")
        log.write(f"mean R² = {float(np.mean(per_fold_r2)):+.4f}\n")
        log.close()

        return {
            "perm_seed": perm_seed,
            "base_kind": base_kind,
            "train_path": train_path,
            "per_fold_r2_true": per_fold_r2,
            "per_fold_n": per_fold_n,
            "mean_r2_true": float(np.mean(per_fold_r2)),
            "elapsed_min": elapsed / 60,
        }
    except Exception as exc:
        log.write(f"\n!!! perm {perm_seed} FAILED: {exc}\n")
        log.close()
        raise


def _run_step_env(cmd: list, log_handle, step_name: str, env: dict) -> None:
    log_handle.write(f"\n--- {step_name} ---\n")
    log_handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
    log_handle.flush()
    res = subprocess.run(cmd, stdout=log_handle, stderr=subprocess.STDOUT, env=env)
    log_handle.flush()
    if res.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit {res.returncode}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--num-perms", type=int, default=1)
    p.add_argument("--start-perm", type=int, default=0)
    p.add_argument("--output-base", type=Path, required=True)
    p.add_argument("--variant-config", type=Path, required=True,
                   help="Base variant YAML (e.g. configs/resdec_mhe/cogn_residual/gpath_only.yaml).")
    p.add_argument("--residual-cache-dir", type=Path, required=True,
                   help="Original variant residual cache (residual_target_fold{0..4}.npz).")
    p.add_argument("--metadata-path", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP")
    p.add_argument("--precomputed-dir", type=Path,
                   default=_ROOT / "data/precomputed")
    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--gpus", default="0,1",
                   help="Comma-separated GPU indices to use within each perm. "
                        "Set to single GPU (e.g. '0' or '1') in perm-shard mode.")
    args = p.parse_args()

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise SystemExit("--gpus must specify at least one GPU index")

    base_kind = _observed_base_kind(args.variant_config)
    if base_kind == "stacked":
        observed_dir = Path(str(OmegaConf.load(args.variant_config).data.tabpfn_oof_dir))
        if not observed_dir.is_absolute():
            observed_dir = _ROOT / observed_dir
        _verify_observed_stacked_base(observed_dir)
    print(f"observed base kind: {base_kind} (rebuilt per permutation)", flush=True)
    train_path = _train_path_from_env()
    print(f"training path: {train_path}", flush=True)

    args.output_base.mkdir(parents=True, exist_ok=True)
    aggregate_path = args.output_base / "permutation_results.json"
    if aggregate_path.exists():
        results = json.loads(aggregate_path.read_text())
    else:
        results = []
    successful_seeds = {
        r["perm_seed"] for r in results
        if "error" not in r and r.get("mean_r2_true") is not None
    }
    failed_records = [r for r in results if "error" in r]
    if failed_records:
        print(f"Resume mode: {len(successful_seeds)} prior successes; "
              f"dropping {len(failed_records)} stale failure records.")
        results = [r for r in results if "error" not in r]
        aggregate_path.write_text(json.dumps(results, indent=2))

    for k in range(args.start_perm, args.start_perm + args.num_perms):
        if k in successful_seeds:
            print(f"=== perm {k} already done; skipping ===", flush=True)
            continue
        print(f"\n=== perm {k} starting @ {time.strftime('%H:%M:%S')} ===", flush=True)
        t0 = time.time()
        try:
            result = run_one_perm(
                perm_seed=k,
                output_base=args.output_base,
                base_residual_cache_dir=args.residual_cache_dir,
                base_variant_config=args.variant_config,
                metadata_path=args.metadata_path,
                precomputed_dir=args.precomputed_dir,
                splits_path=args.splits_path,
                gpus=gpus,
                base_kind=base_kind,
                train_path=train_path,
            )
        except Exception as exc:
            print(f"  perm {k} FAILED: {exc}", flush=True)
            results.append({
                "perm_seed": k, "error": str(exc),
                "elapsed_min": (time.time() - t0) / 60,
            })
            aggregate_path.write_text(json.dumps(results, indent=2))
            continue

        results.append(result)
        aggregate_path.write_text(json.dumps(results, indent=2))
        print(
            f"  perm {k}: mean R²(TRUE) = {result['mean_r2_true']:+.4f}, "
            f"per-fold = {[f'{x:+.3f}' for x in result['per_fold_r2_true']]}, "
            f"took {result['elapsed_min']:.1f} min",
            flush=True,
        )

    print(f"\nwrote {aggregate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
