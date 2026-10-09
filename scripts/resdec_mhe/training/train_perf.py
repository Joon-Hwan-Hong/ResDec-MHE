"""train.py with the opt-in throughput patches of perf_patches.py, for one fold or several in-process.

Same arguments, same outputs and the same code path as scripts/resdec_mhe/training/train.py, which
this runs unmodified as ``__main__`` (runpy) after ``perf_patches.apply()``. train.py itself is not
changed, so every other caller keeps the deployed path. What the patches change is documented in
perf_patches.py: one REASSOCIATING change (the fp32 summation order of the HGT relation-weight
gradient) and one INERT change (the prefetcher's shutdown stall).

``--folds F1 F2 ...`` (instead of ``--fold F``) trains those folds one after another in THIS
process, so python/torch/Lightning imports and the CUDA context are paid once rather than per fold.
Each fold still runs train.py's ``main`` from the top: it re-seeds every RNG
(``pl.seed_everything``), builds a fresh DataModule, model, optimizer and Trainer, and writes the same
files. Between folds the global state a fold could leave behind is cleared: Pyro's global parameter
store (the encoder is a PyroModule), Python garbage and the CUDA caching allocator. Each fold's
stdout/stderr go to ``<output-dir>/fold<F>/fold<F>_train.log`` as with run_5fold_parallel.sh, and a
fold whose ``summary.json`` exists is skipped, as there. Exit status is the number of failed folds.

Usage: identical to train.py, or ``--folds 0 1 2 3 4`` in place of ``--fold``.
"""
from __future__ import annotations

import gc
import logging
import os
import runpy
import sys
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.training import perf_patches  # noqa: E402

_TRAIN_PY = Path(__file__).with_name("train.py")


def _split_folds(argv: list[str]) -> tuple[list[int] | None, list[str]]:
    if "--folds" not in argv:
        return None, argv
    i = argv.index("--folds")
    j = i + 1
    folds = []
    while j < len(argv) and not argv[j].startswith("--"):
        folds.append(int(argv[j]))
        j += 1
    if not folds:
        raise SystemExit("--folds needs at least one fold index")
    if "--fold" in argv:
        raise SystemExit("give --fold or --folds, not both")
    return folds, argv[:i] + argv[j:]


def _clear_between_folds() -> None:
    try:
        import pyro
        pyro.clear_param_store()
    except ImportError:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _record_peak_memory(fold_dir: Path, log, fold: int) -> None:
    """Peak CUDA memory of this fold (allocated and reserved), for sizing concurrent workers."""
    try:
        import json

        import torch
        if not torch.cuda.is_available():
            return
        rec = {"fold": fold, "peak_allocated_GB": torch.cuda.max_memory_allocated() / 1e9,
               "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
               "device_total_GB": torch.cuda.get_device_properties(0).total_memory / 1e9,
               # Host side: a worker holds its fold's cell_data templates in RAM (about 20 GB RSS
               # measured on deployed folds), which also bounds how many workers a host can carry.
               "process_peak_rss_GB": __import__("resource").getrusage(
                   __import__("resource").RUSAGE_SELF).ru_maxrss / 1e6}
        (fold_dir / "perf_peak_memory.json").write_text(json.dumps(rec, indent=1))
        log.info("fold %d peak memory: %s", fold, rec)
        torch.cuda.reset_peak_memory_stats()
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the fold
        log.warning("peak memory not recorded: %s", exc)


def _run_one(argv_rest: list[str]) -> None:
    sys.argv = [str(_TRAIN_PY), *argv_rest]
    runpy.run_path(str(_TRAIN_PY), run_name="__main__")


def main() -> int:
    applied = perf_patches.apply()
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("train_perf")
    log.info("perf patches installed: %s", applied)
    frac = os.environ.get("PERMNULL_GPU_MEM_FRACTION", "").strip()
    if frac:
        # Concurrent workers on one card: each caching allocator frees its own cache and retries
        # inside this budget instead of growing into its neighbour's memory. Allocation policy only.
        import torch
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
        log.info("CUDA memory fraction for this worker: %s", frac)
    folds, rest = _split_folds(sys.argv[1:])
    if folds is None:
        _run_one(rest)
        return 0
    if "--output-dir" not in rest:
        raise SystemExit("--folds needs --output-dir (per-fold logs and resume live under it)")
    out_root = Path(rest[rest.index("--output-dir") + 1])
    n_failed = 0
    saved = (os.dup(1), os.dup(2))
    for f in folds:
        fold_dir = out_root / f"fold{f}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if (fold_dir / "summary.json").is_file():
            log.info("fold %d already done; skipping", f)
            continue
        _clear_between_folds()
        sys.stdout.flush(); sys.stderr.flush()
        with (fold_dir / f"fold{f}_train.log").open("w") as lf:
            os.dup2(lf.fileno(), 1)
            os.dup2(lf.fileno(), 2)
            try:
                _run_one([*rest, "--fold", str(f)])
                ok = True
            except BaseException:  # noqa: BLE001 - a failed fold is recorded and the next one runs
                traceback.print_exc()
                ok = False
            finally:
                sys.stdout.flush(); sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
        _record_peak_memory(fold_dir, log, f)
        log.info("fold %d %s", f, "done" if ok else "FAILED")
        n_failed += not ok
    _clear_between_folds()
    return n_failed


if __name__ == "__main__":
    sys.exit(main())
