"""Parallel multi-method launcher for the Tier-A cohort_inference suite.

The single-method driver ``run_cohort_inference.py`` runs ONE method per
process and (by default ``--n-jobs -1``) lets that method's joblib pool grab
every core. The historical launcher (``/tmp/tier_a_relaunch.sh``) chained the
4 remaining methods in a sequential bash ``for`` loop, so the box ran one
method at a time even though the methods are mutually INDEPENDENT (disjoint
output dirs ``<base>/<method>/``; the only shared resource is the append-only
``manifest.json``, whose ``append_record`` is filelock-protected + atomic-
replace, i.e. concurrency-safe for multiple writer processes).

This launcher schedules a SET of methods concurrently with an explicit
per-method core budget so the 64-core box is filled but never oversubscribed.

Why a schedule (not "just run them all at once"): every method internally
fans out a joblib pool across up to ``min(n_cells, n_jobs)`` cores. Running
N methods each with ``n_jobs=-1`` would request ``N x 64`` cores and thrash.
The scheduler instead packs methods into "waves": within a wave the sum of
per-method core caps is <= the core budget.

Core-utilization profiles drive the packing (measured runtimes + each
helper's ``n_jobs`` docstring in ``src/analysis/cohort_inference/``):

- ``causal_forest`` (~2 hr): econml's CausalForestDML uses ALL physical cores
  via sklearn's internal joblib backend and IGNORES the ``n_jobs=1`` passed at
  the constructor (DOCUMENTED LIMITATION, causal_forest.py n_jobs docstring).
  The driver ``--n-jobs`` only sizes the OUTER per-CT pool. To actually bound
  its CPU footprint for co-scheduling we MUST set ``OMP_NUM_THREADS`` /
  ``MKL_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` in its environment — that is
  the supported knob the docstring points at. So causal_forest is given a core
  cap enforced via env vars, not via ``--n-jobs``.
- ``quantile_regression`` (~4 hr): pure-Python IRLS, loky backend; CPU footprint
  DOES track ``--n-jobs`` (8.2x speedup over threading using all cores). It is
  the long pole and gets the largest share.
- ``gcm_independence`` (~5 min): threading, GIL-releasing OLS; tracks ``--n-jobs``.
- ``mmd_permutation`` (~25 s), ``formal_mediation`` (~minutes),
  ``interaction_term_de`` (~minutes): loky, track ``--n-jobs``; short.
- ``bayesian_hierarchical`` (~3 hr): NumPyro NUTS, JAX-thread bound, no joblib
  per-cell pool; core cap enforced via ``XLA_FLAGS`` host-thread count.

Default schedule (the two long poles run together, light methods piggyback):

    Wave 1 (concurrent): quantile_regression(40c) + causal_forest(16c-capped)
                         + mmd_permutation(8c) + formal_mediation(... )
    ... light methods are slotted into spare cores under the heavy ones.

The exact assignment is computed by :func:`build_schedule` from the requested
method set and the ``--total-cores`` budget; ``--dry-run`` prints it without
launching.

Concurrency-safety of the shared manifest is a PRECONDITION for this launcher
and is satisfied: ``src/analysis/manifest.append_record`` wraps the read-
modify-write in ``filelock.FileLock`` (30 s timeout) on a sibling ``.lock``
file and publishes via tmp-write + ``os.replace`` (atomic). Verified lossless
under 8 concurrent writer processes. If that ever changes, set
``--max-concurrency 1`` to fall back to sequential execution.

Usage:
    # Dry-run: print the schedule, launch nothing.
    PYTHONPATH=$PWD uv run python \
        scripts/resdec_mhe/resilience_ops/run_cohort_inference_parallel.py \
        --methods quantile_regression causal_forest mmd_permutation \
            formal_mediation --dry-run

    # Real run (heavy + light methods concurrently, 64-core budget).
    PYTHONPATH=$PWD uv run python \
        scripts/resdec_mhe/resilience_ops/run_cohort_inference_parallel.py \
        --methods quantile_regression causal_forest mmd_permutation \
            formal_mediation

Per ``feedback_long_runs_need_tmux.md`` a multi-hour run MUST be launched
inside tmux — this launcher does NOT spawn tmux; run it as the binary inside a
tmux session.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_SINGLE_DRIVER = (
    _ROOT / "scripts" / "resdec_mhe" / "resilience_ops" / "run_cohort_inference.py"
)


@dataclass(frozen=True)
class MethodProfile:
    """Static scheduling profile for one Tier-A method.

    Attributes
    ----------
    name
        Method slug accepted by the single-method driver ``--method``.
    est_runtime_sec
        Rough wall-clock estimate (measured / documented) used ONLY to order
        the longest poles first when packing waves. Not load-bearing for
        correctness — only for minimizing makespan.
    cap_via
        How the method's CPU footprint is bounded for co-scheduling:
        - ``"n_jobs"``: footprint tracks the driver ``--n-jobs`` flag (loky /
          threading helpers whose pool size we control).
        - ``"omp_env"``: footprint is set by ``OMP/MKL/OPENBLAS_NUM_THREADS``
          because the inner library (econml/sklearn) ignores ``--n-jobs``
          (see causal_forest.py DOCUMENTED LIMITATION).
        - ``"xla_env"``: NumPyro/JAX host-thread count via ``XLA_FLAGS``.
    min_cores
        Floor on the per-method core cap so a method is never starved to 0.
    """

    name: str
    est_runtime_sec: float
    cap_via: str
    min_cores: int = 1


# Profiles for the 8 Tier-A methods. Runtimes: mmd measured 25 s (relaunch
# log), gcm measured 275 s (provenance.json); causal_forest ~2 hr and
# quantile_regression ~4 hr per the design-doc estimates + helper docstrings;
# bayesian ~3 hr (NumPyro NUTS 4 chains x 2000 draws). formal_mediation /
# interaction_term_de are O(minutes) (HC3 loky over 148 K cells / 31 CTs).
METHOD_PROFILES: dict[str, MethodProfile] = {
    "quantile_regression": MethodProfile(
        "quantile_regression", est_runtime_sec=4 * 3600, cap_via="n_jobs",
        min_cores=8,
    ),
    "causal_forest": MethodProfile(
        "causal_forest", est_runtime_sec=2 * 3600, cap_via="omp_env",
        min_cores=4,
    ),
    "bayesian_hierarchical": MethodProfile(
        "bayesian_hierarchical", est_runtime_sec=3 * 3600, cap_via="xla_env",
        min_cores=4,
    ),
    "gcm_independence": MethodProfile(
        "gcm_independence", est_runtime_sec=275.0, cap_via="n_jobs",
        min_cores=4,
    ),
    "formal_mediation": MethodProfile(
        "formal_mediation", est_runtime_sec=600.0, cap_via="n_jobs",
        min_cores=4,
    ),
    "interaction_term_de": MethodProfile(
        "interaction_term_de", est_runtime_sec=300.0, cap_via="n_jobs",
        min_cores=4,
    ),
    "mmd_permutation": MethodProfile(
        "mmd_permutation", est_runtime_sec=25.0, cap_via="n_jobs", min_cores=2,
    ),
    "per_gene_cmi": MethodProfile(
        "per_gene_cmi", est_runtime_sec=3600.0, cap_via="n_jobs", min_cores=8,
    ),
}


@dataclass(frozen=True)
class ScheduledMethod:
    """A method placed into a wave with a concrete core cap."""

    name: str
    wave: int
    cores: int
    cap_via: str


def build_schedule(
    methods: list[str],
    *,
    total_cores: int,
    max_concurrency: int,
) -> list[ScheduledMethod]:
    """Pack ``methods`` into waves whose per-wave core sum <= ``total_cores``.

    Greedy longest-runtime-first bin packing. Methods are sorted by descending
    ``est_runtime_sec`` so the long poles anchor the early waves; lighter
    methods fill the remaining cores beneath them. Within a wave, the core
    budget is split PROPORTIONALLY to each method's runtime estimate (long
    poles get more cores), subject to each method's ``min_cores`` floor and an
    even-split fallback. ``max_concurrency`` caps how many methods may share a
    wave (set to 1 to force fully-sequential execution).

    Parameters
    ----------
    methods
        Method slugs to schedule. Unknown slugs raise ``ValueError``.
    total_cores
        Physical core budget per wave (e.g. 64). The sum of per-method core
        caps in any wave never exceeds this.
    max_concurrency
        Maximum methods per wave. ``1`` => one method per wave (sequential,
        each at the full budget). ``>= len(methods)`` => single wave if cores
        allow.

    Returns
    -------
    list[ScheduledMethod]
        One entry per method, annotated with its wave index and core cap.
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1; got {max_concurrency}")
    if total_cores < 1:
        raise ValueError(f"total_cores must be >= 1; got {total_cores}")
    unknown = [m for m in methods if m not in METHOD_PROFILES]
    if unknown:
        raise ValueError(
            f"unknown method(s) {unknown}; valid: {sorted(METHOD_PROFILES)}"
        )

    # Longest pole first so heavy methods anchor early waves.
    ordered = sorted(
        methods, key=lambda m: METHOD_PROFILES[m].est_runtime_sec, reverse=True
    )

    # Greedy: open a new wave whenever the current wave is full (by count) or
    # cannot fit the method's min_cores floor in the remaining budget.
    waves: list[list[str]] = []
    for m in ordered:
        floor = METHOD_PROFILES[m].min_cores
        placed = False
        for wave in waves:
            if len(wave) >= max_concurrency:
                continue
            used_floor = sum(METHOD_PROFILES[x].min_cores for x in wave)
            if used_floor + floor <= total_cores:
                wave.append(m)
                placed = True
                break
        if not placed:
            waves.append([m])

    # Allocate cores within each wave proportionally to runtime estimate,
    # honoring min_cores floors, then distribute any remainder to the
    # longest-runtime method (so the long pole gets the spare capacity).
    scheduled: list[ScheduledMethod] = []
    for w_idx, wave in enumerate(waves):
        cores = _allocate_cores(wave, total_cores=total_cores)
        for name in wave:
            scheduled.append(
                ScheduledMethod(
                    name=name,
                    wave=w_idx,
                    cores=cores[name],
                    cap_via=METHOD_PROFILES[name].cap_via,
                )
            )
    # Stable order: by wave, then descending cores, then name.
    scheduled.sort(key=lambda s: (s.wave, -s.cores, s.name))
    return scheduled


def _allocate_cores(wave: list[str], *, total_cores: int) -> dict[str, int]:
    """Split ``total_cores`` across ``wave`` proportional to runtime, >= floors.

    Each method first receives its ``min_cores`` floor; the remaining cores are
    handed out in proportion to ``est_runtime_sec`` (longest pole gets the most
    extra). Any rounding remainder goes to the single longest-runtime method.
    """
    if not wave:
        return {}
    floors = {m: METHOD_PROFILES[m].min_cores for m in wave}
    floor_sum = sum(floors.values())
    # If floors already exceed budget the wave was mis-packed; clamp evenly.
    if floor_sum >= total_cores:
        base = max(total_cores // len(wave), 1)
        alloc = {m: base for m in wave}
        # give remainder to longest pole
        rem = total_cores - base * len(wave)
        if rem > 0:
            longest = max(wave, key=lambda m: METHOD_PROFILES[m].est_runtime_sec)
            alloc[longest] += rem
        return alloc

    spare = total_cores - floor_sum
    weight_sum = sum(METHOD_PROFILES[m].est_runtime_sec for m in wave)
    alloc = dict(floors)
    handed = 0
    for m in wave:
        extra = int(spare * METHOD_PROFILES[m].est_runtime_sec / weight_sum)
        alloc[m] += extra
        handed += extra
    # Remainder to the longest pole.
    rem = spare - handed
    if rem > 0:
        longest = max(wave, key=lambda m: METHOD_PROFILES[m].est_runtime_sec)
        alloc[longest] += rem
    return alloc


def _child_env(sched: ScheduledMethod) -> dict[str, str]:
    """Build the child-process environment enforcing the method's core cap.

    PYTHONPATH is pinned to the worktree root so the child's ``import src.*``
    resolves to THIS worktree, not the parent repo's master ``src/`` (the
    ``python script.py`` entrypoint sets ``sys.path[0]`` to the script dir, and
    in a worktree that lets ``import src`` fall through to the parent checkout —
    see feedback_subprocess_pythonpath_leak.md). Then, per the method's
    ``cap_via`` strategy, set the thread-count env vars that actually bound the
    inner library's CPU footprint.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT)
    if sched.cap_via == "omp_env":
        # econml / sklearn honor these, NOT --n-jobs (causal_forest docstring).
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(sched.cores)
    elif sched.cap_via == "xla_env":
        # NumPyro/JAX host-thread parallelism.
        env["XLA_FLAGS"] = (
            f"--xla_force_host_platform_device_count={sched.cores}"
        )
        env["OMP_NUM_THREADS"] = str(sched.cores)
    else:  # "n_jobs": footprint tracked by --n-jobs; also pin BLAS to 1 so the
        # loky workers don't each spawn a full BLAS thread pool on top of the
        # per-cell pool (thread oversubscription within each worker process).
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _build_cmd(
    sched: ScheduledMethod,
    *,
    stability_bootstrap: int,
    seed: int,
    out_base: Path | None,
    manifest_path: Path | None,
    cohort_parquet: Path | None,
    precomputed_dir: Path | None,
    gene_names_npy: Path | None,
    force: bool,
    outcome_col: str | None = None,
    pathology_col: str | None = None,
) -> list[str]:
    """Construct the single-method driver argv for ``sched``.

    ``--n-jobs`` is set to the method's core cap (the driver forwards it to the
    helper's joblib pool). For ``omp_env`` / ``xla_env`` methods the same cap is
    passed but its real effect is via the env vars in :func:`_child_env`; the
    ``--n-jobs`` value still sizes the OUTER per-CT pool for those.
    """
    cmd = [
        sys.executable,
        str(_SINGLE_DRIVER),
        "--method", sched.name,
        "--stability-bootstrap", str(stability_bootstrap),
        "--n-jobs", str(sched.cores),
        "--seed", str(seed),
    ]
    if force:
        cmd.append("--force")
    if out_base is not None:
        cmd += ["--out-base", str(out_base)]
    if manifest_path is not None:
        cmd += ["--manifest-path", str(manifest_path)]
    if cohort_parquet is not None:
        cmd += ["--cohort-parquet", str(cohort_parquet)]
    if precomputed_dir is not None:
        cmd += ["--precomputed-dir", str(precomputed_dir)]
    if gene_names_npy is not None:
        cmd += ["--gene-names-npy", str(gene_names_npy)]
    if outcome_col is not None:
        cmd += ["--outcome-col", outcome_col]
    if pathology_col is not None:
        cmd += ["--pathology-col", pathology_col]
    return cmd


def format_schedule(
    scheduled: list[ScheduledMethod], *, total_cores: int
) -> str:
    """Render the schedule as a human-readable multi-line table."""
    lines = [
        f"Tier-A parallel schedule (budget {total_cores} cores/wave):",
    ]
    by_wave: dict[int, list[ScheduledMethod]] = {}
    for s in scheduled:
        by_wave.setdefault(s.wave, []).append(s)
    for w in sorted(by_wave):
        members = by_wave[w]
        used = sum(m.cores for m in members)
        lines.append(f"  Wave {w}: {used}/{total_cores} cores")
        for m in members:
            est = METHOD_PROFILES[m.name].est_runtime_sec
            lines.append(
                f"    - {m.name:<22} cores={m.cores:>2} "
                f"cap_via={m.cap_via:<8} est~{est/3600:.2f}h"
            )
    return "\n".join(lines)


def run_schedule(
    scheduled: list[ScheduledMethod],
    *,
    stability_bootstrap: int,
    seed: int,
    out_base: Path | None,
    manifest_path: Path | None,
    cohort_parquet: Path | None,
    precomputed_dir: Path | None,
    gene_names_npy: Path | None,
    force: bool,
    log_dir: Path,
    outcome_col: str | None = None,
    pathology_col: str | None = None,
) -> int:
    """Launch each wave's methods concurrently; wait for a wave before the next.

    Returns the number of FAILED methods (0 on full success). Each method's
    stdout+stderr is tee'd to ``<log_dir>/<method>.log``. A non-zero method
    return code does NOT abort sibling methods in the same wave (they are
    independent) but is counted and reported; subsequent waves still run so a
    single failure doesn't waste the rest of the budget.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    by_wave: dict[int, list[ScheduledMethod]] = {}
    for s in scheduled:
        by_wave.setdefault(s.wave, []).append(s)

    n_failed = 0
    for w in sorted(by_wave):
        members = by_wave[w]
        print(
            f"[parallel] launching wave {w} with "
            f"{len(members)} method(s): {[m.name for m in members]}",
            flush=True,
        )
        procs: list[tuple[ScheduledMethod, subprocess.Popen, object]] = []
        for sched in members:
            cmd = _build_cmd(
                sched,
                stability_bootstrap=stability_bootstrap,
                seed=seed,
                out_base=out_base,
                manifest_path=manifest_path,
                cohort_parquet=cohort_parquet,
                precomputed_dir=precomputed_dir,
                gene_names_npy=gene_names_npy,
                force=force,
                outcome_col=outcome_col,
                pathology_col=pathology_col,
            )
            log_path = log_dir / f"{sched.name}.log"
            log_fh = open(log_path, "w", encoding="utf-8")
            print(
                f"[parallel]   {sched.name}: cores={sched.cores} "
                f"cap_via={sched.cap_via} -> {log_path}",
                flush=True,
            )
            proc = subprocess.Popen(
                cmd,
                cwd=str(_ROOT),
                env=_child_env(sched),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            procs.append((sched, proc, log_fh))

        for sched, proc, log_fh in procs:
            rc = proc.wait()
            log_fh.close()
            status = "OK" if rc == 0 else f"FAILED rc={rc}"
            print(f"[parallel]   {sched.name}: {status}", flush=True)
            if rc != 0:
                n_failed += 1
        print(f"[parallel] wave {w} complete", flush=True)

    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--methods", nargs="+", required=True,
        choices=sorted(METHOD_PROFILES),
        help="Methods to schedule concurrently.",
    )
    p.add_argument(
        "--total-cores", type=int, default=None,
        help="Per-wave core budget. Default: os.cpu_count().",
    )
    p.add_argument(
        "--max-concurrency", type=int, default=4,
        help="Max methods per wave. 1 = fully sequential (each at full "
             "budget). Default 4.",
    )
    p.add_argument(
        "--stability-bootstrap", type=int, default=0,
        help="OUTER stability bootstrap forwarded to each driver. Default 0 "
             "(matches the canonical Tier-A run; selection_freq placeholder).",
    )
    p.add_argument("--seed", type=int, default=42, help="Master seed.")
    p.add_argument(
        "--force", action="store_true",
        help="Forward --force to each driver (overwrite existing outputs).",
    )
    p.add_argument(
        "--out-base", type=Path, default=None,
        help="Forward --out-base to each driver (default: driver default).",
    )
    p.add_argument(
        "--manifest-path", type=Path, default=None,
        help="Forward --manifest-path (default: driver default).",
    )
    p.add_argument(
        "--cohort-parquet", type=Path, default=None,
        help="Forward --cohort-parquet (default: driver default).",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=None,
        help="Forward --precomputed-dir (default: driver default).",
    )
    p.add_argument(
        "--gene-names-npy", type=Path, default=None,
        help="Forward --gene-names-npy (default: driver default).",
    )
    p.add_argument(
        "--outcome-col", default=None,
        help="Forward --outcome-col to every method (default: driver default, "
             "the cognitive composite at the last visit before death). Set it "
             "together with a cohort parquet that carries a rate-of-decline "
             "column to run the whole consensus against decline instead.",
    )
    p.add_argument(
        "--pathology-col", default=None,
        help="Forward --pathology-col to every method (default: driver default).",
    )
    p.add_argument(
        "--log-dir", type=Path,
        default=_ROOT / "outputs/logs/cohort_inference_parallel",
        help="Directory for per-method logs. Defaults under outputs/logs/, because this "
             "project keeps everything under its own tree: /tmp is cleaned on a schedule "
             "and a log that explains a multi-hour run should outlive it.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print the schedule and exit WITHOUT launching anything.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    total_cores = args.total_cores or os.cpu_count() or 1
    scheduled = build_schedule(
        args.methods,
        total_cores=total_cores,
        max_concurrency=args.max_concurrency,
    )
    print(format_schedule(scheduled, total_cores=total_cores), flush=True)
    if args.dry_run:
        print("[parallel] --dry-run: launching nothing.", flush=True)
        return 0

    t0 = time.time()
    n_failed = run_schedule(
        scheduled,
        stability_bootstrap=args.stability_bootstrap,
        seed=args.seed,
        out_base=args.out_base,
        manifest_path=args.manifest_path,
        cohort_parquet=args.cohort_parquet,
        precomputed_dir=args.precomputed_dir,
        gene_names_npy=args.gene_names_npy,
        force=args.force,
        log_dir=args.log_dir,
        outcome_col=args.outcome_col,
        pathology_col=args.pathology_col,
    )
    elapsed = time.time() - t0
    print(
        f"[parallel] ALL WAVES DONE in {elapsed:.1f}s "
        f"({n_failed} method(s) failed)",
        flush=True,
    )
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
