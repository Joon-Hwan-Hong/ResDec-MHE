"""ROSMAP fidelity anchor (whole-model interpretability Phase 1, Task 1.5 / gate G1).

The whole-model program generalizes every existing encoder attribution script with a
``--cohort {rosmap,seaad}`` seam (Task 1.2). The seam was written so the ``--cohort
rosmap`` default path is byte-identical to the deployed v8 method (same attributed
function, same wrapper, same outputs). This driver PROVES that: it re-runs each
seam'd encoder method on ROSMAP with the exact v8 args, into a FRESH out-dir, then
confirms each method's per-CT P6 score vector reproduces the CACHED v8 result with
Spearman >= 0.99. Any method below 0.99 is the G1 STOP condition.

Rank (Spearman) not numerical identity: GPU/TabPFN re-runs are non-deterministic, so
the anchor is "same-recipe, fidelity-anchored", never "byte-for-byte" on the values.

Two stages:
  1. Re-run (heavy, GPU): subprocess each deployed script on ``--cohort rosmap`` with
     the SAME v8 args, redirecting --out-dir into ``_fidelity_anchor/`` so the cached
     v8 JSONs are never clobbered. Skippable via --skip-run (resume the compare stage
     against an already-materialized fresh tree) or narrowed via --methods.
  2. Compare (cheap): extract the per-CT P6 score vector from the FRESH JSON and the
     CACHED JSON using the SAME extractors as make_consensus_heatmap_figure
     (_ct_score_from_captum / _ct_score_from_attention / _ct_score_from_loco -- P6 is
     imported, never reimplemented), align on the shared cell types, and Spearman them.

Methods anchored (the 9 seam'd encoder methods with a cached v8 per-CT ref):
  IG (captum_composite_attribution.py), GradientSHAP + SmoothGrad
  (gradient_shap_smoothgrad_attribution.py), the 5 attention sub-blocks AttnLRP / GMAR
  / GAF AF / GAF AGF / GAF GF (run_attention_attribution.py), and LOCO
  (run_loco_zero_out.py).

EXEMPT (NOT anchored): Wasserstein and CMI are model-free (no frozen model in the
loop), so Task 1.2 did not seam them and they have no --cohort rosmap re-run to
fidelity-check here. They are validated elsewhere (P12 label-perm null), not by G1.

Cross-method IG source: the gradshap re-run's ``--ig-npz-path`` is pointed at THIS
run's own ``<anchor-root>/captum_ig/composite_attributions.npz``, never the deployed
one. Two reasons. The deployed summary predates the provenance seam and carries no
``input_shuffle``, so the producer's arm-identity guard correctly refuses it (contract
section 4 is explicit that guard must not be softened for it). And correlating a FRESH
GradientSHAP against a DEPLOYED IG folds a cross-run difference into a number read as
method robustness, whereas the anchor's own IG comes from the same session, the same
checkpoints and the same device. That path feeds only
``attribution_methods_comparison.json``, a side diagnostic: the G1 verdict reads the
gradientshap and smoothgrad summaries alone (see the gradshap job's ``comparisons``),
so this cannot move the gate. It does make the ig job a PREREQUISITE of the gradshap
job, which run_rerun_stage checks explicitly rather than leaning on the JOBS order.

Fresh tree per run: the re-run stage refuses to start when any selected job's out-dir
already holds files, and names them plus the two ways out (a new --anchor-root, or
--allow-overwrite). This is the driver's own pre-flight rather than the producers'
FileExistsError because it fires before any GPU time, it names the whole populated set
at once instead of one directory per failed attempt, and it also covers the attention
and LOCO scripts, which have no write guard of their own. Minting a timestamped
anchor-root per run was the alternative and was rejected: --skip-run exists to resume
the compare stage against an already-materialized tree, which needs a stable path the
operator can name, and each anchor tree is roughly a gigabyte of per-subject npz.

Gate: writes a report JSON (per-method Spearman + n_shared_CTs + pass) plus a human
summary, and exits NONZERO with a clear "GATE FAIL" line if ANY anchored method's
per-CT Spearman < 0.99.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import spearmanr

# Bootstrap the worktree root so ``scripts.*`` / ``src.*`` import when this file is
# run as ``python scripts/resdec_mhe/whole_model/run_fidelity_anchor.py``.
_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

# Import the P6 per-CT extractors VERBATIM (never reimplement P6). ``_ct_score_from_*``
# read the exact cached-JSON field names; ``resolve_method_json_paths`` documents the
# per-method file layout the seam'd scripts write.
from scripts.resdec_mhe.interpretability.make_consensus_heatmap_figure import (  # noqa: E402
    _ct_score_from_attention,
    _ct_score_from_captum,
    _ct_score_from_loco,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants / gate
# --------------------------------------------------------------------------- #
ANCHOR_DEFAULT_ROOT = "outputs/canonical/interpretability/_fidelity_anchor"
CACHED_DEFAULT_ROOT = "outputs/canonical/interpretability"
GATE_THRESHOLD = 0.99

# The deployed config (configs/default.yaml:22,24) ships UNFILLED placeholders for
# cfg.data.metadata_path ("path/to/your/metadata_dir/") and cfg.data.precomputed_dir
# ("path/to/your/precomputed_dataset_cache/"); v8 supplied the real paths at runtime.
# Every re-run subprocess must pass them explicitly or it crashes at _fold_loader.py:131
# reading Path(cfg.data.metadata_path)/"metadata.csv". Verified on disk:
# data/metadata_ROSMAP/metadata.csv exists; data/precomputed holds 516 R*.pt (matching
# the cached captum summary's n_subjects=516), whereas data/canonical holds ZERO R*.pt.
ROSMAP_METADATA_PATH = "data/metadata_ROSMAP"
ROSMAP_PRECOMPUTED_DIR = "data/precomputed"
# The per-subject IG array the ig job writes (captum_composite_attribution.py:585) and
# the gradshap job cross-correlates. Named here rather than imported because importing
# the producer would pull torch and captum into a driver that has a --dry-run and a
# compare-only mode.
IG_NPZ_FILENAME = "composite_attributions.npz"
# Spearman over <3 points is rank-ill-defined; flag rather than trust it. Every real
# method has 31 CTs, so this only guards a degenerate JSON.
MIN_SHARED_CTS = 3

_INTERP = "scripts/resdec_mhe/interpretability"


# --------------------------------------------------------------------------- #
# P6 extractor helpers
# --------------------------------------------------------------------------- #
def attention_block_extractor(block_key: str) -> Callable[[dict], dict]:
    """Return an extractor that pulls one attention method sub-block (attnlrp / gmar /
    gaf_af / gaf_agf / gaf_gf) out of the attention summary before applying the P6
    ``_ct_score_from_attention`` (which expects a single method block, not the whole
    multi-method file)."""

    def _extract(summary: dict) -> dict:
        return _ct_score_from_attention(summary[block_key])

    return _extract


# --------------------------------------------------------------------------- #
# Method / job registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Comparison:
    """One anchored method: a P6 score vector to reproduce."""

    label: str  # consensus label, e.g. "IG", "GAF AF", "LOCO"
    filename: str  # summary JSON name RELATIVE to the job out_subdir
    extract: Callable[[dict], dict]  # the P6 extractor (imported, not reimplemented)


@dataclass(frozen=True)
class _RerunJob:
    """One deployed script to re-run on ROSMAP (may produce several comparisons)."""

    name: str  # CLI job name (--methods): ig / gradshap / attention / loco
    script: str  # script path RELATIVE to the worktree root
    out_subdir: str  # subdir under BOTH anchor-root and cached-root
    extra_args: tuple[str, ...]  # the exact v8 args (minus --out-dir / --cohort)
    comparisons: tuple[_Comparison, ...]
    # Needs THIS run's IG npz as the third axis of its cross-method Spearman, so
    # --ig-npz-path is injected at runtime (it depends on --anchor-root) and the ig job
    # becomes a prerequisite. See anchor_ig_npz_path / require_anchor_ig_npz.
    needs_anchor_ig_npz: bool = False
    # Only the two captum producers define --allow-overwrite; handing it to the
    # attention or LOCO script is an argparse error, so the anchor-level flag is
    # forwarded per job rather than to all four.
    supports_allow_overwrite: bool = False


# The v8 args below reproduce the deployed run exactly:
#   - IG:        captum_composite_attribution.py argparse defaults (n_subjects=516,
#                n_cell_types=31, n_genes=4785 in the cached summary confirm the recipe).
#   - GradShap:  run_post_sweep_queue.sh:127-133 (--n-steps 50 --internal-batch-size 4
#                --gs-n-samples 20 --gs-n-baselines 5 --sg-n-samples 10); the remaining
#                knobs (--gs-stdevs/--sg-stdevs 0.1, --top-k 50, --baseline-seed 42) are
#                the argparse defaults, passed explicitly for a self-documenting command.
#   - Attention: cached attention_attribution_summary.json provenance (config canonical,
#                pred_root p5_canonical_seed42, splits outputs/splits.json) + defaults
#                (--n-folds 5, --top-k 10).
#   - LOCO:      run_loco_zero_out.py argparse defaults (loco_per_celltype.json
#                provenance confirms n_folds=5, n_cell_types=31, device cuda:0).
# --metadata-path / --precomputed-dir are NOT in extra_args: they are appended to every
# job by build_rerun_commands (the config ships placeholders; see ROSMAP_METADATA_PATH),
# so a single anchor-level override reaches all four scripts.
JOBS: tuple[_RerunJob, ...] = (
    _RerunJob(
        name="ig",
        script=f"{_INTERP}/captum_composite_attribution.py",
        out_subdir="captum_ig",
        extra_args=(
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--pred-root", "outputs/canonical/p5_canonical_seed42",
            "--splits-path", "outputs/splits.json",
            "--n-steps", "50",
            "--internal-batch-size", "4",
            "--top-k", "50",
        ),
        comparisons=(
            _Comparison("IG", "composite_attribution_summary.json", _ct_score_from_captum),
        ),
        supports_allow_overwrite=True,
    ),
    _RerunJob(
        name="gradshap",
        script=f"{_INTERP}/gradient_shap_smoothgrad_attribution.py",
        out_subdir="captum_robustness",
        extra_args=(
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--pred-root", "outputs/canonical/p5_canonical_seed42",
            "--splits-path", "outputs/splits.json",
            "--n-steps", "50",
            "--internal-batch-size", "4",
            "--top-k", "50",
            "--gs-n-samples", "20",
            "--gs-n-baselines", "5",
            "--gs-stdevs", "0.1",
            "--sg-n-samples", "10",
            "--sg-stdevs", "0.1",
            "--baseline-seed", "42",
        ),
        comparisons=(
            _Comparison(
                "GradientSHAP", "gradientshap_attribution_summary.json", _ct_score_from_captum
            ),
            _Comparison(
                "SmoothGrad", "smoothgrad_attribution_summary.json", _ct_score_from_captum
            ),
        ),
        needs_anchor_ig_npz=True,
        supports_allow_overwrite=True,
    ),
    _RerunJob(
        name="attention",
        script=f"{_INTERP}/run_attention_attribution.py",
        out_subdir="attention_attribution",
        extra_args=(
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--pred-root", "outputs/canonical/p5_canonical_seed42",
            "--splits-path", "outputs/splits.json",
            "--n-folds", "5",
            "--top-k", "10",
        ),
        comparisons=(
            _Comparison(
                "AttnLRP", "attention_attribution_summary.json",
                attention_block_extractor("attnlrp"),
            ),
            _Comparison(
                "GMAR", "attention_attribution_summary.json",
                attention_block_extractor("gmar"),
            ),
            _Comparison(
                "GAF AF", "attention_attribution_summary.json",
                attention_block_extractor("gaf_af"),
            ),
            _Comparison(
                "GAF AGF", "attention_attribution_summary.json",
                attention_block_extractor("gaf_agf"),
            ),
            _Comparison(
                "GAF GF", "attention_attribution_summary.json",
                attention_block_extractor("gaf_gf"),
            ),
        ),
    ),
    _RerunJob(
        name="loco",
        script=f"{_INTERP}/run_loco_zero_out.py",
        out_subdir="loco_zero_out",
        extra_args=(
            "--config", "configs/resdec_mhe/canonical.yaml",
            "--canonical-dir", "outputs/canonical/p5_canonical_seed42",
            "--tabpfn-dir", "data/canonical",
            "--splits-path", "outputs/splits.json",
            "--n-folds", "5",
            "--n-cell-types", "31",
            "--device", "cuda:0",
        ),
        comparisons=(
            _Comparison("LOCO", "loco_per_celltype.json", _ct_score_from_loco),
        ),
    ),
)

_JOBS_BY_NAME = {job.name: job for job in JOBS}


def _select_jobs(jobs: list[str] | None) -> list[_RerunJob]:
    """Resolve the requested job names (--methods) to _RerunJob objects, preserving the
    canonical JOBS order. ``None`` selects all."""
    if jobs is None:
        return list(JOBS)
    unknown = [j for j in jobs if j not in _JOBS_BY_NAME]
    if unknown:
        raise ValueError(
            f"unknown job name(s) {unknown}; valid jobs are {list(_JOBS_BY_NAME)}"
        )
    wanted = set(jobs)
    return [job for job in JOBS if job.name in wanted]


# --------------------------------------------------------------------------- #
# Re-run stage (heavy, GPU) -- the driver ORCHESTRATES; the controller runs it
# --------------------------------------------------------------------------- #
def anchor_ig_npz_path(anchor_root: str | Path) -> Path:
    """The IG per-subject npz THIS anchor run produces, under its own root.

    Derived from the ig job's ``out_subdir`` rather than restating "captum_ig", so the
    producer's write target and the gradshap job's read target cannot drift apart.
    """
    return Path(anchor_root) / _JOBS_BY_NAME["ig"].out_subdir / IG_NPZ_FILENAME


def require_anchor_ig_npz(anchor_root: str | Path) -> Path:
    """Fail before launching gradshap if this run's own IG npz is not on disk yet.

    Ordering is load-bearing: gradshap's third comparison axis is the ig job's output.
    The JOBS tuple happens to put ig first, but that is incidental, and ``--methods
    gradshap`` on a fresh anchor-root defeats it. Neither silent fallback is acceptable:
    the deployed npz would be refused by the producer's arm-identity guard anyway (its
    summary predates the provenance seam), and dropping the IG axis would quietly turn
    the 3-way cross-method comparison into a 2-way one.

    Presence is all this checks. An anchor tree written BEFORE the provenance seam has
    the npz but an unstamped summary beside it, and the producer refuses that on the
    same arm-identity rule, which is where that rule lives and must stay. The fix there
    is a fresh --anchor-root with the ig job re-run into it, not --allow-overwrite on
    the stale one.
    """
    npz = anchor_ig_npz_path(anchor_root)
    if npz.is_file():
        return npz
    raise FileNotFoundError(
        f"the gradshap re-run needs THIS run's own IG npz at {npz}, and it is not "
        "there. The ig job writes it, so run ig first (drop --methods, or pass "
        "--methods ig,gradshap). The deployed "
        "outputs/canonical/interpretability/captum_ig npz is deliberately NOT a "
        "fallback: its summary predates the provenance seam and carries no "
        "input_shuffle, so the producer's arm-identity guard refuses it, and a "
        "fresh-vs-deployed rho would report a cross-run difference as method "
        "robustness."
    )


def refuse_populated_job_dirs(
    anchor_root: str | Path,
    jobs: list[str] | None = None,
    *,
    allow_overwrite: bool,
) -> None:
    """Refuse to re-run into an anchor tree that already holds output.

    Checked for every selected job up front, before any mkdir and before any GPU time.
    A populated out-dir means a previous attempt's files are about to be replaced, and
    on a partial replacement the compare stage would Spearman a mix of two runs. The
    ig and gradshap producers refuse this themselves, but only after the anchor has
    already spent hours on whichever jobs ran first, and the attention and LOCO scripts
    do not refuse it at all.

    Raises
    ------
    FileExistsError
        Naming every populated directory and both ways forward.
    """
    if allow_overwrite:
        return
    populated = [
        str(d)
        for d in (Path(anchor_root) / job.out_subdir for job in _select_jobs(jobs))
        if d.is_dir() and any(d.iterdir())
    ]
    if not populated:
        return
    raise FileExistsError(
        f"refusing to re-run into a populated anchor tree: {', '.join(populated)}. "
        "Each anchor run must land in a FRESH tree, or the G1 Spearman is computed "
        "against whatever a previous attempt left behind. Choose one: pass "
        "--anchor-root <a new directory>, or pass --allow-overwrite to replace the "
        "existing tree on purpose. (--skip-run compares an existing tree without "
        "re-running it.)"
    )


def build_rerun_commands(
    anchor_root: str | Path,
    python_exe: str | None = None,
    jobs: list[str] | None = None,
    metadata_path: str = ROSMAP_METADATA_PATH,
    precomputed_dir: str = ROSMAP_PRECOMPUTED_DIR,
    allow_overwrite: bool = False,
) -> list[tuple[str, list[str]]]:
    """Build the exact ROSMAP subprocess invocations, one per re-run job.

    Each argv = ``[python, <abs script>, *v8_args, --metadata-path <..>,
    --precomputed-dir <..>, --out-dir <anchor>/<subdir>, --cohort rosmap]``. The
    metadata/precomputed paths are supplied explicitly on EVERY job because the deployed
    config ships placeholders (see ROSMAP_METADATA_PATH). --out-dir is redirected into
    the anchor tree so the cached v8 JSONs are never overwritten; --cohort rosmap is the
    default, passed explicitly to make the fidelity path self-documenting. Returns
    ``[(job_name, argv), ...]``.

    Two flags are per-job rather than universal, and both depend on runtime state so
    neither can live in the static ``extra_args``: ``--ig-npz-path`` is injected on the
    job that needs it, resolved under THIS ``anchor_root`` (see the module docstring for
    why not the deployed npz), and ``--allow-overwrite`` is forwarded only to the
    producers that define it.
    """
    python_exe = python_exe or sys.executable
    cmds: list[tuple[str, list[str]]] = []
    for job in _select_jobs(jobs):
        out_dir = str(Path(anchor_root) / job.out_subdir)
        argv = [
            python_exe,
            str(_WORKTREE_ROOT / job.script),
            *job.extra_args,
            "--metadata-path", metadata_path,
            "--precomputed-dir", precomputed_dir,
            "--out-dir", out_dir,
            "--cohort", "rosmap",
        ]
        if job.needs_anchor_ig_npz:
            argv += ["--ig-npz-path", str(anchor_ig_npz_path(anchor_root))]
        if allow_overwrite and job.supports_allow_overwrite:
            argv.append("--allow-overwrite")
        cmds.append((job.name, argv))
    return cmds


def _rerun_env(env: dict | None) -> dict:
    """Environment for the re-run subprocesses. Guarantees the worktree root is on
    PYTHONPATH (the child ``python script.py`` would otherwise fall through to another
    src/ -- the documented subprocess PYTHONPATH-leak gotcha) and SCIPY_ARRAY_API=1.
    CUDA_VISIBLE_DEVICES is inherited untouched (the controller's GPU mask is absolute).
    """
    base = dict(os.environ if env is None else env)
    existing = base.get("PYTHONPATH", "")
    root = str(_WORKTREE_ROOT)
    if root not in existing.split(os.pathsep):
        base["PYTHONPATH"] = root if not existing else f"{root}{os.pathsep}{existing}"
    base.setdefault("SCIPY_ARRAY_API", "1")
    return base


def run_rerun_stage(
    anchor_root: str | Path,
    python_exe: str | None = None,
    jobs: list[str] | None = None,
    env: dict | None = None,
    metadata_path: str = ROSMAP_METADATA_PATH,
    precomputed_dir: str = ROSMAP_PRECOMPUTED_DIR,
    allow_overwrite: bool = False,
) -> list[dict]:
    """Subprocess each re-run job on ROSMAP into the anchor tree. Raises on the first
    nonzero exit (STOP condition: a method cannot be cleanly re-run). Returns per-job
    ``{name, returncode}``.

    Two pre-flights, both fatal and both naming the offending path: the anchor tree must
    be fresh (refuse_populated_job_dirs, once up front), and a job that consumes this
    run's IG npz must not start before the ig job produced it (require_anchor_ig_npz,
    re-checked at the moment that job is launched, since the ig job may be earlier in
    THIS same call)."""
    cmds = build_rerun_commands(
        anchor_root, python_exe, jobs, metadata_path, precomputed_dir, allow_overwrite
    )
    refuse_populated_job_dirs(anchor_root, jobs, allow_overwrite=allow_overwrite)
    run_env = _rerun_env(env)
    results: list[dict] = []
    for name, argv in cmds:
        if _JOBS_BY_NAME[name].needs_anchor_ig_npz:
            require_anchor_ig_npz(anchor_root)
        out_dir = argv[argv.index("--out-dir") + 1]
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        logger.info("[fidelity-anchor] re-run job %r -> %s", name, out_dir)
        logger.info("[fidelity-anchor]   %s", " ".join(argv))
        proc = subprocess.run(argv, cwd=str(_WORKTREE_ROOT), env=run_env)
        results.append({"name": name, "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(
                f"re-run job {name!r} failed (exit {proc.returncode}); cmd: "
                f"{' '.join(argv)}"
            )
    return results


# --------------------------------------------------------------------------- #
# Compare stage (cheap) -- P6 vectors + Spearman
# --------------------------------------------------------------------------- #
def resolve_comparison_paths(
    anchor_root: str | Path,
    cached_root: str | Path,
    jobs: list[str] | None = None,
) -> list[dict]:
    """Resolve every anchored method to its FRESH (anchor) and CACHED JSON path.

    Returns ``[{label, job, fresh_path, cached_path, extract}, ...]`` where fresh and
    cached share the identical ``<out_subdir>/<filename>`` relpath, so the compare
    reads the freshly-recomputed vs the deployed v8 file for the same method.
    """
    out: list[dict] = []
    for job in _select_jobs(jobs):
        for comp in job.comparisons:
            rel = Path(job.out_subdir) / comp.filename
            out.append(
                {
                    "label": comp.label,
                    "job": job.name,
                    "fresh_path": str(Path(anchor_root) / rel),
                    "cached_path": str(Path(cached_root) / rel),
                    "extract": comp.extract,
                }
            )
    return out


def spearman_of_aligned(
    fresh_scores: dict[str, float],
    cached_scores: dict[str, float],
) -> tuple[float, int]:
    """Spearman rank correlation of two per-CT score dicts, aligned on the shared cell
    types (sorted for determinism). Returns ``(rho, n_shared)``; ``rho`` is NaN when
    fewer than MIN_SHARED_CTS cell types overlap (rank-ill-defined)."""
    shared = sorted(set(fresh_scores) & set(cached_scores))
    n_shared = len(shared)
    if n_shared < MIN_SHARED_CTS:
        return float("nan"), n_shared
    fresh_vec = [fresh_scores[ct] for ct in shared]
    cached_vec = [cached_scores[ct] for ct in shared]
    rho, _ = spearmanr(fresh_vec, cached_vec)
    return float(rho), n_shared


def compare_one(
    label: str,
    extract: Callable[[dict], dict],
    fresh_json_path: str | Path,
    cached_json_path: str | Path,
) -> dict:
    """Extract the per-CT P6 vector from the fresh + cached JSON and Spearman them."""
    fresh_summary = json.loads(Path(fresh_json_path).read_text())
    cached_summary = json.loads(Path(cached_json_path).read_text())
    fresh_scores = extract(fresh_summary)
    cached_scores = extract(cached_summary)
    rho, n_shared = spearman_of_aligned(fresh_scores, cached_scores)
    return {
        "label": label,
        "spearman": rho,
        "n_shared": n_shared,
        "n_fresh_cts": len(fresh_scores),
        "n_cached_cts": len(cached_scores),
    }


def run_compare_stage(
    anchor_root: str | Path,
    cached_root: str | Path,
    jobs: list[str] | None = None,
    threshold: float = GATE_THRESHOLD,
) -> dict:
    """Compare every anchored method's fresh vs cached per-CT vector; assemble a report
    dict ``{threshold, n_methods, n_pass, n_fail, all_pass, methods:[...]}``. Each
    method record carries label / spearman / n_shared / pass / note."""
    comps = resolve_comparison_paths(anchor_root, cached_root, jobs)
    methods: list[dict] = []
    for comp in comps:
        rec = compare_one(
            comp["label"], comp["extract"], comp["fresh_path"], comp["cached_path"]
        )
        rho = rec["spearman"]
        if rec["n_shared"] < MIN_SHARED_CTS:
            passed, note = False, (
                f"ill-defined: only {rec['n_shared']} shared CTs (<{MIN_SHARED_CTS})"
            )
        elif math.isnan(rho):
            passed, note = False, "degenerate: Spearman is NaN"
        elif rho < threshold:
            passed, note = False, f"below G1 threshold {threshold}"
        else:
            passed, note = True, ""
        rec["pass"] = bool(passed)
        rec["note"] = note
        methods.append(rec)
    n_fail = sum(1 for m in methods if not m["pass"])
    return {
        "threshold": threshold,
        "n_methods": len(methods),
        "n_pass": len(methods) - n_fail,
        "n_fail": n_fail,
        "all_pass": n_fail == 0,
        "methods": methods,
    }


def evaluate_gate(report: dict) -> bool:
    """G1 passes iff EVERY anchored method's per-CT Spearman cleared the threshold."""
    return all(m["pass"] for m in report["methods"])


def format_human_summary(report: dict) -> str:
    """One line per method (Spearman + PASS/FAIL) + the G1 verdict."""
    lines = [
        "ROSMAP fidelity anchor (G1): per-CT P6 Spearman, fresh re-run vs cached v8",
        f"  threshold = {report['threshold']}   "
        f"({report['n_pass']}/{report['n_methods']} pass)",
        "",
    ]
    for m in report["methods"]:
        rho = m["spearman"]
        rho_str = "nan" if (isinstance(rho, float) and math.isnan(rho)) else f"{rho:.4f}"
        tag = "PASS" if m["pass"] else "FAIL"
        suffix = f"   <- {m['note']}" if m["note"] else ""
        lines.append(
            f"  [{tag}] {m['label']:<12} Spearman={rho_str}  "
            f"(n_shared_CT={m['n_shared']}){suffix}"
        )
    lines.append("")
    if report["all_pass"]:
        lines.append("GATE PASS: all methods reproduce the cached v8 per-CT ranking.")
    else:
        failed = ", ".join(m["label"] for m in report["methods"] if not m["pass"])
        lines.append(
            f"GATE FAIL: {report['n_fail']} method(s) below {report['threshold']} "
            f"({failed}). STOP -- do not proceed past G1."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_methods(methods: str | None) -> list[str] | None:
    if methods is None:
        return None
    names = [m.strip() for m in methods.split(",") if m.strip()]
    return names or None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--anchor-root", default=ANCHOR_DEFAULT_ROOT,
                   help="Fresh re-run tree (never the cached v8 dir).")
    p.add_argument("--cached-root", default=CACHED_DEFAULT_ROOT,
                   help="Deployed v8 interpretability dir with the cached per-method JSONs.")
    p.add_argument("--methods", default=None,
                   help="Comma-separated job subset to (re-)run/compare "
                        "(ig,gradshap,attention,loco). Default: all four.")
    p.add_argument("--skip-run", action="store_true",
                   help="Skip the heavy GPU re-run; compare an already-materialized "
                        "fresh tree (resume / compare-only).")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the subprocess invocations and exit (no run, no compare).")
    p.add_argument("--allow-overwrite", action="store_true",
                   help="Re-run into an anchor tree that already holds output, "
                        "replacing it. Off by default: an anchor run lands in a FRESH "
                        "tree so the G1 Spearman cannot mix two attempts. Also "
                        "forwarded to the producers that define the same flag.")
    p.add_argument("--threshold", type=float, default=GATE_THRESHOLD,
                   help="G1 per-CT Spearman floor (default 0.99).")
    p.add_argument("--report-path", default=None,
                   help="Report JSON path (default <anchor-root>/fidelity_anchor_report.json).")
    p.add_argument("--python", default=sys.executable,
                   help="Interpreter for the re-run subprocesses (default this venv).")
    p.add_argument("--rosmap-metadata-path", default=ROSMAP_METADATA_PATH,
                   help="Directory holding metadata.csv, passed to every re-run "
                        "(the deployed config ships a placeholder). Default "
                        f"{ROSMAP_METADATA_PATH}.")
    p.add_argument("--rosmap-precomputed-dir", default=ROSMAP_PRECOMPUTED_DIR,
                   help="PrecomputedDataset R*.pt cache, passed to every re-run "
                        "(the deployed config ships a placeholder). Default "
                        f"{ROSMAP_PRECOMPUTED_DIR}.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    jobs = _parse_methods(args.methods)

    if args.dry_run:
        for name, cmd in build_rerun_commands(
            args.anchor_root, args.python, jobs,
            args.rosmap_metadata_path, args.rosmap_precomputed_dir,
            args.allow_overwrite,
        ):
            print(f"# job: {name}")
            print(" ".join(cmd))
        return 0

    if not args.skip_run:
        run_rerun_stage(
            args.anchor_root, args.python, jobs,
            metadata_path=args.rosmap_metadata_path,
            precomputed_dir=args.rosmap_precomputed_dir,
            allow_overwrite=args.allow_overwrite,
        )

    report = run_compare_stage(
        args.anchor_root, args.cached_root, jobs, args.threshold
    )

    report_path = (
        Path(args.report_path)
        if args.report_path
        else Path(args.anchor_root) / "fidelity_anchor_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))

    summary = format_human_summary(report)
    report_path.with_suffix(".txt").write_text(summary)
    print(summary)
    logger.info("[fidelity-anchor] report -> %s", report_path)

    return 0 if evaluate_gate(report) else 1


if __name__ == "__main__":
    sys.exit(main())
