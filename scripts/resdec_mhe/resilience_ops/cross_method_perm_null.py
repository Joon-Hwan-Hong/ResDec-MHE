"""Cross-method permutation null for the Tier-D consensus audit pipeline.

For each of N=50 random shuffles of subject IDs (resilient/vulnerable for
Tier-B, pathology axis for Tier-A), recompute the consensus audit and store
the distribution of consensus statistics. The empirical null gives a
calibrated p-value for the observed (real) consensus statistics.

Nulls the PER-GENE-TRACK consensus = the reported headline statistic. After
loading the pooled (CT, gene) p-matrix, this script restricts to the per-gene-
track methods (gcm_independence, formal_mediation, interaction_term_de,
quantile_regression, + Tier-B attribution recontrast) and DROPS the per-CT-
broadcast methods (causal_forest, mmd_permutation) via the same
``classify_method_tracks`` rule the two-track audit uses. This matters because
the audit's headline consensus is the per-gene track: a per-CT method emits one
value per cell type which the driver broadcasts across every gene, so pooling it
into the gene-level consensus inflates apparent agreement. Nulling the full
pooled matrix would calibrate a DIFFERENT statistic than the audit reports and
break the manuscript linkage "perm null validates the consensus". The dropped
methods are logged to stdout and recorded in ``summary.json``
(``perm_null_method_set`` = methods shuffled; ``excluded_per_ct_methods`` =
dropped) so the run is auditable.

Two variants exist for "shuffle the labels and recompute":

  1. SCOPED  (default; this script): shuffle each method's column of the
     (n_cells, n_methods) p-matrix INDEPENDENTLY. Per shuffle iteration k
     each method's marginal p-distribution is preserved, but the cross-
     method (CT, gene) co-localization is broken. Tests the null
     hypothesis "methods agree by chance under random per-(CT, gene)
     labeling." Each shuffle iteration is fast (one pass through the
     aggregator dispatch) so N=50 runs in ~minutes on the resilience
     operationalization scale.

  2. FULL (``--full-pipeline``; out of scope for default execution):
     re-run every Tier-A + Tier-B method on cohort labels shuffled at the
     subject level. This is the literal interpretation of the plan spec
     and tests a stronger null, but each shuffle iteration costs roughly
     one Tier-A + Tier-B regeneration (~hours). 50 shuffles is ~50 hr
     of compute, which is too expensive for the autonomous loop. The
     ``--full-pipeline`` flag therefore raises ``NotImplementedError``;
     enabling it requires standing up a multi-day runner.

DEVIATION FROM PLAN:
  - The plan (``docs/plans/2026-05-07-resilience-operationalization-
    plan.md`` lines 1100-1110) prescribes "Per shuffle: permute (resilient,
    vulnerable) IDs per Tier-B (or pathology axis per Tier-A), recompute
    the entire audit pipeline, store consensus statistics."
  - This script implements the SCOPED variant by default. The FULL
    cohort-level shuffle is documented but not run; the ``--full-pipeline``
    flag is wired to ``NotImplementedError`` so callers cannot silently
    accept a partial implementation.
  - Rationale: at 50 shuffles per the plan budget, the FULL variant is
    ~50 hr; the SCOPED variant is minutes. The default execution path
    therefore preserves the headline empirical-null number (per-aggregator
    p_emp) without committing to a 50-hr run, while keeping the stronger
    null test reachable behind an explicit flag.

Per-iteration aggregator CSVs are written under
``permutation_null/{splitter}_{model_target}/iter_{kk}/`` for traceability
but are NOT registered in the manifest -- only the final
``permutation_null/{splitter}_{model_target}/summary.json`` is registered.
Registering 50 x 6 = 300 per-iter CSVs per (splitter, model_target) pair
would flood the manifest without adding referential value (the
summary.json already carries the empirical-null distribution).

The ``{splitter}_{model_target}`` subdirectory is REQUIRED so that
calibrating multiple Tier-D consensus pairs (the audit can be re-run
across 6 splitters x 3 model_targets = 18 combos and the top hits change)
does not have one pair's iter_* directories overwrite another's. Earlier
versions of this script wrote to ``permutation_null/iter_*/`` without a
pair-scoping subdirectory and silently overwrote prior runs.

Outputs::

    out_dir/permutation_null/
      {splitter}_{model_target}/
        iter_{kk:02d}/
          cct_consensus.csv  rra_consensus.csv  ebm_consensus.csv
          minp_consensus.csv mcm_consensus.csv  hmp_consensus.csv
        summary.json
        provenance.json

Each ``iter_kk`` directory contains the same 6 aggregator CSVs the real
audit emits (``aggregator/<agg>_consensus.csv``); the directory layout is
chosen so ``verify_acceptance.gate_d_audit`` can count ``permutation_null/
*/iter_*`` subdirectories across pair subdirs to confirm N >= 50 in at
least one pair.

CLI::

    python cross_method_perm_null.py \\
      --splitter BOCANCEA --model-target canonical \\
      --n-perm 50 --n-jobs 8 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.cohort_inference.consensus_dispatch import (  # noqa: E402
    AGGREGATOR_NAMES,
    aggregate_consensus_batch,
)
from src.analysis.cohort_inference.fdr import storey_q_value  # noqa: E402
from src.analysis.cohort_inference.p_to_z import (  # noqa: E402
    signed_normal_quantile,
)
from src.analysis.manifest import (  # noqa: E402
    ManifestRecord,
    config_hash_of,
    extend_records,
)
from scripts.resdec_mhe.resilience_ops.cross_method_consensus_audit import (  # noqa: E402
    classify_method_tracks,
    load_method_p_z_matrix,
)
from scripts.resdec_mhe.resilience_ops.dedup_manifest import (  # noqa: E402
    dedup_records,
)

_DEFAULT_OUT_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cross_method_consensus_audit"
)
_DEFAULT_MANIFEST = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "manifest.json"
)

# Re-exported for in-script readability; canonical source is
# :data:`src.analysis.cohort_inference.consensus_dispatch.AGGREGATOR_NAMES`.
_AGGREGATORS = AGGREGATOR_NAMES
_THRESHOLD_LENIENT = 0.05  # uncorrected p
_THRESHOLD_MODERATE_Q = 0.10  # Storey q
_THRESHOLD_STRICT_Q = 0.05  # Storey q


# ---------------------------------------------------------------------------
# Scoped per-method shuffle
# ---------------------------------------------------------------------------


def scoped_shuffle_p_matrix(
    *,
    p_matrix: np.ndarray,
    sign_matrix: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle each method's column of ``(p_matrix, sign_matrix)`` independently.

    Per method ``m`` an independent permutation of the (CT, gene) row index
    is applied to both ``p_matrix[:, m]`` and ``sign_matrix[:, m]`` (the
    p / sign pair stays aligned within a method). The marginal distribution
    of each method's p-column is preserved; cross-method co-localization is
    broken.

    Parameters
    ----------
    p_matrix
        ``(n_cells, n_methods)`` p-value matrix.
    sign_matrix
        ``(n_cells, n_methods)`` effect-sign matrix paired with ``p_matrix``.
    rng
        ``numpy.random.Generator`` instance; per-iteration deterministic
        seeding is the caller's responsibility.

    Returns
    -------
    tuple
        ``(p_shuffled, sign_shuffled)`` each ``(n_cells, n_methods)``.
    """
    n_cells, n_methods = p_matrix.shape
    p_shuffled = np.empty_like(p_matrix)
    sign_shuffled = np.empty_like(sign_matrix)
    for m in range(n_methods):
        idx = rng.permutation(n_cells)
        p_shuffled[:, m] = p_matrix[idx, m]
        sign_shuffled[:, m] = sign_matrix[idx, m]
    return p_shuffled, sign_shuffled


# ---------------------------------------------------------------------------
# Empirical p-value
# ---------------------------------------------------------------------------


def empirical_p_value(
    *,
    real_p_min: float,
    null_p_mins: np.ndarray,
) -> float:
    """Add-one empirical p-value: ``(1 + #(null <= real)) / (N + 1)``.

    Uses Phipson & Smyth 2010 (PMID:21044043) "permutation P-values should
    never be zero" — the +1 in numerator and denominator floors the
    empirical p at ``1/(N+1)`` so a perfectly significant statistic still
    receives a finite (rather than zero) p-value. The ``<=`` (rather than
    ``<``) comparison is the standard convention in that paper to handle
    ties between the observed statistic and the null.

    ``real_p_min`` is the smallest aggregator p across all (CT, gene)
    cells in the REAL audit; ``null_p_mins`` is the array of N analogues
    from the permutation iterations. Smaller is more significant.
    """
    n = int(null_p_mins.size)
    n_at_or_below = int((null_p_mins <= real_p_min).sum())
    return (1.0 + n_at_or_below) / (n + 1.0)


# ---------------------------------------------------------------------------
# Per-iteration aggregator CSV writer
# ---------------------------------------------------------------------------


def _add_q_and_sig_columns(df: pd.DataFrame, agg: str) -> pd.DataFrame:
    """Append ``<agg>_q_storey`` + 3-threshold sig columns derived from ``<agg>_p``."""
    p = df[f"{agg}_p"].to_numpy(dtype=np.float64)
    q = storey_q_value(p)
    df[f"{agg}_q_storey"] = q
    df[f"{agg}_lenient_sig"] = (p < _THRESHOLD_LENIENT).astype(np.int8)
    df[f"{agg}_moderate_sig"] = (q < _THRESHOLD_MODERATE_Q).astype(np.int8)
    df[f"{agg}_strict_sig"] = (q < _THRESHOLD_STRICT_Q).astype(np.int8)
    return df


def _write_iter_aggregators(
    *,
    iter_dir: Path,
    key_df: pd.DataFrame,
    consensus: pd.DataFrame,
    splitter: str,
    model_target: str,
) -> dict[str, float]:
    """Write the 6 aggregator CSVs for one shuffle iteration; return per-agg p_min."""
    iter_dir.mkdir(parents=True, exist_ok=True)
    p_min_per_agg: dict[str, float] = {}
    for agg in _AGGREGATORS:
        df = pd.DataFrame({
            "splitter": splitter,
            "model_target": model_target,
            "cell_type": key_df["cell_type"].to_numpy(),
            "gene": key_df["gene"].to_numpy(),
            f"{agg}_p": consensus[f"{agg}_p"].to_numpy(),
        })
        df = _add_q_and_sig_columns(df, agg)
        df.to_csv(iter_dir / f"{agg}_consensus.csv", index=False)
        p_min_per_agg[agg] = float(df[f"{agg}_p"].min())
    return p_min_per_agg


# ---------------------------------------------------------------------------
# One shuffle iteration (worker callable)
# ---------------------------------------------------------------------------


def _one_shuffle_iter(
    *,
    iter_idx: int,
    seed: int,
    p_matrix: np.ndarray,
    sign_matrix: np.ndarray,
    method_names: list[str],
    key_df: pd.DataFrame,
    perm_dir: Path,
    splitter: str,
    model_target: str,
) -> dict:
    """Single shuffle iteration: shuffle, dispatch aggregators, write CSVs.

    Returns a small dict with ``iter_idx`` and per-aggregator ``p_min`` so
    the caller can build the empirical null without re-reading from disk.
    """
    rng_iter = np.random.default_rng(seed * 100 + iter_idx)
    p_shuf, sign_shuf = scoped_shuffle_p_matrix(
        p_matrix=p_matrix, sign_matrix=sign_matrix, rng=rng_iter,
    )
    z_cells_methods = signed_normal_quantile(p_shuf, sign_shuf)
    z_matrix = z_cells_methods.T
    consensus = aggregate_consensus_batch(
        p_matrix=p_shuf, z_matrix=z_matrix, method_names=method_names,
    )
    iter_dir = perm_dir / f"iter_{iter_idx:02d}"
    p_min_per_agg = _write_iter_aggregators(
        iter_dir=iter_dir, key_df=key_df, consensus=consensus,
        splitter=splitter, model_target=model_target,
    )
    return {"iter_idx": iter_idx, "p_min": p_min_per_agg}


# ---------------------------------------------------------------------------
# Real-run aggregator dispatch (for the empirical p-value reference)
# ---------------------------------------------------------------------------


def _compute_real_p_min(
    *,
    p_matrix: np.ndarray,
    sign_matrix: np.ndarray,
    method_names: list[str],
) -> dict[str, float]:
    """Compute per-aggregator ``p_min`` for the unshuffled (real) audit."""
    z_cells_methods = signed_normal_quantile(p_matrix, sign_matrix)
    z_matrix = z_cells_methods.T
    consensus = aggregate_consensus_batch(
        p_matrix=p_matrix, z_matrix=z_matrix, method_names=method_names,
    )
    return {agg: float(consensus[f"{agg}_p"].min()) for agg in _AGGREGATORS}


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    """Repo-root ``git rev-parse HEAD``, or ``"unknown"`` when git is unavailable.

    Delegates to the shared helper instead of shelling out here, so this script
    inherits the per-run memo: the sha is pinned to the LAUNCH commit rather than
    re-sampled when each artifact is written. A commit landing mid-run otherwise
    restamps work it did not produce (D327/D343). Imported inside the function because
    these scripts extend ``sys.path`` at module level, so a top-level import would
    depend on that having run first. Kept as a module-level NAME because tests
    monkeypatch it.
    """
    from src.utils.provenance import git_sha

    return git_sha(_ROOT)


def _write_provenance(
    perm_dir: Path,
    *,
    manifest_path: Path,
    config: dict,
) -> None:
    """Write ``provenance.json`` mirroring the audit script.

    Written under the per-pair subdir ``permutation_null/{splitter}_{model_target}/``
    so each (splitter, model_target) audit pair carries its own provenance
    trace. Citations include Wilson 2019 (HMP) for the upstream aggregator
    reference and Phipson & Smyth 2010 (PMID:21044043) for the add-one
    floor used in the empirical p-value.
    """
    provenance = {
        "script": "scripts/resdec_mhe/resilience_ops/cross_method_perm_null.py",
        "git_sha": _git_sha(),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "config": config,
        "deps": {
            "consensus_dispatch": "src/analysis/cohort_inference/consensus_dispatch.py",
            "p_to_z": "src/analysis/cohort_inference/p_to_z.py",
            "fdr": "src/analysis/cohort_inference/fdr.py",
        },
        "lit_citations": [
            {"name": "Wilson 2019 HMP", "pmid": "30610179"},
            {
                "name": "Phipson & Smyth 2010 add-one permutation p-value",
                "pmid": "21044043",
            },
        ],
    }
    (perm_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str),
    )


def _register_perm_summary_in_manifest(
    *,
    perm_dir: Path,
    manifest_path: Path,
    config: dict,
    git_sha: str,
    produced_at: str,
) -> int:
    """Register the pair-scoped ``summary.json`` + ``provenance.json``.

    Both files live under ``permutation_null/{splitter}_{model_target}/``,
    so re-running additional pairs registers separate manifest records (no
    path collisions). Per-iter aggregator CSVs are intentionally NOT
    registered (300 records per N=50 run would flood the manifest without
    referential value).
    """
    config_hash = config_hash_of(config)
    records: list[ManifestRecord] = []
    for fname, file_type in (
        ("summary.json", "perm_null_summary"),
        ("provenance.json", "perm_null_provenance"),
    ):
        path = perm_dir / fname
        if not path.is_file():
            continue
        records.append(
            ManifestRecord(
                tier="cross_method_perm_null",
                method="cross_method_perm_null",
                file_type=file_type,
                path=str(path),
                config_hash=config_hash,
                produced_at=produced_at,
                git_sha=git_sha,
                size_bytes=path.stat().st_size,
                deps={
                    "consensus_dispatch": "src/analysis/cohort_inference/consensus_dispatch.py",
                    "p_to_z": "src/analysis/cohort_inference/p_to_z.py",
                },
                lit_citations=[
                    {"name": "Wilson 2019 HMP", "pmid": "30610179"},
                    {
                        "name": "Phipson & Smyth 2010 add-one permutation p-value",
                        "pmid": "21044043",
                    },
                ],
            )
        )
    if records:
        extend_records(manifest_path, records)
        # Dedup keeps newest produced_at per path (per the dedup_manifest
        # contract). Re-runs of the perm null overwrite the same
        # ``permutation_null/{splitter}_{model_target}/summary.json`` and
        # ``provenance.json``, so the previous append-only behaviour
        # accumulated duplicate manifest entries that confused downstream
        # ``query(path=...)`` callers.
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text()).get(
                "records", []
            )
            deduped = dedup_records(existing)
            manifest_path.write_text(
                json.dumps({"records": deduped}, indent=2, default=str),
            )
    return len(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main_with_args(argv: list[str] | None = None) -> int:
    """CLI entry-point usable from tests + from ``__main__``.

    ``argv`` mirrors :data:`sys.argv[1:]`. Returns the integer exit code so
    in-process callers (e.g., the unit tests) can assert success without
    raising ``SystemExit``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--splitter", type=str, default="BOCANCEA",
        help="Splitter name for the Tier-B records (Tier-A is splitter-agnostic).",
    )
    parser.add_argument(
        "--model-target", type=str, default="canonical",
        help="Model target for the Tier-B records.",
    )
    parser.add_argument(
        "--manifest-path", type=Path, default=_DEFAULT_MANIFEST,
        help="Path to manifest.json (default: canonical resilience_operationalization manifest).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=_DEFAULT_OUT_DIR,
        help=(
            "Output directory root (writes under "
            "<out-dir>/permutation_null/{splitter}_{model_target}/)."
        ),
    )
    parser.add_argument(
        "--n-perm", type=int, default=50,
        help="Number of label shuffles (default 50; matches plan budget).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=8,
        help="joblib parallel workers (default 8 per plan spec).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Master RNG seed (per-iter seed = seed * 100 + iter_idx).",
    )
    parser.add_argument(
        "--full-pipeline", action="store_true",
        help=(
            "Re-run every Tier-A + Tier-B method on cohort-shuffled labels. "
            "OUT OF SCOPE for default execution (~50 hr at N=50 shuffles); "
            "raises NotImplementedError. The default SCOPED variant shuffles "
            "the per-method p-matrix columns independently and is much faster."
        ),
    )
    args = parser.parse_args(argv)

    if args.full_pipeline:
        raise NotImplementedError(
            "--full-pipeline (cohort-level shuffle of resilient/vulnerable IDs "
            "+ full Tier-A + Tier-B re-run per shuffle) is documented but not "
            "implemented. Cost is ~50 hr at N=50; standing up a multi-day "
            "runner is out of scope for the autonomous loop. Re-run without "
            "--full-pipeline for the SCOPED variant (per-method column "
            "shuffle of the (n_cells, n_methods) p-matrix) which preserves "
            "the headline empirical-null statistic."
        )

    out_dir = args.out_dir
    # Per-pair scoping: each (splitter, model_target) writes to its own
    # subdir so concurrent or sequential runs across the 18 Tier-D combos
    # (6 splitters x 3 model_targets) cannot overwrite one another. See
    # the module docstring for the migration note.
    perm_dir = (
        out_dir / "permutation_null"
        / f"{args.splitter}_{args.model_target}"
    )
    perm_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== cross-method perm null (SCOPED): splitter={args.splitter} "
        f"model_target={args.model_target} n_perm={args.n_perm} "
        f"n_jobs={args.n_jobs} seed={args.seed} ===",
        flush=True,
    )

    # Load real (unshuffled) p / sign matrix once.
    key_df, p_matrix, sign_matrix, method_names = load_method_p_z_matrix(
        splitter=args.splitter, model_target=args.model_target,
        manifest_path=args.manifest_path,
    )

    # Restrict to the PER-GENE-TRACK methods before shuffling/aggregating so
    # the empirical p calibrates EXACTLY the statistic the audit headline
    # reports (the per-gene track). The audit's headline consensus excludes
    # per-CT-broadcast methods (causal_forest, mmd_permutation) because their
    # single per-CT vote, broadcast across n_gene rows, would inflate apparent
    # gene-level agreement. Nulling the full pooled matrix would calibrate a
    # DIFFERENT statistic and break the manuscript linkage "perm null validates
    # the consensus". ``classify_method_tracks`` uses the same rule as the
    # two-track audit (PER_CT_METHODS override + distinct-p auto-detect).
    per_gene_methods, per_ct_methods = classify_method_tracks(
        method_names=method_names, p_matrix=p_matrix, key_df=key_df,
    )
    keep_idx = [j for j, m in enumerate(method_names) if m in per_gene_methods]
    p_matrix = p_matrix[:, keep_idx]
    sign_matrix = sign_matrix[:, keep_idx]
    method_names = [method_names[j] for j in keep_idx]

    n_cells, n_methods = p_matrix.shape
    print(
        f"  loaded n_cells={n_cells}; per-gene-track methods kept="
        f"{method_names} (n={n_methods}); per-CT-broadcast methods dropped="
        f"{per_ct_methods}",
        flush=True,
    )

    # Real p_min reference (the empirical p-value compares each aggregator's
    # null distribution against this).
    real_p_min = _compute_real_p_min(
        p_matrix=p_matrix, sign_matrix=sign_matrix,
        method_names=method_names,
    )

    t0 = time.time()
    # Default joblib backend = loky (subprocess fork). The threading
    # backend would be slightly more efficient since per-iter work is
    # numpy/scipy and releases the GIL, but loky is the more conservative
    # choice for cross-platform reproducibility (Linux fork + macOS spawn
    # + Windows spawn behave consistently) and avoids any potential race
    # conditions on shared ``np.random.default_rng`` state if the
    # underlying RNG implementation changes. The per-iter cost dominates
    # over backend dispatch overhead at N=50, so the loky overhead is
    # acceptable.
    iter_results = Parallel(n_jobs=args.n_jobs)(
        delayed(_one_shuffle_iter)(
            iter_idx=k, seed=args.seed,
            p_matrix=p_matrix, sign_matrix=sign_matrix,
            method_names=method_names, key_df=key_df,
            perm_dir=perm_dir, splitter=args.splitter,
            model_target=args.model_target,
        )
        for k in range(args.n_perm)
    )
    elapsed = round(time.time() - t0, 2)

    # Build per-aggregator null distribution + empirical p-values.
    null_p_min: dict[str, np.ndarray] = {
        agg: np.array(
            [r["p_min"][agg] for r in iter_results], dtype=np.float64,
        )
        for agg in _AGGREGATORS
    }
    emp_p: dict[str, float] = {
        agg: empirical_p_value(
            real_p_min=real_p_min[agg], null_p_mins=null_p_min[agg],
        )
        for agg in _AGGREGATORS
    }

    null_summary = {
        agg: {
            "mean": float(null_p_min[agg].mean()),
            "std": float(null_p_min[agg].std(ddof=1))
            if null_p_min[agg].size >= 2 else 0.0,
            "min": float(null_p_min[agg].min()),
            "max": float(null_p_min[agg].max()),
            "median": float(np.median(null_p_min[agg])),
        }
        for agg in _AGGREGATORS
    }

    summary = {
        "n_perm": int(args.n_perm),
        "splitter": args.splitter,
        "model_target": args.model_target,
        "seed": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "n_cells": int(n_cells),
        "n_methods": int(n_methods),
        # Auditable record of the two-track restriction: the perm null nulls
        # the per-gene-track methods (these were shuffled + aggregated) and
        # excludes the per-CT-broadcast methods, matching the audit headline.
        "perm_null_method_set": list(method_names),
        "excluded_per_ct_methods": list(per_ct_methods),
        "real_p_min": real_p_min,
        "null_p_min_summary": null_summary,
        "elapsed_sec": elapsed,
        "git_sha": _git_sha(),
        "variant": "scoped_per_method_shuffle",
        "note": (
            "Empirical p = (1 + #(null<=real)) / (N+1) per aggregator. "
            "Floor at N=50 = 1/51 = 0.0196. Nulls the per-gene-track "
            "consensus only (per-CT-broadcast methods excluded)."
        ),
    }
    for agg in _AGGREGATORS:
        summary[f"{agg}_emp_p"] = float(emp_p[agg])

    (perm_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
    )
    config_for_provenance = {
        "n_perm": int(args.n_perm),
        "splitter": args.splitter,
        "model_target": args.model_target,
        "seed": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "variant": "scoped_per_method_shuffle",
    }
    _write_provenance(
        perm_dir, manifest_path=args.manifest_path,
        config=config_for_provenance,
    )
    try:
        _register_perm_summary_in_manifest(
            perm_dir=perm_dir,
            manifest_path=args.manifest_path,
            config=config_for_provenance,
            git_sha=_git_sha(),
            produced_at=datetime.now(tz=timezone.utc).isoformat(),
        )
    except Exception as reg_exc:  # noqa: BLE001
        print(
            f"WARNING: manifest registration failed: "
            f"{type(reg_exc).__name__}: {reg_exc}",
            file=sys.stderr, flush=True,
        )
    for agg in _AGGREGATORS:
        print(
            f"  {agg}: real_p_min={real_p_min[agg]:.6g} "
            f"null_mean={null_summary[agg]['mean']:.6g} "
            f"emp_p={emp_p[agg]:.6g}",
            flush=True,
        )
    print(f"  elapsed={elapsed}s", flush=True)
    return 0


def main() -> int:
    """``__main__`` wrapper around :func:`main_with_args`."""
    return main_with_args(None)


if __name__ == "__main__":
    raise SystemExit(main())
