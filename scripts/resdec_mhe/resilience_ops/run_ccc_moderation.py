"""Driver for the directed CCC-moderation analysis (idea 4).

Loads the per-subject LIANA ligand-receptor scores and cell counts for the
ROSMAP cohort, assembles the subject-by-channel ``lr_means`` matrix under the
impute-weak rule, and fits the confound-adjusted OLS-HC3 moderation model plus a
composition-matched permutation null for every directed substrate channel
(:func:`src.analysis.cohort_inference.ccc_moderation.fit_all_channels`). Writes
the per-channel result table, a by-direction-class rollup, and a run manifest
under ``outputs/canonical/ccc_moderation/``.

The estimand per channel is the interaction coefficient ``beta_int`` in
``cogn_global ~ gpath * CCC_score + composition/size confounds``, a signed,
ranked ASSOCIATION (a contribution-ranking of channels that MODERATE the
pathology-to-cognition slope), never evidence of physiological signaling or
necessity. LIANA scores are pseudobulk expression products.

This analysis reads raw ``cogn_global`` + ``gpath`` + LIANA + cell counts and
uses NO TabPFN or deep model, so it is base-independent (unaffected by the
tabpfn package version).

The assembled (ungated) channel matrix is cached to ``_assembled.parquet`` under
the out-dir so the primary run and the cell-gate sensitivity re-run reuse one
assembly. The cache stores the transpose (channel-MultiIndex rows, subject
columns) plus the two per-channel count columns, since a MultiIndex-column frame
does not round-trip through parquet directly.

Usage:
    PYTHONPATH=$PWD uv run python \
        scripts/resdec_mhe/resilience_ops/run_ccc_moderation.py
    # cell-gate sensitivity:
    PYTHONPATH=$PWD uv run python \
        scripts/resdec_mhe/resilience_ops/run_ccc_moderation.py --cell-gate 10
"""
from __future__ import annotations

import os

# Single-thread BLAS BEFORE importing numpy/pandas/torch: the per-channel loky
# pool runs one tiny OLS per worker, so BLAS threads would only oversubscribe
# the cores. setdefault so an explicit env override is respected; loky workers
# inherit the parent env.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.cohort_inference.ccc_moderation import (  # noqa: E402
    _S6_EXCITATORY,
    _S6_INHIBITORY,
    assemble_channel_matrix,
    counts_to_confounds,
    fit_all_channels,
    load_cell_counts,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("run_ccc_moderation")

_DEFAULT_LIANA = _ROOT / "data/liana_cache/rosmap"
_DEFAULT_PRECOMPUTED = _ROOT / "data/precomputed"
_DEFAULT_METADATA = _ROOT / "data/metadata_ROSMAP/metadata.csv"
_DEFAULT_OUT = _ROOT / "outputs/canonical/ccc_moderation"

# Channel-key MultiIndex level names (the cache index / Xwide column names).
_CHANNEL_KEYS = ["source", "target", "ligand_complex", "receptor_complex"]
# Cache sentinel columns holding the per-channel counts alongside the transpose.
_CACHE_N_DETECTED = "__n_detected__"
_CACHE_N_USED = "__n_used__"
# The null's adaptive stratum rule, recorded verbatim in the manifest.
_NULL_G_RULE = "G=min(10, floor(n_used/20))"
# Significance cutoff on the Storey q-value (design Section 6).
_Q_CUTOFF = 0.10
# Statuses marking a channel that was NOT tested (failed an inclusion gate).
_UNTESTED_STATUSES = ("too_sparse", "too_few_subjects")


def _sha256_of_file(path: Path) -> str:
    """Return the hex SHA-256 of a file's bytes, or ``"missing"`` if absent."""
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_of_text(text: str) -> str:
    """Return the hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_sha() -> str:
    """Best-effort ``git rev-parse HEAD`` of the repo root, else ``"unknown"``."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _load_cohort(
    *,
    precomputed_dir: Path,
    liana_dir: Path,
    metadata_csv: Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build the analysis cohort and aligned ``cogn_global`` / ``gpath`` arrays.

    The cohort is the sorted set of ``R<id>.pt`` stems (ignoring ``gene_names.npy``
    and any non-``R*.pt`` file) that also have a ``liana_{sid}.parquet`` and a
    metadata row carrying both ``cogn_global`` and ``gpath``. Subjects missing
    either metadata value are dropped (the design expects none).
    """
    pt_ids = sorted(p.stem for p in precomputed_dir.glob("R*.pt"))
    logger.info("precomputed: %d R*.pt subjects in %s", len(pt_ids), precomputed_dir)

    with_liana = [
        sid for sid in pt_ids if (liana_dir / f"liana_{sid}.parquet").is_file()
    ]
    n_no_liana = len(pt_ids) - len(with_liana)
    if n_no_liana:
        logger.info("dropped %d subject(s) lacking a LIANA parquet", n_no_liana)

    meta = pd.read_csv(metadata_csv)
    for col in ("ROSMAP_IndividualID", "cogn_global", "gpath"):
        if col not in meta.columns:
            raise ValueError(f"metadata.csv missing required column '{col}'")
    _ids = meta["ROSMAP_IndividualID"].astype(str)
    n_dup = int(_ids.duplicated().sum())
    if n_dup:
        raise ValueError(
            f"metadata.csv has {n_dup} duplicate ROSMAP_IndividualID value(s); "
            f"the cohort join would be ambiguous"
        )
    meta = meta.set_index(_ids)
    cogn_by_id = meta["cogn_global"]
    gpath_by_id = meta["gpath"]

    subject_ids: list[str] = []
    cogn_vals: list[float] = []
    gpath_vals: list[float] = []
    n_no_meta = 0
    for sid in with_liana:
        if sid not in cogn_by_id.index:
            n_no_meta += 1
            continue
        c = cogn_by_id.loc[sid]
        g = gpath_by_id.loc[sid]
        if pd.isna(c) or pd.isna(g):
            n_no_meta += 1
            continue
        subject_ids.append(sid)
        cogn_vals.append(float(c))
        gpath_vals.append(float(g))
    if n_no_meta:
        logger.info(
            "dropped %d subject(s) missing cogn_global/gpath in metadata", n_no_meta
        )

    cogn = np.asarray(cogn_vals, dtype=float)
    gpath = np.asarray(gpath_vals, dtype=float)
    logger.info("final cohort n=%d", len(subject_ids))
    return subject_ids, cogn, gpath


def _s6_sha256(S6: tuple[str, ...]) -> str:
    """Order-invariant SHA-256 of the substrate set, for cache provenance."""
    return _sha256_of_text("\n".join(sorted(S6)))


def _write_cache(
    path: Path,
    Xwide: pd.DataFrame,
    n_detected: pd.Series,
    n_used: pd.Series,
    *,
    S6: tuple[str, ...],
    liana_dir: Path,
) -> None:
    """Persist the ungated assemble output to a flat parquet (transpose form).

    A MultiIndex-column frame plus two Series do not round-trip through parquet,
    so store ``Xwide.T`` (channel-MultiIndex rows, subject columns) with the two
    per-channel count columns appended, then reset the index to plain columns. A
    provenance sidecar JSON (``{stem}.meta.json``) records the S6-set hash and the
    liana-dir so a cache built under a different substrate set or input directory
    is not silently served on a later run.
    """
    cache = Xwide.T.copy()
    cache[_CACHE_N_DETECTED] = n_detected
    cache[_CACHE_N_USED] = n_used
    cache.reset_index().to_parquet(path, index=False)
    sidecar = {"s6_sha256": _s6_sha256(S6), "liana_dir": str(liana_dir)}
    path.with_suffix(".meta.json").write_text(json.dumps(sidecar, indent=2))


def _read_cache(
    path: Path, subject_ids: list[str]
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Reconstruct ``(Xwide, n_detected, n_used)`` from the transpose-form cache."""
    c = pd.read_parquet(path).set_index(_CHANNEL_KEYS)
    n_detected = c.pop(_CACHE_N_DETECTED)
    n_used = c.pop(_CACHE_N_USED)
    Xwide = c.T
    missing = set(subject_ids) - set(Xwide.index)
    if missing:
        raise ValueError(
            f"stale assembled-matrix cache {path}: {len(missing)} cohort subject(s) "
            f"absent from the cache (e.g. {sorted(missing)[:3]}). Delete the cache "
            f"or pass --no-cache."
        )
    Xwide = Xwide.reindex(subject_ids)
    if list(Xwide.columns.names) != _CHANNEL_KEYS:
        raise ValueError(
            "cache reconstruction lost the channel MultiIndex names: "
            f"got {list(Xwide.columns.names)}, expected {_CHANNEL_KEYS}"
        )
    return Xwide, n_detected, n_used


def _validate_cache_provenance(
    cache_path: Path, *, S6: tuple[str, ...], liana_dir: Path
) -> None:
    """Reject an on-disk cache built under a different S6 set or liana-dir.

    The cache parquet is keyed only by its filename, so a cache assembled for a
    different substrate set or input directory would otherwise be served
    silently. The ``{stem}.meta.json`` sidecar carries the S6-set hash and the
    liana-dir; a missing or mismatching sidecar is a stale cache.
    """
    sidecar_path = cache_path.with_suffix(".meta.json")
    if not sidecar_path.is_file():
        raise ValueError(
            f"stale assembled-matrix cache {cache_path}: provenance sidecar "
            f"{sidecar_path.name} missing. Delete the cache or pass --no-cache."
        )
    meta = json.loads(sidecar_path.read_text())
    if meta.get("s6_sha256") != _s6_sha256(S6) or meta.get("liana_dir") != str(
        liana_dir
    ):
        raise ValueError(
            f"stale assembled-matrix cache {cache_path}: S6 set or liana-dir "
            f"changed since it was built. Delete the cache or pass --no-cache."
        )


def _assemble_with_cache(
    *,
    liana_dir: Path,
    subject_ids: list[str],
    S6: tuple[str, ...],
    cache_path: Path,
    use_cache: bool,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Assemble the channel matrix, reading/writing the ungated cache when enabled."""
    if use_cache and cache_path.is_file():
        _validate_cache_provenance(cache_path, S6=S6, liana_dir=liana_dir)
        logger.info("loading assembled channel matrix from cache %s", cache_path)
        return _read_cache(cache_path, subject_ids)
    logger.info("assembling channel matrix from %s", liana_dir)
    Xwide, n_detected, n_used = assemble_channel_matrix(liana_dir, subject_ids, S6)
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _write_cache(
            cache_path, Xwide, n_detected, n_used, S6=S6, liana_dir=liana_dir
        )
        logger.info("wrote assembled-matrix cache -> %s", cache_path)
    return Xwide, n_detected, n_used


def _parse_substrate_pairs(spec: str) -> set[tuple[str, str]] | None:
    """Parse a ``"src>tgt,src>tgt"`` restriction into a set, or ``None`` for ``"all"``."""
    if spec == "all":
        return None
    pairs: set[tuple[str, str]] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ">" not in token:
            raise ValueError(
                f"--substrate-pairs token {token!r} is not 'source>target'"
            )
        s, t = token.split(">", 1)
        pairs.add((s.strip(), t.strip()))
    if not pairs:
        raise ValueError("--substrate-pairs parsed to an empty set")
    return pairs


def _restrict_pairs(
    Xwide: pd.DataFrame,
    n_detected: pd.Series,
    n_used: pd.Series,
    pairs: set[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Keep only channels whose ``(source, target)`` is in ``pairs``."""
    keep = [(c[0], c[1]) in pairs for c in Xwide.columns]
    cols = Xwide.columns[keep]
    return Xwide[cols], n_detected.loc[cols], n_used.loc[cols]


def _apply_cell_gate(
    Xwide: pd.DataFrame,
    counts_df: pd.DataFrame,
    cell_gate: int,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Mask low-cell subject-channel entries and recompute the per-channel counts.

    For each channel ``(s, t, L, R)`` the value is set to NaN for any subject
    whose source OR target raw cell count is below ``cell_gate`` (the low-cell,
    low-reliability CT instances). ``n_used`` then re-counts the non-NaN entries
    and ``n_detected`` re-counts the strictly-positive entries. A detected LIANA
    ``lr_means`` is always > 0 by the ~0.1 min-expression floor, so an entry that
    is gated-out (NaN) or imputed below-floor (0.0) is correctly excluded from the
    ``> 0`` detected recomputation.
    """
    # Coerce to float so NaN masking is always valid (an integer-dtype channel
    # column cannot hold NaN).
    gated = Xwide.astype(float, copy=True)
    for channel in gated.columns:
        s, t = channel[0], channel[1]
        low = (counts_df[s] < cell_gate) | (counts_df[t] < cell_gate)
        low = low.reindex(gated.index).fillna(True).to_numpy()
        col = gated[channel].to_numpy()
        col[low] = np.nan
        gated[channel] = col
    n_used = gated.notna().sum(axis=0)
    n_detected = (gated > 0).sum(axis=0)
    return gated, n_detected, n_used


def _by_direction_rollup(result: pd.DataFrame) -> pd.DataFrame:
    """Per-direction-class counts of tested / significant / protective / sensitizing."""
    rows = []
    for direction_class, grp in result.groupby("direction_class", sort=True):
        tested_mask = ~grp["status"].isin(_UNTESTED_STATUSES)
        sig_mask = grp["q_storey"] < _Q_CUTOFF
        rows.append(
            {
                "direction_class": direction_class,
                "n_tested": int(tested_mask.sum()),
                "n_significant": int(sig_mask.sum()),
                "n_protective": int((sig_mask & (grp["effect_sign"] > 0)).sum()),
                "n_sensitizing": int((sig_mask & (grp["effect_sign"] < 0)).sum()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "direction_class",
            "n_tested",
            "n_significant",
            "n_protective",
            "n_sensitizing",
        ],
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--liana-dir", type=Path, default=_DEFAULT_LIANA,
                   help="Directory of per-subject liana_{sid}.parquet files.")
    p.add_argument("--precomputed-dir", type=Path, default=_DEFAULT_PRECOMPUTED,
                   help="Directory of per-subject R<id>.pt files (cell counts).")
    p.add_argument("--metadata-csv", type=Path, default=_DEFAULT_METADATA,
                   help="ROSMAP metadata CSV (ROSMAP_IndividualID, cogn_global, gpath).")
    p.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT,
                   help="Output directory for the table, rollup, manifest, cache.")
    p.add_argument("--k-detected", type=int, default=30,
                   help="Minimum n_detected for a channel to be tested.")
    p.add_argument("--n-min", type=int, default=50,
                   help="Minimum n_used (regression n) for a channel to be tested.")
    p.add_argument("--n-perm", type=int, default=1000,
                   help="Within-strata permutations per tested channel.")
    p.add_argument("--seed", type=int, default=42,
                   help="Master seed forwarded to each channel's permutation null.")
    p.add_argument("--cell-gate", type=int, default=0,
                   help="Sensitivity gate: NaN out a subject-channel when either "
                        "endpoint's raw cell count is below this. 0 = no gate.")
    p.add_argument("--substrate-pairs", type=str, default="all",
                   help="'all' or a comma list of 'source>target' directed pairs "
                        "to restrict the tested channels to (for a fast run).")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="joblib worker count for the per-channel pool. Default -1.")
    p.add_argument("--no-cache", action="store_true",
                   help="Skip reading/writing the assembled-matrix cache.")
    args = p.parse_args(argv)

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cache = not args.no_cache

    S6 = tuple(_S6_EXCITATORY) + tuple(_S6_INHIBITORY)
    logger.info("=== run_ccc_moderation ===")
    logger.info(
        "EFFECTIVE CONFIG | k_detected=%d n_min=%d n_perm=%d seed=%d cell_gate=%d "
        "substrate_pairs=%s n_jobs=%d cache=%s",
        args.k_detected, args.n_min, args.n_perm, args.seed, args.cell_gate,
        args.substrate_pairs, args.n_jobs, use_cache,
    )

    # 1. Cohort + aligned cogn/gpath.
    subject_ids, cogn, gpath = _load_cohort(
        precomputed_dir=args.precomputed_dir,
        liana_dir=args.liana_dir,
        metadata_csv=args.metadata_csv,
    )

    # 3. Counts + confounds in a single .pt pass (build_confounds is NOT called,
    # it would re-load every .pt). counts_df is also reused by the cell-gate.
    counts_df = load_cell_counts(args.precomputed_dir, subject_ids)
    confounds = counts_to_confounds(counts_df)

    # 4. Assemble the ungated channel matrix (cache reused across primary + gate).
    cache_path = out_dir / "_assembled.parquet"
    Xwide, n_detected, n_used = _assemble_with_cache(
        liana_dir=args.liana_dir,
        subject_ids=subject_ids,
        S6=S6,
        cache_path=cache_path,
        use_cache=use_cache,
    )

    # 5. Optional pair restriction (fast run).
    pairs = _parse_substrate_pairs(args.substrate_pairs)
    if pairs is not None:
        Xwide, n_detected, n_used = _restrict_pairs(Xwide, n_detected, n_used, pairs)
        logger.info(
            "restricted to %d directed pair(s) -> %d channels",
            len(pairs), Xwide.shape[1],
        )

    # 6. Optional cell-gate sensitivity: mask low-cell entries, recompute counts.
    if args.cell_gate > 0:
        Xwide, n_detected, n_used = _apply_cell_gate(Xwide, counts_df, args.cell_gate)
        logger.info("applied cell-gate >= %d cells per endpoint", args.cell_gate)

    n_in_scope = int(Xwide.shape[1])
    logger.info("channels in scope: %d", n_in_scope)

    # 7. Fit every channel (observed model + permutation null + FDR).
    result = fit_all_channels(
        Xwide,
        n_detected,
        n_used,
        cogn,
        gpath,
        confounds,
        k_detected=args.k_detected,
        n_min=args.n_min,
        n_perm=args.n_perm,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )

    tested_mask = ~result["status"].isin(_UNTESTED_STATUSES)
    sig_mask = result["q_storey"] < _Q_CUTOFF
    n_tested = int(tested_mask.sum())
    n_significant = int(sig_mask.sum())
    n_protective = int((sig_mask & (result["effect_sign"] > 0)).sum())
    n_sensitizing = int((sig_mask & (result["effect_sign"] < 0)).sum())
    logger.info(
        "channels: in_scope=%d tested=%d significant=%d (protective=%d, sensitizing=%d)",
        n_in_scope, n_tested, n_significant, n_protective, n_sensitizing,
    )

    # 8. by_direction rollup.
    by_direction = _by_direction_rollup(result)

    # 9. Write outputs + manifest.
    per_channel_path = out_dir / "per_channel.csv"
    by_direction_path = out_dir / "by_direction.csv"
    manifest_path = out_dir / "manifest.json"

    result.to_csv(per_channel_path, index=False)
    logger.info("wrote per_channel.csv: rows=%d -> %s", len(result), per_channel_path)
    by_direction.to_csv(by_direction_path, index=False)
    logger.info(
        "wrote by_direction.csv: rows=%d -> %s", len(by_direction), by_direction_path
    )

    status_breakdown = {
        str(k): int(v) for k, v in result["status"].value_counts().items()
    }
    cohort_ids_sha256 = _sha256_of_text("\n".join(subject_ids))
    manifest = {
        "parameters": {
            "S6": list(S6),
            "k_detected": args.k_detected,
            "n_min": args.n_min,
            "n_perm": args.n_perm,
            "null_G_rule": _NULL_G_RULE,
            "q_cutoff": _Q_CUTOFF,
            "seed": args.seed,
            "cell_gate": args.cell_gate,
            "substrate_pairs": args.substrate_pairs,
        },
        "cohort_n": len(subject_ids),
        "channels": {
            "in_scope": n_in_scope,
            "tested": n_tested,
            "significant": n_significant,
            "protective": n_protective,
            "sensitizing": n_sensitizing,
        },
        "status_breakdown": status_breakdown,
        "provenance": {
            "git_sha": _git_sha(),
            "metadata_csv_sha256": _sha256_of_file(args.metadata_csv),
            "cohort_ids_sha256": cohort_ids_sha256,
            "liana_dir": str(args.liana_dir),
            "precomputed_dir": str(args.precomputed_dir),
            "produced_at": datetime.now(timezone.utc).isoformat(),
        },
        "base_independent": True,
        "base_independent_note": (
            "Reads raw cogn_global + gpath + LIANA + cell counts; uses NO TabPFN "
            "or deep model, so it is unaffected by the tabpfn package version."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("wrote manifest.json -> %s", manifest_path)

    logger.info("DONE in %.2f sec", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
