"""Shared loaders for flat pseudobulk features + cognition targets.

Used by scripts/resdec_mhe/tabpfn/compute_* and downstream resdec_mhe tooling.
Replaces duplicated copies previously in each script. All loaders emit rich
logging (counts of loaded / skipped / total).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from src.data.enriched_features import load_enriched_features, load_pathology
from src.data.tabpfn_input import _load_meta_df, flatten_pseudobulk

logger = logging.getLogger(__name__)


def flat_cache_path(precomputed_dir: Path) -> Path:
    """Where the flat-feature cache for ``precomputed_dir`` lives.

    BESIDE the directory, never inside it: a file inside would be swept up by globs over the tree
    and would change the fingerprint of the very directory it describes.
    """
    precomputed_dir = Path(precomputed_dir)
    return precomputed_dir.parent / f"{precomputed_dir.name}.flatcache.npz"


def _flat_fingerprint(precomputed_dir: Path, subject_ids: Sequence[str]) -> str:
    """Cheap identity of the SOURCE files behind a cache.

    Each subject contributes name, byte size and mtime_ns. Stat-ing 516 files costs well under a
    second against the 18.6 s the cache saves, so verification is effectively free and the cache
    never has to be trusted on its filename alone.
    """
    parts = []
    for sid in subject_ids:
        p = Path(precomputed_dir) / f"{sid}.pt"
        try:
            st = p.stat()
            parts.append(f"{sid}:{st.st_size}:{st.st_mtime_ns}")
        except FileNotFoundError:
            parts.append(f"{sid}:absent")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def build_flat_feature_cache(
    precomputed_dir: Path,
    subject_ids: Iterable[str],
) -> Path:
    """Materialise the flat pseudobulk matrix for ``subject_ids`` into one file.

Motivation, MEASURED 2026-08-13 (and two earlier claims about this were wrong, see below).
    The 516 .pt files have an apparent total of 46.5 GB, and the loader traverses essentially all of
    it (syscall-level rchar 48.16 GB, i.e. amplification 1.0x, each file read once) to produce a
    516 x 148,335 float32 matrix of about 306 MB. Caching that matrix cuts the traversal to 0.31 GB
    and the load from 18.6 s to 0.4 s on a quiet box.

    **Two claims I made and retract.** (1) "10 min 43 s per load": that was measured while both GPUs
    were training and another project saturated the box. Quiet it is 18.6 to 24.3 s. Wall-clock under
    contention is a hypothesis about the machine, not a verdict about the code. (2) "3x read
    amplification": that compared read_bytes against `du -sh`, which reports DISK BLOCKS, not the
    apparent bytes a reader traverses. Against the right denominator the amplification is 1.0x and
    there is no re-read defect.

    What remains true, and is why this exists: 46.5 GB of traversal per call for 306 MB of result,
    repeated once per permutation for a matrix that is identical across permutations, plus acute
    sensitivity to contention (643 s under load against 18.6 s quiet).
    """
    precomputed_dir = Path(precomputed_dir)
    subject_ids = list(subject_ids)
    feats = _load_flat_features_uncached(precomputed_dir, subject_ids)
    present = [s for s in subject_ids if s in feats]
    dest = flat_cache_path(precomputed_dir)
    np.savez(
        dest,
        subject_ids=np.array(present, dtype=object),
        features=np.stack([feats[s] for s in present]) if present else np.zeros((0, 0)),
        fingerprint=_flat_fingerprint(precomputed_dir, present),
    )
    logger.info("build_flat_feature_cache: wrote %d subjects to %s", len(present), dest)
    return dest


def _load_flat_features_uncached(
    precomputed_dir: Path,
    subject_ids: Iterable[str],
) -> dict[str, np.ndarray]:
    """The original per-file path. Kept as the reference implementation and the fallback."""
    subject_ids = list(subject_ids)
    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for sid in subject_ids:
        pt_path = Path(precomputed_dir) / f"{sid}.pt"
        if not pt_path.exists():
            missing.append(sid)
            continue
        pt = torch.load(pt_path, weights_only=False)
        out[sid] = flatten_pseudobulk(pt).numpy()
    logger.info(
        "load_flat_features: %d/%d subjects loaded (%d missing .pt files)",
        len(out), len(subject_ids), len(missing),
    )
    if missing and len(missing) <= 10:
        logger.warning("Missing .pt files: %s", missing)
    elif missing:
        logger.warning(
            "Missing .pt files (showing first 10 of %d): %s",
            len(missing), missing[:10],
        )
    return out


def load_flat_features(
    precomputed_dir: Path,
    subject_ids: Iterable[str],
) -> dict[str, np.ndarray]:
    """Flatten pseudobulk per subject. Returns {subject_id -> [F]} numpy arrays.

    Uses the cache at :func:`flat_cache_path` when one exists AND its fingerprint still matches the
    source ``.pt`` files, otherwise falls back to loading them individually. The cache is therefore
    OPT-IN BY EXISTENCE: a caller that never builds one keeps the original behaviour exactly.

    **The refusal is the important part.** Serving a cache whose sources have changed would feed
    stale features into every downstream number while looking fast and healthy, so the fingerprint
    (name, size, mtime_ns per subject) is re-checked on every load. Stat-ing 516 files costs well
    under a second against the 18.6 s the cache saves on a quiet box, and far more under contention.

    Subjects present in the request but absent from the cache are loaded individually rather than
    dropped: callers intersect on what comes back, so a silent drop would shrink n without saying so.

    Logs: total requested, loaded, missing (by filename). Does NOT error on
    missing files — skips with a warning, so callers can intersect with
    target-available subjects explicitly.
    """
    precomputed_dir = Path(precomputed_dir)
    subject_ids = list(subject_ids)
    cache = flat_cache_path(precomputed_dir)
    if not cache.is_file():
        return _load_flat_features_uncached(precomputed_dir, subject_ids)

    try:
        d = np.load(cache, allow_pickle=True)
        cached_ids = [str(s) for s in d["subject_ids"].tolist()]
        stored_fp = str(d["fingerprint"])
    except Exception as exc:                      # unreadable/corrupt cache is a miss, never a crash
        logger.warning("flat feature cache unreadable (%s); loading from source", exc)
        return _load_flat_features_uncached(precomputed_dir, subject_ids)

    if _flat_fingerprint(precomputed_dir, cached_ids) != stored_fp:
        logger.warning(
            "flat feature cache at %s is STALE (source .pt files changed); loading from source. "
            "Rebuild with build_flat_feature_cache().", cache,
        )
        return _load_flat_features_uncached(precomputed_dir, subject_ids)

    feats = d["features"]
    index = {s: i for i, s in enumerate(cached_ids)}
    out: dict[str, np.ndarray] = {}
    from_source: list[str] = []
    for sid in subject_ids:
        if sid in index:
            out[sid] = feats[index[sid]]
        else:
            from_source.append(sid)
    if from_source:
        out.update(_load_flat_features_uncached(precomputed_dir, from_source))
    logger.info(
        "load_flat_features: %d/%d subjects loaded (%d from cache %s, %d from source)",
        len(out), len(subject_ids), len(out) - len(set(from_source) & set(out)),
        cache.name, len(set(from_source) & set(out)),
    )
    return out


def load_features_by_set(
    precomputed_dir: Path,
    meta_csv: Path,
    subject_ids: Iterable[str],
    feature_set: str,
) -> dict[str, np.ndarray]:
    """Dispatch feature loading on ``feature_set``.

    For ``feature_set="A"`` this returns flat pseudobulk vectors via
    :func:`load_flat_features`. For any other set it loads the enriched vector
    via :func:`src.data.enriched_features.load_enriched_features`, first loading
    pathology vectors when ``feature_set="A+C+E+P+R"`` (the only set that needs
    them).

    Returns ``{subject_id -> np.ndarray}``.
    """
    if feature_set == "A":
        return load_flat_features(precomputed_dir, subject_ids)
    pathology = None
    if feature_set == "A+C+E+P+R":
        pathology = load_pathology(meta_csv, subject_ids)
    return load_enriched_features(
        precomputed_dir, subject_ids, feature_set, pathology=pathology,
    )


def load_targets(
    meta_csv: Path,
    subject_ids: Iterable[str],
    target_col: str = "cogn_global",
    id_col: str = "ROSMAP_IndividualID",
) -> dict[str, float]:
    """Load a numeric target per subject via ROSMAP_IndividualID. NOT `projid`.

    Logs: total requested, found-with-non-null-target, not-in-metadata, null-target.
    """
    subject_ids = list(subject_ids)
    # Use shared cached loader: avoids re-reading the same CSV on every
    # ``load_targets`` call (tabpfn_input._load_meta_df has lru_cache).
    df = _load_meta_df(Path(meta_csv))
    wanted = set(subject_ids)
    df = df[df[id_col].isin(wanted)]

    out: dict[str, float] = {}
    null_target = 0
    for _, r in df.iterrows():
        if pd.isna(r[target_col]):
            null_target += 1
            continue
        out[r[id_col]] = float(r[target_col])

    not_in_meta = len(wanted) - len(df)
    logger.info(
        "load_targets (%s): %d/%d subjects with non-null target "
        "(not_in_meta=%d, null_target=%d)",
        target_col, len(out), len(subject_ids), not_in_meta, null_target,
    )
    return out


def load_base_context_targets(
    cfg,
    meta_csv: Path,
    subject_ids: Iterable[str],
    fold: int,
) -> dict[str, float]:
    """The tabular base context's labels, on the arm's own target.

    The occlusion producers used to name ``cogn_global`` here as a literal. That is right for the
    deployed arm, whose base is fitted on raw cognition, and silently wrong for any arm that declares
    ``data.residualize_against``: the decline-resilience arm's cached base sits on a slope-residual
    scale with sd about 0.15, and a base refitted on cognition reproduced it at Spearman 0.787
    against a 0.999 self-check, with the recomputed base target R2 at -55. Dispatching on the config
    key leaves every arm that does not set it byte-unchanged.
    """
    data_cfg = cfg.data
    rcfg = data_cfg.get("residualize_against") if hasattr(data_cfg, "get") else None
    if rcfg is None:
        return load_targets(meta_csv, subject_ids, target_col="cogn_global")
    subject_ids = list(subject_ids)
    out = load_residualized_targets(
        subject_ids=subject_ids, cache_dir=Path(rcfg.cache_dir), fold_idx=int(fold),
        expected_axes=list(rcfg.axes),
    )
    logger.info(
        "base context target: variant residual from %s fold %d, %d/%d subjects (axes=%d)",
        rcfg.cache_dir, fold, len(out), len(subject_ids), len(list(rcfg.axes)),
    )
    return out


def load_residualized_targets(
    subject_ids: Iterable[str],
    cache_dir: Path,
    fold_idx: int,
    expected_axes: Sequence[str] | None = None,
) -> dict[str, float]:
    """Load fold-specific residualized targets from a cache produced by
    ``scripts/resdec_mhe/cogn_residual/compute_residual_target.py``.

    Returns dict[ROSMAP_IndividualID -> residual_target_float], skipping
    any subject whose stored target is NaN.

    ``expected_axes`` verifies that the cache was built from the axes the caller believes it was,
    against the ``axes`` recorded in the cache's ``summary.json``. Residualization happens only in
    the producer script, driven by its ``--axes`` argument, so without this check a config's declared
    axes are decorative and a config could describe one target while the run consumes another.
    Comparison is order-insensitive, because OLS is invariant to the order of its regressors, but
    duplicate-sensitive, because a repeated axis is a different (collinear) design. Opt-in: callers
    that pass nothing keep the previous behaviour, including on caches with no ``summary.json``.

    Note: the (subject_ids, cache_dir, fold_idx) argument order intentionally
    differs from ``load_targets``'s (meta_csv, subject_ids, ...) — both
    helpers preserve their own back-compat contracts with their existing
    call sites; do not align them speculatively.
    """
    cache_dir = Path(cache_dir)
    npz_path = cache_dir / f"residual_target_fold{fold_idx}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"residual target cache not found at {npz_path}. "
            f"Run scripts/resdec_mhe/cogn_residual/compute_residual_target.py first."
        )
    if expected_axes is not None:
        summary_path = cache_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"cannot verify residualization axes: no summary.json in {cache_dir}. "
                "A cache with no provenance record is exactly the case where the caller's "
                "declared axes go unchecked, so it is refused rather than assumed to agree."
            )
        actual_axes = list(json.loads(summary_path.read_text())["axes"])
        if sorted(actual_axes) != sorted(expected_axes):
            raise ValueError(
                f"residualization axes disagree with {summary_path}: "
                f"caller declares {sorted(expected_axes)}, cache was built from "
                f"{sorted(actual_axes)}. Rebuild the cache with "
                "scripts/resdec_mhe/cogn_residual/compute_residual_target.py, or fix the "
                "declared axes. Loading anyway would train on a target that removes different "
                "pathology than the run reports."
            )
    d = np.load(npz_path, allow_pickle=True)
    sids = d["subject_ids"].tolist()
    target = d["target"].astype(float).tolist()
    full_map = dict(zip(sids, target))
    return {
        sid: full_map[sid] for sid in subject_ids
        if sid in full_map and not np.isnan(full_map[sid])
    }


def load_trajectory_targets(
    subject_ids: Iterable[str],
    cache_dir: Path,
    fold_idx: int,
    expected_axes: Sequence[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load the fold's per-VISIT trajectory target, as ``{subject_id: (lag, target)}``.

    Produced by ``scripts/resdec_mhe/cogn_residual/compute_trajectory_target.py``. Each donor gets
    two float32 arrays of equal length: the visit's lag in years before death, and the visit
    composite minus the pathology-expected line through death.

    ``expected_axes`` is checked against the cache's ``summary.json`` exactly as
    ``load_residualized_targets`` checks it, and for the same reason: residualisation happens only
    in the producer, so without the check a config's declared axes are decorative and a run could
    describe one target while consuming another.

    Donors absent from the cache are absent from the result. Unlike the scalar loader there is no
    NaN row to skip: a donor with no dated visit is refused by the producer rather than written as
    an empty sequence, because an empty sequence is a 0/0 inside the loss.
    """
    cache_dir = Path(cache_dir)
    npz_path = cache_dir / f"trajectory_target_fold{fold_idx}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"trajectory target cache not found at {npz_path}. Run "
            f"scripts/resdec_mhe/cogn_residual/compute_trajectory_target.py first."
        )
    if expected_axes is not None:
        summary_path = cache_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"cannot verify residualization axes: no summary.json in {cache_dir}. A cache "
                "with no provenance record is exactly the case where the caller's declared axes "
                "go unchecked, so it is refused rather than assumed to agree."
            )
        actual_axes = list(json.loads(summary_path.read_text())["axes"])
        if sorted(actual_axes) != sorted(expected_axes):
            raise ValueError(
                f"trajectory residualization axes disagree with {summary_path}: caller declares "
                f"{sorted(expected_axes)}, cache was built from {sorted(actual_axes)}. Loading "
                "anyway would train on a target that removes different pathology than the run "
                "reports."
            )

    d = np.load(npz_path, allow_pickle=True)
    sids = [str(s) for s in d["subject_ids"].tolist()]
    offsets = d["visit_offsets"]
    lag, target = d["visit_lag"], d["visit_target"]
    wanted = set(subject_ids)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i, sid in enumerate(sids):
        if sid not in wanted:
            continue
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi <= lo:
            raise ValueError(
                f"trajectory cache {npz_path} holds zero visits for {sid}. The producer refuses "
                "that case, so a cache carrying it was written by something else."
            )
        out[sid] = (lag[lo:hi].copy(), target[lo:hi].copy())
    return out


def compute_age_stats_from_training(
    meta_csv: Path,
    train_subject_ids: Iterable[str],
) -> tuple[float, float]:
    """Compute (mean, std) of age_death over training subjects only (per-fold).

    Used by FiLM metadata loader for per-fold z-scoring (avoids val-set leakage).
    """
    # Use shared cached loader so age stats computation does not re-read
    # the same CSV when the rest of the pipeline already loaded it.
    df = _load_meta_df(Path(meta_csv))
    wanted = set(train_subject_ids)
    df = df[df["ROSMAP_IndividualID"].isin(wanted)]
    ages = df["age_death"].dropna().values
    if len(ages) == 0:
        raise ValueError(
            "No non-null age_death values for given training subjects"
        )
    mean, std = float(np.mean(ages)), float(np.std(ages))
    logger.info(
        "age stats (train subjects): mean=%.4f, std=%.4f (n=%d)",
        mean, std, len(ages),
    )
    return mean, std
