"""Driver for the directed CCC-moderation analysis (idea 4).

Loads the per-subject LIANA ligand-receptor scores and cell counts for one
cohort, assembles the subject-by-channel ``lr_means`` matrix under the
impute-weak rule, and fits the confound-adjusted OLS-HC3 moderation model plus a
composition-matched permutation null for every directed substrate channel
(:func:`src.analysis.cohort_inference.ccc_moderation.fit_all_channels`). Writes
the per-channel result table, a by-direction-class rollup, and a run manifest
under the cohort's out-dir (ROSMAP: ``outputs/canonical/ccc_moderation/``).

The estimand per channel is the interaction coefficient ``beta_int`` in
``cognition ~ pathology * CCC_score + composition/size confounds``, a signed,
ranked ASSOCIATION (a contribution-ranking of channels that MODERATE the
pathology-to-cognition slope), never evidence of physiological signaling or
necessity. LIANA scores are pseudobulk expression products.

This analysis reads the raw cognition outcome + the pathology moderator + LIANA +
cell counts and uses NO TabPFN or deep model, so it is base-independent
(unaffected by the tabpfn package version).

Cohorts
-------
``--cohort rosmap`` (default) is the deployed path: the ``R<id>.pt`` stems of
``data/precomputed`` joined to ROSMAP's ``cogn_global`` outcome and ``gpath``
pathology moderator from ``data/metadata_ROSMAP/metadata.csv``.

``--cohort seaad`` requires ``--region`` and swaps the input SOURCES for that
region's SEA-AD substrate: the region's LIANA directory
(``data/liana_cache/seaad_<REGION>``), the region's pseudobulk ``.pt`` directory
for the cell counts, the region donor ROSTER from the cohort adapter, the PRIMARY
SEA-AD cognition outcome (the harmonized last-visit composite) and the ONE global
pathology construct SEA-AD carries (the harmonized neuropath gpath-mirror
composite). The moderation model is unchanged: it takes one cognition outcome and
one pathology moderator on either cohort, so the estimand keeps its shape and
only the CONSTRUCTS behind it differ. Both construct names are recorded in the
manifest so a reader knows which quantity a result is on.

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
    # one SEA-AD region:
    PYTHONPATH=$PWD uv run python \
        scripts/resdec_mhe/resilience_ops/run_ccc_moderation.py \
        --cohort seaad --region MTG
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
import logging
import math  # noqa: E402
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
from src.analysis.whole_model.batch_provider import (  # noqa: E402
    DEFAULT_LIANA_ROOT,
    DEFAULT_PSEUDOBULK_ROOT,
    seaad_region_roster,
)
from src.analysis.whole_model.inputs import SEAAD_REGIONS  # noqa: E402
from src.analysis.whole_model.method_registry import SEAAD_COHORT_ROOT  # noqa: E402
from src.data.cohorts.seaad import SeaadCohort  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("run_ccc_moderation")

_DEFAULT_LIANA = _ROOT / "data/liana_cache/rosmap"
_DEFAULT_PRECOMPUTED = _ROOT / "data/precomputed"
_DEFAULT_METADATA = _ROOT / "data/metadata_ROSMAP/metadata.csv"
_DEFAULT_OUT = _ROOT / "outputs/canonical/ccc_moderation"

# ROSMAP metadata schema: the join key, the cognition outcome and the pathology
# moderator, all three read from one CSV.
_ROSMAP_ID_COL = "ROSMAP_IndividualID"
_ROSMAP_OUTCOME = "cogn_global"
_ROSMAP_PATHOLOGY = "gpath"

# SEA-AD substrate. The donor roster, the outcome and the pathology moderator come
# from the cohort adapter rather than from a CSV, because SEA-AD's constructs are
# assembled from four workbooks and the adapter owns that assembly.
_SEAAD_COHORT_CONFIG = _ROOT / "configs/cohorts/seaad.yaml"
# A sibling of the SEA-AD interpretability tree rather than inside it, mirroring the
# ROSMAP layout where ccc_moderation is a sibling of interpretability.
_SEAAD_OUT_ROOT = _ROOT / SEAAD_COHORT_ROOT / "ccc_moderation"
# The PRIMARY SEA-AD cognition outcome and the ONE global pathology construct
# SEA-AD carries. The moderation model takes a single pathology moderator on either
# cohort, so its design matrix is cohort-invariant and only the construct differs:
# ROSMAP's gpath is a silver-stain-count composite, SEA-AD's is the harmonized
# neuropath gpath-mirror composite.
_SEAAD_OUTCOME = "harmonized_composite"
_SEAAD_PATHOLOGY = "neuropath_gpath_mirror"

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


def _rosmap_cohort_sources(
    *, precomputed_dir: Path, metadata_csv: Path
) -> tuple[list[str], pd.Series, pd.Series]:
    """ROSMAP candidate ids plus the outcome and pathology series keyed by id.

    The candidates are the sorted ``R<id>.pt`` stems (ignoring ``gene_names.npy``
    and any non-``R*.pt`` file). Both series are keyed by ``ROSMAP_IndividualID``.

    Raises
    ------
    ValueError
        If a required metadata column is absent, or if an id is duplicated, which
        would make the cohort join ambiguous.
    """
    pt_ids = sorted(p.stem for p in precomputed_dir.glob("R*.pt"))
    logger.info("precomputed: %d R*.pt subjects in %s", len(pt_ids), precomputed_dir)

    meta = pd.read_csv(metadata_csv)
    for col in (_ROSMAP_ID_COL, _ROSMAP_OUTCOME, _ROSMAP_PATHOLOGY):
        if col not in meta.columns:
            raise ValueError(f"metadata.csv missing required column '{col}'")
    _ids = meta[_ROSMAP_ID_COL].astype(str)
    n_dup = int(_ids.duplicated().sum())
    if n_dup:
        raise ValueError(
            f"metadata.csv has {n_dup} duplicate {_ROSMAP_ID_COL} value(s); "
            f"the cohort join would be ambiguous"
        )
    meta = meta.set_index(_ids)
    return pt_ids, meta[_ROSMAP_OUTCOME], meta[_ROSMAP_PATHOLOGY]


def _seaad_cohort_sources(
    *,
    region: str,
    precomputed_dir: Path,
    config_path: Path,
    outcome_name: str = _SEAAD_OUTCOME,
) -> tuple[list[str], pd.Series, pd.Series]:
    """One SEA-AD region's donor roster plus its outcome and pathology series.

    The candidates are the region's full donor ROSTER from the cohort adapter,
    which is the row order every other SEA-AD producer aligns on. The outcome is
    the primary SEA-AD cognition construct and the pathology is the one global
    construct SEA-AD carries, both taken from the adapter rather than rebuilt.

    Raises
    ------
    ValueError
        If ``precomputed_dir`` is not the pseudobulk directory the adapter read the
        roster from. The cell counts and the roster would then be drawn from two
        different donor sets, and ``load_cell_counts`` only notices that when the
        counts directory is a strict subset.
    """
    cohort = SeaadCohort.from_config(config_path, region=region)
    roster_dir = Path(cohort.provenance.source_paths["pseudobulk"])
    if roster_dir != Path(precomputed_dir):
        raise ValueError(
            f"--precomputed-dir {precomputed_dir} is not region {region}'s "
            f"pseudobulk directory {roster_dir}, which the cohort adapter read the "
            "donor roster from; the cell counts and the roster would describe "
            "different donor sets."
        )
    roster = seaad_region_roster(cohort)
    logger.info(
        "seaad %s roster: %d donors in %s", region, len(roster), precomputed_dir
    )
    return (
        roster,
        cohort.outcome(outcome_name),
        cohort.pathology(_SEAAD_PATHOLOGY),
    )


def _join_cohort(
    *,
    candidate_ids: list[str],
    outcome_by_id: pd.Series,
    pathology_by_id: pd.Series,
    liana_dir: Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Keep the candidates with a LIANA parquet and both per-subject values.

    Cohort-invariant: each cohort's source function supplies the candidate ids in
    analysis order plus the two per-subject series keyed by id, and the inclusion
    rule is the same on both. A subject with no ``liana_{sid}.parquet``, or with a
    missing outcome or pathology value, is dropped (the design expects none of the
    latter).
    """
    with_liana = [
        sid for sid in candidate_ids if (liana_dir / f"liana_{sid}.parquet").is_file()
    ]
    n_no_liana = len(candidate_ids) - len(with_liana)
    if n_no_liana:
        logger.info("dropped %d subject(s) lacking a LIANA parquet", n_no_liana)

    subject_ids: list[str] = []
    cogn_vals: list[float] = []
    gpath_vals: list[float] = []
    n_no_meta = 0
    for sid in with_liana:
        if sid not in outcome_by_id.index:
            n_no_meta += 1
            continue
        c = outcome_by_id.loc[sid]
        g = pathology_by_id.loc[sid]
        if pd.isna(c) or pd.isna(g):
            n_no_meta += 1
            continue
        subject_ids.append(sid)
        cogn_vals.append(float(c))
        gpath_vals.append(float(g))
    if n_no_meta:
        logger.info(
            "dropped %d subject(s) missing the outcome or the pathology moderator",
            n_no_meta,
        )

    cogn = np.asarray(cogn_vals, dtype=float)
    gpath = np.asarray(gpath_vals, dtype=float)
    logger.info("final cohort n=%d", len(subject_ids))
    return subject_ids, cogn, gpath


def _load_cohort(
    *,
    cohort: str,
    region: str | None,
    precomputed_dir: Path,
    liana_dir: Path,
    metadata_csv: Path | None,
    seaad_outcome: str = _SEAAD_OUTCOME,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build the analysis cohort and its aligned outcome / pathology arrays.

    Dispatches on ``cohort`` for the SOURCES only: which ids are candidates and
    where the two per-subject constructs come from. The inclusion rule and the
    array assembly are shared, so the two arms cannot drift apart.
    """
    if cohort == "seaad":
        candidate_ids, outcome_by_id, pathology_by_id = _seaad_cohort_sources(
            region=region,
            precomputed_dir=precomputed_dir,
            config_path=_SEAAD_COHORT_CONFIG,
            outcome_name=seaad_outcome,
        )
    else:
        candidate_ids, outcome_by_id, pathology_by_id = _rosmap_cohort_sources(
            precomputed_dir=precomputed_dir, metadata_csv=metadata_csv
        )
    return _join_cohort(
        candidate_ids=candidate_ids,
        outcome_by_id=outcome_by_id,
        pathology_by_id=pathology_by_id,
        liana_dir=liana_dir,
    )


def _s6_sha256(S6: tuple[str, ...]) -> str:
    """Order-invariant SHA-256 of the substrate set, for cache provenance."""
    return _sha256_of_text("\n".join(sorted(S6)))


def _cache_sidecar_fields(
    *, S6: tuple[str, ...], liana_dir: Path, cohort: str, region: str | None
) -> dict[str, str | None]:
    """The identity a cached assembly must match to be reusable.

    One definition serving both the writer and the reader, so the two cannot
    disagree about which fields identify a cache.
    """
    return {
        "s6_sha256": _s6_sha256(S6),
        "liana_dir": str(liana_dir),
        "cohort": cohort,
        "region": region,
    }


def _write_cache(
    path: Path,
    Xwide: pd.DataFrame,
    n_detected: pd.Series,
    n_used: pd.Series,
    *,
    S6: tuple[str, ...],
    liana_dir: Path,
    cohort: str,
    region: str | None,
) -> None:
    """Persist the ungated assemble output to a flat parquet (transpose form).

    A MultiIndex-column frame plus two Series do not round-trip through parquet,
    so store ``Xwide.T`` (channel-MultiIndex rows, subject columns) with the two
    per-channel count columns appended, then reset the index to plain columns. A
    provenance sidecar JSON (``{stem}.meta.json``) records the S6-set hash, the
    liana-dir and the cohort/region identity so a cache built for a different
    substrate set, input directory, cohort or region is not silently served on a
    later run.
    """
    cache = Xwide.T.copy()
    cache[_CACHE_N_DETECTED] = n_detected
    cache[_CACHE_N_USED] = n_used
    cache.reset_index().to_parquet(path, index=False)
    sidecar = _cache_sidecar_fields(
        S6=S6, liana_dir=liana_dir, cohort=cohort, region=region
    )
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
    cache_path: Path,
    *,
    S6: tuple[str, ...],
    liana_dir: Path,
    cohort: str,
    region: str | None,
) -> None:
    """Reject a cache built for a different S6 set, liana-dir, cohort or region.

    The cache parquet is keyed only by its filename, so a cache assembled under any
    other identity would otherwise be served silently, and on the SEA-AD arm that
    means one region's channel matrix scored under another region's name. The
    ``{stem}.meta.json`` sidecar carries that identity; a missing or mismatching
    sidecar is a stale cache. The message names every field that disagrees, since a
    stale cache usually differs in one of them and the fix depends on which.
    """
    sidecar_path = cache_path.with_suffix(".meta.json")
    if not sidecar_path.is_file():
        raise ValueError(
            f"stale assembled-matrix cache {cache_path}: provenance sidecar "
            f"{sidecar_path.name} missing. Delete the cache or pass --no-cache."
        )
    meta = json.loads(sidecar_path.read_text())
    expected = _cache_sidecar_fields(
        S6=S6, liana_dir=liana_dir, cohort=cohort, region=region
    )
    mismatched = [
        f"{key}={meta.get(key)!r} in the cache, expected {value!r}"
        for key, value in expected.items()
        if meta.get(key) != value
    ]
    if mismatched:
        raise ValueError(
            f"stale assembled-matrix cache {cache_path}: "
            + "; ".join(mismatched)
            + ". Delete the cache or pass --no-cache."
        )


def _assemble_with_cache(
    *,
    liana_dir: Path,
    subject_ids: list[str],
    S6: tuple[str, ...],
    cache_path: Path,
    use_cache: bool,
    cohort: str,
    region: str | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Assemble the channel matrix, reading/writing the ungated cache when enabled."""
    if use_cache and cache_path.is_file():
        _validate_cache_provenance(
            cache_path, S6=S6, liana_dir=liana_dir, cohort=cohort, region=region
        )
        logger.info("loading assembled channel matrix from cache %s", cache_path)
        return _read_cache(cache_path, subject_ids)
    logger.info("assembling channel matrix from %s", liana_dir)
    Xwide, n_detected, n_used = assemble_channel_matrix(liana_dir, subject_ids, S6)
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _write_cache(
            cache_path,
            Xwide,
            n_detected,
            n_used,
            S6=S6,
            liana_dir=liana_dir,
            cohort=cohort,
            region=region,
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


def _resolve_cohort_paths(args: argparse.Namespace) -> None:
    """Fill the input / output paths IN PLACE for ``args.cohort``.

    An explicitly passed flag always wins on either cohort. Only the untouched
    ``None`` defaults are resolved here, which is what lets one flag override a
    single SEA-AD path without reverting the others to ROSMAP's, and it is why the
    paths carry no argparse default: a concrete default there would pin one
    cohort's path onto the other, and on ``--out-dir`` that means a SEA-AD region's
    channels written into the canonical ROSMAP tree.

    ``--region`` is ignored on the rosmap arm, which has no region.

    Raises
    ------
    ValueError
        If ``--cohort seaad`` was passed without ``--region``, or with a region
        outside the SEA-AD roster. A mistyped region would otherwise resolve to a
        directory that does not exist and fail as a bare loader error.
    """
    if args.cohort == "seaad":
        if args.region is None:
            raise ValueError(
                "--region is required when --cohort=seaad (the SEA-AD region to "
                f"score, one of {', '.join(SEAAD_REGIONS)}); got --region=None."
            )
        if args.region not in SEAAD_REGIONS:
            raise ValueError(
                f"unknown SEA-AD region {args.region!r}; expected one of "
                f"{', '.join(SEAAD_REGIONS)}."
            )
        defaults = {
            "liana_dir": DEFAULT_LIANA_ROOT / f"seaad_{args.region}",
            "precomputed_dir": DEFAULT_PSEUDOBULK_ROOT / args.region,
            "out_dir": _SEAAD_OUT_ROOT / args.region,
            # Unused on the seaad arm, left None so no ROSMAP path leaks in.
            "metadata_csv": None,
        }
    else:
        defaults = {
            "liana_dir": _DEFAULT_LIANA,
            "precomputed_dir": _DEFAULT_PRECOMPUTED,
            "out_dir": _DEFAULT_OUT,
            "metadata_csv": _DEFAULT_METADATA,
        }
    for name, value in defaults.items():
        if value is not None and getattr(args, name) is None:
            setattr(args, name, value)


def _resolve_k_detected(args, cohort_n: int) -> int:
    """The effective detection gate: the fraction when given, else the absolute count.

    Kept as one function so the value that GATES the run and the value STAMPED in the
    manifest cannot diverge; computing it twice at two call sites is how a manifest ends
    up describing a run that did not happen.
    """
    if getattr(args, "k_detected_frac", None) is None:
        return int(args.k_detected)
    frac = float(args.k_detected_frac)
    if not 0.0 < frac <= 1.0:
        raise ValueError(
            f"--k-detected-frac must lie in (0, 1]; got {frac}. It is a FRACTION of the "
            "cohort, not a count; pass --k-detected for an absolute threshold."
        )
    return int(math.ceil(frac * int(cohort_n)))


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Split out of ``main`` so the cohort-dependent path defaults can be exercised
    through the REAL parser. Every path argument defaults to ``None`` here and is
    resolved by :func:`_resolve_cohort_paths`.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cohort", choices=["rosmap", "seaad"], default="rosmap",
                   help="Cohort to analyse. 'rosmap' (default) is the deployed "
                        "path. 'seaad' (requires --region) swaps the LIANA "
                        "directory, the cell-count directory, the donor roster, the "
                        "cognition outcome, the pathology moderator and the "
                        "out-dir for that region's SEA-AD substrate.")
    p.add_argument("--region", default=None,
                   help="SEA-AD region (e.g. DFC/MTG/LEC). Required when "
                        "--cohort=seaad; ignored for --cohort=rosmap.")
    p.add_argument("--liana-dir", type=Path, default=None,
                   help="Directory of per-subject liana_{sid}.parquet files. "
                        "Defaults to the cohort's LIANA directory.")
    p.add_argument("--precomputed-dir", type=Path, default=None,
                   help="Directory of per-subject {sid}.pt files (cell counts). "
                        "Defaults to the cohort's tensor directory.")
    p.add_argument("--metadata-csv", type=Path, default=None,
                   help="ROSMAP metadata CSV (ROSMAP_IndividualID, cogn_global, "
                        "gpath). Unused on --cohort=seaad, whose constructs come "
                        "from the cohort adapter.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output directory for the table, rollup, manifest, cache. "
                        "Defaults to the cohort's (and region's) own directory.")
    p.add_argument("--k-detected", type=int, default=30,
                   help="Minimum n_detected for a channel to be tested (ABSOLUTE count).")
    p.add_argument(
        "--k-detected-frac", type=float, default=None,
        help=(
            "Minimum n_detected as a FRACTION of the cohort, resolved to "
            "ceil(frac * cohort_n) at run time. Overrides --k-detected when given. "
            "EXISTS BECAUSE THE ABSOLUTE COUNT MEANS OPPOSITE THINGS ACROSS COHORTS: 30 "
            # argparse expands %-specifiers in help text, so a literal percent must be
            # doubled: "5.8% u" was read as a %u format and crashed --help outright.
            "of ROSMAP's 516 donors is 5.8%% ubiquity, while 30 of a 40-donor SEA-AD "
            "region is 75%%, so the same flag is a permissive gate on one cohort and a "
            "severe one on the other, and the severe side is where the tested set gets "
            "most concentrated onto the shared donor factor. Default None keeps the "
            "absolute count, so no deployed run changes: selecting on a fraction changes "
            "WHICH channels are tested and therefore the result, which is a scoping "
            "decision rather than a bug fix."
        ),
    )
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
    p.add_argument(
        "--gpath-squared", action="store_true",
        help=(
            "Append a gpath**2 confound column (11-column design). The deployed "
            "permutation null is non-uniform because curvature in the "
            "cognition-pathology relationship stays in the residual of a design linear "
            "in gpath, which is why the SEA-AD CCC replication is uninterpretable "
            "(EXP-092). OFF by default: the registered ROSMAP result (EXP-070) is the "
            "linear specification, so this is a COMPANION arm to report beside it, not "
            "a replacement. Give it its own --out-dir."
        ),
    )
    p.add_argument(
        "--permute-outcome", type=int, default=None, metavar="SEED",
        help=(
            "CALIBRATION ONLY. Permute the outcome (cognition) across subjects with this "
            "seed before fitting, producing a genuine-null replicate: every real "
            "relationship the outcome has is destroyed while the design, confounds, "
            "channel scores and tested set are untouched. Used to measure whether the "
            "observed p-vector's departure from uniform exceeds what a CORRECT null "
            "produces at the same n under the same channel dependence (D226/EXP-107). "
            "A run with this set is NOT a result; give it its own --out-dir."
        ),
    )
    # Mirrors the --outcomes / --seaad-outcome seams on the replication and pooling
    # drivers. Defaulted, never required: changing the default would retroactively alter
    # what every ccc_moderation artifact already on disk means.
    p.add_argument("--seaad-outcome", default=_SEAAD_OUTCOME,
                   help=f"SEA-AD cognition construct (default: {_SEAAD_OUTCOME}).")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="joblib worker count for the per-channel pool. Default -1.")
    p.add_argument("--no-cache", action="store_true",
                   help="Skip reading/writing the assembled-matrix cache.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _resolve_cohort_paths(args)

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cache = not args.no_cache
    # The rosmap arm has no region, so a stray --region never reaches an artifact.
    region = args.region if args.cohort == "seaad" else None
    outcome_construct = (
        args.seaad_outcome if args.cohort == "seaad" else _ROSMAP_OUTCOME
    )
    pathology_construct = (
        _SEAAD_PATHOLOGY if args.cohort == "seaad" else _ROSMAP_PATHOLOGY
    )

    S6 = tuple(_S6_EXCITATORY) + tuple(_S6_INHIBITORY)
    logger.info("=== run_ccc_moderation ===")
    logger.info(
        "EFFECTIVE CONFIG | k_detected=%d n_min=%d n_perm=%d seed=%d cell_gate=%d "
        "substrate_pairs=%s n_jobs=%d cache=%s",
        args.k_detected, args.n_min, args.n_perm, args.seed, args.cell_gate,
        args.substrate_pairs, args.n_jobs, use_cache,
    )
    logger.info(
        "COHORT | cohort=%s region=%s outcome=%s pathology_moderator=%s",
        args.cohort, region, outcome_construct, pathology_construct,
    )

    # 1. Cohort + aligned outcome / pathology-moderator arrays.
    subject_ids, cogn, gpath = _load_cohort(
        cohort=args.cohort,
        region=region,
        precomputed_dir=args.precomputed_dir,
        liana_dir=args.liana_dir,
        metadata_csv=args.metadata_csv,
        seaad_outcome=args.seaad_outcome,
    )

    # 2b. CALIBRATION arm: permute the outcome to build a genuine null.
    #
    # Destroys every real relationship cognition has, while leaving the design, the
    # confounds, the channel scores and the tested SET exactly as they are. It exists
    # because four mechanism-level fixes were built for this analysis's "non-uniform
    # null" before anyone asked whether the observed deviation EXCEEDS what a correct
    # null produces on the same n under the same channel dependence (D226). At n=400 it
    # did not. Settling it at full scale needs replicates over all 10542 channels, and
    # this flag is how each replicate is produced. NEVER use it for a reported result.
    if args.permute_outcome is not None:
        cogn = np.random.default_rng(args.permute_outcome).permutation(
            np.asarray(cogn, dtype=float)
        )
        logger.info(
            "CALIBRATION ARM: cognition PERMUTED with seed %d. This is a NULL replicate, "
            "not a result.", args.permute_outcome,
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
        cohort=args.cohort,
        region=region,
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
        k_detected=_resolve_k_detected(args, len(subject_ids)),
        n_min=args.n_min,
        n_perm=args.n_perm,
        n_jobs=args.n_jobs,
        seed=args.seed,
        gpath_squared=args.gpath_squared,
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
            "k_detected": _resolve_k_detected(args, len(subject_ids)),
            "k_detected_arg": args.k_detected,
            "k_detected_frac": args.k_detected_frac,
            "n_min": args.n_min,
            "n_perm": args.n_perm,
            "null_G_rule": _NULL_G_RULE,
            "q_cutoff": _Q_CUTOFF,
            "seed": args.seed,
            "cell_gate": args.cell_gate,
            "substrate_pairs": args.substrate_pairs,
            "gpath_squared": bool(args.gpath_squared),
            # Present and non-null ONLY on a calibration replicate. A replicate writes a
            # per_channel.csv structurally identical to a result, so the artifact has to
            # carry the fact itself rather than relying on its directory name.
            "permute_outcome_seed": args.permute_outcome,
        },
        "is_null_replicate": args.permute_outcome is not None,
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
            "metadata_csv_sha256": (
                _sha256_of_file(args.metadata_csv)
                if args.metadata_csv is not None
                else None
            ),
            "cohort_ids_sha256": cohort_ids_sha256,
            "liana_dir": str(args.liana_dir),
            "precomputed_dir": str(args.precomputed_dir),
            "produced_at": datetime.now(timezone.utc).isoformat(),
            "cohort": args.cohort,
            "region": region,
            "outcome_construct": outcome_construct,
            "pathology_moderator_construct": pathology_construct,
            "seaad_cohort_config": (
                str(_SEAAD_COHORT_CONFIG) if args.cohort == "seaad" else None
            ),
        },
        "base_independent": True,
        # Names the constructs actually read, so the note is true on either cohort.
        "base_independent_note": (
            f"Reads raw {outcome_construct} + {pathology_construct} + LIANA + cell "
            "counts; uses NO TabPFN or deep model, so it is unaffected by the "
            "tabpfn package version."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("wrote manifest.json -> %s", manifest_path)

    logger.info("DONE in %.2f sec", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
