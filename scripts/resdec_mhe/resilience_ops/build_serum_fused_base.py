"""Fit the tabular base on the fold's tissue features PLUS the ante-mortem signature, in the schema
the full-stack driver reads.

WHY THIS EXISTS. The ante-mortem work sits beside the model as its own regressions. The deployed
composite is `base + encoder_residual`, where the base is TabPFN fitted on the fold's top-2000 tissue
features, and TabPFN carries missing values natively. So the ante-mortem columns can enter the base
itself for the donors who have them, and the model becomes one estimator over both compartments
instead of two estimators reported next to each other.

TWO SIGNATURE FILES ARE READ, and which one is passed decides how much of the cohort is covered. The
single-platform file is the serum metabolome over 253 of 516 donors. The multi-assay file is five
platforms (metabolon, baker, leiden, somascan, monocyte) at 8 components each plus one missingness
bit per platform, covering 346 of 516 on the union. Its metabolome slice reproduces the serum file
exactly on the donors carrying it, so the wider file is the same instrument widened and not a
different measurement.

THE BLOCK IS ALREADY PER-FOLD AND TRAINING-ONLY, so appending fold f's block to fold f's context
leaks nothing. The producers under `scripts/connection/modalities/` take the QC, the PCA and the
component standardisation from the fold's TRAINING donors on each platform, and project the held-out
donors through them.

AN UNCOVERED COMPONENT IS NaN, NEVER A ZERO. The single-platform file stores an uncovered donor as
zeros, and zero is the training MEAN of a standardised component, so passing its stored row through
unchanged would impute every one of those donors at the cohort centre rather than mark them missing.
The multi-assay file writes NaN itself, and this producer checks that it did rather than assuming.

NOTHING ELSE IS RE-IMPLEMENTED. The feature loader, the top-K cache reader with its provenance guard,
the subject filter, the regressor construction and the sigma extraction are the deployed objects,
imported from `compute_outer` / `compute_oof` / `_helpers`. The only difference between this base and
the deployed one is the appended columns, which is what makes the two directly pairable.

THE 2000-FEATURE CHECK IS OFF BY CONSTRUCTION, and that does not confound the comparison. 2000 tissue
columns plus the signature exceed TabPFN-2.6's `MAX_NUMBER_OF_FEATURES` of 2000, so the fit cannot
run with the check on. Under tabpfn 8.0.8 the flag is consumed at exactly one place,
`tabpfn.validation._validate_num_samples_and_features`, where it gates a raise, plus the CPU
sample-count guard which 412 context donors never trip. It reaches no part of the forward pass, so
the deployed 2000-column base remains a valid paired comparator.

THE CONTROL THE HEADLINE NUMBER NEEDS IS `--shuffle-serum`. Donors whose ante-mortem columns are
entirely NaN gain as much as the donors carrying real values, which is what widening an in-context
design does to every query donor at once. The shuffled arm permutes each platform's rows among the
donors THAT platform covers, holding the column count, every donor's own coverage pattern and every
platform's per-column marginals, and destroying only the donor-to-row pairing. `fused minus shuffled`
is then the part of the movement that is ante-mortem CONTENT, and
`scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py` reads the three arms together.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py --device cpu \
         --serum-npz outputs/canonical/multiassay_signature_per_fold.npz \
         --out-dir outputs/canonical/multiassay_fused_base/raw \
         --report outputs/canonical/multiassay_fused_base.json
     ... and again with --shuffle-serum and the _shuffled destinations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import r2_score

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    build_regressor,
    filter_usable_subjects,
    outer_output_filename,
    predict_with_sigma,
    resolve_tabpfn_cache_dir,
    top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.analysis.tabpfn_preprocessing import apply_zscore_train_only  # noqa: E402
from src.data.enriched_features import FEATURE_SETS  # noqa: E402
from src.data.feature_loaders import load_features_by_set, load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_SERUM_NPZ = _ROOT / "outputs/canonical/serum_signature_per_fold.npz"
# The full-stack driver reads `<base-dir>/raw/tabpfn_outer_fold{f}.npz`, so the npz go in a `raw`
# leaf and the directory above it is what a caller passes to `--base-dir`.
DEFAULT_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base/raw"
DEFAULT_REPORT = _ROOT / "outputs/canonical/serum_fused_base.json"
# The shuffled control writes to its own tree. Sharing the real arm's default would let a control
# run silently overwrite the arm it exists to be compared against.
DEFAULT_SHUFFLED_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base_shuffled/raw"
DEFAULT_SHUFFLED_REPORT = _ROOT / "outputs/canonical/serum_fused_base_shuffled.json"
DEFAULT_SCRAMBLED_OUT_DIR = _ROOT / "outputs/canonical/serum_fused_base_scrambled/raw"
DEFAULT_SCRAMBLED_REPORT = _ROOT / "outputs/canonical/serum_fused_base_scrambled.json"
SHUFFLE_SEED_RULE = (
    "numpy default_rng(seed XOR int.from_bytes(sha256('shuffle-serum|fold{f}|{block}')[:4]))"
)


def load_serum_signature(path: Path) -> dict:
    """Read a per-fold signature file, whichever of the two schemas it uses, and index it by donor.

    Two files are in circulation and both are read here rather than forcing a caller to know which
    one it holds. The single-platform serum file carries ``has_serum`` [F, D] and stores an absent
    donor's components as ZEROS. The multi-assay file carries ``has_platform`` [F, D, P] plus
    ``has_any`` [F, D], writes absent components as NaN, and appends one missingness bit per
    platform to the block. The multi-assay file's metabolome slice reproduces the serum file exactly
    on the donors who carry it, so this is one instrument at two widths.

    Returns a normalised view: ``signature`` [F, D, C], ``has_any`` [F, D], ``has_platform``
    [F, D, P], ``platforms``, ``component_slices`` (one (start, stop) per platform, the missingness
    bits excluded), ``absent_is_nan`` and ``pos``.
    """
    d = np.load(path, allow_pickle=True)
    donors = [str(s) for s in d["subject_ids"]]
    pos = {donor: i for i, donor in enumerate(donors)}
    keys = set(d.keys())
    if "has_platform" in keys:
        slices = [(int(a), int(b)) for a, b in d["component_slices"]]
        return {
            "signature": d["signature"], "has_any": d["has_any"],
            "has_platform": d["has_platform"],
            "platforms": [str(p) for p in d["platforms"]],
            "component_slices": slices,
            # The bits are written as 0.0/1.0 and are never permuted: they encode the missingness
            # pattern, which is exactly what the shuffled control has to hold fixed.
            "bit_index": [int(b) for b in d["bit_index"]],
            "absent_is_nan": bool(d["absent_is_nan"]), "pos": pos, "path": str(path),
        }
    has = d["has_serum"]
    k = int(d["k"])
    return {
        "signature": d["signature"], "has_any": has,
        "has_platform": has[:, :, None],
        "platforms": ["metabolon"], "component_slices": [(0, k)], "bit_index": [],
        # The serum file stores an absent donor as zeros, and zero is the training mean of a
        # standardised component, so the block builder has to put the NaN back.
        "absent_is_nan": False, "pos": pos, "path": str(path),
    }


def serum_block(
    subject_ids: list[str],
    serum: dict,
    fold_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``[n, C]`` ante-mortem block and the mask of who carries at least one assay.

    An uncovered component is NaN, which TabPFN reads as missing. On the single-platform file that
    takes work: it stores an uncovered donor as ZEROS, and zero is the training mean of a
    standardised component, so writing the stored row through would impute that donor at the cohort
    centre. The multi-assay file already writes NaN, and this checks that it did rather than
    assuming it.

    A donor absent from the signature roster raises rather than being silently marked missing, since
    a roster that does not cover the model cohort is a stale file and not an absent blood draw.
    """
    missing_from_roster = [s for s in subject_ids if s not in serum["pos"]]
    if missing_from_roster:
        raise KeyError(
            f"{len(missing_from_roster)} donor(s) are not in the serum signature roster, e.g. "
            f"{missing_from_roster[:5]}. The roster must cover the model cohort; rebuild it against "
            "the current splits with the producer under scripts/connection/modalities/."
        )
    rows = np.array([serum["pos"][s] for s in subject_ids])
    has = np.asarray(serum["has_any"][fold_idx][rows], dtype=bool)
    block = np.asarray(serum["signature"][fold_idx][rows], dtype=np.float32).copy()
    if not serum["absent_is_nan"]:
        # Single-platform file: an uncovered donor is stored as zeros and has to be marked missing.
        block[~has] = np.nan
    elif serum["bit_index"]:
        # Multi-platform file: the components are already NaN where a platform is absent, and the
        # missingness bits are finite by construction. Checking both is how a silently rewritten
        # payload announces itself instead of entering the fit as imputed data.
        covered = platform_mask(subject_ids, serum, fold_idx)
        for p, (a, b) in enumerate(serum["component_slices"]):
            wrong = np.isnan(block[:, a:b]).any(1) & covered[:, p]
            if wrong.any():
                raise ValueError(
                    f"{serum['path']}: {int(wrong.sum())} donor(s) are marked as carrying "
                    f"{serum['platforms'][p]!r} but hold NaN components. A covered donor with "
                    "missing values would enter the fit as a silent partial."
                )
        if not np.isfinite(block[:, serum["bit_index"]]).all():
            raise ValueError(
                f"{serum['path']}: the missingness bits are not finite; they are written as 0.0 "
                "or 1.0 and a NaN there would make the fit unable to tell absence from a value."
            )
    return block, has


def platform_mask(subject_ids: list[str], serum: dict, fold_idx: int) -> np.ndarray:
    """The ``[n, P]`` per-platform coverage for ``subject_ids``, in the block's platform order."""
    rows = np.array([serum["pos"][s] for s in subject_ids])
    return np.asarray(serum["has_platform"][fold_idx][rows], dtype=bool)


def seeded(label: str, seed: int) -> np.random.Generator:
    """A generator determined by ``label`` and ``seed`` alone, so no draw depends on run order.

    One shared generator would make every draw depend on how many draws preceded it, so adding a
    fold or a block to the run would move the numbers of blocks whose data did not change. Python's
    ``hash()`` cannot seed this: it is randomised per process unless PYTHONHASHSEED is set, which
    would make the control unreproducible across runs.
    """
    digest = hashlib.sha256(label.encode()).digest()[:4]
    return np.random.default_rng(seed ^ int.from_bytes(digest, "big"))


def shuffle_signature_block(
    block: np.ndarray,
    covered: np.ndarray,
    serum: dict,
    label: str,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Permute EACH PLATFORM's components independently, among the donors that platform covers.

    THE CHOICE, and why this one. Two controls were available once the signature spans five
    platforms. Permuting whole donors across the union of 346 would move a donor's entire coverage
    pattern onto someone else, so a donor carrying two assays could receive a row built from a donor
    carrying four; the missingness pattern would then differ between the arm and its control, which
    is a second difference and breaks the match. Permuting each platform within its own covered
    donors holds every donor's own coverage exactly, holds each platform's per-column marginals
    exactly, leaves the missingness bits untouched because every donor inside a platform's covered
    set shares the same bit, and destroys only which donor each platform's row belongs to.

    What it also destroys, stated because it is part of the null: a donor's five platform rows no
    longer come from one person, so within-donor cross-platform coherence goes as well. That is the
    right null for "does ante-mortem CONTENT predict the target", and a per-donor permutation over
    the union would be the narrower null that keeps coherence and is a different question.
    """
    out = block.copy()
    moved: dict[str, float] = {}
    for p, (name, (start, stop)) in enumerate(
        zip(serum["platforms"], serum["component_slices"])
    ):
        out, moved[name] = shuffle_block(
            out, covered[:, p], f"{label}|{name}", seed, columns=slice(start, stop),
        )
    return out, moved


def shuffle_block(
    block: np.ndarray,
    has: np.ndarray,
    label: str,
    seed: int,
    columns: slice | None = None,
) -> tuple[np.ndarray, float]:
    """Permute the serum rows AMONG the donors who have one, and report the fraction that moved.

    This is the matched control for the fused arm. It holds the column count, the exact missingness
    pattern and every column's marginal distribution, and destroys only which donor a row belongs
    to, which is the one thing that carries serum content. Permuting the NaN rows as well would
    change who is missing and stop the control being matched in the variable that matters.

    The moved fraction is returned because a control is only a control if the treatment took: an
    identity permutation would reproduce the real arm exactly while reporting itself as shuffled.
    """
    out = block.copy()
    cols = slice(None) if columns is None else columns
    idx = np.flatnonzero(has)
    if idx.size < 2:
        return out, 0.0
    perm = seeded(label, seed).permutation(idx.size)
    out[np.ix_(idx, np.arange(*cols.indices(block.shape[1])))] = block[idx][:, cols][perm]
    return out, float(np.mean(perm != np.arange(idx.size)))


def scramble_coverage_block(
    block: np.ndarray,
    has: np.ndarray,
    label: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Permute WHOLE DONOR ROWS across every donor, so coverage lands on different people.

    This is the complement of ``shuffle_signature_block``. That one holds which donors are covered
    and destroys the content; this one holds the content, each donor's within-row cross-platform
    coherence and the number of donors covered, and destroys only WHICH donors carry an assay. The
    missingness bits and the NaN pattern travel with the row rather than staying behind, which is
    the whole point: a donor who had no blood draw can now receive one.

    The two together separate the two things a fused design changes at once. Coverage is not
    incidental here: donors carrying SomaScan sit 0.53 sd lower in cognition than those without, so
    a bit encoding coverage is itself a predictor, and a control that holds it cannot say whether
    the model is reading blood or reading who got sampled.

    Returns the permuted block, the permuted coverage mask, the permutation itself so a caller can
    move a per-platform mask the same way, and the fraction of rows that moved.
    """
    n = block.shape[0]
    if n < 2:
        return block.copy(), has.copy(), np.arange(n), 0.0
    perm = seeded(label, seed).permutation(n)
    return block[perm].copy(), has[perm].copy(), perm, float(np.mean(perm != np.arange(n)))


def per_platform_gaps(
    covered: np.ndarray, y: np.ndarray, platforms: list[str],
) -> dict[str, float | None]:
    """``coverage_target_gap`` for each platform separately, keyed by platform name."""
    return {
        name: coverage_target_gap(covered[:, p], y) for p, name in enumerate(platforms)
    }


def coverage_target_gap(has: np.ndarray, y: np.ndarray) -> float | None:
    """Mean target among covered donors minus among uncovered, in sd units of the whole set.

    A coverage control is only a control if the treatment took, and the quantity it is meant to
    destroy is exactly this gap.
    """
    if has.all() or not has.any():
        return None
    sd = float(np.std(y))
    if sd == 0.0:
        return None
    return round(float(np.mean(y[has]) - np.mean(y[~has])) / sd, 4)


def fuse(X_tissue: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Concatenate the tissue and serum blocks into the fitted design."""
    if X_tissue.shape[0] != block.shape[0]:
        raise ValueError(
            f"tissue block has {X_tissue.shape[0]} rows and serum block has {block.shape[0]}; "
            "the two are gathered from the same donor list and must agree."
        )
    return np.hstack([X_tissue.astype(np.float32), block.astype(np.float32)])


# A subset below this many donors, or carrying fewer than this many distinct target values, has no
# estimable rank correlation. Such a subset is reported with null scores rather than with a NaN,
# which json writes as the bare token `NaN` that a strict reader rejects.
_MIN_SCORABLE = 3


def _scorable(y_true: np.ndarray) -> bool:
    return len(y_true) >= _MIN_SCORABLE and np.unique(y_true).size >= _MIN_SCORABLE


def _scores(y_true: np.ndarray, pred: np.ndarray) -> dict:
    if not _scorable(y_true):
        return {"n": int(len(y_true)), "spearman": None, "r2": None}
    return {
        "n": int(len(y_true)),
        "spearman": round(float(stats.spearmanr(pred, y_true).statistic), 4),
        "r2": round(float(r2_score(y_true, pred)), 4),
    }


def donor_subsets(val_has: np.ndarray) -> dict[str, np.ndarray]:
    """The three donor sets every score is reported over.

    `covered_donors` are the held-out donors the signature actually populates, which is 253 under
    the metabolome-only file and 346 under the five-platform one. They are named for coverage rather
    than for serum because the mask changed meaning when the signature widened, and a key that keeps
    its name while changing what it counts is how a number gets read against the wrong denominator.

    `covered_donors` alone would judge the fusion only where the columns are populated, and
    `all_donors` alone would hide which part of the cohort the movement came from. `uncovered_donors`
    is the one that is easy to leave out and is not a control for the other two: a donor carrying no
    assay still sits in a design whose context columns changed, so their predictions move as well.
    """
    return {
        "all_donors": np.ones_like(val_has, dtype=bool),
        "covered_donors": val_has,
        "uncovered_donors": ~val_has,
    }


def paired_difference(
    y_true: np.ndarray,
    pred_fused: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    """Bootstrap the DIFFERENCE between two predictions of the same donors on the same target.

    Both arms are scored on one resample of donors per draw, so the target's own sampling variance
    is common to the two and cancels in the difference. Comparing two independently drawn intervals
    instead would answer a question nobody asked: the arms are paired by construction, since the
    fused design is the deployed design plus eight columns over the same donors.
    """
    n = len(y_true)
    if not _scorable(y_true):
        return {
            "n": int(n), "d_spearman": None, "d_spearman_ci95": None,
            "d_r2": None, "d_r2_ci95": None,
            "n_boot_requested": int(n_boot), "n_boot_used": 0,
        }
    rng = np.random.default_rng(seed)
    d_rho, d_r2 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if np.unique(yb).size < 3:
            continue
        rho_f = stats.spearmanr(pred_fused[idx], yb).statistic
        rho_b = stats.spearmanr(pred_base[idx], yb).statistic
        if not (np.isfinite(rho_f) and np.isfinite(rho_b)):
            continue
        d_rho.append(float(rho_f - rho_b))
        d_r2.append(float(r2_score(yb, pred_fused[idx]) - r2_score(yb, pred_base[idx])))
    d_rho_arr, d_r2_arr = np.array(d_rho), np.array(d_r2)
    point_rho = (
        float(stats.spearmanr(pred_fused, y_true).statistic)
        - float(stats.spearmanr(pred_base, y_true).statistic)
    )
    point_r2 = float(r2_score(y_true, pred_fused)) - float(r2_score(y_true, pred_base))
    return {
        "n": int(n),
        "d_spearman": round(point_rho, 4),
        "d_spearman_ci95": _ci95(d_rho_arr),
        "d_r2": round(point_r2, 4),
        "d_r2_ci95": _ci95(d_r2_arr),
        "n_boot_requested": int(n_boot),
        "n_boot_used": int(len(d_rho_arr)),
    }


def _ci95(draws: np.ndarray) -> list[float] | None:
    """The percentile interval, or None when no draw survived the degeneracy guard.

    A subgroup small enough that every resample carries fewer than three distinct target values has
    no estimable interval. Returning None says so; taking a percentile of an empty array raises
    after the fit has already been paid for, and returning a zero-width interval would report a
    certainty the resamples never supported.
    """
    if draws.size == 0:
        return None
    return [
        round(float(np.percentile(draws, 2.5)), 4),
        round(float(np.percentile(draws, 97.5)), 4),
    ]


def process_fold(
    fold_idx: int,
    fold_split: dict,
    features: dict,
    targets: dict[str, float],
    serum: dict,
    args,
    device: str,
    out_dir: Path,
) -> dict:
    """Fit the fused base for one fold and write the `compute_outer` npz.

    Mirrors `scripts/resdec_mhe/tabpfn/compute_outer.py::process_outer_fold`, including its
    raise-on-dropped-val-subject guard, and appends the serum block to both the context and the
    query design.
    """
    n_val_raw = len(fold_split["val"])
    train_ids, dropped_train_no_feat, dropped_train_no_tgt = filter_usable_subjects(
        fold_split["train"], features, targets,
    )
    val_ids, dropped_val_no_feat, dropped_val_no_tgt = filter_usable_subjects(
        fold_split["val"], features, targets,
    )
    logger.info(
        "fold %d: train usable=%d/%d (no_features=%d, no_target=%d) | val usable=%d/%d "
        "(no_features=%d, no_target=%d)",
        fold_idx, len(train_ids), len(fold_split["train"]),
        dropped_train_no_feat, dropped_train_no_tgt,
        len(val_ids), n_val_raw, dropped_val_no_feat, dropped_val_no_tgt,
    )
    # Same guard as the deployed producer: the per-fold R2 denominator is len(val_ids), and a
    # silently reduced val set changes what the reported number is over.
    if len(val_ids) != n_val_raw:
        raise ValueError(
            f"fold {fold_idx}: {n_val_raw - len(val_ids)} of {n_val_raw} val subjects dropped "
            f"(no_features={dropped_val_no_feat}, no_target={dropped_val_no_tgt}); the per-fold R2 "
            "would be over a reduced val set. Restore the missing subjects before reporting."
        )

    X_train_full = np.stack([features[s] for s in train_ids]).astype(np.float32)
    top_k = load_validated_top_k(
        top_k_filename(Path(args.top_k_dir), args.top_k, fold_idx, args.feature_set),
        X_train_full.shape[1], args.feature_set,
    )
    X_train = X_train_full[:, top_k]
    X_val = np.stack([features[s] for s in val_ids])[:, top_k].astype(np.float32)
    y_train = np.array([targets[s] for s in train_ids], dtype=np.float32)
    y_val = np.array([targets[s] for s in val_ids], dtype=np.float32)

    if args.zscore:
        # Tissue only. The serum block already carries a per-fold training-only standardisation from
        # its producer, and re-fitting a scaler over a column that is NaN for half the donors would
        # need a different estimator than the deployed one.
        X_train, X_val = apply_zscore_train_only(X_train, X_val)

    train_block, train_has = serum_block(train_ids, serum, fold_idx)
    val_block, val_has = serum_block(val_ids, serum, fold_idx)
    train_cov = platform_mask(train_ids, serum, fold_idx)
    val_cov = platform_mask(val_ids, serum, fold_idx)
    moved: dict[str, dict[str, float]] = {"context": {}, "query": {}}
    if args.shuffle_serum:
        # Context and query are permuted SEPARATELY. A permutation across the two would move a
        # held-out donor's row into the fitting context, which changes what the context contains
        # rather than only which donor each row belongs to.
        train_block, moved["context"] = shuffle_signature_block(
            train_block, train_cov, serum,
            f"shuffle-serum|fold{fold_idx}|context", args.seed,
        )
        val_block, moved["query"] = shuffle_signature_block(
            val_block, val_cov, serum,
            f"shuffle-serum|fold{fold_idx}|query", args.seed,
        )
        logger.info(
            "fold %d: SHUFFLED control, rows moved per platform context %s, query %s",
            fold_idx,
            {k: round(v, 3) for k, v in moved["context"].items()},
            {k: round(v, 3) for k, v in moved["query"].items()},
        )
    gap_before = {
        "context": per_platform_gaps(train_cov, y_train, serum["platforms"]),
        "query": per_platform_gaps(val_cov, y_val, serum["platforms"]),
    }
    gap_after = {k: dict(v) for k, v in gap_before.items()}
    if args.scramble_coverage:
        # Context and query are permuted separately for the same reason the content shuffle is:
        # a permutation across the two would move a held-out donor's row into the fitting context.
        train_block, train_has, ctx_perm, moved["context"]["all_donors"] = (
            scramble_coverage_block(
                train_block, train_has, f"scramble-coverage|fold{fold_idx}|context", args.seed,
            )
        )
        val_block, val_has, qry_perm, moved["query"]["all_donors"] = scramble_coverage_block(
            val_block, val_has, f"scramble-coverage|fold{fold_idx}|query", args.seed,
        )
        # The permutation moves whole rows, so every platform's coverage mask moves with it.
        train_cov, val_cov = train_cov[ctx_perm], val_cov[qry_perm]
        gap_after = {
            "context": per_platform_gaps(train_cov, y_train, serum["platforms"]),
            "query": per_platform_gaps(val_cov, y_val, serum["platforms"]),
        }
        logger.info(
            "fold %d: COVERAGE-SCRAMBLED control, rows moved context %.3f query %.3f; "
            "query coverage-to-target gap in sd before %s after %s",
            fold_idx, moved["context"]["all_donors"], moved["query"]["all_donors"],
            gap_before["query"], gap_after["query"],
        )
    X_train_f = fuse(X_train, train_block)
    X_val_f = fuse(X_val, val_block)
    logger.info(
        "fold %d: design %s (tissue %d + serum %d), context donors with serum %d/%d, "
        "query donors with serum %d/%d",
        fold_idx, X_train_f.shape, X_train.shape[1], train_block.shape[1],
        int(train_has.sum()), len(train_ids), int(val_has.sum()), len(val_ids),
    )

    reg = build_regressor(
        device=device, seed=args.seed,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
        model_version=args.model_version,
    )
    reg.fit(X_train_f, y_train)
    mean, sigma = predict_with_sigma(reg, X_val_f)

    out_path = outer_output_filename(out_dir, fold_idx, args.feature_set)
    np.savez(
        out_path,
        val_subject_ids=np.array(val_ids, dtype=object),
        y_true=y_val,
        y_tabpfn=mean.astype(np.float32),
        sigma_tabpfn=sigma.astype(np.float32),
        train_n=len(train_ids),
    )

    row = {
        "fold": fold_idx,
        "n_train": len(train_ids), "n_train_with_serum": int(train_has.sum()),
        "n_val": len(val_ids), "n_val_with_serum": int(val_has.sum()),
        "n_features": int(X_train_f.shape[1]),
        "n_tissue_features": int(X_train.shape[1]),
        "n_serum_features": int(train_block.shape[1]),
        "mean_sigma": round(float(sigma.mean()), 4),
        "shuffle_serum": bool(args.shuffle_serum),
        "scramble_coverage": bool(args.scramble_coverage),
        "coverage_target_gap_sd": gap_before,
        "coverage_target_gap_sd_after": gap_after,
        "context_frac_rows_moved": {k: round(v, 4) for k, v in moved["context"].items()},
        "query_frac_rows_moved": {k: round(v, 4) for k, v in moved["query"].items()},
        "n_train_by_platform": dict(zip(
            serum["platforms"], train_cov.sum(0).astype(int).tolist(),
        )),
        "n_val_by_platform": dict(zip(
            serum["platforms"], val_cov.sum(0).astype(int).tolist(),
        )),
        "path": str(out_path),
    }
    for name, sel in donor_subsets(val_has).items():
        row[f"fused_{name}"] = _scores(y_val[sel], mean[sel])
    logger.info(
        "fold %d: fused Spearman %+.4f, R2 %+.4f on n=%d (wrote %s)",
        fold_idx, row["fused_all_donors"]["spearman"], row["fused_all_donors"]["r2"],
        len(val_ids), out_path,
    )

    compare_dir = Path(args.compare_base_dir) if args.compare_base_dir else None
    if compare_dir is not None:
        row["comparison"] = compare_to_deployed(
            fold_idx=fold_idx, compare_dir=compare_dir, val_ids=val_ids, y_val=y_val,
            pred_fused=mean, val_has=val_has, args=args,
        )
    return row


def compare_to_deployed(
    fold_idx: int,
    compare_dir: Path,
    val_ids: list[str],
    y_val: np.ndarray,
    pred_fused: np.ndarray,
    val_has: np.ndarray,
    args,
) -> dict:
    """Score the fused base against the deployed tissue-only base on the SAME donors and target.

    The deployed prediction is gathered by donor id rather than by position, and its stored `y_true`
    is checked against this run's target before anything is differenced. Two arms scored against two
    different target vectors would produce a difference that is partly a relabelling.
    """
    path = outer_output_filename(compare_dir, fold_idx, args.feature_set)
    if not path.is_file():
        raise FileNotFoundError(
            f"deployed base for fold {fold_idx} not found at {path}. Pass --compare-base-dir "
            "pointing at the directory holding the deployed tabpfn_outer_fold*.npz, or pass "
            "--no-compare to skip the paired comparison."
        )
    d = np.load(path, allow_pickle=True)
    pos = {str(s): i for i, s in enumerate(d["val_subject_ids"])}
    missing = [s for s in val_ids if s not in pos]
    if missing:
        raise KeyError(
            f"fold {fold_idx}: {len(missing)} donor(s) scored here are absent from the deployed "
            f"base at {path}, e.g. {missing[:5]}. The comparison must be over the same donors."
        )
    take = np.array([pos[s] for s in val_ids])
    pred_base = np.asarray(d["y_tabpfn"])[take].astype(np.float64)
    y_base = np.asarray(d["y_true"])[take].astype(np.float64)
    if not np.allclose(y_base, y_val.astype(np.float64), rtol=0, atol=1e-5):
        worst = int(np.argmax(np.abs(y_base - y_val)))
        raise ValueError(
            f"fold {fold_idx}: the deployed base at {path} stores a different target than this run "
            f"for donor {val_ids[worst]} ({y_base[worst]:.6f} against {y_val[worst]:.6f}). The "
            "paired difference would be partly a relabelling; reconcile the targets first."
        )
    y = y_val.astype(np.float64)
    pred_f = pred_fused.astype(np.float64)
    out = {"deployed_base_path": str(path)}
    for name, sel in donor_subsets(val_has).items():
        out[f"deployed_{name}"] = _scores(y[sel], pred_base[sel])
        out[f"paired_{name}"] = paired_difference(
            y[sel], pred_f[sel], pred_base[sel], args.n_boot, args.seed,
        )
    return out


def _refuse_foreign_overwrite(report: Path, serum_npz: str, force: bool) -> None:
    """Refuse to overwrite an arm that was built from a DIFFERENT signature file.

    The arms are only comparable because they share everything but one block, and the destination
    trees are what keeps them apart. A rerun pointed at a wider signature but left on the previous
    arm's default paths would overwrite the very predictions the new numbers are read against, and
    nothing downstream could tell, since both trees carry the same schema.
    """
    if force or not report.is_file():
        return
    try:
        previous = json.loads(report.read_text()).get("serum_npz")
    except (json.JSONDecodeError, OSError):
        return
    if previous and str(previous) != str(serum_npz):
        raise SystemExit(
            f"{report} was built from {previous} but this run uses {serum_npz}. Writing here would "
            "overwrite an arm that other results are compared against. Pass --out-dir and --report "
            "for the new signature, or --force-overwrite if replacing it is the intent."
        )


def main(args) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    t0 = time.time()
    resolve_tabpfn_cache_dir(default="/host/milan/tank/Joon/__external_programs/tabpfn")
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits(args.splits_path)
    if args.shuffle_serum and args.scramble_coverage:
        raise SystemExit(
            "--shuffle-serum and --scramble-coverage are two different controls and running both "
            "at once holds neither: the first destroys the content and holds the coverage, the "
            "second holds the content and moves the coverage. Run them as separate arms."
        )
    default_out, default_report = DEFAULT_OUT_DIR, DEFAULT_REPORT
    if args.shuffle_serum:
        default_out, default_report = DEFAULT_SHUFFLED_OUT_DIR, DEFAULT_SHUFFLED_REPORT
    elif args.scramble_coverage:
        default_out, default_report = DEFAULT_SCRAMBLED_OUT_DIR, DEFAULT_SCRAMBLED_REPORT
    out_dir = Path(args.out_dir or default_out)
    report = Path(args.report or default_report)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ids = all_subject_ids(splits)
    features = load_features_by_set(
        Path(args.precomputed_dir), Path(args.metadata_csv), all_ids, args.feature_set,
    )
    targets = load_targets(Path(args.metadata_csv), all_ids)
    serum = load_serum_signature(Path(args.serum_npz))
    _refuse_foreign_overwrite(report, args.serum_npz, args.force_overwrite)
    logger.info(
        "device %s, %d subjects, signature width %d over platforms %s, folds %s",
        device, len(all_ids), serum["signature"].shape[2], serum["platforms"], args.folds,
    )

    rows = [
        process_fold(
            fold_idx=f, fold_split=splits["folds"][f], features=features, targets=targets,
            serum=serum, args=args, device=device, out_dir=out_dir,
        )
        for f in args.folds
    ]

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "what": "the tabular base fitted on the fold's top-K tissue features plus the per-fold "
                "serum signature, in the compute_outer schema the full-stack driver reads from a "
                "--base-dir",
        "why": "the deployed composite is base + encoder residual and TabPFN carries missing values "
               "natively, so the ante-mortem panel can enter the model rather than sit beside it",
        "missing_serum": "NaN, which TabPFN reads as missing; the signature file stores those donors "
                         "as zeros, and zero is the training mean of a standardised component",
        "leak": "the serum block is fitted on the fold's TRAINING donors with serum and the "
                "held-out donors are projected through it, so fold f's block meets fold f's context",
        "pretraining_limits": "off, because the design is wider than TabPFN-2.6's 2000-feature "
                              "check by construction; under tabpfn 8.0.8 the flag gates a "
                              "validation raise only and does not reach the forward pass",
        "arm": (
            "shuffled_control" if args.shuffle_serum
            else "coverage_scrambled_control" if args.scramble_coverage
            else "fused"
        ),
        "coverage_scramble_control": "whole donor rows are permuted across EVERY donor, separately "
                                     "within the context and the query, so the content, each "
                                     "donor's cross-platform coherence and the number covered are "
                                     "held and only WHICH donors carry an assay is destroyed; it "
                                     "is the arm that separates a gain from the ante-mortem panel "
                                     "from a gain from who was sampled",
        "shuffle_control": "the serum rows are permuted among the donors who HAVE one, separately "
                           "within the context and the query, so the column count, the missingness "
                           "pattern and every column's marginal are held and only the donor-to-row "
                           "pairing is destroyed",
        "shuffle_granularity": "each platform's components are permuted independently among the "
                               "donors THAT platform covers, so every donor keeps its own coverage "
                               "pattern and every platform keeps its per-column marginals",
        "shuffle_seed_rule": SHUFFLE_SEED_RULE,
        "serum_npz": str(args.serum_npz),
        "platforms": serum["platforms"],
        "signature_width": int(serum["signature"].shape[2]),
        "n_donors_with_any_assay": int(serum["has_any"][0].sum()),
        "top_k": args.top_k, "feature_set": args.feature_set, "seed": args.seed,
        "model_version": args.model_version, "zscore": bool(args.zscore), "device": device,
        "folds": rows,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    logger.info("wrote %d fold(s) under %s", len(rows), out_dir)
    logger.info("wrote %s", report)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--splits-path", default=str(_ROOT / "outputs/splits.json"))
    p.add_argument("--precomputed-dir", default=str(_ROOT / "data/precomputed"))
    p.add_argument(
        "--metadata-csv", default=str(_ROOT / "data/metadata_ROSMAP/metadata.csv"),
    )
    p.add_argument("--top-k-dir", default=str(_ROOT / "data/canonical"))
    p.add_argument("--serum-npz", default=str(DEFAULT_SERUM_NPZ))
    p.add_argument(
        "--scramble-coverage", action="store_true",
        help=(
            "Control arm: permute whole donor rows across every donor, so the ante-mortem coverage "
            "pattern lands on different people. Holds the content and the number covered, and "
            "destroys only who carries an assay. Writes to its own tree."
        ),
    )
    p.add_argument(
        "--out-dir", default=None,
        help=(
            "Directory for the per-fold npz. The full-stack driver expects them under a 'raw' "
            "leaf and is pointed at the directory above it. Defaults to the tree for whichever "
            "arm is running, so a control run cannot overwrite the arm it is compared against."
        ),
    )
    p.add_argument(
        "--report", default=None,
        help="Report path. Defaults to the running arm's own file.",
    )
    p.add_argument(
        "--force-overwrite", action="store_true", default=False,
        help="Allow writing over an arm that was built from a different signature file.",
    )
    p.add_argument(
        "--shuffle-serum", action="store_true", default=False,
        help=(
            "Matched control: permute the serum rows among the donors who have one, within the "
            "fold and separately for context and query. Holds the column count, the missingness "
            "pattern and every column's marginal; destroys only the donor-to-serum pairing."
        ),
    )
    p.add_argument(
        "--compare-base-dir", default=str(_ROOT / "data/canonical"),
        help=(
            "Directory holding the tissue-only base to score against, on the same donors and the "
            "same target."
        ),
    )
    p.add_argument(
        "--no-compare", dest="compare_base_dir", action="store_const", const=None,
        help="Skip the paired comparison against the tissue-only base.",
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--feature-set", default="A", choices=list(FEATURE_SETS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--model-version", default="V2_6", choices=["V2_6", "V3"])
    p.add_argument(
        "--device", default=None,
        help="Torch device for TabPFN. Defaults to cuda when one is visible, otherwise cpu.",
    )
    p.add_argument(
        "--zscore", action="store_true", default=False,
        help=(
            "Per-feature z-score the TISSUE block on training donors only. The deployed base runs "
            "without it; the serum block carries its own per-fold training-only standardisation."
        ),
    )
    p.add_argument(
        "--strict-pretraining-limits", dest="ignore_pretraining_limits",
        action="store_false", default=True,
        help=(
            "Keep TabPFN's feature-count check on. The fused design is 2000 tissue plus 8 serum "
            "columns, which exceeds the 2000-feature check, so this makes the fit refuse."
        ),
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
