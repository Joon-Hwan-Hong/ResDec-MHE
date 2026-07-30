"""Subsample-without-replacement bootstrap for KSG conditional MI per cell type.

Background
----------
The KSG-MI estimator under standard bootstrap-with-replacement is UPWARD-BIASED
because duplicate points (the same subject sampled twice) have pairwise
distance zero, which inflates the k-NN counts that drive the digamma sum.
Empirically in our run that bias is ~+0.28-0.30 nats uniform across CTs, and
it is large enough that the basic-bootstrap reflection (``2·obs - q``)
over-corrects to impossible negative-CMI bounds.

Subsampling-without-replacement (Politis & Romano 1994; Politis, Romano &
Wolf 1999) avoids the duplicate-point artifact entirely: each bootstrap
draw of size ``m < n`` contains only distinct subjects, so the KSG digamma
counts are unbiased on each draw.

CI construction (Politis-Romano 1999, Theorem 2.1)
--------------------------------------------------
For an estimator T_n consistent at rate ``√n`` with nondegenerate limiting
distribution, the subsampled distribution at size m, recentered at the
full-sample point estimate T_n and rescaled by ``√(m/n)``, approximates the
sampling distribution of T_n at scale ``√n``. Concretely:

    P( √n · (T_n − μ) ≤ x )  ≈  P( √m · (T_m − T_n) ≤ x )

so the basic-bootstrap-style CI for T_n at level (1−α) is

    [ T_n − √(m/n) · q_{1−α/2}(T_m − T_n),
      T_n − √(m/n) · q_{α/2}  (T_m − T_n) ]

This is the canonical subsampling CI; it is bias-aware (the recentering at
T_n cancels additive bias of the bootstrap distribution, and the
``√(m/n)`` rescaling restores the correct standard error).

We also report the simpler symmetric CI

    T_n ± z_{0.975} · √(m/n) · sd(T_m)

as a robustness comparator.

What this probe IS
------------------
A MODEL-DEFINED probe. ``Y`` is the model's COMPOSITE PREDICTION
(``ŷ_tabpfn + residual``), not the cognition target, so what the estimator
measures is how much per-cell-type expression carries about the model's own
composite once pathology is conditioned out.

Cohorts
-------
``--cohort rosmap`` (default) is the deployed path, conditioning on the three
ROSMAP pathology columns ``gpath, amylsqrt, tangsqrt``.

``--cohort seaad`` requires ``--region`` and reads that region's SEA-AD
substrate: the region's pseudobulk ``.pt`` directory, the ``prediction``
column of the pinned per-region residual CSV, and the ONE pathology construct
SEA-AD carries (the harmonized neuropath gpath-mirror composite). The
conditioning vector is therefore 1-dimensional against ROSMAP's 3, which is a
property of what the two cohorts measure rather than a defect: the estimator
conditions on the vector each cohort HAS, and the dimension is recorded in
the output so a reader can weigh it.

The subsample size ``m`` is derived PER ROSTER from the fixed ``m/n`` ratio of
the deployed ROSMAP regime, so the Politis-Romano regime is the same quantity
at every roster size. A roster small enough that ``m`` falls below the
estimator's ``min_samples`` gets NaN on every draw and therefore no CI; that
is reported (``subsample_below_min_samples``, ``n_boot_nonfinite``) rather
than repaired by loosening the estimator.

Usage
-----
    PYTHONPATH=. uv run python scripts/resdec_mhe/interpretability/run_cmi_subsample_bootstrap.py \\
        --n-subsample 400 \\
        --n-boot 200 \\
        --n-jobs 32

ROSMAP defaults match ``run_ct_ranking_nulls.py`` (precomputed-dir,
gene-names, metadata-csv, pred-root, tabpfn-dir).

Writes
------
``outputs/canonical/interpretability/ct_ranking_nulls/cmi_subsample_bootstrap_ci.json``
on rosmap, and the same relative path under
``outputs/replication/seaad/interpretability/<REGION>/`` on seaad.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.composite_y import load_composite_y_with_sanity_check
from src.analysis.conditional_mi import conditional_mi_per_celltype
from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.analysis.whole_model.batch_provider import seaad_region_roster
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    stamp_provenance,
)
from src.data.cohorts.seaad import SeaadCohort
from src.data.constants import CELL_TYPE_ORDER
from src.utils.provenance import git_sha

logger = logging.getLogger(__name__)

_Z_975 = 1.959963984540054

# The other two per-cell-type fields the CMI estimator emits beside the conditioned
# one. Their sampling spread is accumulated in the same draws, which costs nothing:
# every draw already computes all three, and only the conditioned one was retained.
_SIBLING_FIELDS = ("unconditional_mi", "delta")

# ROSMAP input / output defaults, resolved in :func:`_resolve_cohort_paths` rather
# than as argparse defaults so the cohort branch can supply its own without losing
# the ability to tell an explicit flag from an untouched default.
_ROSMAP_PRECOMPUTED_DIR = "data/precomputed"
_ROSMAP_GENE_NAMES_NPY = "data/precomputed/gene_names.npy"
_ROSMAP_METADATA_CSV = "data/metadata_ROSMAP/metadata.csv"
_ROSMAP_OUT_PATH = (
    "outputs/canonical/interpretability/ct_ranking_nulls/cmi_subsample_bootstrap_ci.json"
)
_ROSMAP_Z_COLS = ("gpath", "amylsqrt", "tangsqrt")

# SEA-AD substrate. The residual CSV is the PINNED per-region collapse of the
# composite predictions (columns ``subject_id, target, prediction, residual``); its
# ``prediction`` column is the same composite quantity the ROSMAP path loads through
# ``load_composite_y_with_sanity_check``.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"
_SEAAD_RESIDUAL_ROOT = "outputs/replication/seaad/whole_model/composite_predictions"
_SEAAD_PSEUDOBULK_ROOT = "outputs/replication/seaad/pseudobulk"
_SEAAD_INTERP_ROOT = "outputs/replication/seaad/interpretability"
_SEAAD_OUT_RELPATH = "ct_ranking_nulls/cmi_subsample_bootstrap_ci.json"
# The single pathology construct SEA-AD carries: the harmonized neuropath
# gpath-mirror composite. amylsqrt / tangsqrt have no SEA-AD analog on the ROSMAP
# silver-stain-count scale and are NOT padded with zeros, which would enter the
# residualizer as data.
_SEAAD_Z_COLS = ("neuropath_gpath_mirror",)

_SEAAD_CONDITIONING_NOTE = (
    "SEA-AD conditions on 1 pathology construct (the harmonized neuropath "
    "gpath-mirror composite) against ROSMAP's 3 (gpath, amylsqrt, tangsqrt). "
    "The conditioning vector is the one each cohort measures, so the two "
    "conditional MIs residualize against different-dimension covariate spaces."
)

# The deployed ROSMAP subsample size, and the m/n ratio it defines. Holding the
# RATIO fixed rather than the SIZE keeps the Politis-Romano regime (m/n well below
# 1) the same quantity at every roster size; holding the size fixed would demand
# more donors than a SEA-AD region has.
_ROSMAP_DEFAULT_N_SUBSAMPLE = 400
_ROSMAP_N_KEEP = 516
_SUBSAMPLE_FRACTION = _ROSMAP_DEFAULT_N_SUBSAMPLE / _ROSMAP_N_KEEP

# The estimator's own finite-sample floor, below which it returns NaN. Read off the
# signature so this record cannot drift from the value actually applied.
_CMI_MIN_SAMPLES = int(
    inspect.signature(conditional_mi_per_celltype).parameters["min_samples"].default
)

_ESTIMAND_CMI = "ksg_conditional_mi_given_pathology"


def cmi_subsample_bootstrap(
    pb: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_subsample: int,
    n_boot: int,
    seed: int,
    n_jobs: int,
) -> dict:
    """Subsample-without-replacement bootstrap for per-CT KSG conditional MI.

    Parameters
    ----------
    pb
        ``[n_subjects, n_celltypes, n_genes]`` raw pseudobulk array.
    y
        ``[n_subjects]`` composite cognition (``ŷ_tabpfn + residual``).
    z
        ``[n_subjects, n_pathology]`` conditioning variables.
    n_subsample
        Subsample size ``m`` (must be ``< n_subjects``). Choose so that
        ``m / n_subjects`` is well below 1 (we use ~0.78 by default; the
        Politis-Romano scaling holds in the limit ``m/n → 0`` but performs
        well for m/n up to ~0.8 with KSG estimators in our experience).
    n_boot
        Number of subsample draws.
    seed
        RNG seed for reproducibility.
    n_jobs
        ``conditional_mi_per_celltype`` joblib parallelism.

    Returns
    -------
    dict with keys
        ``n_boot``, ``n_subjects``, ``n_subsample``, ``per_ct``, where
        ``per_ct[ct]`` contains observed CMI, valid-boot count, raw
        subsample quantiles, the Politis-Romano CI, the symmetric SE-based CI,
        and the bias estimate.
    """
    rng = np.random.default_rng(seed)
    n_subj = pb.shape[0]
    if not (1 <= n_subsample < n_subj):
        raise ValueError(
            f"n_subsample must satisfy 1 <= m < n; got m={n_subsample}, n={n_subj}"
        )

    # Observed (KSG on full sample — unbiased point estimate).
    obs = conditional_mi_per_celltype(
        pb, y, z, aggregation="max", regressor="linear", n_jobs=n_jobs,
        cell_type_names=CELL_TYPE_ORDER,
    )
    obs_cmi = {
        e["cell_type"]: e["conditional_mi_given_pathology"]
        for e in obs["per_cell_type"]
    }

    # Subsample loop with heartbeat (every ~5%).
    HEARTBEAT_EVERY = max(1, n_boot // 20)
    t0 = time.time()
    boot_per_ct: dict[str, list[float]] = {ct: [] for ct in obs_cmi}
    # The SIBLING fields of the same estimator, accumulated alongside the conditioned
    # one so the sampling spread of each is available without a second bootstrap.
    # Kept in a separate accumulator writing to its own output key, so the existing
    # ``per_ct`` block and every quantile derived from it are untouched.
    sibling_boot: dict[str, dict[str, list[float]]] = {
        field: {ct: [] for ct in obs_cmi}
        for field in _SIBLING_FIELDS
    }
    # A draw whose finite-sample count falls below the estimator's ``min_samples``
    # returns NaN rather than raising, so it must be counted as an INVALID draw here.
    # Admitting it would make every quantile of the subsample distribution NaN and
    # turn a small-roster regime into a silently absent CI.
    nonfinite_per_ct: dict[str, int] = {ct: 0 for ct in obs_cmi}
    for b in range(n_boot):
        idx = rng.choice(n_subj, size=n_subsample, replace=False)
        # F7: narrow exception handling so unexpected exceptions surface
        # immediately instead of being silently swallowed. KSG estimator
        # failure modes we expect: ValueError (degenerate inputs / sklearn
        # input checks), RuntimeError (numerical KSG failure under tiny n),
        # LinAlgError (rank-deficient Z in the residualizer). Anything else
        # (KeyboardInterrupt, MemoryError, AttributeError) propagates.
        try:
            r = conditional_mi_per_celltype(
                pb[idx], y[idx], z[idx], aggregation="max",
                regressor="linear", n_jobs=n_jobs,
                cell_type_names=CELL_TYPE_ORDER,
            )
            for e in r["per_cell_type"]:
                value = e["conditional_mi_given_pathology"]
                for field in _SIBLING_FIELDS:
                    sib = e.get(field)
                    if sib is not None and np.isfinite(sib):
                        sibling_boot[field][e["cell_type"]].append(float(sib))
                if not np.isfinite(value):
                    nonfinite_per_ct[e["cell_type"]] += 1
                    continue
                boot_per_ct[e["cell_type"]].append(value)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            # Include the subsample seed so the failure is reproducible.
            logger.warning(
                "subsample %d (seed=%d, m=%d) failed: %s",
                b, seed, n_subsample, exc,
            )
            continue
        if (b + 1) % HEARTBEAT_EVERY == 0 or b == n_boot - 1:
            elapsed = time.time() - t0
            eta = (n_boot - b - 1) * (elapsed / max(b + 1, 1))
            logger.info(
                "  cmi_subsample_bootstrap heartbeat: %d / %d (%.0f%%) "
                "elapsed=%.1fmin ETA=%.1fmin",
                b + 1, n_boot, 100 * (b + 1) / n_boot,
                elapsed / 60.0, eta / 60.0,
            )

    # Politis-Romano scaling factor.
    scale = np.sqrt(n_subsample / n_subj)
    out: dict[str, dict] = {}
    for ct, vals in boot_per_ct.items():
        if len(vals) < 10:
            out[ct] = {
                "observed_cmi": obs_cmi[ct],
                "n_valid_boots": len(vals),
                "n_boot_nonfinite": nonfinite_per_ct[ct],
                "subsample_size": n_subsample,
                "scale_m_over_n": float(scale),
                "ci_pr_lo": None,
                "ci_pr_hi": None,
                "ci_se_lo": None,
                "ci_se_hi": None,
                "subsample_mean": None,
                "subsample_std": None,
            }
            continue
        arr = np.array(vals, dtype=np.float64)
        obs_val = obs_cmi[ct]
        centered = arr - obs_val  # T_m - T_n
        # Politis-Romano CI: invert quantiles of the recentered scaled distribution.
        q_lo = np.quantile(centered, 0.025)
        q_hi = np.quantile(centered, 0.975)
        ci_pr_lo = obs_val - scale * q_hi
        ci_pr_hi = obs_val - scale * q_lo
        # Symmetric SE-based comparator.
        sd_m = float(arr.std(ddof=1))
        se_n = scale * sd_m
        ci_se_lo = obs_val - _Z_975 * se_n
        ci_se_hi = obs_val + _Z_975 * se_n
        # Bias estimate from the subsample mean (after recentering: should be
        # ~0 if no systematic bias remains; nonzero indicates residual bias).
        subsample_mean = float(arr.mean())
        out[ct] = {
            "observed_cmi": float(obs_val),
            "n_valid_boots": len(vals),
            "n_boot_nonfinite": nonfinite_per_ct[ct],
            "subsample_size": n_subsample,
            "scale_m_over_n": float(scale),
            "ci_pr_lo": float(ci_pr_lo),
            "ci_pr_hi": float(ci_pr_hi),
            "ci_se_lo": float(ci_se_lo),
            "ci_se_hi": float(ci_se_hi),
            "subsample_mean": subsample_mean,
            "subsample_std": sd_m,
            "subsample_centered_q_2_5": float(q_lo),
            "subsample_centered_q_97_5": float(q_hi),
            "residual_bias_estimate": subsample_mean - float(obs_val),
        }
    return {
        "n_boot": n_boot,
        "n_subjects": n_subj,
        "n_subsample": n_subsample,
        # ``scale_m_over_n`` is the Politis-Romano RESCALING factor sqrt(m/n), not the
        # ratio itself; ``m_over_n`` carries the ratio a reader weighs the regime by.
        "scale_m_over_n": float(scale),
        "m_over_n": float(n_subsample / n_subj),
        "cmi_min_samples": _CMI_MIN_SAMPLES,
        "subsample_below_min_samples": bool(n_subsample < _CMI_MIN_SAMPLES),
        "method": "politis_romano_subsampling",
        "note": (
            "KSG-MI subsample bootstrap (without replacement). "
            "Avoids the duplicate-point upward bias of the with-replacement "
            "bootstrap. Two CIs reported: Politis-Romano basic-pivot "
            "(ci_pr_*) and a symmetric SE-based comparator (ci_se_*) "
            "scaled by sqrt(m/n)."
        ),
        "per_ct": out,
        # Sampling spread of the sibling fields, for judging whether THEIR per-cell-type
        # ranking is identifiable. Only the subsample mean and SD are emitted: the
        # full-sample point estimates live in the per-cell-type summary the consumer
        # already reads, so pairing the two needs no observed value duplicated here.
        "per_ct_sibling_fields": {
            field: {
                ct: {
                    "n_valid_boots": len(vals),
                    "subsample_mean": float(np.mean(vals)) if len(vals) >= 10 else None,
                    "subsample_std": (
                        float(np.std(vals, ddof=1)) if len(vals) >= 10 else None
                    ),
                }
                for ct, vals in per_ct_vals.items()
            }
            for field, per_ct_vals in sibling_boot.items()
        },
    }


def _resolve_id_col(df: pd.DataFrame) -> str:
    for cand in ("ROSMAP_IndividualID", "subject_id", "subject"):
        if cand in df.columns:
            return cand
    raise ValueError(
        f"DataFrame missing subject-ID column; expected one of "
        f"['ROSMAP_IndividualID', 'subject_id', 'subject'], got {list(df.columns)}"
    )


def _resolve_cohort_paths(args: argparse.Namespace) -> None:
    """Fill the input / output paths IN PLACE for ``args.cohort``.

    An explicitly passed flag always wins, on either cohort. Only the untouched
    ``None`` defaults are resolved here, which is what lets one flag override a
    single SEA-AD path without reverting the others to ROSMAP's.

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
            "precomputed_dir": f"{_SEAAD_PSEUDOBULK_ROOT}/{args.region}",
            "gene_names_npy": f"{_SEAAD_PSEUDOBULK_ROOT}/gene_names.npy",
            "residual_csv": f"{_SEAAD_RESIDUAL_ROOT}/{args.region}/residual_per_subject.csv",
            "out_path": f"{_SEAAD_INTERP_ROOT}/{args.region}/{_SEAAD_OUT_RELPATH}",
        }
    else:
        # No residual CSV: ROSMAP's Y comes from the per-fold prediction npzs under
        # ``--pred-root``, which the SEA-AD path has already collapsed to one row
        # per donor.
        defaults = {
            "precomputed_dir": _ROSMAP_PRECOMPUTED_DIR,
            "gene_names_npy": _ROSMAP_GENE_NAMES_NPY,
            "out_path": _ROSMAP_OUT_PATH,
        }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def _load_rosmap_inputs(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Pseudobulk, composite-prediction Y and the 3-column pathology Z for ROSMAP."""
    files = sorted(Path(args.precomputed_dir).glob("R*.pt"))
    all_ids = [f.stem for f in files]
    pb_full = load_pseudobulk_matrix(Path(args.precomputed_dir), all_ids)

    # Composite Y via shared helper (runs heuristic mean/std guard AND the
    # stronger Pearson-correlation guard against the metadata target column).
    y = load_composite_y_with_sanity_check(
        pred_root=Path(args.pred_root),
        all_ids=all_ids,
        metadata_path=Path(args.metadata_csv),
    )

    # Pathology Z from metadata.
    meta = pd.read_csv(args.metadata_csv)
    id_col = _resolve_id_col(meta)
    meta = meta.set_index(id_col)
    z_cols = list(_ROSMAP_Z_COLS)
    z = np.full((len(all_ids), len(z_cols)), np.nan)
    for i, sid in enumerate(all_ids):
        if sid in meta.index:
            row = meta.loc[sid]
            for j, c in enumerate(z_cols):
                if c in meta.columns:
                    z[i, j] = float(row[c]) if pd.notna(row[c]) else np.nan
    return pb_full, y, z, all_ids


def _load_seaad_inputs(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """The same three inputs for one SEA-AD region, from the existing substrate.

    Row order is the region's full donor roster, which is also the row order every
    other SEA-AD producer uses. ``Y`` is the residual CSV's ``prediction`` column,
    the same composite quantity the ROSMAP path loads. ``Z`` is the single
    pathology construct SEA-AD carries, taken from the cohort adapter rather than
    rebuilt.

    Raises
    ------
    FileNotFoundError
        If the pinned per-region residual CSV is absent.
    ValueError
        If the CSV lacks the ``prediction`` column, or does not cover every donor
        on the roster. A roster donor with no prediction is a mis-paired input, not
        an unlabelled donor, so it is fatal rather than filled.
    """
    residual_csv = Path(args.residual_csv)
    if not residual_csv.is_file():
        raise FileNotFoundError(
            f"SEA-AD residual CSV {residual_csv} is absent; build it with "
            "scripts/resdec_mhe/whole_model/run_composite_predictions.py then "
            "scripts/resdec_mhe/resilience_ops/build_seaad_residual_csv.py "
            f"--region {args.region}."
        )
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    all_ids = seaad_region_roster(cohort)

    res = pd.read_csv(residual_csv)
    if "prediction" not in res.columns:
        raise ValueError(
            f"{residual_csv} has no 'prediction' column (found "
            f"{list(res.columns)[:10]}); it is the composite Y this probe scores."
        )
    res = res.set_index(res.columns[0])
    missing = [sid for sid in all_ids if sid not in res.index]
    if missing:
        raise ValueError(
            f"{residual_csv} covers {len(res.index)} donors but is missing "
            f"{len(missing)} of region {args.region}'s {len(all_ids)} roster donors "
            f"(e.g. {missing[:5]}); the CSV and the roster describe different sets."
        )
    y = res["prediction"].reindex(all_ids).to_numpy(dtype=float)

    z = np.column_stack([
        cohort.pathology(name).reindex(all_ids).to_numpy(dtype=float)
        for name in _SEAAD_Z_COLS
    ])

    pb_full = load_pseudobulk_matrix(Path(args.precomputed_dir), all_ids)
    return pb_full, y, z, all_ids


def _resolve_n_subsample(args: argparse.Namespace, n_keep: int) -> int:
    """The subsample size ``m`` for a roster of ``n_keep`` donors.

    An explicit ``--n-subsample`` wins. Otherwise ROSMAP takes its deployed size and
    every other roster takes the size that reproduces ROSMAP's ``m/n``, floored so
    ``m < n`` holds by construction.
    """
    if args.n_subsample is not None:
        return int(args.n_subsample)
    if args.cohort == "rosmap":
        return _ROSMAP_DEFAULT_N_SUBSAMPLE
    return max(1, int(_SUBSAMPLE_FRACTION * n_keep))


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Split out of ``main`` so the cohort-dependent path defaults can be exercised
    through the REAL parser. Every path argument defaults to ``None`` here and is
    resolved by :func:`_resolve_cohort_paths`; a concrete default on any of them
    would silently pin one cohort's path onto the other.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to score. 'rosmap' (default) is the deployed path, "
             "conditioning on gpath/amylsqrt/tangsqrt. 'seaad' (requires --region) "
             "reads the region's pseudobulk and the prediction column of its pinned "
             "residual CSV, and conditions on the one pathology construct SEA-AD "
             "carries.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/LEC). Required when --cohort=seaad; "
             "ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--precomputed-dir",
        default=None,
        help="Directory containing per-subject .pt pseudobulk tensors.",
    )
    p.add_argument(
        "--gene-names-npy",
        default=None,
    )
    p.add_argument(
        "--metadata-csv",
        default=_ROSMAP_METADATA_CSV,
        help="ROSMAP metadata CSV (composite-Y guard and pathology Z). "
             "Unused on --cohort=seaad.",
    )
    p.add_argument(
        "--residual-csv",
        default=None,
        help="SEA-AD per-region residual CSV whose 'prediction' column is Y. "
             "Unused on --cohort=rosmap.",
    )
    p.add_argument(
        "--pred-root",
        default="outputs/canonical/p5_canonical_seed42",
        help="Per-fold predictions root for val_predictions_best.npz.",
    )
    p.add_argument(
        "--tabpfn-dir",
        default="data/canonical",
        help="Directory containing tabpfn_outer_fold{0..4}.npz.",
    )
    p.add_argument("--out-path", default=None)
    p.add_argument(
        "--n-subsample", type=int, default=None,
        help="Subsample size m. Default: the deployed 400 on rosmap, and the size "
             "reproducing that m/n ratio on any other roster.",
    )
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> int:
    args = build_parser().parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    _resolve_cohort_paths(args)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    if args.cohort == "seaad":
        pb_full, y, z, all_ids = _load_seaad_inputs(args)
        z_cols = list(_SEAAD_Z_COLS)
    else:
        pb_full, y, z, all_ids = _load_rosmap_inputs(args)
        z_cols = list(_ROSMAP_Z_COLS)

    # Drop subjects with missing Y or Z.
    keep_mask = np.isfinite(y) & np.all(np.isfinite(z), axis=1)
    pb_keep = pb_full[keep_mask]
    y_keep = y[keep_mask]
    z_keep = z[keep_mask]
    n_keep = int(keep_mask.sum())
    logger.info("subsample bootstrap on n=%d subjects with valid Y+Z", n_keep)

    n_subsample = _resolve_n_subsample(args, n_keep)
    logger.info(
        "subsample bootstrap: cohort=%s region=%s m=%d / n=%d (m/n=%.3f), "
        "n_boot=%d, n_jobs=%d",
        args.cohort, args.region, n_subsample, n_keep, n_subsample / n_keep,
        args.n_boot, args.n_jobs,
    )
    if n_subsample < _CMI_MIN_SAMPLES:
        logger.warning(
            "m=%d is below the estimator's min_samples=%d, so every subsample draw "
            "returns NaN and this roster gets an observed CMI with no CI; the "
            "estimator is NOT loosened to compensate",
            n_subsample, _CMI_MIN_SAMPLES,
        )

    if n_subsample >= n_keep:
        raise ValueError(
            f"--n-subsample={n_subsample} must be < n_keep={n_keep}; "
            f"choose a smaller subsample size."
        )

    boot = cmi_subsample_bootstrap(
        pb_keep, y_keep, z_keep,
        n_subsample=n_subsample,
        n_boot=args.n_boot,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    boot["conditioning_columns"] = z_cols
    boot["n_conditioning"] = len(z_cols)
    if args.cohort == "seaad":
        boot["conditioning_note"] = _SEAAD_CONDITIONING_NOTE
    stamp_provenance(
        boot,
        cohort=args.cohort,
        region=args.region,
        smoke=False,
        estimand=_ESTIMAND_CMI,
        input_shuffle=INPUT_SHUFFLE_NONE,
    )
    boot["git_commit"] = git_sha(_WORKTREE_ROOT)
    boot["elapsed_min"] = round((time.time() - t0) / 60, 2)
    out_path.write_text(json.dumps(boot, indent=2))
    logger.info(
        "wrote %s (%d CTs, %.1f min)",
        out_path, len(boot.get("per_ct", {})),
        boot["elapsed_min"],
    )

    # Print top 10 by observed CMI.
    items = sorted(
        boot["per_ct"].items(), key=lambda kv: -kv[1]["observed_cmi"],
    )
    print("\nTop 10 CTs by observed CMI (bias-free Politis-Romano subsample CI):")
    for ct, v in items[:10]:
        if v.get("ci_pr_lo") is None:
            print(f"  {ct:42s}  obs={v['observed_cmi']:.4f}  CI=N/A (n_valid={v['n_valid_boots']})")
            continue
        print(
            f"  {ct:42s}  obs={v['observed_cmi']:.4f}  "
            f"PR-CI=[{v['ci_pr_lo']:.4f}, {v['ci_pr_hi']:.4f}]  "
            f"SE-CI=[{v['ci_se_lo']:.4f}, {v['ci_se_hi']:.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
