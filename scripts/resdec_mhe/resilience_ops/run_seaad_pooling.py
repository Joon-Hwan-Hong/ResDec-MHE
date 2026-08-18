"""Phase 6.1: random-effects pooling of the moderation interaction betas.

Pools the frozen moderation substrate's per-(cell_type, gene) interaction beta
ACROSS COHORTS with a DerSimonian-Laird random-effects meta-analysis. For one
SEA-AD region R the pool is 2-study: ROSMAP paired with region R
(ROSMAP+R). The three SEA-AD regions share donors and so are NOT independent
studies; each region is therefore pooled with ROSMAP SEPARATELY (run this driver
once per region), never all three at once.

Comparable scale (why z-standardize)
-------------------------------------
The two cohorts differ in cognitive battery, pathology assay, and dynamic range,
so their RAW interaction betas are not on a common scale and cannot be pooled
directly. Before each OLS the driver z-standardizes the cognition outcome, the
pathology, and the pair's expression vector (mean 0 / population SD 1) in BOTH
cohorts. z-standardization is a positive linear rescaling, so it leaves the
interaction SIGN unchanged (the pooled directional-agreement fraction matches the
raw sign concordance) while putting the magnitudes on a poolable z-scale.

The estimand is REUSED, never reimplemented: ``fit_pairs_z`` slices each frozen
pair's expression column and calls the DEPLOYED per-pair helper
:func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair`
(``cogn = b0 + b1*path + b2*gene + b3*(path*gene)`` OLS-HC3 with the
ill-conditioning guard) on the z-standardized inputs, mirroring
``sign_concordance.fit_frozen_pairs`` and additionally returning the HC3 standard
error the pooling needs.

Outputs (under ``--out-dir``):
- ``pooling_<region>.csv`` : per-pair ROSMAP + region betas/SEs and the pooled
  effect, CI, and heterogeneity diagnostics.
- ``pooling_<region>.json`` : the same per-pair records PLUS an aggregate block
  (n pooled, I2 median/quartiles, heterogeneous fraction, directional agreement,
  and the per-study beta arrays for forest plots).

BUILD-ONLY: defaults point at the real configs + frozen substrate; run it in the
execution session, not here.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.cohort_inference.interaction_term_de import _fit_one_pair
from src.analysis.replication.pooling import random_effects_meta
from src.data.cohorts.rosmap import RosmapCohort
from src.data.cohorts.seaad import SeaadCohort

logger = logging.getLogger("run_seaad_pooling")

_ROOT = Path(__file__).resolve().parents[3]

# The PRIMARY moderation cell of the replication, one construct per cohort. The
# pool combines the SAME estimand fit on each cohort's own primary constructs.
ROSMAP_OUTCOME = "cogn_global"
ROSMAP_PATHOLOGY = "gpath"
SEAAD_OUTCOME = "harmonized_composite"
SEAAD_PATHOLOGY = "neuropath_gpath_mirror"

DEFAULT_CONFIG = _ROOT / "configs" / "cohorts" / "seaad.yaml"
DEFAULT_ROSMAP_CONFIG = _ROOT / "configs" / "cohorts" / "rosmap.yaml"
DEFAULT_FROZEN = _ROOT / "outputs" / "replication" / "frozen_substrate.csv"
DEFAULT_OUT_DIR = _ROOT / "outputs" / "replication" / "seaad"

# Columns of the per-pair fit table returned by ``fit_pairs_z``.
_FIT_COLUMNS = ["cell_type", "gene", "beta", "se", "n_used"]

# On-disk per-pair pooling CSV schema (superset of the design-spec's required
# columns; extras se_pool/Q/tau2/k carried for the forest plot + audit).
_CSV_COLUMNS = [
    "cell_type",
    "gene",
    "rosmap_beta",
    "rosmap_se",
    "seaad_beta",
    "seaad_se",
    "beta_pool",
    "se_pool",
    "ci_lo",
    "ci_hi",
    "Q",
    "tau2",
    "I2",
    "p_het",
    "k",
]


def _zscore(x: NDArray, *, ddof: int = 0) -> NDArray:
    """z-standardize ``x`` to mean 0 / SD 1 over its finite entries.

    Non-finite entries stay non-finite (NaN - mean = NaN), so the downstream
    ``_fit_one_pair`` finite mask drops exactly the same donors it would on the
    raw inputs. ``ddof=0`` (population SD) matches the codebase's StandardScaler
    / harmonized-composite convention. A degenerate column (fewer than two
    finite values, or zero / non-finite SD) yields an all-NaN vector so the pair
    is emitted as a NaN row rather than dividing by zero.

    Each variable is standardized over its OWN marginal finite set (cognition,
    pathology, and each gene over their respective finite donors), not over the
    per-pair complete-case intersection those variables share in the OLS. Because
    z-standardization is a positive linear rescale, the interaction SIGN is
    unaffected and the pooled magnitudes stay comparable across cohorts to second
    order (any difference in per-variable vs joint SD is a small scalar factor).
    """
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if int(finite.sum()) < 2:
        return np.full(x.shape, np.nan, dtype=np.float64)
    mu = float(x[finite].mean())
    sd = float(x[finite].std(ddof=ddof))
    if not np.isfinite(sd) or sd <= 0.0:
        return np.full(x.shape, np.nan, dtype=np.float64)
    return (x - mu) / sd


def _absent_row(ct_name: str, gene_name: str) -> dict:
    """NaN row for a frozen pair whose CT or gene is absent from the cohort axes.

    No fit is attempted (there is no expression column to slice), so ``n_used``
    is 0. Should be 0 rows on real data since ROSMAP and SEA-AD share the same
    gene panel + 31-supercluster axis.
    """
    return {
        "cell_type": ct_name,
        "gene": gene_name,
        "beta": float("nan"),
        "se": float("nan"),
        "n_used": 0,
    }


def fit_pairs_z(
    pseudobulk: NDArray,
    cell_types: list[str],
    genes: list[str],
    cogn: NDArray,
    path: NDArray,
    frozen_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Fit the DEPLOYED interaction estimand on Z-STANDARDIZED inputs per pair.

    Mirrors :func:`src.analysis.replication.sign_concordance.fit_frozen_pairs`
    (slice ``gene_vec = pseudobulk[:, ct_idx, g_idx]`` and call the deployed
    :func:`src.analysis.cohort_inference.interaction_term_de._fit_one_pair`) with
    two differences required by the pooling:

    1. cognition, pathology, and the pair's expression vector are each
       z-standardized (:func:`_zscore`) before the OLS, putting the interaction
       beta on a cross-cohort-comparable z-scale. Cognition and pathology are
       z-standardized ONCE (they are the same across pairs); the expression
       vector is z-standardized PER PAIR. z-standardization is sign-preserving,
       so the returned ``sign(beta)`` matches a raw fit's sign.
    2. it returns the HC3 ``se`` (the pooling weight) alongside ``beta``.

    Parameters
    ----------
    pseudobulk
        Per-(subject, CT, gene) pseudobulk. Shape ``(n_subj, n_ct, n_gene)``.
    cell_types, genes
        Labels for pseudobulk axes 1 and 2.
    cogn, path
        Length-``n_subj`` cognition / pathology, ALREADY aligned to the
        pseudobulk row order (axis 0).
    frozen_pairs
        DataFrame with ``cell_type`` and ``gene`` columns (the frozen substrate).

    Returns
    -------
    pd.DataFrame
        One row per frozen pair, in ``frozen_pairs`` order, columns
        ``cell_type, gene, beta, se, n_used``. ``beta``/``se`` are the
        z-standardized interaction estimate + its HC3 SE, NaN for an
        absent / ill-conditioned / undersized pair (matching ``_fit_one_pair``).
    """
    pb = np.asarray(pseudobulk, dtype=np.float64)
    n_subj, n_ct, n_gene = pb.shape

    cogn_arr = np.asarray(cogn, dtype=np.float64)
    path_arr = np.asarray(path, dtype=np.float64)
    if cogn_arr.shape != (n_subj,):
        raise ValueError(f"cogn shape {cogn_arr.shape} != (n_subj,)=({n_subj},)")
    if path_arr.shape != (n_subj,):
        raise ValueError(f"path shape {path_arr.shape} != (n_subj,)=({n_subj},)")
    if len(cell_types) != n_ct:
        raise ValueError(f"len(cell_types)={len(cell_types)} != n_ct={n_ct}")
    if len(genes) != n_gene:
        raise ValueError(f"len(genes)={len(genes)} != n_gene={n_gene}")

    # Cognition / pathology are z-standardized ONCE (shared across all pairs).
    cogn_z = _zscore(cogn_arr)
    path_z = _zscore(path_arr)

    ct_to_idx = {name: i for i, name in enumerate(cell_types)}
    gene_to_idx = {name: i for i, name in enumerate(genes)}

    pairs = list(
        zip(
            frozen_pairs["cell_type"].astype(str).tolist(),
            frozen_pairs["gene"].astype(str).tolist(),
        )
    )
    rows: list[dict] = []
    for ct_name, gene_name in pairs:
        ct_idx = ct_to_idx.get(ct_name)
        g_idx = gene_to_idx.get(gene_name)
        if ct_idx is None or g_idx is None:
            logger.warning(
                "frozen pair (%s, %s) absent from cohort axes "
                "(ct_present=%s, gene_present=%s) -> NaN row",
                ct_name,
                gene_name,
                ct_idx is not None,
                g_idx is not None,
            )
            rows.append(_absent_row(ct_name, gene_name))
            continue
        gene_z = _zscore(pb[:, ct_idx, g_idx])
        fit = _fit_one_pair(
            ct_name=ct_name,
            gene_name=gene_name,
            cogn=cogn_z,
            path=path_z,
            gene_vec=gene_z,
        )
        rows.append(
            {
                "cell_type": ct_name,
                "gene": gene_name,
                "beta": fit["beta_interaction"],
                "se": fit["se_interaction"],
                "n_used": fit["n_used"],
            }
        )

    return pd.DataFrame(rows, columns=_FIT_COLUMNS)


def _fit_cohort_betas(
    cohort,
    outcome_name: str,
    pathology_name: str,
    frozen_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """z-standardized frozen-pair betas/SEs for one cohort.

    Pulls the cohort's pseudobulk + primary outcome/pathology, reindexes the
    per-subject series to the pseudobulk row order, and fits every frozen pair.
    """
    pb, subject_ids, cell_types, genes = cohort.pseudobulk()
    cogn = cohort.outcome(outcome_name).reindex(subject_ids).to_numpy(dtype=float)
    path = (
        cohort.pathology(pathology_name).reindex(subject_ids).to_numpy(dtype=float)
    )
    return fit_pairs_z(pb, cell_types, genes, cogn, path, frozen_pairs)


def _aggregate(pair_records: list[dict]) -> dict:
    """Aggregate block over the per-pair pooled records.

    Reports the pooled-pair count (k == 2), I2 median/quartiles and the
    heterogeneous fraction (p_het < 0.05) over pooled pairs, the directional
    agreement (sign(ROSMAP z-beta) == sign(region z-beta) over pairs where both
    are finite and non-zero), and the per-study beta arrays for forest plots.
    """
    k = np.array([p["k"] for p in pair_records], dtype=float)
    i2 = np.array([p["I2"] for p in pair_records], dtype=float)
    p_het = np.array([p["p_het"] for p in pair_records], dtype=float)
    rosmap_beta = np.array([p["rosmap_beta"] for p in pair_records], dtype=float)
    seaad_beta = np.array([p["seaad_beta"] for p in pair_records], dtype=float)

    pooled_mask = k == 2
    n_pooled = int(pooled_mask.sum())

    i2_pooled = i2[pooled_mask]
    i2_pooled = i2_pooled[np.isfinite(i2_pooled)]

    p_het_pooled = p_het[pooled_mask]
    het = np.isfinite(p_het_pooled) & (p_het_pooled < 0.05)
    n_het = int(het.sum())

    dir_eval = (
        np.isfinite(rosmap_beta)
        & np.isfinite(seaad_beta)
        & (rosmap_beta != 0.0)
        & (seaad_beta != 0.0)
    )
    dir_conc = dir_eval & (np.sign(rosmap_beta) == np.sign(seaad_beta))
    n_dir_eval = int(dir_eval.sum())
    n_dir_conc = int(dir_conc.sum())

    def _frac(num: int, den: int) -> float:
        return float(num) / float(den) if den > 0 else float("nan")

    def _q(a: NDArray, q: float) -> float:
        return float(np.quantile(a, q)) if a.size > 0 else float("nan")

    return {
        "n_pairs_total": len(pair_records),
        "n_pairs_pooled": n_pooled,
        "i2_median": _q(i2_pooled, 0.5),
        "i2_q25": _q(i2_pooled, 0.25),
        "i2_q75": _q(i2_pooled, 0.75),
        "n_heterogeneous": n_het,
        "frac_heterogeneous": _frac(n_het, n_pooled),
        "n_directional_evaluable": n_dir_eval,
        "n_directional_concordant": n_dir_conc,
        "directional_agreement": _frac(n_dir_conc, n_dir_eval),
        "forest": {
            "cell_type": [p["cell_type"] for p in pair_records],
            "gene": [p["gene"] for p in pair_records],
            "rosmap_beta": [p["rosmap_beta"] for p in pair_records],
            "rosmap_se": [p["rosmap_se"] for p in pair_records],
            "seaad_beta": [p["seaad_beta"] for p in pair_records],
            "seaad_se": [p["seaad_se"] for p in pair_records],
            "beta_pool": [p["beta_pool"] for p in pair_records],
            "ci_lo": [p["ci_lo"] for p in pair_records],
            "ci_hi": [p["ci_hi"] for p in pair_records],
        },
    }


def run_pooling(
    rosmap_cohort,
    seaad_cohort,
    frozen_df: pd.DataFrame,
    *,
    region: str,
    out_dir: Path,
    seaad_outcome: str = SEAAD_OUTCOME,
) -> dict:
    """Fit both cohorts on the frozen pairs, DL-pool per pair, write the CSV.

    Returns the summary dict (also serialized to the region JSON by ``main``).
    The two cohorts are fit independently on their own primary constructs, then
    each frozen pair's ``[rosmap_beta, region_beta]`` is pooled with
    :func:`src.analysis.replication.pooling.random_effects_meta` (2-study DL).

    ``seaad_outcome`` selects which SEA-AD cognition construct is fit, so the
    co-pathology-corrected composite pools through the same path as the shipped one.
    It reaches the FIT, not only the summary's provenance block: a version that
    recorded the name while fitting the module default would pool the uncorrected
    outcome under a corrected label, and nothing on disk would show the mismatch.
    The ROSMAP side is the fixed anchor and does not move with it.
    """
    frozen_pairs = frozen_df[["cell_type", "gene"]]

    rosmap_fits = _fit_cohort_betas(
        rosmap_cohort, ROSMAP_OUTCOME, ROSMAP_PATHOLOGY, frozen_pairs
    ).rename(columns={"beta": "rosmap_beta", "se": "rosmap_se", "n_used": "rosmap_n_used"})
    seaad_fits = _fit_cohort_betas(
        seaad_cohort, seaad_outcome, SEAAD_PATHOLOGY, frozen_pairs
    ).rename(columns={"beta": "seaad_beta", "se": "seaad_se", "n_used": "seaad_n_used"})

    # Align by (cell_type, gene); how="left" on frozen_pairs preserves order.
    merged = frozen_pairs.merge(
        rosmap_fits, on=["cell_type", "gene"], how="left", validate="one_to_one"
    ).merge(
        seaad_fits, on=["cell_type", "gene"], how="left", validate="one_to_one"
    )

    pair_records: list[dict] = []
    for row in merged.itertuples(index=False):
        pooled = random_effects_meta(
            [row.rosmap_beta, row.seaad_beta],
            [row.rosmap_se, row.seaad_se],
        )
        pair_records.append(
            {
                "cell_type": row.cell_type,
                "gene": row.gene,
                "rosmap_beta": float(row.rosmap_beta),
                "rosmap_se": float(row.rosmap_se),
                "rosmap_n_used": int(row.rosmap_n_used),
                "seaad_beta": float(row.seaad_beta),
                "seaad_se": float(row.seaad_se),
                "seaad_n_used": int(row.seaad_n_used),
                "beta_pool": pooled["beta_pool"],
                "se_pool": pooled["se_pool"],
                "ci_lo": pooled["ci_lo"],
                "ci_hi": pooled["ci_hi"],
                "Q": pooled["Q"],
                "tau2": pooled["tau2"],
                "I2": pooled["I2"],
                "p_het": pooled["p_het"],
                "k": pooled["k"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"pooling_{region}.csv"
    pd.DataFrame(pair_records)[_CSV_COLUMNS].to_csv(csv_path, index=False)

    aggregate = _aggregate(pair_records)
    logger.info(
        "[%s] pooled %d/%d pairs  I2 median=%.1f  heterogeneous(p<0.05)=%d/%d  "
        "directional agreement=%d/%d (%.3f)",
        region,
        aggregate["n_pairs_pooled"],
        aggregate["n_pairs_total"],
        aggregate["i2_median"],
        aggregate["n_heterogeneous"],
        aggregate["n_pairs_pooled"],
        aggregate["n_directional_concordant"],
        aggregate["n_directional_evaluable"],
        aggregate["directional_agreement"],
    )

    return {
        "region": region,
        "rosmap_outcome": ROSMAP_OUTCOME,
        "rosmap_pathology": ROSMAP_PATHOLOGY,
        "seaad_outcome": seaad_outcome,
        "seaad_pathology": SEAAD_PATHOLOGY,
        "n_frozen_pairs": int(len(frozen_df)),
        "pooling_csv": str(csv_path),
        "pairs": pair_records,
        "aggregate": aggregate,
    }


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=["DFC", "MTG", "MEC"], default="DFC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--rosmap-config", type=Path, default=DEFAULT_ROSMAP_CONFIG
    )
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    # Mirrors the --outcomes seam on the two replication drivers. Defaulted, never
    # required: changing the default would retroactively alter what every pooling_*.json
    # already on disk means.
    parser.add_argument(
        "--seaad-outcome", default=SEAAD_OUTCOME,
        help=f"SEA-AD cognition construct to fit (default: {SEAAD_OUTCOME}).",
    )
    args = parser.parse_args(argv)

    rosmap_cohort = RosmapCohort.from_config(args.rosmap_config)
    seaad_cohort = SeaadCohort.from_config(args.config, region=args.region)
    frozen_df = pd.read_csv(args.frozen)
    logger.info(
        "Loaded frozen substrate: %d pairs <- %s", len(frozen_df), args.frozen
    )

    summary = run_pooling(
        rosmap_cohort,
        seaad_cohort,
        frozen_df,
        region=args.region,
        out_dir=args.out_dir,
        seaad_outcome=args.seaad_outcome,
    )

    json_path = args.out_dir / f"pooling_{args.region}.json"
    # allow_nan=True: an empty-denominator fraction / single-study I2 is NaN and
    # Python's json round-trips the non-strict NaN token back to float('nan').
    json_path.write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    logger.info("Wrote pooling summary -> %s", json_path)
    return summary


if __name__ == "__main__":
    main()
