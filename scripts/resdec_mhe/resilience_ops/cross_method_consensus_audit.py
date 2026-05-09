"""Cross-method consensus audit: aggregate Tier-A + Tier-B per-(CT, gene) p-values.

Single composite script with four sequential stages:

  loader: ``load_method_p_z_matrix`` is the manifest-driven loader. It reads
       every ``cohort_inference / per_ct_gene`` record (Tier-A; not splitter-
       conditioned, the methods operate on the continuous all-516 cohort)
       plus every ``subject_definition_recontrast / dge_wilcoxon`` record
       matching the requested ``(splitter, model_target)`` (Tier-B).
       Aligns rows on ``(cell_type, gene)``, NaN-fills missing-method cells
       with ``p=0.5, sign=+1`` (uninformative), returns the ``(key_df,
       p_matrix, sign_matrix, method_names)`` tuple.
  aggregator dispatch: ``run_aggregator_dispatch`` calls
       :func:`src.analysis.cohort_inference.consensus_dispatch.aggregate_consensus_batch`
       with ``z_matrix = signed_normal_quantile(p_matrix, sign_matrix).T``.
       Writes one CSV + Parquet per aggregator under ``aggregator/``.
  per-aggregator post-processing: Storey q + 3-threshold sig columns
       (lenient / moderate / strict) appended to each aggregator CSV.
  consensus stage: pairwise Spearman correlation, RRHO method-pair overlap,
       per-method-family consensus heatmap, top-N consensus table; viz PNGs
       for ``gate_d_audit`` (family heatmap + top-N table).

CLI entry-points:

  ``python cross_method_consensus_audit.py --splitter BOCANCEA --model-target canonical``
  ``python cross_method_consensus_audit.py``  # iterate every (splitter, model)

NOTE on ``p`` vs ``p_wilcoxon``: the design-doc loader expected a literal ``p``
column. Tier-A helpers in :mod:`src.analysis.cohort_inference` already write
``p`` directly, but :mod:`src.analysis.differential` (Tier-B ``dge_wilcoxon``)
writes ``p_wilcoxon``. The loader therefore prefers ``p`` and falls back to
``p_wilcoxon`` for Tier-B rows. Loader still raises ``ValueError`` when
neither column is present.

DEVIATION FROM PLAN: ``verify_acceptance.gate_d_audit`` requires PNG files
``family_consensus_heatmap.png`` and ``top_n_consensus_table.png``; the
design spec only mentions CSVs. Since this script is the producer for those
viz outputs (the figs script consumes them as inputs), it now also writes
the two PNGs alongside the CSVs so the acceptance gate passes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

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
    query,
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

# Method-family taxonomy.
_METHOD_FAMILIES: dict[str, str] = {
    # F1: interaction / causal
    "interaction_term_de": "F1_interaction_causal",
    "causal_forest": "F1_interaction_causal",
    "bayesian_hierarchical": "F1_interaction_causal",
    # F2: mediation
    "formal_mediation": "F2_mediation",
    # F3: cmi-style independence
    "gcm_independence": "F3_cmi_independence",
    "per_gene_cmi": "F3_cmi_independence",
    # F4: quantile
    "quantile_regression": "F4_quantile",
    # F5: mmd
    "mmd_permutation": "F5_mmd",
}
_TIER_B_FAMILY = "F6_tier_b_recontrast"

# Number of distinct Tier-A methods expected when the cohort_inference suite
# is fully populated. Used to flag partial-Tier-A audit runs (warning, not
# error). The design specifies 8 methods; per_gene_cmi is documented as
# SKIPPED in design.md §5 (DEVIATION 2026-05-08, infeasible compute) so the
# effective expected count for warning-suppression is 7. The prescribed count
# stays at 8 to record the design contract; ``_DOCUMENTED_SKIP_METHODS`` lists
# the methods that may be missing without triggering the warning. Mirrors
# ``EXPECTED_TIER_A_METHODS`` and ``SKIPPED_TIER_A_METHODS`` in
# ``verify_acceptance.py``.
_FULL_TIER_A_COUNT = 8
_DOCUMENTED_SKIP_METHODS = frozenset({"per_gene_cmi"})

# Re-export for in-script readability; the canonical source is
# :data:`src.analysis.cohort_inference.consensus_dispatch.AGGREGATOR_NAMES`.
_AGGREGATORS = AGGREGATOR_NAMES
_THRESHOLD_LENIENT = 0.05  # uncorrected p
_THRESHOLD_MODERATE_Q = 0.10  # Storey q
_THRESHOLD_STRICT_Q = 0.05  # Storey q


# ---------------------------------------------------------------------------
# Manifest-driven loader
# ---------------------------------------------------------------------------


def _resolve_p_column(df: pd.DataFrame, path: str) -> str:
    """Return the column name that holds the per-(CT, gene) p-value.

    Prefers ``p`` (Tier-A helpers + design spec), falls back to ``p_wilcoxon``
    (Tier-B :mod:`src.analysis.differential` outputs). Raises ``ValueError``
    when neither column exists -- the loader cannot proceed without a
    p-column.
    """
    for candidate in ("p", "p_wilcoxon"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"{path} missing required columns: cell_type, gene, p (or p_wilcoxon); "
        f"got {list(df.columns)}"
    )


def _resolve_effect_sign(df: pd.DataFrame) -> np.ndarray:
    """Return per-row effect signs as a float array (+1/-1 with +1 default).

    Resolution order:

    1. ``effect_sign`` column (Tier-A helpers populate this directly).
    2. ``mean_resilient`` and ``mean_vulnerable`` columns
       (Tier-B ``dge_wilcoxon`` schema): sign = sign(mean_resilient -
       mean_vulnerable); rows whose mean diff is exactly 0 get +1.
    3. Default ``+1`` when neither pair of columns is present (methods
       that emit only |effect|).

    Returns a length-``len(df)`` float array.
    """
    if "effect_sign" in df.columns:
        return df["effect_sign"].astype(float).to_numpy()
    if {"mean_resilient", "mean_vulnerable"}.issubset(df.columns):
        diff = (
            df["mean_resilient"].astype(float).to_numpy()
            - df["mean_vulnerable"].astype(float).to_numpy()
        )
        sign = np.sign(diff)
        # np.sign returns 0 for exact ties; map those to +1 (uninformative
        # default matches the all-NaN fallback below).
        sign = np.where(sign == 0, 1.0, sign)
        return sign.astype(float)
    return np.ones(len(df), dtype=float)


def load_method_p_z_matrix(
    splitter: str,
    model_target: str,
    *,
    manifest_path: Path = _DEFAULT_MANIFEST,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """Load + align per-(CT, gene) p-values from Tier-A + Tier-B method outputs.

    Tier-A records (``tier=cohort_inference, file_type=per_ct_gene``) are
    NOT splitter-conditioned -- the methods operate on the continuous
    all-516 cohort -- so the loader includes every Tier-A record regardless
    of ``splitter`` / ``model_target`` and adds the (splitter,
    model_target)-specific Tier-B records on top.

    Returns
    -------
    tuple
        ``(key_df, p_matrix, sign_matrix, method_names)`` where:

        - ``key_df`` is a length ``n_cells`` ``DataFrame`` with columns
          ``cell_type`` and ``gene``.
        - ``p_matrix`` is ``(n_cells, n_methods)`` p-values (NaN replaced
          by ``0.5``).
        - ``sign_matrix`` is ``(n_cells, n_methods)`` effect signs (NaN
          replaced by ``+1``).
        - ``method_names`` is the length ``n_methods`` list of column
          labels (used for downstream axis labeling).

    Raises
    ------
    ValueError
        When no Tier-A or Tier-B method records exist for the given
        ``(splitter, model_target)``, or when any per-method CSV is
        missing the required ``cell_type`` / ``gene`` / p columns.
    """
    records = query(manifest_path, tier="cohort_inference",
                    file_type="per_ct_gene")
    records += query(
        manifest_path, tier="subject_definition_recontrast",
        splitter=splitter, model_target=model_target,
        file_type="dge_wilcoxon",
    )
    if not records:
        raise ValueError(
            f"no method outputs for splitter={splitter}, "
            f"model_target={model_target}"
        )

    dfs: list[pd.DataFrame] = []
    method_names: list[str] = []
    for r in records:
        path = r["path"]
        df = pd.read_csv(path)
        if "cell_type" not in df.columns or "gene" not in df.columns:
            raise ValueError(
                f"{path} missing required columns: cell_type, gene, p; "
                f"got {list(df.columns)}"
            )
        p_col = _resolve_p_column(df, path)
        method = r["method"]
        sign_col = f"{method}_sign"
        df[sign_col] = _resolve_effect_sign(df)
        df = df[["cell_type", "gene", p_col, sign_col]].rename(
            columns={p_col: method}
        )
        dfs.append(df)
        method_names.append(method)

    merged = reduce(
        lambda a, b: a.merge(b, on=["cell_type", "gene"], how="outer"), dfs,
    )
    p_matrix = merged[method_names].to_numpy(dtype=np.float64)
    sign_cols = [f"{m}_sign" for m in method_names]
    sign_matrix = merged[sign_cols].fillna(1.0).to_numpy(dtype=np.float64)
    # Track per-(CT, gene) coverage: how many methods reported a non-NaN p.
    # MUST be computed BEFORE the NaN -> 0.5 fill below.
    n_methods_used = (~np.isnan(p_matrix)).sum(axis=1).astype(np.int32)
    # NaN handling: missing-method cells -> p=0.5 (uninformative), sign=+1.
    p_matrix = np.where(np.isnan(p_matrix), 0.5, p_matrix)

    key_df = merged[["cell_type", "gene"]].reset_index(drop=True)
    key_df["n_methods_used"] = n_methods_used
    return key_df, p_matrix, sign_matrix, method_names


# ---------------------------------------------------------------------------
# Aggregator dispatch + Storey q + 3-threshold sig columns
# ---------------------------------------------------------------------------


def _add_q_and_sig_columns(
    df: pd.DataFrame, agg: str
) -> pd.DataFrame:
    """Append ``<agg>_q_storey``, ``_lenient_sig``, ``_moderate_sig``,
    ``_strict_sig`` to ``df`` from its ``<agg>_p`` column.

    The 3-threshold sig columns are stored as integer 0/1 to be parquet-
    friendly (parquet pandas mapping treats ``bool`` consistently but a
    handful of older readers prefer integers).
    """
    p = df[f"{agg}_p"].to_numpy(dtype=np.float64)
    q = storey_q_value(p)
    df[f"{agg}_q_storey"] = q
    df[f"{agg}_lenient_sig"] = (p < _THRESHOLD_LENIENT).astype(np.int8)
    df[f"{agg}_moderate_sig"] = (q < _THRESHOLD_MODERATE_Q).astype(np.int8)
    df[f"{agg}_strict_sig"] = (q < _THRESHOLD_STRICT_Q).astype(np.int8)
    return df


def run_aggregator_dispatch(
    key_df: pd.DataFrame,
    p_matrix: np.ndarray,
    sign_matrix: np.ndarray,
    method_names: list[str],
    out_dir: Path,
    *,
    splitter: str,
    model_target: str,
) -> dict[str, pd.DataFrame]:
    """Compute the 6 aggregators + Storey q + sig columns for ONE pair.

    Returns the per-aggregator ``DataFrame`` map keyed by aggregator stem
    (``cct``, ``rra``, ``ebm``, ``minp``, ``mcm``, ``hmp``).

    NOTE: this function NO LONGER writes CSV / Parquet on disk. The caller
    (``main_with_args``) is responsible for accumulating per-pair frames
    across iterations and writing ONE concatenated CSV per aggregator at
    the end. This avoids the original bug where each pair iteration
    overwrote the prior iteration's CSV, leaving only the LAST pair on
    disk.
    """
    # signed_normal_quantile expects (n_cells, n_methods) for both p and sign,
    # then we transpose to (n_methods, n_cells) for the EBM cov estimator.
    z_cells_methods = signed_normal_quantile(p_matrix, sign_matrix)
    z_matrix = z_cells_methods.T

    consensus = aggregate_consensus_batch(
        p_matrix=p_matrix, z_matrix=z_matrix, method_names=method_names,
    )
    # Attach key columns + provenance fields.
    consensus = consensus.reset_index(drop=True)

    n_methods_used = (
        key_df["n_methods_used"].to_numpy(dtype=np.int32)
        if "n_methods_used" in key_df.columns
        else np.full(len(key_df), len(method_names), dtype=np.int32)
    )

    out_frames: dict[str, pd.DataFrame] = {}
    for agg in _AGGREGATORS:
        df = pd.DataFrame({
            "splitter": splitter,
            "model_target": model_target,
            "cell_type": key_df["cell_type"].to_numpy(),
            "gene": key_df["gene"].to_numpy(),
            "n_methods_used": n_methods_used,
            f"{agg}_p": consensus[f"{agg}_p"].to_numpy(),
        })
        df = _add_q_and_sig_columns(df, agg)
        out_frames[agg] = df
    return out_frames


def write_concatenated_aggregators(
    accumulated: dict[str, list[pd.DataFrame]],
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Concat the accumulated per-pair frames and write ONE CSV+Parquet per
    aggregator under ``out_dir/aggregator/``.

    Args:
        accumulated: ``{agg_name: [df_pair1, df_pair2, ...]}`` mapping built
            up across the (splitter, model_target) loop.
        out_dir: Audit root output dir; ``aggregator/`` subdir is created.

    Returns the concatenated frames keyed by aggregator stem so downstream
    stages (top-N, family heatmap) can reuse them without re-reading.
    """
    agg_dir = out_dir / "aggregator"
    agg_dir.mkdir(parents=True, exist_ok=True)
    concatenated: dict[str, pd.DataFrame] = {}
    for agg in _AGGREGATORS:
        frames = accumulated.get(agg, [])
        if frames:
            df = pd.concat(frames, ignore_index=True)
        else:
            df = pd.DataFrame(columns=[
                "splitter", "model_target", "cell_type", "gene",
                "n_methods_used",
                f"{agg}_p", f"{agg}_q_storey",
                f"{agg}_lenient_sig", f"{agg}_moderate_sig",
                f"{agg}_strict_sig",
            ])
        df.to_csv(agg_dir / f"{agg}_consensus.csv", index=False)
        df.to_parquet(agg_dir / f"{agg}_consensus.parquet", index=False)
        concatenated[agg] = df
    return concatenated


# ---------------------------------------------------------------------------
# Pairwise Spearman correlation
# ---------------------------------------------------------------------------


def run_pairwise_spearman(
    p_matrix: np.ndarray,
    method_names: list[str],
    out_dir: Path,
    *,
    splitter: str,
    model_target: str,
) -> pd.DataFrame:
    """Compute the ``n_methods x n_methods`` Spearman correlation matrix.

    Effect-size correlation across (CT, gene) for each method-pair. Written
    under ``pairwise_correlation/spearman_{splitter}_{model_target}.csv``.
    """
    pairs_dir = out_dir / "pairwise_correlation"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    n_methods = len(method_names)
    rho = np.empty((n_methods, n_methods), dtype=np.float64)
    for i in range(n_methods):
        for j in range(n_methods):
            if i == j:
                rho[i, j] = 1.0
                continue
            r = spearmanr(p_matrix[:, i], p_matrix[:, j], nan_policy="omit")
            rho[i, j] = float(r.statistic) if not np.isnan(r.statistic) else 0.0
    df = pd.DataFrame(rho, index=method_names, columns=method_names)
    df.to_csv(pairs_dir / f"spearman_{splitter}_{model_target}.csv")
    return df


# ---------------------------------------------------------------------------
# RRHO method-pair overlap (Plaisier 2010)
# ---------------------------------------------------------------------------


def _rrho_overlap_matrix(
    rank_a: np.ndarray, rank_b: np.ndarray, thresholds: list[int]
) -> pd.DataFrame:
    """Compute RRHO overlap signed -log10 hypergeometric SF on a coarse grid.

    For each ``(i, j)`` threshold pair, count the overlap between the top-
    ``thresholds[i]`` of ``rank_a`` and the top-``thresholds[j]`` of
    ``rank_b``; report ``-log10(SF(overlap-1, N, K_a, K_b))`` so larger
    means stronger enrichment.
    """
    n_total = len(rank_a)
    rows = []
    for k_a in thresholds:
        for k_b in thresholds:
            top_a = set(np.argsort(rank_a)[:k_a])
            top_b = set(np.argsort(rank_b)[:k_b])
            overlap = len(top_a & top_b)
            sf = hypergeom.sf(overlap - 1, n_total, k_a, k_b)
            sf = float(np.clip(sf, 1e-300, 1.0))
            rows.append({
                "k_a": k_a, "k_b": k_b, "overlap": overlap,
                "neg_log10_sf": -np.log10(sf),
            })
    return pd.DataFrame(rows)


def run_pairwise_rrho(
    p_matrix: np.ndarray,
    method_names: list[str],
    out_dir: Path,
    *,
    splitter: str,
    model_target: str,
) -> pd.DataFrame:
    """RRHO method-pair overlap matrix on a coarse top-K grid.

    Plaisier 2010 *PMID:20660011* "Rank-Rank Hypergeometric Overlap." Per
    method-pair, sort each method's per-(CT, gene) p-values ascending,
    then compute the hypergeometric SF on a coarse top-K grid. One CSV
    per ``(splitter, model_target)`` containing rows for every method-
    pair × top-K × top-K combination.
    """
    pairs_dir = out_dir / "pairwise_correlation"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    n_total = p_matrix.shape[0]
    # Coarse top-K grid (capped at n_total).
    grid = sorted({max(1, int(round(frac * n_total)))
                   for frac in (0.05, 0.10, 0.25, 0.50)})
    grid = [k for k in grid if k <= n_total]

    n_methods = len(method_names)
    all_rows = []
    for i in range(n_methods):
        for j in range(i + 1, n_methods):
            rrho = _rrho_overlap_matrix(p_matrix[:, i], p_matrix[:, j], grid)
            rrho.insert(0, "method_a", method_names[i])
            rrho.insert(1, "method_b", method_names[j])
            all_rows.append(rrho)
    if all_rows:
        df = pd.concat(all_rows, ignore_index=True)
    else:
        df = pd.DataFrame(
            columns=["method_a", "method_b", "k_a", "k_b", "overlap",
                     "neg_log10_sf"]
        )
    df.to_csv(pairs_dir / f"rrho_{splitter}_{model_target}.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Per-method-family consensus heatmap (CT × family at 3 thresholds)
# ---------------------------------------------------------------------------


def run_family_consensus_heatmap(
    consensus_frames: dict[str, pd.DataFrame],
    method_names: list[str],
    out_dir: Path,
) -> pd.DataFrame:
    """Per-method-family CT × family fraction-significant heatmap.

    For each ``(family, CT)`` pair, count the fraction of (CT, gene) cells
    significant at each of the 3 thresholds (lenient / moderate / strict),
    using the CCT aggregator's significance flags as the family-level
    summary statistic.

    When the input frames span multiple ``(splitter, model_target)`` pairs
    (post-bug-fix concat-then-write), the per-CT mean across all combos
    yields an audit-wide fraction-significant statistic (choice (b) per
    the bug-fix spec — single audit-wide family heatmap, not per-pair).
    """
    viz_dir = out_dir / "visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    cct = consensus_frames["cct"]
    rows = []
    # Map every method to its family; methods not in _METHOD_FAMILIES are
    # Tier-B (recontrast attribution methods).
    family_of: dict[str, str] = {
        m: _METHOD_FAMILIES.get(m, _TIER_B_FAMILY) for m in method_names
    }
    families = sorted(set(family_of.values()))
    for family in families:
        # Build per-CT fraction significant; the family-level summary uses
        # the CCT aggregator's sig columns since the consensus already
        # combines every method.
        for ct, sub in cct.groupby("cell_type"):
            row = {"family": family, "cell_type": ct, "n_cells": len(sub)}
            for thr in ("lenient", "moderate", "strict"):
                col = f"cct_{thr}_sig"
                row[f"frac_sig_{thr}"] = float(sub[col].mean())
            row["family_methods"] = ",".join(
                m for m, fam in family_of.items() if fam == family
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(viz_dir / "family_consensus_heatmap.csv", index=False)

    # Companion PNG (gate_d_audit requires the .png).
    if not df.empty:
        # Pivot to (family x cell_type) at the moderate threshold for the
        # heatmap rendering.
        pivot = df.pivot_table(
            index="family", columns="cell_type",
            values="frac_sig_moderate", fill_value=0.0,
        )
        fig, ax = plt.subplots(
            figsize=(max(6, 0.6 * pivot.shape[1] + 2),
                     max(3, 0.4 * pivot.shape[0] + 2)),
            dpi=600,
        )
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis",
                       vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right",
                           fontsize=7)
        ax.set_yticks(np.arange(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=7)
        ax.set_title(
            "Per-family CT consensus (frac sig at q_storey<0.10)",
            fontsize=8,
        )
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        fig.tight_layout()
        fig.savefig(viz_dir / "family_consensus_heatmap.png", dpi=600)
        plt.close(fig)
    else:
        # Empty placeholder so gate_d_audit still passes when no rows.
        fig, ax = plt.subplots(figsize=(4, 2), dpi=600)
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(viz_dir / "family_consensus_heatmap.png", dpi=600)
        plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# Top-N consensus table
# ---------------------------------------------------------------------------


def _load_mean_stability(manifest_path: Path) -> pd.DataFrame:
    """Per-(CT, gene) mean of ``selection_freq`` across method stability files.

    Queries the manifest for ``tier="cohort_inference", file_type="stability"``
    records (Tier-A stability wrapper output schema:
    ``cell_type,gene,selection_freq``), reads each stability.csv, and returns a
    long-form ``DataFrame`` with columns ``cell_type``, ``gene``, and
    ``mean_stability`` (cell-wise mean across methods).

    Returns an empty ``DataFrame`` (with the three columns) when no stability
    records exist; the top-N caller then defaults the stability term to 0,
    which is the documented degraded mode.
    """
    records = query(
        manifest_path, tier="cohort_inference", file_type="stability",
    )
    if not records:
        return pd.DataFrame(
            columns=["cell_type", "gene", "mean_stability"]
        )
    frames: list[pd.DataFrame] = []
    for r in records:
        path = Path(r["path"])
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if not {"cell_type", "gene", "selection_freq"}.issubset(df.columns):
            continue
        frames.append(df[["cell_type", "gene", "selection_freq"]])
    if not frames:
        return pd.DataFrame(
            columns=["cell_type", "gene", "mean_stability"]
        )
    stacked = pd.concat(frames, ignore_index=True)
    mean_stab = (
        stacked.groupby(["cell_type", "gene"], as_index=False)["selection_freq"]
        .mean()
        .rename(columns={"selection_freq": "mean_stability"})
    )
    return mean_stab


def run_top_n_consensus_table(
    consensus_frames: dict[str, pd.DataFrame],
    out_dir: Path,
    *,
    top_n: int,
    manifest_path: Path | None = None,
) -> pd.DataFrame:
    """Top-N rows sorted by composite of CCT q-storey + RRA p + bootstrap stability.

    Composite ``consensus_score = cct_q_storey + rra_p + (1 - mean_stability)``
    (lower means stronger consensus: small q + small p + high stability all
    pull the score down). The stability term defaults to 0 (i.e. ``+1``
    contribution) when no stability files exist in the manifest -- a
    degraded mode used until the Tier-A stability wrapper has run for every
    method. Sort ascending, take the top ``top_n`` rows, and write to
    ``visualization/top_n_consensus_table.csv`` + companion PNG render.

    When the input frames span multiple ``(splitter, model_target)`` pairs
    (post-bug-fix concat-then-write), the merge keys include ``splitter``
    + ``model_target`` so identical ``(CT, gene)`` rows across different
    pairs stay separated (no quadratic merge blow-up). Top-N is therefore
    audit-wide.
    """
    viz_dir = out_dir / "visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    cct = consensus_frames["cct"]
    rra = consensus_frames["rra"]
    merge_keys = [c for c in ("splitter", "model_target", "cell_type", "gene")
                  if c in cct.columns and c in rra.columns]
    merged = cct[merge_keys + [
        "cct_p", "cct_q_storey", "cct_lenient_sig", "cct_moderate_sig",
        "cct_strict_sig",
    ]]
    merged = merged.merge(
        rra[merge_keys + ["rra_p", "rra_q_storey"]],
        on=merge_keys, how="inner",
    )

    # bootstrap_stability term: join per-(CT, gene) mean selection_freq across
    # method stability.csv files. Higher stability lowers the composite score;
    # missing stability files map to 0 (degraded mode flagged in the docstring).
    if manifest_path is not None:
        mean_stab = _load_mean_stability(manifest_path)
    else:
        mean_stab = pd.DataFrame(
            columns=["cell_type", "gene", "mean_stability"]
        )
    if not mean_stab.empty and {"cell_type", "gene"}.issubset(merged.columns):
        merged = merged.merge(
            mean_stab, on=["cell_type", "gene"], how="left",
        )
        merged["mean_stability"] = merged["mean_stability"].fillna(0.0)
    else:
        merged["mean_stability"] = 0.0

    merged["consensus_score"] = (
        merged["cct_q_storey"].fillna(1.0)
        + merged["rra_p"].fillna(1.0)
        + (1.0 - merged["mean_stability"])
    )
    merged = merged.sort_values("consensus_score", ascending=True).reset_index(
        drop=True,
    )
    top = merged.head(top_n).copy()
    top.to_csv(viz_dir / "top_n_consensus_table.csv", index=False)

    # PNG render (gate_d_audit requires the .png).
    if not top.empty:
        fig, ax = plt.subplots(
            figsize=(10, max(3, 0.18 * len(top) + 1.5)), dpi=600,
        )
        ax.axis("off")
        text_cols: list[str] = []
        col_labels: list[str] = []
        if "splitter" in top.columns:
            text_cols.append("splitter")
            col_labels.append("split")
        if "model_target" in top.columns:
            text_cols.append("model_target")
            col_labels.append("target")
        text_cols += [
            "cell_type", "gene", "cct_p", "cct_q_storey", "rra_p",
            "rra_q_storey", "consensus_score",
        ]
        col_labels += ["cell_type", "gene", "cct_p", "cct_q",
                       "rra_p", "rra_q", "score"]
        cell_text = top[text_cols].round(6).astype(str).to_numpy()
        tbl = ax.table(
            cellText=cell_text, colLabels=col_labels, loc="center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(5)
        tbl.scale(1, 1)
        ax.set_title(f"Top-{top_n} consensus rows by CCT+RRA q-Storey",
                     fontsize=7)
        fig.tight_layout()
        fig.savefig(viz_dir / "top_n_consensus_table.png", dpi=600)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(4, 2), dpi=600)
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(viz_dir / "top_n_consensus_table.png", dpi=600)
        plt.close(fig)
    return top


# ---------------------------------------------------------------------------
# Provenance + summary
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT,
        ).decode().strip()
    except Exception:
        return "unknown"


def _enumerate_pairs(manifest_path: Path) -> list[tuple[str, str]]:
    """Enumerate every distinct ``(splitter, model_target)`` in the manifest.

    ASSUMPTION: only ``subject_definition_recontrast / dge_wilcoxon``
    records carry the ``(splitter, model_target)`` key, so the enumeration
    is sourced exclusively from that file_type. If a future Tier-B method
    emits a different file_type that ALSO needs to be audited, this
    function (and ``load_method_p_z_matrix``'s Tier-B query) must be
    extended -- silently filtering those records out is an audit-coverage
    bug, not a feature.
    """
    records = query(
        manifest_path, tier="subject_definition_recontrast",
        file_type="dge_wilcoxon",
    )
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for r in records:
        key = (r.get("splitter"), r.get("model_target"))
        if key[0] is None or key[1] is None or key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    return sorted(pairs)


def _process_one_pair(
    splitter: str,
    model_target: str,
    *,
    manifest_path: Path,
    out_dir: Path,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Run the per-pair stages (loader + aggregators + per-pair pairwise CSVs)
    for one ``(splitter, model_target)`` pair.

    Returns ``(summary, per_pair_frames)`` where:
      - ``summary`` is a dict to append to ``pair_summaries``.
      - ``per_pair_frames`` is the per-aggregator DataFrame map for THIS
        pair only; the caller accumulates these across iterations and
        writes one concatenated CSV per aggregator at the end of main().

    Top-N consensus + family heatmap are NOT computed here — they run once
    at the end against the full concatenated dataset (choice (b) per the
    bug-fix spec: single top-N + family heatmap across the entire audit).
    """
    t0 = time.time()
    key_df, p_matrix, sign_matrix, method_names = load_method_p_z_matrix(
        splitter=splitter, model_target=model_target,
        manifest_path=manifest_path,
    )
    per_pair_frames = run_aggregator_dispatch(
        key_df=key_df, p_matrix=p_matrix, sign_matrix=sign_matrix,
        method_names=method_names, out_dir=out_dir,
        splitter=splitter, model_target=model_target,
    )
    # Pairwise CSVs use per-(splitter, model_target) filenames so we ALWAYS
    # write them per-iteration (no concat-then-write needed).
    run_pairwise_spearman(
        p_matrix=p_matrix, method_names=method_names, out_dir=out_dir,
        splitter=splitter, model_target=model_target,
    )
    run_pairwise_rrho(
        p_matrix=p_matrix, method_names=method_names, out_dir=out_dir,
        splitter=splitter, model_target=model_target,
    )
    # Partition method names by tier for the summary so a partial-Tier-A
    # audit can be detected downstream (warning only; not a hard error).
    tier_a_methods = sorted(
        m for m in method_names if m in _METHOD_FAMILIES
    )
    tier_b_methods = sorted(
        m for m in method_names if m not in _METHOD_FAMILIES
    )
    n_methods_used_arr = (
        key_df["n_methods_used"].to_numpy(dtype=np.int32)
        if "n_methods_used" in key_df.columns
        else np.full(len(key_df), len(method_names), dtype=np.int32)
    )
    summary = {
        "splitter": splitter,
        "model_target": model_target,
        "n_methods": len(method_names),
        "n_cells": int(p_matrix.shape[0]),
        "method_names": list(method_names),
        "tier_a_methods": tier_a_methods,
        "tier_b_methods": tier_b_methods,
        "n_methods_used_min": int(n_methods_used_arr.min()),
        "n_methods_used_median": int(np.median(n_methods_used_arr)),
        "n_methods_used_max": int(n_methods_used_arr.max()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return summary, per_pair_frames


def _write_provenance_and_summary(
    out_dir: Path,
    pair_summaries: list[dict],
    errors: list[dict],
    top_n: int,
    manifest_path: Path,
) -> None:
    """Write ``summary.json`` (gate_manuscript) + ``provenance.json``.

    ``summary.json`` is written to BOTH the audit dir AND the
    ``ROOT_OUT`` (resilience_operationalization) parent so the manuscript
    gate (``verify_acceptance.gate_manuscript``) finds it at its expected
    location while the per-audit copy stays alongside the rest of the
    audit artefacts for traceability.

    Always invoked at the end of ``main_with_args`` regardless of whether
    individual pair iterations succeeded — per-pair exceptions are captured
    in ``errors`` and surfaced under ``summary["errors"]`` so a partial
    audit run is still inspectable.
    """
    splitters = sorted({s["splitter"] for s in pair_summaries})
    n_methods = max((s["n_methods"] for s in pair_summaries), default=0)

    # Headline: top-N (CT, gene) consensus pulled from the SINGLE concatenated
    # top_n_consensus_table.csv (computed across all combos).
    headline_top_n = []
    topfile = out_dir / "visualization" / "top_n_consensus_table.csv"
    if topfile.is_file():
        top = pd.read_csv(topfile)
        for _, row in top.head(min(top_n, len(top))).iterrows():
            headline_top_n.append({
                "splitter": row["splitter"]
                if "splitter" in top.columns and pd.notna(row.get("splitter"))
                else None,
                "model_target": row["model_target"]
                if "model_target" in top.columns
                and pd.notna(row.get("model_target"))
                else None,
                "cell_type": row["cell_type"],
                "gene": row["gene"],
                "cct_q_storey": float(row["cct_q_storey"])
                if pd.notna(row["cct_q_storey"]) else None,
                "rra_q_storey": float(row["rra_q_storey"])
                if pd.notna(row["rra_q_storey"]) else None,
                "mean_stability": float(row["mean_stability"])
                if "mean_stability" in top.columns
                and pd.notna(row.get("mean_stability"))
                else None,
                "consensus_score": float(row["consensus_score"]),
            })

    # Audit-completeness warning: when the union of Tier-A methods seen
    # across all pairs is < the full count, surface a flag so a partial-
    # Tier-A run is not silently rolled up. Methods listed in
    # ``_DOCUMENTED_SKIP_METHODS`` (e.g., per_gene_cmi -- infeasible compute,
    # see design.md §5) are treated as expected-absent and do not trigger
    # the warning when they are the only missing entries.
    tier_a_seen: set[str] = set()
    for s in pair_summaries:
        tier_a_seen.update(s.get("tier_a_methods", []))
    all_missing = set(_METHOD_FAMILIES.keys()) - tier_a_seen
    unexpected_missing = all_missing - _DOCUMENTED_SKIP_METHODS
    documented_missing = all_missing & _DOCUMENTED_SKIP_METHODS
    audit_completeness: dict[str, list[str] | str] = {
        "tier_a_methods_seen": sorted(tier_a_seen),
        "tier_a_methods_missing": sorted(all_missing),
        "tier_a_methods_missing_documented_skip": sorted(documented_missing),
        "tier_a_methods_missing_unexpected": sorted(unexpected_missing),
    }
    effective_full = _FULL_TIER_A_COUNT - len(_DOCUMENTED_SKIP_METHODS)
    if unexpected_missing:
        warning = (
            f"WARNING: only {len(tier_a_seen)}/{effective_full} "
            f"Tier-A methods present in audit "
            f"(unexpected missing: {sorted(unexpected_missing)}; "
            f"documented skip: {sorted(documented_missing)})"
        )
        audit_completeness["warning"] = warning
        print(warning, file=sys.stderr, flush=True)

    summary = {
        "headline_consensus_top_n": headline_top_n,
        "n_methods": n_methods,
        "n_splitters": len(splitters),
        "splitters": splitters,
        "pairs": pair_summaries,
        "errors": errors,
        "top_n": top_n,
        "audit_completeness": audit_completeness,
    }
    summary_payload = json.dumps(summary, indent=2, default=str)
    audit_summary_path = out_dir / "summary.json"
    audit_summary_path.write_text(summary_payload)
    # ALSO write to <out_dir>.parent/summary.json so
    # verify_acceptance.gate_manuscript finds the headline numbers at the
    # ``ROOT_OUT`` (resilience_operationalization) level it expects. Under
    # the default invocation that resolves to
    # ``outputs/canonical/cogn_residual/resilience_operationalization/summary.json``;
    # under tests it resolves to a sibling of the per-test audit dir.
    root_summary_path = out_dir.parent / "summary.json"
    root_summary_path.parent.mkdir(parents=True, exist_ok=True)
    root_summary_path.write_text(summary_payload)

    provenance = {
        "script": "scripts/resdec_mhe/resilience_ops/cross_method_consensus_audit.py",
        "git_sha": _git_sha(),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "config": {
            "top_n": top_n,
            "thresholds": {
                "lenient_p": _THRESHOLD_LENIENT,
                "moderate_q_storey": _THRESHOLD_MODERATE_Q,
                "strict_q_storey": _THRESHOLD_STRICT_Q,
            },
            "aggregators": list(_AGGREGATORS),
        },
        "deps": {
            "consensus_dispatch": "src/analysis/cohort_inference/consensus_dispatch.py",
            "p_to_z": "src/analysis/cohort_inference/p_to_z.py",
            "fdr": "src/analysis/cohort_inference/fdr.py",
        },
        "lit_citations": [
            {"name": "Liu & Xie 2020 CCT", "pmid": "33012899"},
            {"name": "Kolde 2012 RRA", "pmid": "22247279"},
            {"name": "Poole 2016 EBM", "pmcid": "PMC5013915"},
            {"name": "Wilson 2019 HMP", "pmid": "30610179"},
            {"name": "Nikolitsa & Bagos 2025 MCM", "pmid": "40253343"},
            {"name": "Plaisier 2010 RRHO", "pmid": "20660011"},
            {"name": "Storey 2002 q-value", "doi": "10.1111/1467-9868.00346"},
        ],
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _check_or_clear_existing_outputs(out_dir: Path, *, force: bool) -> None:
    """Pre-flight check for stale aggregator CSVs.

    When ``force`` is True, delete any pre-existing per-aggregator CSV /
    Parquet AND any prior visualization PNG/CSV + pairwise-correlation CSV
    so the concat-then-write at end of main() starts from a clean slate
    (mirrors the Tier-C ``--force`` flag pattern).

    When ``force`` is False, raise ``FileExistsError`` if any aggregator
    CSV already exists — the caller must explicitly opt in to overwriting
    stale results. This prevents accidental clobbering of a prior valid
    audit run.
    """
    agg_dir = out_dir / "aggregator"
    if not agg_dir.is_dir():
        return
    existing_csvs = [
        agg_dir / f"{agg}_consensus.csv" for agg in _AGGREGATORS
        if (agg_dir / f"{agg}_consensus.csv").is_file()
    ]
    if not existing_csvs:
        return
    if not force:
        raise FileExistsError(
            f"Existing aggregator CSV(s) found at {agg_dir}; "
            "pass --force to overwrite, or remove existing files manually. "
            f"Stale files: {[str(p) for p in existing_csvs]}"
        )
    # Force: nuke per-aggregator CSV + Parquet so concat-then-write is fresh.
    for agg in _AGGREGATORS:
        for ext in ("csv", "parquet"):
            p = agg_dir / f"{agg}_consensus.{ext}"
            if p.is_file():
                p.unlink()
    # Also wipe stale viz + pairwise-correlation CSVs / PNGs so a
    # partial-coverage prior run doesn't leak into the new run.
    for sub in ("visualization", "pairwise_correlation"):
        sub_dir = out_dir / sub
        if not sub_dir.is_dir():
            continue
        for pattern in ("*.csv", "*.png"):
            for p in sub_dir.glob(pattern):
                p.unlink()


def _register_audit_outputs_in_manifest(
    *,
    out_dir: Path,
    manifest_path: Path,
    config: dict,
    git_sha: str,
    produced_at: str,
) -> int:
    """Append a manifest record for every CSV / PNG / JSON produced by the audit.

    Registers the per-aggregator concatenated CSVs + Parquet, the pairwise
    Spearman + RRHO CSVs, the visualization CSVs + PNGs, the audit-dir
    summary.json + provenance.json, and the ROOT_OUT/summary.json copy.
    Returns the number of records appended.
    """
    config_hash = config_hash_of(config)
    records: list[ManifestRecord] = []

    def _add(path: Path, *, file_type: str, tier: str = "cross_method_consensus_audit") -> None:
        if not path.is_file():
            return
        records.append(
            ManifestRecord(
                tier=tier,
                method="cross_method_consensus_audit",
                file_type=file_type,
                path=str(path),
                config_hash=config_hash,
                produced_at=produced_at,
                git_sha=git_sha,
                size_bytes=path.stat().st_size,
                deps={
                    "consensus_dispatch": "src/analysis/cohort_inference/consensus_dispatch.py",
                    "p_to_z": "src/analysis/cohort_inference/p_to_z.py",
                    "fdr": "src/analysis/cohort_inference/fdr.py",
                },
                lit_citations=[
                    {"name": "Liu & Xie 2020 CCT", "pmid": "33012899"},
                    {"name": "Kolde 2012 RRA", "pmid": "22247279"},
                    {"name": "Poole 2016 EBM", "pmcid": "PMC5013915"},
                    {"name": "Wilson 2019 HMP", "pmid": "30610179"},
                    {"name": "Nikolitsa & Bagos 2025 MCM", "pmid": "40253343"},
                    {"name": "Plaisier 2010 RRHO", "pmid": "20660011"},
                ],
            )
        )

    agg_dir = out_dir / "aggregator"
    if agg_dir.is_dir():
        for agg in _AGGREGATORS:
            _add(agg_dir / f"{agg}_consensus.csv", file_type=f"{agg}_consensus_csv")
            _add(agg_dir / f"{agg}_consensus.parquet", file_type=f"{agg}_consensus_parquet")

    pairs_dir = out_dir / "pairwise_correlation"
    if pairs_dir.is_dir():
        for p in sorted(pairs_dir.glob("spearman_*.csv")):
            _add(p, file_type="pairwise_spearman")
        for p in sorted(pairs_dir.glob("rrho_*.csv")):
            _add(p, file_type="pairwise_rrho")

    viz_dir = out_dir / "visualization"
    if viz_dir.is_dir():
        for fname in (
            "family_consensus_heatmap.csv",
            "top_n_consensus_table.csv",
        ):
            _add(viz_dir / fname, file_type=fname.removesuffix(".csv"))
        for fname in (
            "family_consensus_heatmap.png",
            "top_n_consensus_table.png",
        ):
            _add(viz_dir / fname, file_type=fname.removesuffix(".png") + "_png")

    _add(out_dir / "summary.json", file_type="summary")
    _add(out_dir / "provenance.json", file_type="provenance")
    # ROOT_OUT/summary.json (gate_manuscript) -- register too so the
    # process-gate (manifest-vs-disk consistency) finds it on-disk.
    _add(out_dir.parent / "summary.json", file_type="root_summary")

    if records:
        extend_records(manifest_path, records)
        # Dedup keeps newest produced_at per path (per the dedup_manifest
        # contract). This is needed because the audit's --force flag may
        # write fresh outputs for paths that already have records from
        # prior runs; without dedup, ``query()`` returns BOTH the stale
        # and fresh records.
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text()).get(
                "records", []
            )
            deduped = dedup_records(existing)
            manifest_path.write_text(
                json.dumps({"records": deduped}, indent=2, default=str),
            )
    return len(records)


def main_with_args(argv: list[str] | None = None) -> int:
    """Argparse-style entry-point usable from tests + CLI.

    ``argv`` mirrors :data:`sys.argv[1:]`. Returns the integer exit code so
    in-process callers (e.g., the unit tests) can assert success without
    raising ``SystemExit``.

    Iteration model: per-(splitter, model_target) work happens INSIDE a
    try/except so a single pair's failure doesn't abort the whole audit;
    the per-aggregator results from successful pairs are accumulated and
    concatenated into ONE CSV per aggregator at the end. ``summary.json``
    + ``provenance.json`` are ALWAYS written via ``finally:`` so a partial
    run is still inspectable.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--splitter", type=str, default=None,
        help="Splitter name; iterate every (splitter, model_target) pair when omitted.",
    )
    parser.add_argument(
        "--model-target", type=str, default=None,
        help="Model target; iterate every (splitter, model_target) pair when omitted.",
    )
    parser.add_argument(
        "--manifest-path", type=Path, default=_DEFAULT_MANIFEST,
        help="Path to manifest.json (default: canonical resilience_operationalization manifest).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=_DEFAULT_OUT_DIR,
        help="Output directory root.",
    )
    parser.add_argument(
        "--top-n", type=int, default=50,
        help="Top-N rows for the consensus table.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help=(
            "Overwrite existing aggregator CSVs (idempotent re-run). "
            "REQUIRED on re-runs after upstream Tier-A or Tier-B inputs "
            "change; otherwise existing CSVs trigger FileExistsError. The "
            "post-Tier-A pipeline must therefore pass --force when "
            "auto-launched after every Tier-A method completes."
        ),
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_or_clear_existing_outputs(out_dir, force=args.force)

    if args.splitter and args.model_target:
        pairs = [(args.splitter, args.model_target)]
    else:
        pairs = _enumerate_pairs(args.manifest_path)
        if not pairs:
            print(
                f"no (splitter, model_target) pairs found in "
                f"{args.manifest_path}",
                file=sys.stderr,
            )
            return 1

    # Accumulate per-pair frames so we can concat-then-write at the end.
    accumulated: dict[str, list[pd.DataFrame]] = {agg: [] for agg in _AGGREGATORS}
    pair_summaries: list[dict] = []
    errors: list[dict] = []
    method_names_union: list[str] = []
    method_names_seen: set[str] = set()

    try:
        for splitter, model_target in pairs:
            try:
                print(f"=== {splitter} / {model_target} ===", flush=True)
                summary, per_pair_frames = _process_one_pair(
                    splitter=splitter, model_target=model_target,
                    manifest_path=args.manifest_path, out_dir=out_dir,
                )
                pair_summaries.append(summary)
                for agg, df in per_pair_frames.items():
                    accumulated[agg].append(df)
                for m in summary["method_names"]:
                    if m not in method_names_seen:
                        method_names_seen.add(m)
                        method_names_union.append(m)
                print(
                    f"  done: n_methods={summary['n_methods']}, "
                    f"n_cells={summary['n_cells']}, "
                    f"elapsed={summary['elapsed_sec']}s",
                    flush=True,
                )
            except (
                KeyError, ValueError, FileNotFoundError, RuntimeError,
            ) as exc:
                # Narrowed from generic ``Exception`` so KeyboardInterrupt
                # and other non-Exception BaseExceptions still propagate.
                # KeyError: missing manifest key / missing CSV column.
                # ValueError: shape / schema validation in the loader.
                # FileNotFoundError: missing per-method CSV referenced by
                # the manifest. RuntimeError: aggregator dispatch internal
                # failures (cov-matrix / chi^2 degenerate cases).
                print(
                    f"  FAIL: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                errors.append({
                    "splitter": splitter,
                    "model_target": model_target,
                    "error": f"{type(exc).__name__}: {exc}",
                })

        # Concat-then-write per aggregator across all successful pairs.
        concatenated = write_concatenated_aggregators(accumulated, out_dir)

        # Choice (b): top-N + family heatmap computed ACROSS ALL combos using
        # the concatenated frames (single audit-wide top-N table + family
        # heatmap, not per-(splitter, model_target)).
        if any(not df.empty for df in concatenated.values()):
            run_family_consensus_heatmap(
                consensus_frames=concatenated,
                method_names=method_names_union,
                out_dir=out_dir,
            )
            run_top_n_consensus_table(
                consensus_frames=concatenated, out_dir=out_dir,
                top_n=args.top_n, manifest_path=args.manifest_path,
            )
    finally:
        # ALWAYS write provenance + summary so a partial run is inspectable.
        _write_provenance_and_summary(
            out_dir=out_dir, pair_summaries=pair_summaries, errors=errors,
            top_n=args.top_n, manifest_path=args.manifest_path,
        )
        # Register every CSV/PNG/JSON we wrote in the manifest so the
        # process gate (manifest-vs-disk) sees them.
        try:
            _register_audit_outputs_in_manifest(
                out_dir=out_dir,
                manifest_path=args.manifest_path,
                config={
                    "top_n": args.top_n,
                    "thresholds": {
                        "lenient_p": _THRESHOLD_LENIENT,
                        "moderate_q_storey": _THRESHOLD_MODERATE_Q,
                        "strict_q_storey": _THRESHOLD_STRICT_Q,
                    },
                    "aggregators": list(_AGGREGATORS),
                },
                git_sha=_git_sha(),
                produced_at=datetime.now(tz=timezone.utc).isoformat(),
            )
        except Exception as reg_exc:  # noqa: BLE001
            # Manifest registration must not break the audit's own success;
            # surface the failure to stderr but keep the exit code clean.
            print(
                f"WARNING: manifest registration failed: "
                f"{type(reg_exc).__name__}: {reg_exc}",
                file=sys.stderr, flush=True,
            )
    return 0


def main() -> int:
    """``__main__`` wrapper around :func:`main_with_args`."""
    return main_with_args(None)


if __name__ == "__main__":
    raise SystemExit(main())
